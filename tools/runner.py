"""Run experiment games: policy x opponent x opening x colour (x repeat), in parallel, resumable.

Each game starts fresh worker processes for both sides through the starter's
controller (`play_game` with `starting_fen`), using the official 30 s + 0.3 s
time control. Results are appended to experiments/runs/<run_id>/:

    run.json      run parameters, host, variant manifest hash (written once)
    games.jsonl   one record per finished game
    moves.jsonl   one record per move of ours: controller elapsed + parsed #T telemetry

Re-running the same command skips scenarios already in games.jsonl.

Usage:
    uv run python tools/runner.py --split dev --policies clock,combined \
        --opponents minimax,opp_shallow,opp_material --workers 6 --run-id dev-01
Options:
    --repeats N    play each (opening, opponent, colour, policy) N times with distinct seeds
    --limit N      only run the first N pending scenarios (smoke tests)
    --pin          Linux only: pin pool worker k (and its agent processes) to CPU first_cpu+k
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path



ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from build_variants import check as check_variants  # noqa: E402
from openings import load_split  # noqa: E402

AGENTS_DIR = ROOT / "experiments" / "agents"
RUNS_DIR = ROOT / "experiments" / "runs"
PUBLIC = {"random", "greedy"}
OURS, THEIRS = "ours", "opponent"


def stable_seed(*parts) -> int:
    digest = hashlib.sha256("|".join(map(str, parts)).encode()).digest()
    return int.from_bytes(digest[:4], "big")


def file_sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def resolve_opponent(name: str, manifest: dict) -> dict:
    if name in PUBLIC:
        return {"name": name, "kind": "public", "path": None, "sha256": None}
    if name == "minimax":
        path = ROOT / "workspace" / "example_minimax.py"
    elif name in manifest["variants"]:
        path = ROOT / manifest["variants"][name]["file"]
    elif name.endswith(".py"):
        path = Path(name).resolve()
    else:
        raise SystemExit(f"unknown opponent {name!r}")
    return {"name": name, "kind": "file", "path": str(path), "sha256": file_sha(path)}


def build_scenarios(split: str, openings: list[dict], policies: list[str], opponents: list[str],
                    repeats: int) -> list[dict]:
    scenarios = []
    for opening in openings:
        for opponent in opponents:
            for color in ("white", "black"):
                for rep in range(repeats):
                    # Same seed for every policy in a (opening, opponent, colour, repeat) unit: paired design.
                    seed = stable_seed(split, opening["id"], opponent, color, rep)
                    for policy in policies:
                        scenarios.append({
                            "id": f"{split}|{opening['id']}|{opponent}|{color}|r{rep}|{policy}",
                            "unit": f"{opening['id']}|{opponent}|{color}|r{rep}",
                            "split": split, "opening_id": opening["id"], "family": opening["family"],
                            "fen": opening["fen"], "opponent": opponent, "color": color, "rep": rep,
                            "policy": policy, "seed": seed,
                        })
    return scenarios


# ── executed inside pool workers ───────────────────────────────────────────
def _pin_worker(cpu_queue) -> None:
    cpu = cpu_queue.get()
    os.sched_setaffinity(0, {cpu})   # child agent processes inherit the affinity


def _endpoint(spec: dict):
    from chess_student_app.controller import LocalEndpoint, WorkerEndpoint

    if spec["kind"] == "public":
        from public_agents import GreedyAgent, RandomAgent

        return LocalEndpoint(RandomAgent() if spec["name"] == "random" else GreedyAgent())
    return WorkerEndpoint(spec["path"])


def play_scenario(scenario: dict, ours: dict, theirs: dict) -> tuple[dict, list[dict]]:
    from chess_student_app.controller import GameConfig, play_game

    config = GameConfig()
    started_wall = datetime.now(timezone.utc).isoformat(timespec="seconds")
    started = time.perf_counter()
    a = b = None
    try:
        a, b = _endpoint(ours), _endpoint(theirs)
        we_are_white = scenario["color"] == "white"
        white, black = (a, b) if we_are_white else (b, a)
        out = play_game(
            white, black,
            white_id=OURS if we_are_white else THEIRS,
            black_id=THEIRS if we_are_white else OURS,
            white_opponent_id=theirs["name"] if we_are_white else scenario["policy"],
            black_opponent_id=scenario["policy"] if we_are_white else theirs["name"],
            match_id=scenario["id"], match_game_index=1, seed=scenario["seed"],
            config=config, starting_fen=scenario["fen"],
        )
    finally:
        for endpoint in (a, b):
            if endpoint is not None:
                endpoint.close()
    duration = time.perf_counter() - started
    res = out["result"]
    we_are_white = scenario["color"] == "white"
    score = res["white_score"] if we_are_white else res["black_score"]
    fault = None if res["fault_agent_id"] is None else ("self" if res["fault_agent_id"] == OURS else "opponent")

    elapsed_by_ply = {c["ply"]: c["elapsed_seconds"] for c in out["move_callbacks"] if c["agent_id"] == OURS}
    traces: dict[int, dict] = {}
    for log in out["callback_logs"]:
        if log["agent_id"] == OURS and log["callback"] == "choose_move":
            for line in log["text"].splitlines():
                if line.startswith("#T"):
                    try:
                        trace = json.loads(line[2:])
                    except json.JSONDecodeError:
                        continue
                    traces[trace["ply"]] = trace
    # Both plies count moves played since the starting FEN (telemetry: len(move_history) + 1).
    moves = [{"id": scenario["id"], "ply": ply, "elapsed": elapsed, "trace": traces.get(ply)}
             for ply, elapsed in sorted(elapsed_by_ply.items())]

    record = {
        **{k: scenario[k] for k in ("id", "unit", "split", "opening_id", "family", "opponent", "color",
                                    "rep", "policy", "seed")},
        "starting_fen": scenario["fen"],
        "result": res["result"], "score": score, "termination": res["termination_code"], "fault": fault,
        "plies": len(res["moves"]),
        "our_time": res["white_time"] if we_are_white else res["black_time"],
        "opp_time": res["black_time"] if we_are_white else res["white_time"],
        "ours_sha256": ours["sha256"], "opp_sha256": theirs["sha256"],
        "initialization_faults": out["initialization_faults"], "hook_faults": out["hook_faults"],
        "telemetry_moves": len(traces), "our_moves": len(elapsed_by_ply),
        "started": started_wall, "duration": round(duration, 2), "pid": os.getpid(),
        "pgn": res["pgn"],
    }
    return record, moves


# ── driver ─────────────────────────────────────────────────────────────────
def host_info() -> dict:
    import chess as chess_module

    return {"platform": platform.platform(), "python": platform.python_version(),
            "chess": chess_module.__version__, "cpus": os.cpu_count(), "machine": platform.machine()}


def read_done(path: Path) -> set[str]:
    if not path.exists():
        return set()
    done, valid, torn = set(), [], 0
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:  # torn line from an interrupted write: drop it, the game is replayed
                torn += 1
                continue
            if record["id"] not in done:
                done.add(record["id"])
                valid.append(line + "\n")
            else:
                torn += 1
    if torn:   # rewrite so the next append starts on a clean line
        tmp = path.with_suffix(".jsonl.tmp")
        tmp.write_text("".join(valid), encoding="utf-8")
        os.replace(tmp, path)
        print(f"repaired {path.name}: dropped {torn} torn or duplicate line(s)")
    return done


def clean_moves(path: Path, done: set[str]) -> int:
    """Keep only move records of finished games, once per (id, ply); return how many were dropped.

    A game's moves are written just before its games.jsonl record, so an interruption in
    between leaves orphan move records that a resumed run would otherwise duplicate.
    """
    if not path.exists():
        return 0
    kept, seen, dropped = [], set(), 0
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:      # torn final line
                dropped += 1
                continue
            key = (record["id"], record["ply"])
            if record["id"] not in done or key in seen:
                dropped += 1
                continue
            seen.add(key)
            kept.append(line if line.endswith("\n") else line + "\n")
    if dropped:
        tmp = path.with_suffix(".jsonl.tmp")
        tmp.write_text("".join(kept), encoding="utf-8")
        os.replace(tmp, path)
    return dropped


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--split", required=True, choices=("pilot", "dev", "test"))
    parser.add_argument("--policies", required=True, help="comma list of variant names (manifest)")
    parser.add_argument("--opponents", required=True, help="comma list: minimax, random, greedy, opp_*, or a .py path")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--order-seed", type=int, default=12345)
    parser.add_argument("--pin", action="store_true")
    parser.add_argument("--first-cpu", type=int, default=0)
    parser.add_argument("--allow-stale", action="store_true", help="run even if variants do not match the source")
    args = parser.parse_args()

    problems = check_variants(AGENTS_DIR)
    if problems and not args.allow_stale:
        for p in problems:
            print("variant check:", p)
        print("rebuild with tools/build_variants.py (or pass --allow-stale)")
        return 2
    manifest = json.loads((AGENTS_DIR / "manifest.json").read_text(encoding="utf-8"))

    policies = args.policies.split(",")
    opponents = args.opponents.split(",")
    for p in policies:
        if p not in manifest["variants"]:
            raise SystemExit(f"unknown policy {p!r}")
    ours = {p: {"name": p, "kind": "file", "path": str(ROOT / manifest["variants"][p]["file"]),
                "sha256": manifest["variants"][p]["sha256"]} for p in policies}
    theirs = {o: resolve_opponent(o, manifest) for o in opponents}

    openings = load_split(args.split)
    run_dir = RUNS_DIR / args.run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    meta = {
        "run_id": args.run_id, "split": args.split, "policies": policies, "opponents": opponents,
        "repeats": args.repeats, "workers": args.workers, "pin": args.pin,
        "manifest_source_sha256": manifest["source_sha256"],
        # Exact identities of everything that decides a game: a resumed run must match all of them.
        "policy_sha256": {p: ours[p]["sha256"] for p in policies},
        "opponent_sha256": {o: theirs[o]["sha256"] for o in opponents},
        "openings_sha256": hashlib.sha256(json.dumps(openings, sort_keys=True).encode()).hexdigest(),
        "variants": {p: manifest["variants"][p] for p in policies},
        "opponent_files": theirs, "host": host_info(),
    }
    meta_path = run_dir / "run.json"
    if meta_path.exists():
        old = json.loads(meta_path.read_text(encoding="utf-8"))
        keys = ("split", "policies", "opponents", "repeats", "manifest_source_sha256",
                "policy_sha256", "opponent_sha256", "openings_sha256")
        changed = [k for k in keys if old.get(k) != meta[k]]
        if changed:
            raise SystemExit(f"{meta_path} exists with different {changed}; use a new --run-id")
    else:
        meta["created"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
        meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    scenarios = build_scenarios(args.split, openings, policies, opponents, args.repeats)
    random.Random(args.order_seed).shuffle(scenarios)    # interleave policies over time
    games_path, moves_path = run_dir / "games.jsonl", run_dir / "moves.jsonl"
    done = read_done(games_path)
    dropped = clean_moves(moves_path, done)
    if dropped:
        print(f"removed {dropped} move records of unfinished or duplicated games from {moves_path.name}")
    pending = [s for s in scenarios if s["id"] not in done]
    if args.limit:
        pending = pending[: args.limit]
    print(f"run {args.run_id}: {len(scenarios)} scenarios, {len(done)} done, {len(pending)} to play, "
          f"P={args.workers}", flush=True)
    if not pending:
        return 0

    pool_kwargs = {}
    if args.pin:
        if not hasattr(os, "sched_setaffinity"):
            raise SystemExit("--pin needs Linux (os.sched_setaffinity)")
        import multiprocessing

        cpu_queue = multiprocessing.Manager().Queue()
        for k in range(args.workers):
            cpu_queue.put(args.first_cpu + k)
        pool_kwargs = {"initializer": _pin_worker, "initargs": (cpu_queue,)}

    t0 = time.perf_counter()
    finished = faults = 0
    with ProcessPoolExecutor(args.workers, **pool_kwargs) as pool, \
            games_path.open("a", encoding="utf-8") as games_fh, moves_path.open("a", encoding="utf-8") as moves_fh:
        futures = {pool.submit(play_scenario, s, ours[s["policy"]], theirs[s["opponent"]]): s for s in pending}
        for future in as_completed(futures):
            scenario = futures[future]
            try:
                record, moves = future.result()
            except Exception as exc:   # infrastructure failure: report, do not record (re-run picks it up)
                print(f"ERROR {scenario['id']}: {type(exc).__name__}: {exc}", flush=True)
                continue
            for m in moves:
                moves_fh.write(json.dumps(m, separators=(",", ":")) + "\n")
            moves_fh.flush()
            games_fh.write(json.dumps(record, separators=(",", ":")) + "\n")
            games_fh.flush()
            finished += 1
            faults += record["fault"] == "self"
            rate = (time.perf_counter() - t0) / finished
            print(f"[{finished}/{len(pending)}] {record['id']} {record['result']} {record['termination']}"
                  f" score={record['score']} self_faults={faults} eta={rate * (len(pending) - finished) / 60:.1f}m",
                  flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
