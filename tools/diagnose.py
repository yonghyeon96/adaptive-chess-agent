"""Fixed-position diagnostics: every policy on identical boards and clocks vs a long-search reference.

Games show whether a policy scores better; these diagnostics show *why*, on positions
where all policies face exactly the same board and clock:

    sample   rebuild positions where our agent moved in recorded dev games (PGN + the
             telemetry clock), drop forced moves, stratify by game phase.
    run      for each position, every policy chooses a move from a fresh agent with the
             recorded clock; the Clock-only engine then searches --ref-budget seconds to a
             reference depth D, and every distinct candidate move (policy choices, the move
             held before an extension, and the reference move itself) is searched on its own
             to depth D from an empty transposition table. Resumable.
    rescore  keep an earlier run's choices, reference depth and move; re-score every
             candidate that way into a new directory (diag-01 shared the reference search's
             TT, so deeper entries could leak into candidate scores).
    report   agreement with the reference move, centipawn loss at depth D, misleading
             stability (stopped early on a move that loses >= 50 cp), extension outcomes
             against Clock-only on the same positions, phase breakdown, and paired
             differences vs Clock-only.

The reference is a longer search by the same engine: a diagnostic yardstick, not ground
truth. Only dev-split games are sampled; the held-out test split is never touched.

Usage:
    uv run python tools/diagnose.py sample --runs experiments/runs/dev-02-self --n 150 --out experiments/diagnostics/diag-01
    uv run python tools/diagnose.py run experiments/diagnostics/diag-01 --workers 8
    uv run python tools/diagnose.py report experiments/diagnostics/diag-01 --out experiments/diagnostics/diag-01/summary.md
    uv run python tools/diagnose.py rescore experiments/diagnostics/diag-01 --out experiments/diagnostics/diag-02
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import importlib.util
import io
import json
import random
import statistics
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from time import perf_counter

import chess
import chess.pgn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from analyze import load_runs, table  # noqa: E402
from runner import file_sha, host_info, stable_seed  # noqa: E402

AGENTS_DIR = ROOT / "experiments" / "agents"
DEFAULT_POLICIES = ("clock", "stop", "extend", "combined", "clock_plus")
PHASE_WEIGHT = {chess.KNIGHT: 1, chess.BISHOP: 1, chess.ROOK: 2, chess.QUEEN: 4}
LOSS_CAP = 1000          # centipawns; mate scores and huge swings are capped
MISLEADING_CP = 50       # stopped early on a move this much worse than the reference move
BLUNDER_CP = 150
RESCORE_LIMIT = 120.0    # seconds per candidate for the independent depth-D re-score


def phase_bucket(board: chess.Board) -> str:
    phase = sum(w * len(board.pieces(pt, c)) for pt, w in PHASE_WEIGHT.items() for c in chess.COLORS)
    return "middlegame" if phase >= 16 else ("transition" if phase >= 8 else "endgame")


# ── sample ─────────────────────────────────────────────────────────────────
def sample_positions(runs: list[Path], n: int, seed: int, per_game: int = 2) -> list[dict]:
    games, moves = load_runs(runs)
    for g in games:
        if g["split"] != "dev":
            raise SystemExit(f"{g['id']}: diagnostics sample dev games only")
    traces = {(m["id"], m["ply"]): m["trace"] for m in moves if m.get("trace")}
    buckets: dict[str, list[dict]] = defaultdict(list)
    for g in games:
        game = chess.pgn.read_game(io.StringIO(g["pgn"]))
        board = game.board()
        ours = chess.WHITE if g["color"] == "white" else chess.BLACK
        history: list[str] = []
        for move in game.mainline_moves():
            ply = len(history) + 1
            trace = traces.get((g["id"], ply))
            if (board.turn == ours and trace and not trace.get("forced") and trace.get("b0", 0) > 0
                    and board.legal_moves.count() > 1):
                buckets[phase_bucket(board)].append({
                    "pid": f"{g['id']}@{ply}", "game": g["id"], "ply": ply, "fen": board.fen(),
                    "start_fen": g["starting_fen"], "history": list(history),
                    "T": trace["T"], "inc": 0.3, "phase": phase_bucket(board),
                    "color": g["color"], "game_move": move.uci(),
                })
            board.push(move)
            history.append(move.uci())

    rng = random.Random(seed)
    names = ["middlegame", "transition", "endgame"]
    quota = {b: n // 3 + (1 if k < n % 3 else 0) for k, b in enumerate(names)}
    chosen, used = [], Counter()
    leftovers = []
    for b in names:
        pool = buckets.get(b, [])
        rng.shuffle(pool)
        take = []
        for pos in pool:
            if len(take) < quota[b] and used[(pos["game"], b)] < per_game:
                take.append(pos)
                used[(pos["game"], b)] += 1
            else:
                leftovers.append(pos)
        chosen += take
    rng.shuffle(leftovers)          # a short bucket is filled from the others, same per-game cap
    picked = {p["pid"] for p in chosen}
    for pos in leftovers:
        if len(chosen) >= n:
            break
        if pos["pid"] not in picked and used[(pos["game"], pos["phase"])] < per_game:
            chosen.append(pos)
            picked.add(pos["pid"])
            used[(pos["game"], pos["phase"])] += 1
    if len(chosen) < n:
        print(f"warning: only {len(chosen)} of {n} positions satisfy the per-game cap", file=sys.stderr)
    return sorted(chosen, key=lambda p: p["pid"])


# ── run (inside pool workers) ─────────────────────────────────────────────
_MODULES: dict = {}


def _module(name: str):
    if name not in _MODULES:
        path = AGENTS_DIR / f"{name}.py"
        spec = importlib.util.spec_from_file_location(f"diag_{name}", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _MODULES[name] = mod
    return _MODULES[name]


def _history_keys(pos: dict) -> set:
    board = chess.Board(pos["start_fen"])
    keys = {board._transposition_key()}
    for uci in pos["history"]:
        board.push_uci(uci)
        keys.add(board._transposition_key())
    return keys                      # includes the current position


def _parse_trace(text: str) -> dict | None:
    for line in text.splitlines():
        if line.startswith("#T"):
            return json.loads(line[2:])
    return None


def choose(name: str, pos: dict, keys: set, seed: int) -> dict:
    from chess_tournament_api import Observation

    mod = _module(name)
    agent = mod.AlphaGoAgent()
    agent.initialize(color=pos["color"], opponent_id="diag", time_control=(30.0, pos["inc"]), seed=seed)
    agent.game_keys = set(keys)
    obs = Observation(fen=pos["fen"], move_history=tuple(pos["history"]), my_remaining_time=pos["T"],
                      opponent_remaining_time=pos["T"], increment=pos["inc"], color=pos["color"],
                      opponent_id="diag", match_game_index=1, seed=seed)
    buf = io.StringIO()
    started = perf_counter()
    with contextlib.redirect_stdout(buf):
        uci = agent.choose_move(obs)
    wall = perf_counter() - started
    trace = _parse_trace(buf.getvalue())
    pre = None
    if trace and trace.get("ext"):
        pre = next((d[1] for d in trace["d"] if d[0] == trace["ext"]), None)
    return {"move": uci, "pre_ext_move": pre, "wall": round(wall, 4), "trace": trace}


def rescore(fen: str, keys: set, depth: int, uci: str, limit: float = RESCORE_LIMIT) -> int | None:
    """Depth-`depth` score of one root move, searched on its own from an empty TT and history.

    Iterative deepening 1..depth restricted to that move, so no entry from another candidate or from
    a deeper aborted iteration can leak into the score; every candidate (the reference move included)
    is scored the same way. None if the search does not finish within `limit` seconds.
    """
    mod = _module("clock")
    board = chess.Board(fen)
    searcher = mod.Searcher(set(keys), perf_counter() + limit)
    move = chess.Move.from_uci(uci)
    score = None
    try:
        for d in range(1, depth + 1):
            _, score = searcher.search_root(board, d, [move])
    except mod.SearchTimeout:
        return None
    return score


def rescore_all(fen: str, keys: set, depth: int, ref_move: str, candidates: set[str]) -> dict:
    scores = {u: rescore(fen, keys, depth, u) for u in sorted(candidates | {ref_move})}
    return {"score": scores[ref_move], "scores": scores, "rescore": "independent"}


def reference(pos: dict, keys: set, budget: float, candidates: set[str]) -> dict:
    mod = _module("clock")
    cfg = dict(mod.CONFIG, stop=False, extend=False)
    board = chess.Board(pos["fen"])
    agent = mod.AlphaGoAgent()
    agent.game_keys = set(keys)
    root = mod.order_moves(board, list(board.legal_moves))
    trace = mod.MoveTrace(pos["ply"], pos["T"], budget, budget)
    agent._iterative_deepening(board, root, perf_counter(), budget, budget, trace, cfg)
    done = trace.data["d"]
    depth, ref_move, id_score = done[-1][0], done[-1][1], done[-1][2]
    return {"depth": depth, "move": ref_move, "id_score": id_score, "mate_bound": mod.MATE_BOUND,
            **rescore_all(pos["fen"], keys, depth, ref_move, candidates)}


def candidates_of(result: dict) -> set[str]:
    return {r["move"] for r in result["policies"].values()} | {
        r["pre_ext_move"] for r in result["policies"].values() if r["pre_ext_move"]}


def analyse(pos: dict, policies: list[str], ref_budget: float) -> dict:
    keys = _history_keys(pos)
    before = keys - {chess.Board(pos["fen"])._transposition_key()}   # choose_move adds the current key
    seed = stable_seed("diag", pos["pid"])
    out = {"pid": pos["pid"], "phase": pos["phase"], "T": pos["T"], "policies": {}}
    for name in policies:
        out["policies"][name] = choose(name, pos, before, seed)
    out["ref"] = reference(pos, keys, ref_budget, candidates_of(out))
    return out


def _worker(job: tuple) -> dict:
    pos, policies, ref_budget = job
    return analyse(pos, policies, ref_budget)


def _rescore_worker(job: tuple) -> dict:
    """Keep an earlier run's policy choices, reference depth and move; re-score every candidate."""
    pos, result = job
    old = result["ref"]
    new = dict(result)
    new["ref"] = {"depth": old["depth"], "move": old["move"], "mate_bound": old["mate_bound"],
                  "id_score": old.get("id_score", old["score"]), "shared_tt_scores": old["scores"],
                  **rescore_all(pos["fen"], _history_keys(pos), old["depth"], old["move"], candidates_of(result))}
    return new


# ── report ─────────────────────────────────────────────────────────────────
def loss_of(ref: dict, uci: str | None) -> float | None:
    if uci is None:
        return None
    score = ref["scores"].get(uci)
    best = ref["score"]
    if score is None or best is None:
        return None
    if max(abs(best), abs(score)) >= ref["mate_bound"]:
        return float(LOSS_CAP) if score < best else 0.0
    return float(max(0, min(LOSS_CAP, best - score)))


def _boot_ci(xs: list[float], iterations: int, seed: int) -> str:
    if not xs:
        return "-"
    rng = random.Random(seed)
    means = sorted(statistics.mean(rng.choices(xs, k=len(xs))) for _ in range(iterations))
    return f"[{means[int(0.025 * iterations)]:+.1f}, {means[min(iterations - 1, int(0.975 * iterations))]:+.1f}]"


def report(results: list[dict], iterations: int = 2000, seed: int = 7) -> str:
    policies = [p for p in DEFAULT_POLICIES if any(p in r["policies"] for r in results)]
    independent = all(r["ref"].get("rescore") == "independent" for r in results)
    method = ("every candidate, the reference move included, searched on its own to depth D from an empty "
              "transposition table" if independent else
              "candidates re-searched at depth D with the reference search's transposition table, the reference "
              "move keeping its iterative-deepening score (approximate: deeper entries can leak in)")
    timeouts = sum(s is None for r in results for s in r["ref"]["scores"].values())
    mate_only = Counter(p for r in results for p, c in r["policies"].items() if _mate_distance_only(r["ref"], c["move"]))
    parts = [f"# Fixed-position diagnostics ({len(results)} positions)",
             f"Reference: Clock-only engine, depth D reached in the reference budget (mean depth "
             f"{statistics.mean(r['ref']['depth'] for r in results):.1f}). Scoring: {method}. Loss = depth-D score "
             f"of the reference move minus that of the chosen move, floored at 0 and capped at {LOSS_CAP} cp; any "
             f"mate-score deficit counts as {LOSS_CAP}.",
             f"Re-score timeouts (excluded): {timeouts}. Losses of {LOSS_CAP} where both moves are mates for the "
             f"same side (only the mate distance differs): "
             + (", ".join(f"{p} {mate_only[p]}" for p in policies if mate_only[p]) or "none") + "."]

    def rows_for(subset: list[dict]) -> list[list]:
        rows = []
        for p in policies:
            agree, losses, used, depth = [], [], [], []
            for r in subset:
                c = r["policies"].get(p)
                if not c:
                    continue
                agree.append(c["move"] == r["ref"]["move"])
                loss = loss_of(r["ref"], c["move"])
                if loss is not None:
                    losses.append(loss)
                t = c["trace"] or {}
                if t.get("used") is not None:
                    used.append(t["used"])
                if t.get("d"):
                    depth.append(t["d"][-1][0])
            rows.append([p, len(agree), f"{100 * statistics.mean(agree):.1f}%" if agree else "-",
                         f"{statistics.mean(losses):.1f}" if losses else "-",
                         f"{100 * sum(x >= MISLEADING_CP for x in losses) / len(losses):.1f}%" if losses else "-",
                         f"{100 * sum(x >= BLUNDER_CP for x in losses) / len(losses):.1f}%" if losses else "-",
                         f"{statistics.mean(used):.2f}" if used else "-",
                         f"{statistics.mean(depth):.2f}" if depth else "-"])
        return rows

    headers = ["policy", "N", "= ref move", "mean loss cp", f"loss>={MISLEADING_CP}", f"loss>={BLUNDER_CP}",
               "time s", "depth"]
    parts += ["## Overall", table(headers, rows_for(results))]
    for phase in ("middlegame", "transition", "endgame"):
        subset = [r for r in results if r["phase"] == phase]
        if subset:
            parts += [f"## Phase: {phase} ({len(subset)} positions)", table(headers, rows_for(subset))]

    # Paired differences vs Clock-only on the same positions.
    if "clock" in policies:
        rows = []
        for p in policies:
            if p == "clock":
                continue
            dl = [loss_of(r["ref"], r["policies"][p]["move"]) - loss_of(r["ref"], r["policies"]["clock"]["move"])
                  for r in results if p in r["policies"] and "clock" in r["policies"]
                  and loss_of(r["ref"], r["policies"][p]["move"]) is not None
                  and loss_of(r["ref"], r["policies"]["clock"]["move"]) is not None]
            rows.append([f"{p} - clock", len(dl), f"{statistics.mean(dl):+.1f}" if dl else "-",
                         _boot_ci(dl, iterations, seed),
                         f"{sum(x < 0 for x in dl)}/{sum(x == 0 for x in dl)}/{sum(x > 0 for x in dl)}"])
        parts += ["## Paired loss difference vs clock (negative = smaller loss; bootstrap over positions)",
                  table(["comparison", "positions", "mean diff cp", "95% CI", "better/same/worse"], rows)]

    # Early stopping: how often a stable verdict hid a worse move.
    rows, cases = [], []
    for p in policies:
        stopped = [r for r in results if p in r["policies"] and (r["policies"][p]["trace"] or {}).get("stop")]
        if not stopped:
            continue
        misleading = []
        for r in stopped:
            c = r["policies"][p]
            loss = loss_of(r["ref"], c["move"])
            if c["move"] != r["ref"]["move"] and loss is not None and loss >= MISLEADING_CP:
                clock = r["policies"].get("clock")
                misleading.append(r)
                cases.append((loss, p, r, clock["move"] if clock else None,
                              loss_of(r["ref"], clock["move"]) if clock else None))
        rescued = sum(1 for r in misleading if "clock" in r["policies"]
                      and (loss_of(r["ref"], r["policies"]["clock"]["move"]) or 0) < MISLEADING_CP)
        rows.append([p, len(stopped), f"{100 * statistics.mean(r['policies'][p]['move'] == r['ref']['move'] for r in stopped):.1f}%",
                     len(misleading), f"{100 * len(misleading) / len(stopped):.1f}%", rescued])
    if rows:
        parts += [f"## Early stopping: misleading stability (stopped, move != reference, loss >= {MISLEADING_CP} cp)",
                  table(["policy", "stopped moves", "= ref move", "misleading", "rate", "Clock-only avoided it"], rows)]
        cases.sort(key=lambda c: -c[0])
        lines = []
        for loss, p, r, cm, cl in cases[:10]:
            c = r["policies"][p]
            lines.append([r["pid"].replace("|", "/"), r["phase"], p, c["move"], f"{loss:.0f}", c["trace"]["stop"],
                          r["ref"]["move"], r["ref"]["depth"], cm or "-", "-" if cl is None else f"{cl:.0f}"])
        parts += ["### Largest misleading-stability cases",
                  table(["position", "phase", "policy", "move", "loss", "stop depth", "ref move", "ref depth",
                         "clock move", "clock loss"], lines)]

    # Extensions: did the extra search move toward the reference? The held move is from a shallower
    # depth, so "before -> after" also contains search Clock-only would have done inside b0; the
    # Clock-only move on the same positions separates that from the extension itself.
    rows = []
    for p in policies:
        ext = [r for r in results if p in r["policies"] and r["policies"][p]["pre_ext_move"]]
        if not ext:
            continue
        changed = improved = worsened = 0
        before, after, clock, vs_clock = [], [], [], []
        for r in ext:
            c = r["policies"][p]
            lb, la = loss_of(r["ref"], c["pre_ext_move"]), loss_of(r["ref"], c["move"])
            lc = loss_of(r["ref"], r["policies"]["clock"]["move"]) if "clock" in r["policies"] else None
            changed += c["move"] != c["pre_ext_move"]
            if lb is not None and la is not None and lc is not None:
                before.append(lb)
                after.append(la)
                clock.append(lc)
                vs_clock.append(la - lc)
                improved += la < lb
                worsened += la > lb

        def avg(xs):
            return f"{statistics.mean(xs):.1f}" if xs else "-"
        rows.append([p, len(ext), f"{100 * changed / len(ext):.1f}%", avg(before), avg(after), avg(clock),
                     f"{statistics.mean(vs_clock):+.1f}" if vs_clock else "-", _boot_ci(vs_clock, iterations, seed),
                     f"{improved}/{worsened}"])
    if rows:
        parts += ["## Extensions (held move at the extension point, final move, and Clock-only on the same positions)",
                  table(["policy", "extended moves", "move changed", "loss held", "loss final", "loss clock",
                         "final - clock", "95% CI", "final vs held better/worse"], rows)]
    return "\n\n".join(parts) + "\n"


def _mate_distance_only(ref: dict, uci: str | None) -> bool:
    score, best, bound = ref["scores"].get(uci), ref["score"], ref["mate_bound"]
    if score is None or best is None or score >= best:
        return False
    return abs(score) >= bound and abs(best) >= bound and (score > 0) == (best > 0)


# ── driver ─────────────────────────────────────────────────────────────────
def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                pass                 # torn final line: that position is re-run
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sample")
    s.add_argument("--runs", nargs="+", type=Path, required=True)
    s.add_argument("--n", type=int, default=150)
    s.add_argument("--seed", type=int, default=1)
    s.add_argument("--out", type=Path, required=True)
    r = sub.add_parser("run")
    r.add_argument("dir", type=Path)
    r.add_argument("--policies", default=",".join(DEFAULT_POLICIES))
    r.add_argument("--ref-budget", type=float, default=10.0)
    r.add_argument("--workers", type=int, default=8)
    r.add_argument("--limit", type=int, default=0)
    q = sub.add_parser("rescore")
    q.add_argument("src", type=Path)
    q.add_argument("--out", type=Path, required=True)
    q.add_argument("--workers", type=int, default=8)
    p = sub.add_parser("report")
    p.add_argument("dir", type=Path)
    p.add_argument("--out", type=Path)
    args = parser.parse_args()

    if args.cmd == "sample":
        positions = sample_positions(args.runs, args.n, args.seed)
        args.out.mkdir(parents=True, exist_ok=True)
        path = args.out / "positions.jsonl"
        if path.exists():
            raise SystemExit(f"{path} exists; choose a new directory")
        path.write_text("".join(json.dumps(x) + "\n" for x in positions), encoding="utf-8")
        print(f"{len(positions)} positions -> {path}: {dict(Counter(x['phase'] for x in positions))}")
        return 0

    if args.cmd == "report":
        text = report(read_jsonl(args.dir / "results.jsonl"))
        print(text)
        if args.out:
            args.out.write_text(text, encoding="utf-8")
        return 0

    if args.cmd == "rescore":
        args.out.mkdir(parents=True, exist_ok=True)
        dst_positions = args.out / "positions.jsonl"
        if not dst_positions.exists():
            dst_positions.write_bytes((args.src / "positions.jsonl").read_bytes())
        meta = {"rescore_of": args.src.as_posix(), "source_results_sha256": file_sha(args.src / "results.jsonl"),
                "positions_sha256": file_sha(dst_positions), "clock_sha256": file_sha(AGENTS_DIR / "clock.py"),
                "rescore_limit": RESCORE_LIMIT}
        _check_meta(args.out, meta, args.workers)
        positions = {x["pid"]: x for x in read_jsonl(dst_positions)}
        jobs = [(positions[r["pid"]], r) for r in read_jsonl(args.src / "results.jsonl")]
        return _execute(args.out, jobs, _rescore_worker, args.workers, lambda job: job[1]["pid"], 0)

    policies = [x for x in args.policies.split(",") if x]
    manifest = json.loads((AGENTS_DIR / "manifest.json").read_text(encoding="utf-8"))
    meta = {"policies": policies, "ref_budget": args.ref_budget,
            "manifest_source_sha256": manifest["source_sha256"],
            "policy_sha256": {n: file_sha(AGENTS_DIR / f"{n}.py") for n in sorted(set(policies) | {"clock"})},
            "positions_sha256": file_sha(args.dir / "positions.jsonl"), "rescore": "independent"}
    _check_meta(args.dir, meta, args.workers)
    jobs = [(x, policies, args.ref_budget) for x in read_jsonl(args.dir / "positions.jsonl")]
    return _execute(args.dir, jobs, _worker, args.workers, lambda job: job[0]["pid"], args.limit)


def _check_meta(directory: Path, meta: dict, workers: int) -> None:
    meta_path = directory / "run.json"
    if meta_path.exists():
        old = json.loads(meta_path.read_text(encoding="utf-8"))
        diff = [k for k in meta if old.get(k) != meta[k]]
        if diff:
            raise SystemExit(f"refusing to resume {directory}: {', '.join(diff)} changed; use a new directory")
    else:
        meta_path.write_text(json.dumps({**meta, "host": host_info(), "workers": workers}, indent=2),
                             encoding="utf-8")


def _execute(directory: Path, jobs: list, worker, workers: int, pid_of, limit: int) -> int:
    """Run jobs not yet in results.jsonl in a process pool, appending each result as it finishes."""
    out_path = directory / "results.jsonl"
    done = {x["pid"] for x in read_jsonl(out_path)}
    if out_path.exists():            # drop a torn final line before appending
        out_path.write_text("".join(json.dumps(x) + "\n" for x in read_jsonl(out_path)), encoding="utf-8")
    todo = [j for j in jobs if pid_of(j) not in done]
    if limit:
        todo = todo[:limit]
    print(f"{len(jobs)} positions, {len(done)} done, {len(todo)} to run, P={workers}", flush=True)
    started = perf_counter()
    with ProcessPoolExecutor(workers) as pool, out_path.open("a", encoding="utf-8") as fh:
        futures = [pool.submit(worker, j) for j in todo]
        for k, fut in enumerate(as_completed(futures), 1):
            res = fut.result()
            fh.write(json.dumps(res) + "\n")
            fh.flush()
            eta = (perf_counter() - started) / k * (len(todo) - k) / 60
            print(f"[{k}/{len(todo)}] {res['pid']} {res['phase']} ref d{res['ref']['depth']} "
                  f"{res['ref']['move']} eta={eta:.1f}m", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
