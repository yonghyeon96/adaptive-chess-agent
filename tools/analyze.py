"""Summarise experiment runs: scores, faults, paired policy differences, mechanism metrics.

Usage:
    uv run python tools/analyze.py experiments/runs/<run_id> [more run dirs] \
        [--reference clock] [--bootstrap 2000] [--out summary.md]

Score rate = (W + 0.5 D) / N with faults counted as played (a fault is a loss).
Paired differences compare each policy with --reference on identical units
(opening, opponent, colour, repeat; same seed). Confidence intervals resample
opening families with replacement (block bootstrap), keeping every unit of a
family, its colours and its policy pairing together.
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
from collections import Counter, defaultdict
from pathlib import Path


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:     # torn line from an interrupted write
                    print(f"note: skipped an unreadable line in {path}")
    return rows


def load_runs(dirs: list[Path]) -> tuple[list[dict], list[dict]]:
    games, moves = [], []
    seen = set()
    for d in dirs:
        for g in read_jsonl(d / "games.jsonl"):
            if g["id"] in seen:
                raise SystemExit(f"duplicate scenario {g['id']} across runs")
            seen.add(g["id"])
            games.append(g)
        moves.extend(read_jsonl(d / "moves.jsonl"))
    # Count each move once, and only for finished games (an interrupted run can leave
    # orphan or repeated move records; runner.py also cleans these on resume).
    unique, keys = [], set()
    for m in moves:
        key = (m["id"], m["ply"])
        if m["id"] in seen and key not in keys:
            keys.add(key)
            unique.append(m)
    if len(unique) != len(moves):
        print(f"note: ignored {len(moves) - len(unique)} orphan or duplicate move records")
    return games, unique


def fmt_rate(xs: list[float]) -> str:
    return f"{statistics.mean(xs):.3f}" if xs else "-"


def table(headers: list[str], rows: list[list]) -> str:
    out = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    out += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(out)


# ── outcome tables ─────────────────────────────────────────────────────────
def outcome_section(games: list[dict], policies: list[str], opponents: list[str]) -> str:
    rows = []
    for p in policies:
        gs = [g for g in games if g["policy"] == p]
        w = sum(g["score"] == 1 for g in gs)
        d = sum(g["score"] == 0.5 for g in gs)
        l = sum(g["score"] == 0 for g in gs)
        self_faults = Counter(g["termination"] for g in gs if g["fault"] == "self")
        # clock_timeout: clock ran out; choose_move_timeout: the 5 s callback cap was hit with clock left.
        timeouts = self_faults.get("clock_timeout", 0) + self_faults.get("choose_move_timeout", 0)
        rows.append([p, len(gs), f"{w}/{d}/{l}", fmt_rate([g["score"] for g in gs]), timeouts,
                     sum(self_faults.values()), f"{statistics.mean(g['plies'] for g in gs):.0f}" if gs else "-",
                     f"{min((g['our_time'] for g in gs), default=0):.2f}"])
    parts = ["## Outcomes by policy",
             table(["policy", "N", "W/D/L", "score", "timeouts", "self faults", "mean plies", "min clock left"], rows)]

    rows = []
    for p in policies:
        row = [p]
        for o in opponents:
            gs = [g["score"] for g in games if g["policy"] == p and g["opponent"] == o]
            row.append(f"{fmt_rate(gs)} ({len(gs)})")
        rows.append(row)
    parts += ["## Score rate by opponent", table(["policy"] + opponents, rows)]

    term = Counter((g["policy"], g["termination"]) for g in games)
    codes = sorted({t for _, t in term})
    parts += ["## Terminations", table(["policy"] + codes, [[p] + [term.get((p, c), 0) for c in codes] for p in policies])]
    return "\n\n".join(parts)


# ── paired differences with opening-family block bootstrap ────────────────
def paired_section(games: list[dict], policies: list[str], reference: str, iterations: int, seed: int) -> str:
    by_unit = defaultdict(dict)
    family_of = {}
    for g in games:
        by_unit[g["unit"]][g["policy"]] = g["score"]
        family_of[g["unit"]] = g["family"]
    rows = []
    for p in policies:
        if p == reference:
            continue
        diffs = defaultdict(list)          # family -> list of unit differences
        for unit, scores in by_unit.items():
            if p in scores and reference in scores:
                diffs[family_of[unit]].append(scores[p] - scores[reference])
        units = [x for xs in diffs.values() for x in xs]
        if not units:
            rows.append([f"{p} - {reference}", 0, "-", "-", "-"])
            continue
        families = sorted(diffs)
        rng = random.Random(seed)
        boots = []
        for _ in range(iterations):
            sample = [x for f in rng.choices(families, k=len(families)) for x in diffs[f]]
            boots.append(statistics.mean(sample))
        boots.sort()
        lo = boots[int(0.025 * iterations)]
        hi = boots[min(iterations - 1, int(0.975 * iterations))]
        wins = sum(x > 0 for x in units)
        losses = sum(x < 0 for x in units)
        rows.append([f"{p} - {reference}", len(units), f"{statistics.mean(units):+.3f}",
                     f"[{lo:+.3f}, {hi:+.3f}]", f"{wins}/{len(units) - wins - losses}/{losses}"])
    return "\n\n".join([
        f"## Paired score difference vs {reference} (block bootstrap by opening family, {iterations} resamples)",
        table(["comparison", "pairs", "mean diff", "95% CI", "better/same/worse"], rows),
    ])


# ── mechanism metrics from telemetry ──────────────────────────────────────
def mechanism_section(games: list[dict], moves: list[dict], policies: list[str]) -> str:
    policy_of = {g["id"]: g["policy"] for g in games}
    per = defaultdict(list)
    overhead = defaultdict(list)
    missing = Counter()
    for m in moves:
        p = policy_of.get(m["id"])
        if p is None:
            continue
        t = m["trace"]
        if t is None:
            missing[p] += 1
            continue
        overhead[p].append(m["elapsed"] - t["used"])
        if t["forced"] or t["b0"] <= 0:
            continue
        per[p].append(t)

    rows, depth_rows, ext_rows, clock_rows = [], [], [], []
    buckets = [(1, 20), (21, 40), (41, 60), (61, 80), (81, 120), (121, 10_000)]
    for p in policies:
        ts = per[p]
        if not ts:
            continue
        n = len(ts)
        final_state = Counter(t["d"][-1][5] if t["d"] and len(t["d"][-1]) > 5 else "-" for t in ts)
        depths = [t["d"][-1][0] if t["d"] else 0 for t in ts]
        rows.append([
            p, n, f"{statistics.mean(depths):.2f}",
            f"{100 * sum(t['stop'] is not None for t in ts) / n:.1f}",
            f"{100 * sum(t['ext'] is not None for t in ts) / n:.1f}",
            f"{100 * sum(t['aborted'] is not None for t in ts) / n:.1f}",
            f"{100 * sum(t['fallback'] for t in ts) / n:.1f}",
            f"{statistics.mean(t['used'] / t['b0'] for t in ts):.2f}",
            f"{100 * final_state['s'] / n:.0f}/{100 * final_state['u'] / n:.0f}/{100 * final_state['i'] / n:.0f}",
            f"{1000 * statistics.mean(overhead[p]):.1f}" if overhead[p] else "-",
            f"{1000 * max(overhead[p]):.1f}" if overhead[p] else "-",
            missing[p],
        ])
        dist = Counter(min(d, 8) for d in depths)
        depth_rows.append([p] + [f"{100 * dist.get(k, 0) / n:.0f}" for k in range(0, 9)])

        ext = [t for t in ts if t["ext"] is not None]
        if ext:
            gained = sum(any(e[3] > t["b0"] * 1000 for e in t["d"]) for t in ext)
            changed = 0
            for t in ext:
                at = next((e for e in t["d"] if e[0] == t["ext"]), None)
                if at is not None and t["d"][-1][1] != at[1]:
                    changed += 1
            ext_rows.append([p, len(ext), f"{100 * gained / len(ext):.0f}",
                             f"{statistics.mean(t['used'] - t['b0'] for t in ext):.3f}",
                             f"{100 * changed / len(ext):.0f}"])
        row = [p]
        for lo, hi in buckets:
            xs = [t["T"] for t in ts if lo <= t["ply"] <= hi]
            row.append(f"{statistics.mean(xs):.1f}" if xs else "-")
        clock_rows.append(row)

    parts = [
        "## Deliberation mechanism (searched moves: not forced, b0 > 0)",
        table(["policy", "moves", "mean depth", "stop %", "ext %", "aborted %", "fallback %", "used/b0",
               "final state s/u/i %", "RPC overhead ms (mean)", "(max)", "no telemetry"], rows),
        "## Completed depth distribution (% of searched moves; 8 = 8+)",
        table(["policy"] + [str(k) for k in range(0, 9)], depth_rows),
    ]
    if ext_rows:
        parts += ["## Extensions",
                  table(["policy", "extended moves", "completed a depth past b0 %", "extra time s (mean)",
                         "best changed after extension %"], ext_rows)]
    parts += ["## Mean clock left at our move, by game ply",
              table(["policy"] + [f"{lo}-{hi if hi < 10_000 else ''}" for lo, hi in buckets], clock_rows)]
    return "\n\n".join(parts)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--reference", default="clock")
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()

    games, moves = load_runs(args.runs)
    if not games:
        raise SystemExit("no games found")
    order = ["clock", "stop", "extend", "combined", "clock_plus"]
    present = {g["policy"] for g in games}
    policies = [p for p in order if p in present] + sorted(present - set(order))
    opponents = sorted({g["opponent"] for g in games})

    sections = [f"# Experiment summary: {', '.join(str(r) for r in args.runs)}",
                f"{len(games)} games, {len(moves)} of our moves, policies {policies}, opponents {opponents}",
                outcome_section(games, policies, opponents)]
    if args.reference in present and len(policies) > 1:
        sections.append(paired_section(games, policies, args.reference, args.bootstrap, args.seed))
    sections.append(mechanism_section(games, moves, policies))
    text = "\n\n".join(sections) + "\n"
    print(text)
    if args.out:
        args.out.write_text(text, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
