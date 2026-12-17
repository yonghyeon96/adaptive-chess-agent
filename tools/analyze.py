"""Summarise experiment runs: scores, faults, paired policy differences, mechanism metrics.

Usage:
    uv run python tools/analyze.py experiments/runs/<run_id> [more run dirs] \
        [--reference clock] [--bootstrap 2000] [--out summary.md]

Score rate = (W + 0.5 D) / N with faults counted as played (a fault is a loss).
Paired differences compare each policy with --reference on identical units
(opening, opponent, colour, repeat; same seed). Confidence intervals resample
opening families with replacement (block bootstrap), keeping every unit of a
family, its colours and its policy pairing together.

Games whose opponent is itself a policy variant (clock/stop/extend/combined/
clock_plus) are policy-vs-policy meta-game games. They are kept out of the
per-opponent tables and feed the empirical meta-game section instead, where
opp_self (the Clock-only engine without telemetry) counts as Clock-only.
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


# ── empirical meta-game (policies as strategies) ─────────────────────────
POLICY_NAMES = ("clock", "stop", "extend", "combined", "clock_plus")
ALIAS = {"opp_self": "clock"}          # opp_self is the Clock-only engine (no telemetry)


def _solve(a: list[list[float]], b: list[float]) -> list[float] | None:
    """Gaussian elimination with partial pivoting; None if (near) singular."""
    n = len(b)
    m = [row[:] + [b[i]] for i, row in enumerate(a)]
    for c in range(n):
        piv = max(range(c, n), key=lambda r: abs(m[r][c]))
        if abs(m[piv][c]) < 1e-12:
            return None
        m[c], m[piv] = m[piv], m[c]
        for r in range(n):
            if r != c:
                f = m[r][c] / m[c][c]
                m[r] = [x - f * y for x, y in zip(m[r], m[c])]
    return [m[i][n] / m[i][i] for i in range(n)]


def symmetric_equilibrium(a: list[list[float]], tol: float = 1e-9) -> list[float]:
    """A symmetric Nash equilibrium of the zero-sum game with antisymmetric payoff a (value 0).

    Support enumeration, smallest support first: x is an equilibrium iff (a x)_i <= 0
    for every pure strategy i (equality on the support follows). Falls back to
    regret matching if no support solves exactly (degenerate ties).
    """
    from itertools import combinations

    n = len(a)
    for k in range(1, n + 1):
        for support in combinations(range(n), k):
            if k == 1:
                x = [1.0 if i == support[0] else 0.0 for i in range(n)]
            else:
                x = None
                for drop in support:     # one indifference equation is implied by antisymmetry
                    rows = [[a[i][j] for j in support] for i in support if i != drop] + [[1.0] * k]
                    sol = _solve(rows, [0.0] * (k - 1) + [1.0])
                    if sol is not None and min(sol) > -tol:
                        x = [0.0] * n
                        for j, v in zip(support, sol):
                            x[j] = max(0.0, v)
                        break
                if x is None:
                    continue
            if all(sum(a[i][j] * x[j] for j in range(n)) <= tol for i in range(n)):
                total = sum(x)
                return [v / total for v in x]
    regret, avg = [0.0] * n, [0.0] * n
    for _ in range(20000):
        pos = [max(r, 0.0) for r in regret]
        s = sum(pos)
        x = [v / s for v in pos] if s > 0 else [1.0 / n] * n
        u = [sum(a[i][j] * x[j] for j in range(n)) for i in range(n)]
        ux = sum(xi * ui for xi, ui in zip(x, u))
        regret = [r + ui - ux for r, ui in zip(regret, u)]
        avg = [v + xi for v, xi in zip(avg, x)]
    return [v / sum(avg) for v in avg]


def _meta_scores(games: list[dict]) -> dict:
    """(i, j) -> {family: [scores of i against j]}, both orientations; (i, i) for mirror games."""
    cells: dict = defaultdict(lambda: defaultdict(list))
    for g in games:
        i, j = g["policy"], ALIAS.get(g["opponent"], g["opponent"])
        if i not in POLICY_NAMES or j not in POLICY_NAMES:
            continue
        cells[(i, j)][g["family"]].append(g["score"])
        if i != j:
            cells[(j, i)][g["family"]].append(1.0 - g["score"])
    return cells


def _matrix(cells: dict, names: list[str], families: list[str] | None = None) -> list[list[float | None]]:
    out = []
    for i in names:
        row = []
        for j in names:
            fam = cells.get((i, j), {})
            keys = families if families is not None else list(fam)
            xs = [x for f in keys for x in fam.get(f, [])]
            row.append(statistics.mean(xs) if xs else None)
        out.append(row)
    return out


def _dominance(rows: dict[str, list[float]]) -> list[str]:
    found = []
    for i, ri in rows.items():
        for j, rj in rows.items():
            if i == j:
                continue
            if all(x > y for x, y in zip(ri, rj)):
                found.append(f"{i} strictly dominates {j}")
            elif all(x >= y for x, y in zip(ri, rj)) and any(x > y for x, y in zip(ri, rj)):
                found.append(f"{i} weakly dominates {j}")
    return found


def metagame_section(games: list[dict], policies: list[str], iterations: int, seed: int) -> str:
    parts = ["## Empirical meta-game (policies as strategies)"]

    # (a) policy x reference-opponent payoff matrix: best responses and dominance.
    refs = sorted({g["opponent"] for g in games if g["opponent"] not in POLICY_NAMES})
    core = [p for p in policies if p in POLICY_NAMES[:4]]
    if refs and core:
        rows, payoff = [], {}
        for p in core:
            vals = []
            for o in refs:
                xs = [g["score"] for g in games if g["policy"] == p and g["opponent"] == o]
                vals.append(statistics.mean(xs) if xs else float("nan"))
            payoff[p] = vals
            have = [v for v in vals if v == v]           # skip NaN (no games for that pair)
            rows.append([p] + [f"{v:.3f}" if v == v else "-" for v in vals]
                        + [f"{statistics.mean(have):.3f}" if have else "-", f"{min(have):.3f}" if have else "-"])
        # Best responses and dominance use only opponents that every policy has faced.
        full = [k for k in range(len(refs)) if all(payoff[p][k] == payoff[p][k] for p in core)]
        best = []
        for k in full:
            top = max(payoff[p][k] for p in core)
            best.append(f"{refs[k]}: {', '.join(p for p in core if payoff[p][k] == top)} ({top:.3f})")
        dom = _dominance({p: [payoff[p][k] for k in full] for p in core}) if full else []
        parts += ["### Payoff vs reference opponents (row = our policy, entry = score rate)",
                  table(["policy"] + refs + ["mean", "worst"], rows),
                  "Best response per opponent (ties listed): " + "; ".join(best),
                  "Dominance among policies: " + ("; ".join(dom) if dom else "none")]

    # (b) policy-vs-policy symmetric meta-game.
    cells = _meta_scores(games)
    # Strategies are the four ablation policies; clock_plus is a sensitivity baseline, not a strategy.
    names = [p for p in POLICY_NAMES[:4] if any((p, q) in cells for q in POLICY_NAMES[:4])]
    if len(names) < 2:
        return "\n\n".join(parts + ["(no policy-vs-policy games)"])
    m = _matrix(cells, names)
    counts = [[sum(len(v) for v in cells.get((i, j), {}).values()) for j in names] for i in names]
    rows = [[i] + [("-" if m[a][b] is None else f"{m[a][b]:.3f} ({counts[a][b]})") for b in range(len(names))]
            for a, i in enumerate(names)]
    parts += ["### Policy-vs-policy payoff M[i][j] = score of row i against column j (games)",
              "Diagonal = mirror games (expected 0.5; a check of colour/opening balance).",
              table(["policy"] + names, rows)]
    missing = [f"{i}-{j}" for a, i in enumerate(names) for b, j in enumerate(names) if a != b and m[a][b] is None]
    if missing:
        parts.append("Incomplete matrix, missing: " + ", ".join(missing))
        return "\n\n".join(parts)

    # Pairwise CIs by opening-family block bootstrap.
    rng = random.Random(seed)
    families = sorted({f for fam in cells.values() for f in fam})
    boots = [_matrix(cells, names, rng.choices(families, k=len(families))) for _ in range(iterations)]
    rows = []
    for a, i in enumerate(names):
        for b, j in enumerate(names):
            if a < b:
                xs = sorted(bm[a][b] for bm in boots if bm[a][b] is not None)
                lo, hi = xs[int(0.025 * len(xs))], xs[min(len(xs) - 1, int(0.975 * len(xs)))]
                rows.append([f"{i} vs {j}", f"{m[a][b]:.3f}", f"[{lo:.3f}, {hi:.3f}]"])
    parts += ["### Pairwise scores with 95% CI (block bootstrap by opening family)",
              table(["pair", "score of first", "95% CI"], rows)]

    # Zero-sum form: A = M - 0.5 off the diagonal, 0 on it (antisymmetric by construction).
    def anti(mat):
        return [[0.0 if a == b else mat[a][b] - 0.5 for b in range(len(names))] for a in range(len(names))]

    a_mat = anti(m)
    beats = {(names[x], names[y]) for x in range(len(names)) for y in range(len(names)) if a_mat[x][y] > 0}
    condorcet = [i for i in names if all((i, j) in beats for j in names if j != i)]
    cycles = [(i, j, k) for i in names for j in names for k in names
              if len({i, j, k}) == 3 and i == min(i, j, k)
              and (i, j) in beats and (j, k) in beats and (k, i) in beats]
    dom = _dominance({i: a_mat[x] for x, i in enumerate(names)})
    eq = symmetric_equilibrium(a_mat)
    exploit = max(sum(a_mat[x][y] * eq[y] for y in range(len(names))) for x in range(len(names)))

    support_freq: Counter = Counter()
    weight_sum: dict = defaultdict(float)
    valid = 0
    for bm in boots:
        if any(bm[x][y] is None for x in range(len(names)) for y in range(len(names)) if x != y):
            continue
        valid += 1
        e = symmetric_equilibrium(anti(bm))
        for x, i in enumerate(names):
            weight_sum[i] += e[x]
            if e[x] > 0.05:
                support_freq[i] += 1
    rows = [[i, f"{eq[x]:.3f}", f"{weight_sum[i] / valid:.3f}" if valid else "-",
             f"{100 * support_freq[i] / valid:.0f}%" if valid else "-"] for x, i in enumerate(names)]
    parts += [
        "### Meta-game analysis (zero-sum form A = M - 0.5)",
        "Condorcet winner (beats every other policy head-to-head): " + (", ".join(condorcet) or "none"),
        "Non-transitive cycles (i > j > k > i): "
        + (", ".join(" > ".join(c) + f" > {c[0]}" for c in cycles) or "none"),
        "Dominance in the meta-game: " + ("; ".join(dom) if dom else "none"),
        f"Symmetric Nash equilibrium (exploitability {exploit:.4f}; bootstrap over {valid} resamples):",
        table(["policy", "NE weight", "bootstrap mean weight", "in support (>0.05)"], rows),
    ]
    return "\n\n".join(parts)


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


AGENTS_MANIFEST = Path(__file__).resolve().parents[1] / "experiments" / "agents" / "manifest.json"
DEFAULT_STOP_RULE = {"window": 2, "min_depth": 3, "min_frac": 0.3}


def stop_rule() -> dict:
    """The early-stop parameters of the Stop-only variant, as frozen in the manifest."""
    try:
        cfg = json.loads(AGENTS_MANIFEST.read_text(encoding="utf-8"))["variants"]["stop"]["config"]
        return {k: cfg[k] for k in DEFAULT_STOP_RULE}
    except (OSError, KeyError, ValueError):
        return dict(DEFAULT_STOP_RULE)


def stop_rule_fires_at(d: list, b0: float, window: int, min_depth: int, min_frac: float) -> int | None:
    """Index of the first completed depth at which the early-stop rule would fire, or None.

    Same test as Deliberation.on_depth_complete: depth >= min_depth, the last `window` completed
    depths share the best move, and elapsed >= min_frac * b0 (trace times are in ms).
    """
    for i, e in enumerate(d):
        recent = d[max(0, i - window + 1): i + 1]
        if (e[0] >= min_depth and len(recent) == window and all(r[1] == e[1] for r in recent)
                and e[3] / 1000 >= min_frac * b0):
            return i
    return None


def stop_rule_section(games: list[dict], moves: list[dict], rule: dict) -> str:
    """Why early stopping costs little: replay the stop rule on Clock-only traces of the same games,
    and project the next depth's cost at the points where Stop-only actually stopped."""
    policy_of = {g["id"]: g["policy"] for g in games}
    traces = defaultdict(list)
    for m in moves:
        t = m.get("trace")
        p = policy_of.get(m["id"])
        if p and t and t.get("d") and not t["forced"] and t["b0"] > 0:
            traces[p].append(t)
    parts = ["## Early-stop rule: counterfactual on Clock-only moves "
             f"(window {rule['window']}, min depth {rule['min_depth']}, min elapsed {rule['min_frac']} b0)"]
    clock = traces.get("clock", [])
    if clock:
        pairs = same = 0
        for t in clock:
            for a, b in zip(t["d"], t["d"][1:]):
                if b[0] >= rule["min_depth"]:
                    pairs += 1
                    same += a[1] == b[1]
        aborted = sum(t["aborted"] is not None for t in clock)
        discarded = [(t["used"] - t["d"][-1][3] / 1000) / t["used"] for t in clock if t.get("used")]
        fired, deeper, changed, frac = 0, 0, 0, []
        for t in clock:
            k = stop_rule_fires_at(t["d"], t["b0"], **rule)
            if k is None:
                continue
            fired += 1
            frac.append(t["d"][k][3] / 1000 / t["b0"])
            if k < len(t["d"]) - 1:
                deeper += 1
                changed += t["d"][-1][1] != t["d"][k][1]
        rows = [
            ["searched Clock-only moves", len(clock)],
            [f"consecutive completed depths (>= {rule['min_depth']}) with the same best move",
             f"{100 * same / pairs:.1f}%" if pairs else "-"],
            ["moves ending in an aborted (discarded) depth", f"{100 * aborted / len(clock):.1f}%"],
            ["share of move time spent in the discarded depth (mean)",
             f"{100 * statistics.mean(discarded):.1f}%" if discarded else "-"],
            ["moves on which the stop rule would fire", f"{100 * fired / len(clock):.1f}%"],
        ]
        if fired:
            rows += [["elapsed / b0 when it fires (median)", f"{statistics.median(frac):.2f}"],
                     ["... Clock-only then completed a deeper depth", f"{100 * deeper / fired:.1f}%"],
                     ["... and its final move differs from the move at the stop point",
                      f"{100 * changed / fired:.1f}%"]]
        parts.append(table(["measure", "value"], rows))
    stopped = [t for t in traces.get("stop", []) if t.get("stop") and len(t["d"]) >= 2]
    if stopped:
        ratios, fits = [], 0
        for t in stopped:
            d = t["d"]
            t1, t0 = d[-1][3] / 1000, max(d[-2][3] / 1000, 1e-4)
            prev = d[-3][3] / 1000 if len(d) >= 3 else 0.0
            r = (t1 - t0) / max(t0 - prev, 1e-4)        # growth of the per-depth search time
            ratios.append(r)
            fits += t1 + r * (t1 - t0) <= t["b0"]
        n = len(traces["stop"])
        parts.append(table(["Stop-only: stopped moves", "per-depth time growth (median)",
                            "next depth projected to finish within b0"],
                           [[f"{len(stopped)}/{n} = {100 * len(stopped) / n:.1f}%", f"{statistics.median(ratios):.1f}x",
                             f"{100 * fits / len(stopped):.1f}%"]]))
    return "\n\n".join(parts)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--reference", default="clock")
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()

    all_games, all_moves = load_runs(args.runs)
    if not all_games:
        raise SystemExit("no games found")
    # Policy-vs-policy games feed only the meta-game section.
    games = [g for g in all_games if g["opponent"] not in POLICY_NAMES]
    ids = {g["id"] for g in games}
    moves = [m for m in all_moves if m["id"] in ids]
    n_meta = len(all_games) - len(games)
    present = {g["policy"] for g in all_games}
    policies = [p for p in POLICY_NAMES if p in present] + sorted(present - set(POLICY_NAMES))
    opponents = sorted({g["opponent"] for g in games})

    sections = [f"# Experiment summary: {', '.join(str(r) for r in args.runs)}",
                f"{len(games)} games vs reference opponents, {n_meta} policy-vs-policy games, "
                f"{len(moves)} of our moves (reference games), policies {policies}, opponents {opponents}"]
    if games:
        sections.append(outcome_section(games, policies, opponents))
        if args.reference in {g["policy"] for g in games} and len(policies) > 1:
            sections.append(paired_section(games, policies, args.reference, args.bootstrap, args.seed))
    sections.append(metagame_section(all_games, policies, args.bootstrap, args.seed))
    if games:
        sections.append(mechanism_section(games, moves, policies))
        if any(g["policy"] == "clock" for g in games):
            sections.append(stop_rule_section(games, moves, stop_rule()))
    text = "\n\n".join(sections) + "\n"
    print(text)
    if args.out:
        args.out.write_text(text, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
