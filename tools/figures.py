"""Report figures from the frozen experiment outputs.

matplotlib is not a project dependency; run it on the side:
    uv run --with matplotlib python tools/figures.py --out doc/report/figures

Inputs (all already produced by analyze.py / diagnose.py; nothing is re-simulated):
    experiments/runs/test-main/summary.md          paired differences, meta-game, depth distribution
    experiments/runs/test-main/moves.jsonl         clock left by ply
    experiments/diagnostics/diag-02/summary.md     extension diagnostics
Outputs: vector PDFs sized for one IEEE column (3.5 in).
"""

from __future__ import annotations

import argparse
import statistics
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from analyze import load_runs  # noqa: E402

TEST_MAIN = ROOT / "experiments" / "runs" / "test-main"
DIAG = ROOT / "experiments" / "diagnostics" / "diag-02"

POLICIES = ["clock", "stop", "extend", "combined", "clock_plus"]
LABEL = {"clock": "Clock-only", "stop": "Stop-only", "extend": "Extend-only", "combined": "Combined",
         "clock_plus": "Clock+"}
SHORT = {"clock": "Clock", "stop": "Stop", "extend": "Extend", "combined": "Comb."}
# Okabe-Ito (colour-blind safe); line styles keep the curves apart in greyscale print.
COLOR = {"clock": "#0072B2", "stop": "#E69F00", "extend": "#009E73", "combined": "#D55E00", "clock_plus": "#CC79A7"}
STYLE = {"clock": "-", "stop": "--", "extend": ":", "combined": "-.", "clock_plus": (0, (5, 1, 1, 1, 1, 1))}
MARKER = {"clock": "o", "stop": "s", "extend": "^", "combined": "D", "clock_plus": "v"}
COL_W = 3.45  # inches, one IEEE column


def style() -> None:
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "mathtext.fontset": "stix", "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7, "axes.linewidth": 0.6,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6, "lines.linewidth": 1.2,
        "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42, "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
    })


# ── markdown tables written by analyze.py / diagnose.py ──────────────────────
def md_table(text: str, heading: str) -> list[dict]:
    """Rows of the first table after the line starting with `heading`."""
    lines = text.splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith(heading))
    i = next(k for k in range(start + 1, len(lines)) if lines[k].startswith("|"))
    header = [c.strip() for c in lines[i].strip("|").split("|")]
    rows = []
    for line in lines[i + 2:]:
        if not line.startswith("|"):
            break
        rows.append(dict(zip(header, (c.strip() for c in line.strip("|").split("|")))))
    return rows


def ci(text: str) -> tuple[float, float]:
    lo, hi = text.strip("[]").split(",")
    return float(lo), float(hi)


def cell(text: str) -> float | None:
    text = text.split()[0]
    return None if text in {"-", "—"} else float(text)


def save(fig, out: Path, name: str) -> None:
    fig.savefig(out / f"{name}.pdf")
    fig.savefig(out / f"{name}.png", dpi=200)
    plt.close(fig)
    print(f"wrote {out / name}.pdf")


# ── figures ───────────────────────────────────────────────────────────────────
def fig_paired(summary: str, out: Path) -> None:
    rows = md_table(summary, "## Paired score difference vs clock")
    names = [r["comparison"].split(" - ")[0] for r in rows]
    fig, ax = plt.subplots(figsize=(COL_W, 1.45))
    for y, (p, r) in enumerate(zip(names, rows)):
        mean, (lo, hi) = float(r["mean diff"]), ci(r["95% CI"])
        ax.plot([lo, hi], [y, y], color=COLOR[p], lw=1.4, solid_capstyle="butt")
        ax.plot(mean, y, MARKER[p], color=COLOR[p], ms=4.5)
        b, s, w = r["better/same/worse"].split("/")
        ax.text(0.088, y, f"{b}/{s}/{w}", va="center", ha="left", fontsize=6.5, color="0.3")
    ax.axvline(0, color="0.4", lw=0.6, ls="--")
    ax.set_yticks(range(len(names)), [f"{LABEL[p]} − Clock-only" for p in names])
    ax.invert_yaxis()
    ax.set_xlim(-0.04, 0.115)
    ax.set_xlabel("Paired difference in score rate (95% CI, opening-family bootstrap)")
    ax.text(0.088, -0.85, "better/same/worse", fontsize=6.5, color="0.3", ha="left")
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    save(fig, out, "fig_paired")


def fig_clock(out: Path) -> None:
    games, moves = load_runs([TEST_MAIN])
    policy_of = {g["id"]: g["policy"] for g in games}
    width, last = 10, 160
    bins: dict = defaultdict(lambda: defaultdict(list))
    for m in moves:
        t = m.get("trace")
        p = policy_of.get(m["id"])
        if t and p and t["ply"] <= last:
            bins[p][(t["ply"] - 1) // width].append(t["T"])
    fig, ax = plt.subplots(figsize=(COL_W, 1.9))
    for p in POLICIES:
        xs, ys = [], []
        for b in sorted(bins[p]):
            if len(bins[p][b]) >= 40:
                xs.append(b * width + width / 2)
                ys.append(statistics.mean(bins[p][b]))
        ax.plot(xs, ys, color=COLOR[p], ls=STYLE[p], label=LABEL[p])
    ax.set_xlabel("Game ply")
    ax.set_ylabel("Mean clock left at our move (s)")
    ax.set_xlim(0, last)
    ax.set_ylim(0, 31)
    ax.legend(frameon=False, ncol=2, loc="upper right", handlelength=2.6)
    save(fig, out, "fig_clock")


def fig_extension(diag: str, out: Path) -> None:
    rows = {r["policy"]: r for r in md_table(diag, "## Extensions")}
    kinds = [("loss held", "held move at the extension point", "0.75"),
             ("loss final", "final move (policy colour)", None),
             ("loss clock", "Clock-only move, same positions", "white")]
    fig, ax = plt.subplots(figsize=(COL_W, 2.0))
    group = ["extend", "combined"]
    w = 0.26
    for g, p in enumerate(group):
        r = rows[p]
        for k, (key, _, face) in enumerate(kinds):
            x = g + (k - 1) * w
            fc = COLOR[p] if face is None else face
            ax.bar(x, float(r[key]), w * 0.92, color=fc, edgecolor="0.2", lw=0.6,
                   hatch="///" if face == "white" else None)
            ax.text(x, float(r[key]) + 1.2, r[key], ha="center", va="bottom", fontsize=6.5)
        lo, hi = ci(r["95% CI"])
        ax.text(g + w, 50, minus(f"final − Clock\n{float(r['final - clock']):+.1f} cp\n[{lo:+.1f}, {hi:+.1f}]"),
                ha="center", va="bottom", fontsize=6.5)
    ax.set_xticks(range(len(group)), [f"{LABEL[p]} (n = {rows[p]['extended moves']})" for p in group])
    ax.set_ylabel("Mean loss at reference depth (cp)")
    ax.set_ylim(0, 75)
    handles = [plt.Rectangle((0, 0), 1, 1, fc=f if f else "0.45", ec="0.2", lw=0.6, hatch="///" if f == "white" else None)
               for _, _, f in kinds]
    ax.legend(handles, [lab for _, lab, _ in kinds], frameon=False, fontsize=6.5, loc="lower center",
              bbox_to_anchor=(0.5, 1.0), ncol=2, handlelength=1.4, columnspacing=1.0)
    save(fig, out, "fig_extension")


def minus(text: str) -> str:
    """Typographic minus signs in numbers written by hand."""
    return text.replace("-", "−")


def fig_metagame(summary: str, out: Path) -> None:
    names = ["clock", "stop", "extend", "combined"]
    rows = {r["policy"]: r for r in md_table(summary, "### Policy-vs-policy payoff")}
    m = [[cell(rows[i][j]) for j in names] for i in names]
    fig, (ax, gx) = plt.subplots(1, 2, figsize=(COL_W, 1.75), gridspec_kw={"width_ratios": [1.05, 1]})
    cmap = plt.get_cmap("RdBu")
    for i in range(4):
        for j in range(4):
            v = m[i][j]
            if i == j:
                ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fc="0.92", ec="white", lw=1))
                ax.text(j, i, "mirror\n" + (f"{v:.3f}" if v is not None else "—"), ha="center", va="center",
                        fontsize=5.5, color="0.35")
                continue
            ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fc=cmap((v - 0.25) / 0.5), ec="white", lw=1))
            ax.text(j, i, f"{v:.3f}", ha="center", va="center", fontsize=6.5,
                    color="white" if abs(v - 0.5) > 0.13 else "black")
    ax.set_xlim(-0.5, 3.5)
    ax.set_ylim(3.5, -0.5)
    ax.set_aspect("equal")
    ax.set_xticks(range(4), [SHORT[n] for n in names])
    ax.set_yticks(range(4), [SHORT[n] for n in names])
    ax.tick_params(length=0)
    ax.xaxis.tick_top()
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title("(a) score of row vs column", fontsize=7, y=-0.16)

    # (b) "beats" graph: arrow from the winner to the loser, labelled with the winner's score.
    # The three single-signal policies sit on a triangle (their cycle runs along its sides);
    # Combined sits in the middle, so its three wins point outwards.
    pos = {"clock": (0.0, 0.95), "stop": (0.9, -0.55), "extend": (-0.9, -0.55), "combined": (0.0, 0.0)}
    node = {"clock": "Clock", "stop": "Stop", "extend": "Ext.", "combined": "Comb."}
    for n, (x, y) in pos.items():
        gx.add_patch(plt.Circle((x, y), 0.25, fc=COLOR[n], ec="0.2", lw=0.6, zorder=3))
        gx.text(x, y, node[n], ha="center", va="center", fontsize=6, color="white", zorder=4, weight="bold")
    cx, cy = 0.0, -0.05
    for a in range(4):
        for b in range(4):
            i, j = names[a], names[b]
            if a == b or m[a][b] is None or m[a][b] <= 0.5:
                continue
            (x0, y0), (x1, y1) = pos[i], pos[j]
            gx.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=7, lw=0.8,
                                         color="0.25", shrinkA=12, shrinkB=12))
            mx, my = (x0 + x1) / 2, (y0 + y1) / 2
            if i == "combined":                 # radial edge: label beside the arrow
                mx, my = x0 + 0.55 * (x1 - x0) + 0.17 * (y1 - y0), y0 + 0.55 * (y1 - y0) - 0.17 * (x1 - x0)
            else:                               # triangle side: label outside the triangle
                vx, vy = mx - cx, my - cy
                norm = (vx * vx + vy * vy) ** 0.5
                mx, my = mx + 0.2 * vx / norm, my + 0.2 * vy / norm
            gx.text(mx, my, f"{m[a][b]:.2f}", ha="center", va="center", fontsize=6,
                    bbox=dict(fc="white", ec="none", pad=0.3))
    gx.set_xlim(-1.3, 1.3)
    gx.set_ylim(-0.95, 1.3)
    gx.set_aspect("equal")
    gx.axis("off")
    gx.set_title("(b) arrow: winner → loser", fontsize=7, y=-0.16)
    save(fig, out, "fig_metagame")


def fig_depth(summary: str, out: Path) -> None:
    rows = {r["policy"]: r for r in md_table(summary, "## Completed depth distribution")}
    depths = ["3", "4", "5", "6", "7", "8"]
    fig, ax = plt.subplots(figsize=(COL_W, 1.6))
    w = 0.16
    for k, p in enumerate(POLICIES):
        xs = [d + (k - 2) * w for d in range(len(depths))]
        ax.bar(xs, [float(rows[p][d]) for d in depths], w * 0.95, color=COLOR[p], label=LABEL[p], lw=0)
    ax.set_xticks(range(len(depths)), depths[:-1] + ["8+"])
    ax.set_xlabel("Last completed depth")
    ax.set_ylabel("Searched moves (%)")
    ax.legend(frameon=False, ncol=5, fontsize=6, loc="lower center", bbox_to_anchor=(0.5, 1.0),
              handlelength=1.0, columnspacing=0.8)
    save(fig, out, "fig_depth")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=ROOT / "doc" / "report" / "figures")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    style()
    summary = (TEST_MAIN / "summary.md").read_text(encoding="utf-8")
    diag = (DIAG / "summary.md").read_text(encoding="utf-8")
    fig_paired(summary, args.out)
    fig_clock(args.out)
    fig_extension(diag, args.out)
    fig_metagame(summary, args.out)
    fig_depth(summary, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
