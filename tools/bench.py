"""Engine benchmark: nodes/second and completed depth on fixed positions.

Usage:
    uv run python tools/bench.py [--agent workspace/ys7240.py] [--budget 1.0]
"""

from __future__ import annotations

import argparse
import importlib.util
import platform
import statistics
import sys
import time
from pathlib import Path

import chess

ROOT = Path(__file__).resolve().parents[1]

POSITIONS = {
    "start": chess.STARTING_FEN,
    "italian": "r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4",
    "middlegame": "r2q1rk1/pp2bppp/2np1n2/2p1p3/4P3/2PP1N2/PP1NBPPP/R2Q1RK1 w - - 0 9",
    "open_tactics": "r1b2rk1/2q1bppp/p2p1n2/np2p3/3PP3/2P2N1P/PPB2PP1/RNBQR1K1 w - - 0 12",
    "rook_endgame": "8/5pk1/6p1/8/3R4/6P1/5PK1/3r4 w - - 0 40",
    "pawn_endgame": "8/2k5/3p4/p2P1p2/P4P2/8/4K3/8 w - - 0 50",
}


def load(path: Path):
    sys.path.insert(0, str(ROOT))
    spec = importlib.util.spec_from_file_location("bench_agent", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--agent", default=str(ROOT / "workspace" / "ys7240.py"))
    parser.add_argument("--budget", type=float, default=1.0, help="seconds per position")
    args = parser.parse_args()
    mod = load(Path(args.agent))

    print(f"python {platform.python_version()} | chess {chess.__version__} | {platform.system()} | budget {args.budget}s")
    print(f"{'position':14s} {'depth':>5s} {'nodes':>8s} {'nps':>8s}  per-depth ms (cumulative)")
    rates = []
    for name, fen in POSITIONS.items():
        board = chess.Board(fen)
        agent = mod.AlphaGoAgent()
        agent.game_keys.add(board._transposition_key())
        root = mod.order_moves(board, list(board.legal_moves))
        trace = mod.MoveTrace(1, 30.0, args.budget, args.budget)
        start = time.perf_counter()
        agent._iterative_deepening(board, root, start, args.budget, args.budget, trace)
        elapsed = time.perf_counter() - start
        done = trace.data["d"]
        nodes = done[-1][4] if done else 0
        # nodes visited in the aborted depth are not in the trace; nps uses completed work only
        nps = nodes / (done[-1][3] / 1000) if done and done[-1][3] > 0 else 0.0
        rates.append(nps)
        depth = done[-1][0] if done else 0
        cumulative = " ".join(f"{d[3]:.0f}" for d in done)
        print(f"{name:14s} {depth:5d} {nodes:8d} {nps:8.0f}  {cumulative}   (wall {elapsed:.3f}s)")
    print(f"median nps over completed depths: {statistics.median(rates):.0f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
