"""Opening sets for the experiments: one short SAN line per opening family.

Splits are disjoint by family: pilot (2) for shake-down runs, dev (12) for
calibration, test (20) for the frozen evaluation. Lines are validated for
legality, ongoing play and FEN uniqueness across all splits.

Usage:
    uv run python tools/openings.py [--out experiments/openings] [--balance SECONDS]

--balance also prints a short engine evaluation of every position so that
strongly unbalanced lines can be spotted (informational only).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import chess

ROOT = Path(__file__).resolve().parents[1]

SPLITS: dict[str, list[tuple[str, str, str]]] = {
    # (id, family, SAN line)
    "pilot": [
        ("P01", "Scotch Game", "e4 e5 Nf3 Nc6 d4 exd4 Nxd4"),
        ("P02", "London System", "d4 d5 Bf4 Nf6 e3 e6 Nf3"),
    ],
    "dev": [
        ("D01", "Ruy Lopez", "e4 e5 Nf3 Nc6 Bb5 a6 Ba4 Nf6 O-O Be7"),
        ("D02", "Sicilian Najdorf", "e4 c5 Nf3 d6 d4 cxd4 Nxd4 Nf6 Nc3 a6"),
        ("D03", "French Winawer", "e4 e6 d4 d5 Nc3 Bb4"),
        ("D04", "Caro-Kann Advance", "e4 c6 d4 d5 e5 Bf5"),
        ("D05", "Queen's Gambit Declined", "d4 d5 c4 e6 Nc3 Nf6 Bg5 Be7"),
        ("D06", "King's Indian Defence", "d4 Nf6 c4 g6 Nc3 Bg7 e4 d6 Nf3 O-O"),
        ("D07", "English Reversed Sicilian", "c4 e5 Nc3 Nf6 g3 d5 cxd5 Nxd5"),
        ("D08", "Pirc Defence", "e4 d6 d4 Nf6 Nc3 g6"),
        ("D09", "Slav Defence", "d4 d5 c4 c6 Nf3 Nf6 Nc3 dxc4"),
        ("D10", "Petrov Defence", "e4 e5 Nf3 Nf6 Nxe5 d6 Nf3 Nxe4"),
        ("D11", "Scandinavian Defence", "e4 d5 exd5 Qxd5 Nc3 Qa5"),
        ("D12", "Nimzo-Indian Defence", "d4 Nf6 c4 e6 Nc3 Bb4 Qc2"),
    ],
    "test": [
        ("T01", "Italian Giuoco Piano", "e4 e5 Nf3 Nc6 Bc4 Bc5 c3 Nf6"),
        ("T02", "Two Knights Defence", "e4 e5 Nf3 Nc6 Bc4 Nf6 d3 Be7"),
        ("T03", "Sicilian Dragon", "e4 c5 Nf3 d6 d4 cxd4 Nxd4 Nf6 Nc3 g6"),
        ("T04", "Sicilian Taimanov", "e4 c5 Nf3 e6 d4 cxd4 Nxd4 Nc6"),
        ("T05", "Sicilian Alapin", "e4 c5 c3 Nf6 e5 Nd5 d4 cxd4"),
        ("T06", "French Tarrasch", "e4 e6 d4 d5 Nd2 c5"),
        ("T07", "French Advance", "e4 e6 d4 d5 e5 c5 c3 Nc6"),
        ("T08", "Caro-Kann Classical", "e4 c6 d4 d5 Nc3 dxe4 Nxe4 Bf5"),
        ("T09", "Queen's Gambit Accepted", "d4 d5 c4 dxc4 Nf3 Nf6 e3 e6"),
        ("T10", "Grunfeld Defence", "d4 Nf6 c4 g6 Nc3 d5 cxd5 Nxd5"),
        ("T11", "Queen's Indian Defence", "d4 Nf6 c4 e6 Nf3 b6 g3 Bb7"),
        ("T12", "Modern Benoni", "d4 Nf6 c4 c5 d5 e6 Nc3 exd5 cxd5 d6"),
        ("T13", "Dutch Defence", "d4 f5 g3 Nf6 Bg2 e6 Nf3 Be7"),
        ("T14", "English Symmetrical", "c4 c5 Nc3 Nc6 g3 g6 Bg2 Bg7"),
        ("T15", "Reti Opening", "Nf3 d5 g3 Nf6 Bg2 c6 O-O Bg4"),
        ("T16", "Alekhine Defence", "e4 Nf6 e5 Nd5 d4 d6 Nf3 Bg4"),
        ("T17", "Vienna Game", "e4 e5 Nc3 Nf6 f4 d5 fxe5 Nxe4"),
        ("T18", "Philidor Defence", "e4 e5 Nf3 d6 d4 Nf6 Nc3 Nbd7"),
        ("T19", "Catalan Opening", "d4 Nf6 c4 e6 g3 d5 Bg2 Be7 Nf3 O-O"),
        ("T20", "Trompowsky Attack", "d4 Nf6 Bg5 e6 e4 h6 Bxf6 Qxf6"),
    ],
}


def line_to_fen(san_line: str) -> str:
    board = chess.Board()
    for san in san_line.split():
        board.push_san(san)          # raises on an illegal or ambiguous move
    if board.is_game_over(claim_draw=True):
        raise ValueError(f"line ends the game: {san_line}")
    return board.fen()


def build_sets() -> dict[str, list[dict]]:
    """Validate every split and return {split: [{id, family, san, fen}, ...]}."""
    seen_ids: set[str] = set()
    seen_families: dict[str, str] = {}
    seen_positions: dict[str, str] = {}
    out: dict[str, list[dict]] = {}
    for split, rows in SPLITS.items():
        out[split] = []
        for opening_id, family, san in rows:
            if opening_id in seen_ids:
                raise ValueError(f"duplicate id {opening_id}")
            seen_ids.add(opening_id)
            if family in seen_families:
                raise ValueError(f"family {family!r} in both {seen_families[family]} and {split}")
            seen_families[family] = split
            fen = line_to_fen(san)
            position = " ".join(fen.split()[:4])      # ignore move counters
            if position in seen_positions:
                raise ValueError(f"{opening_id} repeats the position of {seen_positions[position]}")
            seen_positions[position] = opening_id
            out[split].append({"id": opening_id, "family": family, "san": san, "fen": fen})
    return out


def load_split(split: str, directory: Path | None = None) -> list[dict]:
    directory = directory or ROOT / "experiments" / "openings"
    return json.loads((directory / f"{split}.json").read_text(encoding="utf-8"))


def balance_report(sets: dict[str, list[dict]], seconds: float) -> None:
    import importlib.util
    import sys
    import time

    sys.path.insert(0, str(ROOT))
    spec = importlib.util.spec_from_file_location("engine", ROOT / "workspace" / "ys7240.py")
    engine = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(engine)
    for split, rows in sets.items():
        for row in rows:
            board = chess.Board(row["fen"])
            agent = engine.AlphaGoAgent()
            agent.game_keys.add(board._transposition_key())
            trace = engine.MoveTrace(1, 30.0, seconds, seconds)
            start = engine.perf_counter()
            agent._iterative_deepening(board, engine.order_moves(board, list(board.legal_moves)),
                                       start, seconds, seconds, trace)
            depth, move, score = trace.data["d"][-1][:3] if trace.data["d"] else (0, "-", 0)
            white_pov = score if board.turn == chess.WHITE else -score
            flag = "  <-- check" if abs(white_pov) > 150 else ""
            print(f"{split:5s} {row['id']} {row['family']:28s} d{depth} {white_pov:+5d} cp{flag}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", default=str(ROOT / "experiments" / "openings"))
    parser.add_argument("--balance", type=float, default=0.0, help="seconds of search per position")
    args = parser.parse_args()
    sets = build_sets()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for split, rows in sets.items():
        (out / f"{split}.json").write_text(json.dumps(rows, indent=1) + "\n", encoding="utf-8", newline="\n")
        print(f"{split:5s} {len(rows):3d} openings -> {out / (split + '.json')}")
    if args.balance > 0:
        balance_report(sets, args.balance)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
