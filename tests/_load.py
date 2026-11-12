"""Load the single-file agent (workspace/ is not a package) for tests."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
AGENT_PATH = ROOT / "workspace" / "ys7240.py"


def load_agent_module(path: Path = AGENT_PATH, name: str = "agent_under_test"):
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def make_observation(fen: str, remaining: float = 30.0, increment: float = 0.3, seed: int = 1, history=()):
    from chess_tournament_api import Observation

    import chess

    board = chess.Board(fen)
    return Observation(
        fen=fen,
        move_history=tuple(history),
        my_remaining_time=remaining,
        opponent_remaining_time=remaining,
        increment=increment,
        color="white" if board.turn == chess.WHITE else "black",
        opponent_id="opponent-test",
        match_game_index=1,
        seed=seed,
    )
