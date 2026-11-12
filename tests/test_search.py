"""Correctness of evaluation, move choice and output contract."""

from __future__ import annotations

import random
import unittest

import chess

from _load import load_agent_module, make_observation

M = load_agent_module()

MIDGAME = "r2q1rk1/pp2bppp/2np1n2/2p1p3/4P3/2PP1N2/PP1NBPPP/R2Q1RK1 w - - 0 9"


def choose(fen: str, remaining: float = 3.0, seed: int = 1) -> str:
    agent = M.AlphaGoAgent()
    agent.initialize(color="white", opponent_id="o", time_control=(30.0, 0.3), seed=seed)
    return agent.choose_move(make_observation(fen, remaining=remaining, seed=seed))


class EvaluationTests(unittest.TestCase):
    def test_start_position_is_zero(self):
        self.assertEqual(M.evaluate(chess.Board()), 0)

    def test_extra_material_is_positive_for_side_to_move(self):
        board = chess.Board("4k3/8/8/8/8/8/8/3QK3 w - - 0 1")
        self.assertGreater(M.evaluate(board), 0)
        board.turn = chess.BLACK
        self.assertLess(M.evaluate(board), 0)

    def test_color_symmetry(self):
        rng = random.Random(7)
        for _ in range(40):
            board = chess.Board()
            for _ in range(rng.randrange(0, 60)):
                moves = list(board.legal_moves)
                if not moves:
                    break
                board.push(rng.choice(moves))
            self.assertEqual(M.evaluate(board), M.evaluate(board.mirror()), board.fen())


class MoveChoiceTests(unittest.TestCase):
    def test_mate_in_one_white(self):
        self.assertEqual(choose("6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1"), "d1d8")

    def test_mate_in_one_black(self):
        self.assertEqual(choose("3r2k1/5ppp/8/8/8/8/5PPP/6K1 b - - 0 1"), "d8d1")

    def test_captures_hanging_queen(self):
        self.assertEqual(choose("4k3/8/8/3q4/8/8/8/3QK3 w - - 0 1"), "d1d5")

    def test_promotes_to_queen(self):
        self.assertEqual(choose("8/P7/8/8/8/8/k7/7K w - - 0 1"), "a7a8q")

    def test_en_passant_capture(self):
        self.assertEqual(choose("8/8/8/3pP3/8/8/8/k6K w - d6 0 1"), "e5d6")

    def test_avoids_stalemate(self):
        fen = "7k/8/6Q1/8/8/8/8/6K1 w - - 0 1"
        board = chess.Board(fen)
        board.push_uci(choose(fen))
        self.assertFalse(board.is_stalemate())

    def test_forced_move_is_returned(self):
        fen = "k7/8/2K5/8/8/8/8/1R6 b - - 0 1"
        self.assertEqual([m.uci() for m in chess.Board(fen).legal_moves], ["a8a7"])
        self.assertEqual(choose(fen), "a8a7")

    def test_castling_position_returns_legal_move(self):
        fen = "r3k2r/pppq1ppp/2n2n2/2bpp3/2BPP3/2N2N2/PPPQ1PPP/R3K2R w KQkq - 0 8"
        move = choose(fen, remaining=1.0)
        self.assertIn(chess.Move.from_uci(move), chess.Board(fen).legal_moves)


class ContractTests(unittest.TestCase):
    def test_returns_legal_str_on_random_positions_both_colors(self):
        rng = random.Random(11)
        agent = M.AlphaGoAgent()
        agent.initialize(color="white", opponent_id="o", time_control=(30.0, 0.3), seed=3)
        checked = 0
        while checked < 30:
            board = chess.Board()
            for _ in range(rng.randrange(0, 80)):
                moves = list(board.legal_moves)
                if not moves:
                    break
                board.push(rng.choice(moves))
            if board.is_game_over():
                continue
            move = agent.choose_move(make_observation(board.fen(), remaining=0.6))
            self.assertIs(type(move), str)
            self.assertLessEqual(len(move.encode()), 32)
            self.assertIn(chess.Move.from_uci(move), board.legal_moves, board.fen())
            checked += 1

    def test_exactly_one_agent_class(self):
        from chess_tournament_api import ChessAgent

        classes = [
            v for v in vars(M).values()
            if isinstance(v, type) and issubclass(v, ChessAgent) and v is not ChessAgent and v.__module__ == M.__name__
        ]
        self.assertEqual(len(classes), 1)
        classes[0]()   # constructible without arguments

    def test_logging_disabled_in_submission(self):
        self.assertFalse(M.CONFIG["log"])


if __name__ == "__main__":
    unittest.main()
