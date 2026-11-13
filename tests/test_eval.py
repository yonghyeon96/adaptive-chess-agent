"""PeSTO table indexing, game phase and tapering."""

from __future__ import annotations

import random
import unittest

import chess

from _load import load_agent_module

M = load_agent_module()


def random_positions(seed: int, count: int):
    rng = random.Random(seed)
    for _ in range(count):
        board = chess.Board()
        for _ in range(rng.randrange(0, 90)):
            moves = list(board.legal_moves)
            if not moves:
                break
            board.push(rng.choice(moves))
        yield board


class TableIndexingTests(unittest.TestCase):
    def test_white_knight_e4_matches_published_table(self):
        # PeSTO mg knight table, rank-4 row (5th row from the top), e-file entry = 28; value 337.
        self.assertEqual(M._MG_SQ[chess.KNIGHT][chess.WHITE][chess.E4], 337 + 28)

    def test_black_uses_vertically_mirrored_square(self):
        for pt in range(1, 7):
            for sq in range(64):
                self.assertEqual(M._MG_SQ[pt][chess.WHITE][sq], M._MG_SQ[pt][chess.BLACK][chess.square_mirror(sq)])
                self.assertEqual(M._EG_SQ[pt][chess.WHITE][sq], M._EG_SQ[pt][chess.BLACK][chess.square_mirror(sq)])

    def test_pawn_rows_on_back_ranks_are_zero(self):
        for sq in list(range(8)) + list(range(56, 64)):
            self.assertEqual(M._MG_SQ[chess.PAWN][chess.WHITE][sq], 82)
            self.assertEqual(M._EG_SQ[chess.PAWN][chess.WHITE][sq], 94)


class PhaseTests(unittest.TestCase):
    def test_start_position_full_phase(self):
        self.assertEqual(M.game_phase(chess.Board()), 24)

    def test_kings_and_pawns_zero_phase(self):
        self.assertEqual(M.game_phase(chess.Board("4k3/pppp4/8/8/8/8/PPPP4/4K3 w - - 0 1")), 0)

    def test_phase_is_capped(self):
        # Extra queens from promotion must not push the phase above 24.
        self.assertEqual(M.game_phase(chess.Board("QQQQkQQQ/8/8/8/8/8/8/4K3 w - - 0 1")), 24)

    def test_pure_endgame_uses_endgame_terms(self):
        board = chess.Board("4k3/8/8/8/8/8/4P3/4K3 w - - 0 1")
        expected = (
            M._EG_SQ[chess.PAWN][chess.WHITE][chess.E2]
            + M._EG_SQ[chess.KING][chess.WHITE][chess.E1]
            - M._EG_SQ[chess.KING][chess.BLACK][chess.E8]
        )
        self.assertEqual(M.evaluate_pesto(board), expected)


class SymmetryTests(unittest.TestCase):
    def test_start_position_is_zero(self):
        self.assertEqual(M.evaluate_pesto(chess.Board()), 0)

    def test_colour_mirror_symmetry(self):
        for board in random_positions(21, 60):
            self.assertEqual(M.evaluate_pesto(board), M.evaluate_pesto(board.mirror()), board.fen())
            self.assertEqual(M.evaluate_material(board), M.evaluate_material(board.mirror()), board.fen())

    def test_side_to_move_negation(self):
        for board in random_positions(22, 40):
            flipped = board.copy(stack=False)
            flipped.turn = not board.turn
            flipped.ep_square = None
            # Floor division by 24 can differ by one centipawn between the two signs.
            self.assertLessEqual(abs(M.evaluate_pesto(board) + M.evaluate_pesto(flipped)), 1, board.fen())


class DeadDrawTests(unittest.TestCase):
    def test_bare_kings_and_single_minor_are_zero(self):
        for fen in ("4k3/8/8/8/8/8/8/4K3 w - - 0 1", "4k3/8/8/8/8/8/8/3NK3 w - - 0 1",
                    "4k3/8/8/8/8/8/8/3BK3 b - - 0 1"):
            board = chess.Board(fen)
            self.assertTrue(board.is_insufficient_material())
            self.assertEqual(M.evaluate_pesto(board), 0, fen)
            self.assertEqual(M.evaluate_material(board), 0, fen)

    def test_material_that_can_still_win_is_not_zeroed(self):
        for fen in ("4k3/8/8/8/8/8/4P3/4K3 w - - 0 1", "4k3/8/8/8/8/8/8/3RK3 w - - 0 1"):
            self.assertFalse(M.is_dead_draw(chess.Board(fen)), fen)


if __name__ == "__main__":
    unittest.main()
