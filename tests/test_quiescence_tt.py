"""Quiescence search, transposition table and killer/history ordering (S3)."""

from __future__ import annotations

import unittest

import chess

from _load import load_agent_module, make_observation

M = load_agent_module()

FAR = float("inf")


def searcher(board: chess.Board, **kw):
    return M.Searcher({board._transposition_key()}, FAR, **kw)


def deepen(s, board: chess.Board, max_depth: int):
    moves = M.order_moves(board, list(board.legal_moves))
    results = []
    for depth in range(1, max_depth + 1):
        move, score = s.search_root(board, depth, moves)
        results.append((depth, move, score))
        moves = [move] + [m for m in moves if m != move]
    return results


class QuiescenceTests(unittest.TestCase):
    def test_quiet_position_stands_pat(self):
        board = chess.Board()
        self.assertEqual(searcher(board)._quiesce(board, -M.INF, M.INF, 0, 0), M.evaluate(board))

    def test_hanging_queen_is_captured(self):
        board = chess.Board("4k3/8/8/3q4/8/8/8/3QK3 w - - 0 1")
        score = searcher(board)._quiesce(board, -M.INF, M.INF, 0, 0)
        self.assertGreater(score, M.evaluate(board) + 800)

    def test_checkmated_side_gets_mate_score(self):
        board = chess.Board("rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3")   # fool's mate
        self.assertEqual(searcher(board)._quiesce(board, -M.INF, M.INF, 3, 0), -(M.MATE - 3))

    def test_poisoned_pawn_refused_at_depth_one(self):
        # Qxd5 wins a pawn at the horizon but loses the queen to exd5.
        board = chess.Board("4k3/8/4p3/3p4/8/8/8/3QK3 w - - 0 1")
        moves = M.order_moves(board, list(board.legal_moves))
        move, _ = searcher(board).search_root(board, 1, moves)
        self.assertNotEqual(move.uci(), "d1d5")
        # Without quiescence the same depth-1 search grabs the pawn: the test is meaningful.
        blind = searcher(board)
        blind.use_quiescence = False
        move, _ = blind.search_root(board, 1, moves)
        self.assertEqual(move.uci(), "d1d5")

    def test_stalemate_is_a_draw_not_a_static_score(self):
        # Review finding #1: Black (bare king) has no legal move and is not in check.
        board = chess.Board("k7/2Q5/5K2/8/8/8/8/8 b - - 0 1")
        self.assertTrue(board.is_stalemate())
        self.assertEqual(searcher(board)._quiesce(board, -M.INF, M.INF, 1, 0), 0)

    def test_depth_one_does_not_stalemate_a_won_position(self):
        board = chess.Board("k7/2Q5/4K3/8/8/8/8/8 w - - 0 1")
        moves = M.order_moves(board, list(board.legal_moves))
        move, score = searcher(board).search_root(board, 1, moves)
        board.push(move)
        self.assertFalse(board.is_stalemate(), move.uci())
        self.assertGreater(score, 500)

    def test_static_horizon_still_sees_mate_and_stalemate(self):
        # Review finding #2: with quiescence off (opponent variant) a depth-3 search must
        # find Kc7 Ka7 Ra1# instead of scoring the mated leaf by material.
        board = chess.Board("k7/8/2K5/8/8/8/8/7R w - - 0 1")
        blind = searcher(board)
        blind.use_quiescence = False
        _, score = blind.search_root(board, 3, M.order_moves(board, list(board.legal_moves)))
        self.assertEqual(score, M.MATE - 3)
        stalemated = chess.Board("k7/2Q5/5K2/8/8/8/8/8 b - - 0 1")
        blind = searcher(stalemated)
        blind.use_quiescence = False
        self.assertEqual(blind._negamax(stalemated, 0, -M.INF, M.INF, 1), 0)

    def test_equal_minor_trade_is_not_filtered(self):
        # Bxc6 (bishop takes a pawn-defended knight) is an even trade that the bad-capture filter must keep.
        board = chess.Board("4k3/1p6/2n5/8/4B3/8/8/4K3 w - - 0 1")
        s = searcher(board)
        s._quiesce(board, -M.INF, M.INF, 0, 0)
        self.assertGreater(s.nodes, 1)      # Bxc6 was expanded, not pruned


class TranspositionTableTests(unittest.TestCase):
    def test_mate_score_ply_round_trip(self):
        for score in (0, 37, -512, M.MATE - 5, -(M.MATE - 8)):
            for ply in (0, 1, 7, 30):
                self.assertEqual(M.score_from_tt(M.score_to_tt(score, ply), ply), score)

    def test_move_packing_round_trip(self):
        for uci in ("e2e4", "a7a8q", "h2h1n", "e1g1", "b7c8r"):
            move = chess.Move.from_uci(uci)
            self.assertEqual(M.unpack_move(M.pack_move(move)), move)

    def test_mate_distance_survives_table_reuse(self):
        # Mate in 2 (no mate in 1): score must be exactly MATE - 3 at every depth >= 3,
        # including a second search that starts from a populated table.
        board = chess.Board("k7/8/2K5/8/8/8/8/7R w - - 0 1")
        tt = {}
        for run in range(2):
            results = deepen(searcher(board, tt=tt), board, 6)
            self.assertLess(results[0][2], M.MATE_BOUND, f"run {run}: no mate in 1 exists")
            for depth, move, score in results[2:]:
                self.assertEqual(score, M.MATE - 3, f"run {run} depth {depth}")
            self.assertTrue(tt)

    def test_table_size_is_bounded(self):
        saved = M.TT_MAX
        M.TT_MAX = 64
        try:
            board = chess.Board("r2q1rk1/pp2bppp/2np1n2/2p1p3/4P3/2PP1N2/PP1NBPPP/R2Q1RK1 w - - 0 9")
            s = searcher(board)
            deepen(s, board, 3)
            self.assertLessEqual(len(s.tt), 64)
        finally:
            M.TT_MAX = saved

    def test_agent_keeps_table_within_game_and_resets_between_games(self):
        agent = M.AlphaGoAgent()
        agent.initialize(color="white", opponent_id="x", time_control=(30.0, 0.3), seed=3)
        agent.choose_move(make_observation(chess.STARTING_FEN, remaining=3.0, seed=3))
        self.assertTrue(agent.tt)
        agent.initialize(color="black", opponent_id="x", time_control=(30.0, 0.3), seed=4)
        self.assertEqual(agent.tt, {})
        self.assertEqual(max(agent.history), 0)


class OrderingTests(unittest.TestCase):
    def setUp(self):
        # White: Nf3 can take e5 (capture); several quiet moves exist.
        self.board = chess.Board("4k3/8/8/4p3/8/5N2/8/4K3 w - - 0 1")
        self.capture = chess.Move.from_uci("f3e5")
        self.quiet_a = chess.Move.from_uci("e1d2")
        self.quiet_b = chess.Move.from_uci("f3h4")

    def test_killer_after_captures_before_other_quiets(self):
        moves = list(self.board.legal_moves)
        ordered = M.order_moves(self.board, moves, killers=[self.quiet_a, None])
        self.assertEqual(ordered[0], self.capture)
        self.assertEqual(ordered[1], self.quiet_a)

    def test_history_ranks_quiet_moves(self):
        history = M.new_history()
        idx = 4096 | (self.quiet_b.from_square << 6) | self.quiet_b.to_square
        history[idx] = 50
        ordered = M.order_moves(self.board, list(self.board.legal_moves), history=history)
        self.assertEqual(ordered[:2], [self.capture, self.quiet_b])

    def test_first_move_beats_everything(self):
        ordered = M.order_moves(self.board, list(self.board.legal_moves), first=self.quiet_a,
                                killers=[self.quiet_b, None])
        self.assertEqual(ordered[:3], [self.quiet_a, self.capture, self.quiet_b])


if __name__ == "__main__":
    unittest.main()
