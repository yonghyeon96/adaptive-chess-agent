"""Clock compliance, interruption handling and the time budget."""

from __future__ import annotations

import time
import unittest

import chess

from _load import load_agent_module, make_observation

M = load_agent_module()

MIDGAME = "r2q1rk1/pp2bppp/2np1n2/2p1p3/4P3/2PP1N2/PP1NBPPP/R2Q1RK1 w - - 0 9"
TOLERANCE = 0.05   # seconds of overshoot allowed beyond the planned budget


class FakeClock:
    """Deterministic clock that advances a fixed step on every read."""

    def __init__(self, step: float) -> None:
        self.now = 1000.0
        self.step = step

    def __call__(self) -> float:
        self.now += self.step
        return self.now


class BudgetTests(unittest.TestCase):
    def test_budget_bounds(self):
        for remaining in (0.0, 0.01, 0.05, 0.3, 1.0, 5.0, 30.0, 300.0):
            for increment in (0.0, 0.3):
                b0, hard = M.compute_budget(remaining, increment)
                self.assertGreaterEqual(b0, 0.0)
                self.assertGreaterEqual(hard, 0.0)
                self.assertLessEqual(b0, hard)
                self.assertLess(hard, max(1e-9, min(remaining, M.MOVE_CAP)))

    def test_no_search_time_when_clock_nearly_empty(self):
        b0, hard = M.compute_budget(0.05, 0.3)
        self.assertEqual((b0, hard), (0.0, 0.0))


class WallClockTests(unittest.TestCase):
    def test_move_time_stays_within_budget(self):
        for remaining in (30.0, 5.0, 1.0, 0.3, 0.05):
            with self.subTest(remaining=remaining):
                agent = M.AlphaGoAgent()
                agent.initialize(color="white", opponent_id="o", time_control=(30.0, 0.3), seed=5)
                b0, hard = M.compute_budget(remaining, 0.3)
                cap = min(M.CONFIG["ext_mult"] * b0, hard) if M.CONFIG["extend"] else b0
                started = time.perf_counter()
                move = agent.choose_move(make_observation(MIDGAME, remaining=remaining))
                elapsed = time.perf_counter() - started
                self.assertIn(chess.Move.from_uci(move), chess.Board(MIDGAME).legal_moves)
                self.assertLessEqual(elapsed, cap + TOLERANCE)

    def test_every_policy_stays_within_its_largest_budget(self):
        saved = {k: M.CONFIG[k] for k in ("stop", "extend")}
        self.addCleanup(M.CONFIG.update, saved)
        for stop in (False, True):
            for extend in (False, True):
                M.CONFIG.update(stop=stop, extend=extend)
                for remaining in (30.0, 2.0, 0.3):
                    with self.subTest(stop=stop, extend=extend, remaining=remaining):
                        agent = M.AlphaGoAgent()
                        agent.initialize(color="white", opponent_id="o", time_control=(30.0, 0.3), seed=6)
                        b0, hard = M.compute_budget(remaining, 0.3)
                        cap = min(M.CONFIG["ext_mult"] * b0, hard) if extend else b0
                        started = time.perf_counter()
                        agent.choose_move(make_observation(MIDGAME, remaining=remaining))
                        self.assertLessEqual(time.perf_counter() - started, cap + TOLERANCE)


class InterruptionTests(unittest.TestCase):
    def setUp(self):
        self.saved = (M.perf_counter, M.CHECK_MASK)

    def tearDown(self):
        M.perf_counter, M.CHECK_MASK = self.saved

    def test_aborted_depth_is_never_adopted(self):
        M.CHECK_MASK = 0               # check the clock on every node
        clock = FakeClock(step=1e-4)
        M.perf_counter = clock
        board = chess.Board(MIDGAME)
        fen_before = board.fen()
        root_moves = M.order_moves(board, list(board.legal_moves))
        trace = M.MoveTrace(1, 30.0, 1.0, 2.0)
        agent = M.AlphaGoAgent()
        start = clock.now
        best = agent._iterative_deepening(board, root_moves, start, 0.2, 0.2, trace)

        completed = trace.data["d"]
        self.assertGreaterEqual(len(completed), 1)
        self.assertEqual(trace.data["aborted"], completed[-1][0] + 1)
        self.assertEqual(best.uci(), completed[-1][1])      # result of the last *completed* depth
        self.assertEqual(board.fen(), fen_before)            # caller's board untouched
        self.assertEqual(len(board.move_stack), 0)

    def test_timeout_before_first_depth_returns_fallback(self):
        M.CHECK_MASK = 0
        clock = FakeClock(step=1.0)    # every read is already past the deadline
        M.perf_counter = clock
        board = chess.Board(MIDGAME)
        root_moves = M.order_moves(board, list(board.legal_moves))
        trace = M.MoveTrace(1, 30.0, 1.0, 2.0)
        best = M.AlphaGoAgent()._iterative_deepening(board, root_moves, clock.now, 0.5, 0.5, trace)
        self.assertEqual(best, root_moves[0])
        self.assertEqual(trace.data["aborted"], 1)
        self.assertEqual(trace.data["fallback"], 1)


if __name__ == "__main__":
    unittest.main()
