"""Deliberation (stop / extend) policy logic, its wiring into the search, and telemetry."""

from __future__ import annotations

import contextlib
import io
import json
import unittest

import chess

from _load import load_agent_module, make_observation

M = load_agent_module()

MIDGAME = "r2q1rk1/pp2bppp/2np1n2/2p1p3/4P3/2PP1N2/PP1NBPPP/R2Q1RK1 w - - 0 9"
PAWN_ENDGAME = "8/2k5/3p4/p2P1p2/P4P2/8/4K3/8 w - - 0 50"

POLICIES = {
    "clock": (False, False),
    "stop": (True, False),
    "extend": (False, True),
    "combined": (True, True),
}


def cfg(policy: str = "combined", **overrides) -> dict:
    stop, extend = POLICIES[policy]
    out = dict(M.CONFIG, stop=stop, extend=extend, window=2, min_depth=3, min_frac=0.3, ext_mult=2.0)
    out.update(overrides)
    return out


def feed(delib, bests, times):
    """Feed completed depths 1..n; return the 1-based depth that stopped, or None."""
    for depth, (best, t) in enumerate(zip(bests, times), start=1):
        if delib.on_depth_complete(depth, best, t):
            return depth
    return None


class StateTests(unittest.TestCase):
    def test_states_follow_the_definition(self):
        d = M.Deliberation(1.0, 4.0, cfg("clock"))
        bests = ["a", "a", "a", "b", "b", "b"]
        expected = ["i", "i", "s", "u", "s", "s"]
        for depth, best in enumerate(bests, start=1):
            d.on_depth_complete(depth, best, 0.0)
            self.assertEqual(d.state, expected[depth - 1], f"depth {depth}")

    def test_change_at_depth_two_is_unstable(self):
        d = M.Deliberation(1.0, 4.0, cfg("clock"))
        d.on_depth_complete(1, "a", 0.0)
        d.on_depth_complete(2, "b", 0.0)
        self.assertEqual(d.state, M.STATE_UNSTABLE)

    def test_window_three_needs_three_agreeing_depths(self):
        d = M.Deliberation(1.0, 4.0, cfg("clock", window=3))
        for depth, best in enumerate(["x", "a", "a"], start=1):
            d.on_depth_complete(depth, best, 0.0)
        self.assertNotEqual(d.state, M.STATE_STABLE)
        d.on_depth_complete(4, "a", 0.0)
        self.assertEqual(d.state, M.STATE_STABLE)


class StopTests(unittest.TestCase):
    def test_insufficient_evidence_keeps_base_budget(self):           # (1)
        d = M.Deliberation(1.0, 4.0, cfg("combined"))
        self.assertIsNone(feed(d, ["a", "a"], [0.9, 0.95]))
        self.assertEqual(d.budget, 1.0)
        self.assertIsNone(d.extended_at)

    def test_stable_and_min_frac_stops(self):                         # (2)
        d = M.Deliberation(1.0, 4.0, cfg("stop"))
        self.assertEqual(feed(d, ["a", "a", "a"], [0.05, 0.1, 0.35]), 3)
        self.assertEqual(d.stopped_at, 3)

    def test_stable_before_min_frac_does_not_stop(self):
        d = M.Deliberation(1.0, 4.0, cfg("stop"))
        self.assertIsNone(feed(d, ["a", "a", "a", "a"], [0.01, 0.02, 0.1, 0.29]))
        self.assertTrue(d.on_depth_complete(5, "a", 0.31))


class ExtendTests(unittest.TestCase):
    def test_unstable_extends_once_capped_by_hard(self):               # (3)
        d = M.Deliberation(1.0, 1.5, cfg("extend"))
        feed(d, ["a", "b"], [0.1, 0.2])
        self.assertEqual(d.extended_at, 2)
        self.assertEqual(d.budget, 1.5)                                 # min(2.0 * 1.0, H)
        feed_more = [("c", 0.4), ("d", 0.6)]
        for depth, (best, t) in enumerate(feed_more, start=3):
            d.on_depth_complete(depth, best, t)
        self.assertEqual(d.extended_at, 2)                              # never a second time
        self.assertEqual(d.budget, 1.5)

    def test_uncapped_extension_is_ext_mult_times_b0(self):
        d = M.Deliberation(0.5, 4.0, cfg("extend", ext_mult=2.0))
        feed(d, ["a", "b"], [0.1, 0.2])
        self.assertEqual(d.budget, 1.0)

    def test_no_extension_when_b0_reaches_hard(self):                  # (4)
        d = M.Deliberation(2.0, 2.0, cfg("extend"))
        feed(d, ["a", "b", "c"], [0.1, 0.2, 0.3])
        self.assertIsNone(d.extended_at)
        self.assertEqual(d.budget, 2.0)

    def test_no_extension_after_b0_elapsed(self):
        d = M.Deliberation(1.0, 4.0, cfg("extend"))
        feed(d, ["a", "b"], [0.5, 1.0])
        self.assertIsNone(d.extended_at)

    def test_combined_stops_after_extension_when_stable(self):         # (5)
        d = M.Deliberation(1.0, 4.0, cfg("combined"))
        stopped = feed(d, ["a", "b", "c", "c"], [0.1, 0.2, 0.6, 1.4])
        self.assertEqual(d.extended_at, 2)
        self.assertEqual(stopped, 4)


class SwitchMatrixTests(unittest.TestCase):                           # (6)
    BESTS = ["a", "b", "b", "b", "b"]          # unstable at 2, stable from 3
    TIMES = [0.1, 0.2, 0.5, 0.7, 0.9]

    def run_policy(self, policy):
        d = M.Deliberation(1.0, 4.0, cfg(policy))
        return feed(d, self.BESTS, self.TIMES), d.extended_at, d.budget

    def test_clock_only_neither_stops_nor_extends(self):
        self.assertEqual(self.run_policy("clock"), (None, None, 1.0))

    def test_stop_only_stops_without_extending(self):
        self.assertEqual(self.run_policy("stop"), (3, None, 1.0))

    def test_extend_only_extends_without_stopping(self):
        self.assertEqual(self.run_policy("extend"), (None, 2, 2.0))

    def test_combined_extends_then_stops(self):
        self.assertEqual(self.run_policy("combined"), (3, 2, 2.0))


class WiringTests(unittest.TestCase):
    def test_stop_policy_ends_search_at_stable_depth(self):
        board = chess.Board(MIDGAME)
        root = M.order_moves(board, list(board.legal_moves))
        trace = M.MoveTrace(1, 30.0, 5.0, 5.0)
        start = M.perf_counter()
        c = cfg("stop", window=1, min_depth=1, min_frac=0.0)
        M.AlphaGoAgent()._iterative_deepening(board, root, start, 5.0, 5.0, trace, c)
        self.assertEqual(trace.data["stop"], 1)
        self.assertEqual(len(trace.data["d"]), 1)

    def test_extension_moves_the_search_deadline(self):
        saved = (M.perf_counter, M.CHECK_MASK, M.Deliberation)
        self.addCleanup(lambda: setattr(M, "perf_counter", saved[0]))
        self.addCleanup(lambda: setattr(M, "CHECK_MASK", saved[1]))
        self.addCleanup(lambda: setattr(M, "Deliberation", saved[2]))

        class AlwaysExtend(saved[2]):
            def on_depth_complete(self, depth, best, elapsed):
                self.bests.append(best)
                if self.extended_at is None:
                    self.budget, self.extended_at = self.hard, depth
                return False

        def completed_depths(policy_cls):
            M.Deliberation = policy_cls
            step = 1e-4
            now = [0.0]

            def clock():
                now[0] += step
                return now[0]

            M.perf_counter, M.CHECK_MASK = clock, 0
            board = chess.Board(MIDGAME)
            root = M.order_moves(board, list(board.legal_moves))
            trace = M.MoveTrace(1, 30.0, 0.05, 0.5)
            M.AlphaGoAgent()._iterative_deepening(board, root, 0.0, 0.05, 0.5, trace, cfg("clock"))
            return trace

        base = completed_depths(saved[2])
        extended = completed_depths(AlwaysExtend)
        self.assertEqual(extended.data["ext"], 1)
        self.assertEqual(extended.data["budget"], 0.5)
        self.assertGreater(len(extended.data["d"]), len(base.data["d"]))


class TelemetryTests(unittest.TestCase):
    def setUp(self):
        self.saved = M.CONFIG["log"]
        M.CONFIG["log"] = True

    def tearDown(self):
        M.CONFIG["log"] = self.saved

    def test_one_parseable_line_under_worker_limit(self):
        for fen in (MIDGAME, PAWN_ENDGAME):
            agent = M.AlphaGoAgent()
            agent.initialize(color="white", opponent_id="o", time_control=(30.0, 0.3), seed=2)
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                move = agent.choose_move(make_observation(fen, remaining=30.0))
            lines = out.getvalue().splitlines()
            self.assertEqual(len(lines), 1)
            self.assertTrue(lines[0].startswith("#T"))
            self.assertLess(len(lines[0]), 8192)
            data = json.loads(lines[0][2:])
            self.assertEqual(data["move"], move)
            for key in ("ply", "T", "b0", "H", "budget", "stop", "ext", "d", "aborted", "nodes", "used"):
                self.assertIn(key, data)
            self.assertTrue(all(len(entry) == 6 for entry in data["d"]))
            self.assertEqual(data["d"][-1][1], move)


if __name__ == "__main__":
    unittest.main()
