"""Experiment tooling: variant generation, opening sets, scenario table, paired analysis."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

import chess

from _load import AGENT_PATH, ROOT

sys.path.insert(0, str(ROOT / "tools"))

import analyze  # noqa: E402
import build_variants  # noqa: E402
import diagnose  # noqa: E402
import openings  # noqa: E402
import runner  # noqa: E402


class BuildVariantsTests(unittest.TestCase):
    def setUp(self):
        self.source = Path(AGENT_PATH).read_text(encoding="utf-8")

    def test_only_config_block_changes(self):
        before, _, after = build_variants.split_config(self.source)
        for name, overrides in build_variants.VARIANTS.items():
            text = build_variants.build_source(self.source, overrides)
            b2, block, a2 = build_variants.split_config(text)
            self.assertEqual((b2, a2), (before, after), name)
            for key, value in overrides.items():
                self.assertIn(f'"{key}": {value!r}', block, name)

    def test_unknown_key_is_rejected(self):
        with self.assertRaises(KeyError):
            build_variants.build_source(self.source, {"no_such_key": 1})

    def test_check_flags_variant_definition_drift(self):
        out = ROOT / "experiments" / "agents"
        saved = build_variants.VARIANTS["clock"]
        try:
            build_variants.VARIANTS["clock"] = {**saved, "min_frac": 0.5}
            self.assertTrue(any("overrides differ" in p for p in build_variants.check(out)))
        finally:
            build_variants.VARIANTS["clock"] = saved

    def test_values_round_trip_through_python(self):
        text = build_variants.build_source(self.source, {"alpha": 1 / 20, "eval": "material", "stop": True})
        _, block, _ = build_variants.split_config(text)
        namespace: dict = {}
        exec(block, namespace)       # the block is a plain dict literal
        config = namespace["CONFIG"]
        self.assertEqual((config["alpha"], config["eval"], config["stop"]), (0.05, "material", True))

    def test_policy_variants_differ_only_in_switches(self):
        policies = {k: v for k, v in build_variants.VARIANTS.items() if k in ("clock", "stop", "extend", "combined")}
        self.assertEqual({(v["stop"], v["extend"]) for v in policies.values()},
                         {(False, False), (True, False), (False, True), (True, True)})
        for v in policies.values():
            self.assertEqual(set(v), {"stop", "extend", "log"})


class OpeningTests(unittest.TestCase):
    def test_sets_are_valid_disjoint_and_sized(self):
        sets = openings.build_sets()
        self.assertEqual({k: len(v) for k, v in sets.items()}, {"pilot": 2, "dev": 12, "test": 20})
        families = [row["family"] for rows in sets.values() for row in rows]
        self.assertEqual(len(families), len(set(families)))
        for rows in sets.values():
            for row in rows:
                board = chess.Board(row["fen"])
                self.assertTrue(board.is_valid())
                self.assertFalse(board.is_game_over())

    def test_duplicate_position_is_rejected(self):
        saved = openings.SPLITS
        try:
            openings.SPLITS = {"a": [("X1", "One", "e4 e5 Nf3"), ("X2", "Two", "Nf3 e5 e4")]}
            with self.assertRaises(ValueError):
                openings.build_sets()
        finally:
            openings.SPLITS = saved


class ScenarioTests(unittest.TestCase):
    def test_table_size_and_paired_seeds(self):
        opening_rows = openings.build_sets()["pilot"]
        policies = ["clock", "stop", "extend", "combined"]
        scenarios = runner.build_scenarios("pilot", opening_rows, policies, ["minimax", "opp_shallow"], repeats=2)
        self.assertEqual(len(scenarios), 2 * 2 * 2 * 2 * 4)
        self.assertEqual(len({s["id"] for s in scenarios}), len(scenarios))
        seeds = {}
        for s in scenarios:
            seeds.setdefault(s["unit"], set()).add(s["seed"])
        self.assertTrue(all(len(v) == 1 for v in seeds.values()))     # same seed for every policy in a unit
        self.assertEqual(len({next(iter(v)) for v in seeds.values()}), len(seeds))   # distinct across units


class ResumeSafetyTests(unittest.TestCase):
    """Review findings #3/#4: resumed runs must not mix or duplicate records."""

    def setUp(self):
        import tempfile

        self.tmp = Path(tempfile.mkdtemp())

    def tearDown(self):
        import shutil

        shutil.rmtree(self.tmp, ignore_errors=True)

    def write(self, name, lines):
        path = self.tmp / name
        path.write_text("".join(lines), encoding="utf-8")
        return path

    def test_orphan_and_duplicate_moves_are_dropped(self):
        rec = lambda gid, ply: json.dumps({"id": gid, "ply": ply, "elapsed": 0.1, "trace": None}) + "\n"
        path = self.write("moves.jsonl", [rec("A", 1), rec("A", 3), rec("B", 1), rec("A", 1), '{"id": "A", "pl'])
        dropped = runner.clean_moves(path, {"A"})
        self.assertEqual(dropped, 3)            # B (unfinished), repeated A/1, torn line
        kept = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines()]
        self.assertEqual([(r["id"], r["ply"]) for r in kept], [("A", 1), ("A", 3)])

    def test_torn_game_line_is_repaired_and_replayed(self):
        path = self.write("games.jsonl", [json.dumps({"id": "A"}) + "\n", '{"id": "B", "res'])
        self.assertEqual(runner.read_done(path), {"A"})
        self.assertEqual(path.read_text(encoding="utf-8"), json.dumps({"id": "A"}) + "\n")

    def test_analysis_counts_each_move_once(self):
        run = self.tmp / "run"
        run.mkdir()
        (run / "games.jsonl").write_text(json.dumps({"id": "A", "policy": "clock"}) + "\n", encoding="utf-8")
        move = json.dumps({"id": "A", "ply": 1, "elapsed": 0.1, "trace": None}) + "\n"
        orphan = json.dumps({"id": "Z", "ply": 1, "elapsed": 0.1, "trace": None}) + "\n"
        (run / "moves.jsonl").write_text(move + move + orphan, encoding="utf-8")
        _, moves = analyze.load_runs([run])
        self.assertEqual(len(moves), 1)


class AnalyzeTests(unittest.TestCase):
    def test_callback_cap_timeouts_are_counted(self):
        # Review finding #5: a 5 s cap hit with clock left is reported as choose_move_timeout.
        base = {"policy": "clock", "opponent": "o", "plies": 40, "our_time": 9.0, "score": 0.0, "fault": "self"}
        games = [dict(base, termination="clock_timeout"), dict(base, termination="choose_move_timeout")]
        text = analyze.outcome_section(games, ["clock"], ["o"])
        self.assertIn("| clock | 2 | 0/0/2 | 0.000 | 2 | 2 |", text)

    def test_paired_difference_and_interval(self):
        games = []
        for f in range(6):
            for color in ("white", "black"):
                unit = f"F{f}|opp|{color}|r0"
                games.append({"unit": unit, "family": f"F{f}", "policy": "clock", "score": 0.5})
                games.append({"unit": unit, "family": f"F{f}", "policy": "combined", "score": 1.0})
        text = analyze.paired_section(games, ["clock", "combined"], "clock", 200, 1)
        self.assertIn("+0.500", text)
        self.assertIn("[+0.500, +0.500]", text)
        self.assertIn("12/0/0", text)


class StopRuleReplayTests(unittest.TestCase):
    def test_replay_matches_the_engine_deliberation(self):
        import importlib.util
        spec = importlib.util.spec_from_file_location("agent_for_replay", AGENT_PATH)
        agent = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(agent)
        rule = analyze.DEFAULT_STOP_RULE
        cfg = dict(agent.CONFIG, stop=True, extend=False, **rule)
        rng = __import__("random").Random(3)
        for _ in range(300):
            b0, elapsed, d = 1.0, 0.0, []
            for depth in range(1, rng.randint(2, 9)):
                elapsed += rng.uniform(0.005, 0.4)
                d.append([depth, rng.choice("ab"), 0, elapsed * 1000, 0, "-"])
            delib = agent.Deliberation(b0, 4.0, cfg)
            engine = next((i for i, e in enumerate(d) if delib.on_depth_complete(e[0], e[1], e[3] / 1000)), None)
            self.assertEqual(analyze.stop_rule_fires_at(d, b0, **rule), engine)

    def test_frozen_stop_rule_is_read_from_the_manifest(self):
        self.assertEqual(analyze.stop_rule(), {"window": 2, "min_depth": 3, "min_frac": 0.3})


class MetaGameTests(unittest.TestCase):
    """Professor feedback (1): policies as strategies in an empirical meta-game."""

    def test_equilibrium_of_rock_paper_scissors_is_uniform(self):
        a = [[0, -1, 1], [1, 0, -1], [-1, 1, 0]]
        for x in analyze.symmetric_equilibrium(a):
            self.assertAlmostEqual(x, 1 / 3, places=6)

    def test_equilibrium_with_a_dominant_strategy_is_pure(self):
        a = [[0, -0.2, -0.1], [0.2, 0, 0.05], [0.1, -0.05, 0]]
        self.assertEqual([round(x, 6) for x in analyze.symmetric_equilibrium(a)], [0, 1, 0])

    def test_section_reports_cycle_and_opp_self_counts_as_clock(self):
        games = []
        # clock > stop > extend > clock, each pairing 3/4; opp_self games are Clock-only mirrors.
        for policy, opponent in (("clock", "stop"), ("stop", "extend"), ("extend", "opp_self")):
            for f in range(4):
                games.append({"policy": policy, "opponent": opponent, "family": f"F{f}", "score": 1.0 if f else 0.0})
        games.append({"policy": "clock", "opponent": "opp_self", "family": "F0", "score": 0.5})
        text = analyze.metagame_section(games, ["clock", "stop", "extend"], 200, 1)
        self.assertIn("clock > stop > extend > clock", text)
        self.assertIn("Condorcet winner (beats every other policy head-to-head): none", text)
        self.assertIn("| clock | 0.500 (1) | 0.750 (4) | 0.250 (4) |", text)


class DiagnosticsTests(unittest.TestCase):
    def test_loss_is_capped_and_zero_for_the_reference_move(self):
        ref = {"move": "e2e4", "score": 30, "scores": {"e2e4": 30, "d2d4": 10, "a2a3": -99990, "h2h3": None},
               "mate_bound": 99000}
        self.assertEqual(diagnose.loss_of(ref, "e2e4"), 0)
        self.assertEqual(diagnose.loss_of(ref, "d2d4"), 20)
        self.assertEqual(diagnose.loss_of(ref, "a2a3"), diagnose.LOSS_CAP)
        self.assertIsNone(diagnose.loss_of(ref, "h2h3"))

    def test_every_policy_sees_the_same_position_and_the_reference_scores_all_choices(self):
        fen = "r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4"
        pos = {"pid": "t@1", "fen": fen, "start_fen": fen, "history": [], "T": 1.5, "inc": 0.3,
               "phase": "middlegame", "color": "white", "ply": 1}
        out = diagnose.analyse(pos, ["clock", "combined"], 0.3)
        self.assertEqual(set(out["policies"]), {"clock", "combined"})
        for choice in out["policies"].values():
            self.assertIn(chess.Move.from_uci(choice["move"]), chess.Board(fen).legal_moves)
            self.assertIn(choice["move"], out["ref"]["scores"])
        self.assertEqual(out["ref"]["rescore"], "independent")
        self.assertEqual(out["ref"]["score"], out["ref"]["scores"][out["ref"]["move"]])
        self.assertEqual(diagnose.loss_of(out["ref"], out["ref"]["move"]), 0)

    def test_independent_rescore_does_not_depend_on_earlier_searches(self):
        fen = "r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4"
        keys = {chess.Board(fen)._transposition_key()}
        first = diagnose.rescore(fen, keys, 4, "e1g1")
        diagnose.rescore(fen, keys, 5, "f3g5")          # a deeper search of another move in between
        self.assertIsNotNone(first)
        self.assertEqual(diagnose.rescore(fen, keys, 4, "e1g1"), first)

    def test_mate_distance_only_losses_are_flagged_separately(self):
        ref = {"score": -99992, "scores": {"g5g4": -99992, "g5h6": -99994, "a2a3": -40}, "mate_bound": 99000}
        self.assertEqual(diagnose.loss_of(ref, "g5h6"), diagnose.LOSS_CAP)
        self.assertTrue(diagnose._mate_distance_only(ref, "g5h6"))
        self.assertFalse(diagnose._mate_distance_only(ref, "a2a3"))
        win = {"score": 99995, "scores": {"a": 99995, "b": 120}, "mate_bound": 99000}
        self.assertFalse(diagnose._mate_distance_only(win, "b"))   # a missed mate changes the result


if __name__ == "__main__":
    unittest.main()
