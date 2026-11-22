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


if __name__ == "__main__":
    unittest.main()
