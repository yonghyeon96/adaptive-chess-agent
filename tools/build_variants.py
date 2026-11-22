"""Generate policy and opponent variants of the submission by rewriting only its CONFIG block.

Every variant is byte-identical to workspace/ys7240.py outside
`# BEGIN CONFIG ... # END CONFIG`, so all policies share one engine. A
manifest records each file's SHA-256 and effective CONFIG.

Usage:
    uv run python tools/build_variants.py [--source workspace/ys7240.py] [--out experiments/agents]
    uv run python tools/build_variants.py --check      # verify existing files match the manifest
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BEGIN, END = "# BEGIN CONFIG", "# END CONFIG"

# Overrides applied on top of the source CONFIG. Experiment variants log telemetry.
# clock_plus (larger Clock-only budget) and any calibrated parameters are set at the
# calibration step and then frozen (doc/PROTOCOL_FREEZE.md).
VARIANTS: dict[str, dict] = {
    "clock":        {"stop": False, "extend": False, "log": True},
    "stop":         {"stop": True,  "extend": False, "log": True},
    "extend":       {"stop": False, "extend": True,  "log": True},
    "combined":     {"stop": True,  "extend": True,  "log": True},
    "clock_plus":   {"stop": False, "extend": False, "log": True, "alpha": 1 / 20, "beta": 0.9},
    # Opponents: Clock-only engine, weakened along one axis (opp_self: not weakened), no telemetry.
    "opp_shallow":  {"stop": False, "extend": False, "log": False, "max_depth": 3, "quiescence": False},
    "opp_material": {"stop": False, "extend": False, "log": False, "eval": "material"},
    "opp_self":     {"stop": False, "extend": False, "log": False},
}


def split_config(source: str) -> tuple[str, str, str]:
    """Return (before, block, after) around the CONFIG markers; exactly one block must exist."""
    if source.count(BEGIN) != 1 or source.count(END) != 1:
        raise ValueError("source must contain exactly one CONFIG block")
    before, rest = source.split(BEGIN, 1)
    block, after = rest.split(END, 1)
    return before, block, after


def rewrite_block(block: str, overrides: dict) -> str:
    """Replace the value of each overridden key in place, keeping comments and layout."""
    for key, value in overrides.items():
        pattern = re.compile(rf'^(\s*"{re.escape(key)}":\s*)([^#\n]*?)(,\s*(?:#.*)?)$', re.M)
        block, count = pattern.subn(lambda m: m.group(1) + repr(value) + m.group(3), block)
        if count != 1:
            raise KeyError(f"CONFIG key {key!r} found {count} times")
    return block


def build_source(source: str, overrides: dict) -> str:
    before, block, after = split_config(source)
    return before + BEGIN + rewrite_block(block, overrides) + END + after


def load_config(path: Path) -> dict:
    spec = importlib.util.spec_from_file_location(f"variant_{path.stem}", path)
    module = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(ROOT))
    spec.loader.exec_module(module)
    return dict(module.CONFIG)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build(source_path: Path, out_dir: Path) -> dict:
    source = source_path.read_text(encoding="utf-8")
    base = load_config(source_path)
    before, _, after = split_config(source)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = {"source": source_path.relative_to(ROOT).as_posix(), "source_sha256": sha256(source_path),
                "variants": {}}
    for name, overrides in VARIANTS.items():
        text = build_source(source, overrides)
        b2, _, a2 = split_config(text)
        assert (b2, a2) == (before, after), "engine code outside CONFIG changed"
        path = out_dir / f"{name}.py"
        path.write_text(text, encoding="utf-8", newline="\n")
        config = load_config(path)
        expected = {**base, **overrides}
        if config != expected:
            raise AssertionError(f"{name}: CONFIG {config} != expected {expected}")
        manifest["variants"][name] = {
            "file": path.relative_to(ROOT).as_posix(),
            "sha256": sha256(path),
            "overrides": overrides,
            "config": config,
        }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n")
    return manifest


def check(out_dir: Path) -> list[str]:
    """Return a list of problems with the existing variants (empty when all match)."""
    manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    problems = []
    source_path = ROOT / manifest["source"]
    if sha256(source_path) != manifest["source_sha256"]:
        problems.append(f"{manifest['source']} changed since the variants were built")
    if set(manifest["variants"]) != set(VARIANTS):
        problems.append("variant names differ from VARIANTS in build_variants.py")
    for name, entry in manifest["variants"].items():
        path = ROOT / entry["file"]
        if not path.exists() or sha256(path) != entry["sha256"]:
            problems.append(f"{name}: file missing or hash mismatch")
        if name in VARIANTS and json.loads(json.dumps(VARIANTS[name])) != entry["overrides"]:
            problems.append(f"{name}: overrides differ from VARIANTS in build_variants.py")
    return problems


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--source", default=str(ROOT / "workspace" / "ys7240.py"))
    parser.add_argument("--out", default=str(ROOT / "experiments" / "agents"))
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    out_dir = Path(args.out).resolve()
    if args.check:
        problems = check(out_dir)
        for p in problems:
            print("FAIL", p)
        print("OK" if not problems else f"{len(problems)} problem(s)")
        return 1 if problems else 0
    manifest = build(Path(args.source).resolve(), out_dir)
    for name, entry in manifest["variants"].items():
        print(f"{name:13s} {entry['sha256'][:12]}  {entry['overrides']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
