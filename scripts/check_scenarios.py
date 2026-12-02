#!/usr/bin/env python3
# Copyright OpenSearch Contributors
# SPDX-License-Identifier: Apache-2.0

"""Check that the scenario lists and the test names agree.

Every scenario id listed in ``tests/SCENARIOS.md`` and ``integration/SCENARIOS.md``
(table rows, ``| UT-RET-001 | ... |``) must have a test whose name carries it,
and tests may name only listed ids. ``scripts/scenario-exemptions.json`` (shared
with the TypeScript SDK, ``{id: {"languages": [...], "reason": ...}}``) lists the
ids only some SDKs implement: an id whose ``languages`` omit ``"py"`` needs no
Python test, and fails the check if one gains a test. A Python test carries an id as the start
of its name, lower case with underscores: ``UT-RET-001`` is
``test_ut_ret_001_...``. The same rules as the TypeScript SDK's
``scripts/check-scenarios.mjs``. Exits 1 on any mismatch.
"""

from __future__ import annotations

import ast
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LANGUAGE = "py"
EXEMPTIONS = ROOT / "scripts" / "scenario-exemptions.json"
ID = re.compile(r"\b(?:UT|IT)-[A-Z]+-\d{3}\b")
NAME_ID = re.compile(r"^test_((?:ut|it)_[a-z]+_\d{3})(?:_|$)")
SUITES = (
    ("tests/SCENARIOS.md", "tests", "UT-"),
    ("integration/SCENARIOS.md", "integration", "IT-"),
)


def listed_ids(path: Path) -> set[str]:
    rows = (line for line in path.read_text().splitlines() if line.startswith("|"))
    return {match for row in rows for match in ID.findall(row)}


def ids_in_tests(directory: Path) -> dict[str, list[str]]:
    """Scenario id -> the ``file::test`` names that carry it."""
    found: dict[str, list[str]] = {}
    for path in sorted(directory.rglob("test_*.py")):
        tree = ast.parse(path.read_text(), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
                match = NAME_ID.match(node.name)
                if match:
                    scenario = match.group(1).upper().replace("_", "-")
                    where = f"{path.relative_to(ROOT)}::{node.name}"
                    found.setdefault(scenario, []).append(where)
    return found


def not_implemented_here() -> dict[str, str]:
    """Exempt id -> reason, for the ids whose ``languages`` omit this SDK."""
    if not EXEMPTIONS.exists():
        return {}
    entries = json.loads(EXEMPTIONS.read_text())
    return {
        scenario: entry.get("reason", "")
        for scenario, entry in entries.items()
        if not scenario.startswith("_") and LANGUAGE not in entry.get("languages", [])
    }


def main() -> int:
    failed = False
    exempt = not_implemented_here()
    for listing, directory, prefix in SUITES:
        listed = listed_ids(ROOT / listing)
        tested = ids_in_tests(ROOT / directory)
        for scenario in sorted(listed):
            if not scenario.startswith(prefix):
                print(f"{listing}: {scenario} does not belong in this list", file=sys.stderr)
                failed = True
            if scenario in exempt:
                if scenario in tested:
                    print(
                        f"{listing}: {scenario} has a test now: remove it from "
                        "scripts/scenario-exemptions.json",
                        file=sys.stderr,
                    )
                    failed = True
            elif scenario not in tested:
                print(f"{listing}: {scenario} has no test", file=sys.stderr)
                failed = True
        for scenario, tests in sorted(tested.items()):
            if scenario not in listed:
                print(f"{', '.join(tests)}: {scenario} is not listed in {listing}", file=sys.stderr)
                failed = True
        skipped = len(listed & set(exempt))
        print(
            f"{listing}: {len(listed)} scenarios, {len(tested)} with tests, "
            f"{skipped} not implemented here (see exemptions)"
        )
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
