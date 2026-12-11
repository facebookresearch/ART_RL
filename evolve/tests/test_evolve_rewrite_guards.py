# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Acceptance guards: a rewrite that drops a test it never names, and an
easier rewrite predicting near-all-solved, are rejected before the fold."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import evolve_ondella as od
import test_evolve_lineage as tl
from tmax import layout


@pytest.fixture(autouse=True)
def _test_removal_guard_on(monkeypatch):
    monkeypatch.setenv("EVOLVE_REJECT_UNDECLARED_TEST_REMOVAL", "1")


def test_the_test_removal_guard_is_off_by_default(monkeypatch):
    monkeypatch.delenv("EVOLVE_REJECT_UNDECLARED_TEST_REMOVAL")
    assert not od.reject_undeclared_test_removal()

SEED_TESTS = """\
def test_output_exists():
    assert True


def test_decompresses_second_file_correctly():
    assert True


class TestFormat:
    def test_header(self):
        assert True
"""

KEPT = """\
def test_output_exists():
    assert True


class TestFormat:
    def test_header(self):
        assert True
"""


def _run(tmp_path, monkeypatch, *, direction="easier", tests=None, notes=None, **rec):
    """One round whose rewrite leaves tests/test_outputs.py as `tests` and
    writes run/<name> for each of `notes`; returns its rewrite.json and the
    ledger line."""
    root = tl._root(tmp_path, monkeypatch)
    seed = root.data / "sources" / "tw-extract" / "tasks" / "tw_a"
    (seed / "tests" / "test_outputs.py").write_text(SEED_TESTS)
    tl._signal(root, direction=direction)
    seen = tl._stub(monkeypatch, **rec)
    process = od.fb.process_one

    def edit_tests(rewrite, *args, **kwargs):
        result = process(rewrite, *args, **kwargs)
        if tests is not None:
            (rewrite.package / "tests" / "test_outputs.py").write_text(tests)
        for name, text in (notes or {}).items():
            (rewrite.package / "run" / name).write_text(text)
        return result

    monkeypatch.setattr(od.fb, "process_one", edit_tests)
    od.run_round(root, workers=1)
    meta = json.loads(seen[0]["rewrite"].meta.read_text())
    return meta, layout.read_jsonl(root.evolution.ledger)[-1]


def test_undeclared_test_removal_is_rejected(tmp_path, monkeypatch):
    meta, line = _run(
        tmp_path, monkeypatch, tests=KEPT, simplify={"change": "smaller input"}
    )
    assert meta["status"] == "rejected"
    assert meta["stage"] == "undeclared_test_removal"
    assert "test_decompresses_second_file_correctly" in meta["reason"]
    assert meta["result_rev"] is None
    assert line["outcome"] == "handled" and line["stage"] == "undeclared_test_removal"


def test_removed_class_method_counts(tmp_path, monkeypatch):
    tests = SEED_TESTS.replace("    def test_header(self):\n        assert True\n", "    pass\n")
    meta, _ = _run(tmp_path, monkeypatch, direction="harder", tests=tests)
    assert meta["status"] == "rejected"
    assert "TestFormat.test_header" in meta["reason"]


def test_removal_declared_in_a_repair_is_accepted(tmp_path, monkeypatch):
    repair = [
        {
            "defect": "test_decompresses_second_file_correctly reimplements the encoder",
            "evidence": "attempt-01 turn 3",
            "change": "dropped it",
            "kind": "hidden_requirement",
        }
    ]
    meta, line = _run(tmp_path, monkeypatch, tests=KEPT, repair=repair)
    assert meta["status"] == "accepted" and meta["result_rev"] == 1
    assert "stage" not in line


def test_removal_declared_in_hardening_notes_is_accepted(tmp_path, monkeypatch):
    notes = {"hardening.md": "Merged test_decompresses_second_file_correctly into one.\n"}
    meta, _ = _run(tmp_path, monkeypatch, direction="harder", tests=KEPT, notes=notes)
    assert meta["status"] == "accepted"


def test_merge_mentioned_in_the_change_is_accepted(tmp_path, monkeypatch):
    merged = KEPT.replace("def test_output_exists", "def test_decompresses_fresh_input")
    change = (
        "merged test_output_exists and test_decompresses_second_file_correctly "
        "into test_decompresses_fresh_input"
    )
    meta, _ = _run(tmp_path, monkeypatch, tests=merged, simplify={"change": change})
    assert meta["status"] == "accepted"


def test_swap_with_the_same_count_is_accepted(tmp_path, monkeypatch):
    swapped = SEED_TESTS.replace(
        "test_decompresses_second_file_correctly", "test_decompresses_fresh_input"
    )
    meta, _ = _run(tmp_path, monkeypatch, tests=swapped, simplify={"change": "x"})
    assert meta["status"] == "accepted"


def test_wholesale_verifier_replacement_is_accepted(tmp_path, monkeypatch):
    fresh = "def test_new_contract():\n    assert True\n"
    meta, _ = _run(tmp_path, monkeypatch, direction="harder", tests=fresh)
    assert meta["status"] == "accepted"


def test_no_removal_is_accepted(tmp_path, monkeypatch):
    added = SEED_TESTS + "\n\ndef test_extra():\n    assert True\n"
    meta, _ = _run(tmp_path, monkeypatch, tests=added, simplify={"change": "x"})
    assert meta["status"] == "accepted"


def test_flag_zero_turns_the_removal_guard_off(tmp_path, monkeypatch):
    monkeypatch.setenv("EVOLVE_REJECT_UNDECLARED_TEST_REMOVAL", "0")
    meta, _ = _run(tmp_path, monkeypatch, tests=KEPT, simplify={"change": "x"})
    assert meta["status"] == "accepted"


def test_unparseable_test_file_falls_back_to_top_level_defs(tmp_path):
    (tmp_path / "a.py").write_text("def test_a():\n    x = (\n\ndef test_b():\n")
    assert od.tests_defined(tmp_path) == {"test_a", "test_b"}


@pytest.mark.parametrize(
    "expected, status",
    [("12 of 12", "rejected"), ("11 of 12", "rejected"), ("10 of 12", "accepted"),
     ("6 of 12", "accepted")],
)
def test_easier_prediction_band(tmp_path, monkeypatch, expected, status):
    meta, _ = _run(tmp_path, monkeypatch, simplify={"expected": expected})
    assert meta["status"] == status
    if status == "rejected":
        assert meta["stage"] == "predicted_out_of_band"
        assert expected in meta["reason"]


@pytest.mark.parametrize("value", ["1", ""])
def test_band_guard_disabled(tmp_path, monkeypatch, value):
    monkeypatch.setenv("EVOLVE_EASIER_MAX_EXPECTED_FRAC", value)
    meta, _ = _run(tmp_path, monkeypatch, simplify={"expected": "12 of 12"})
    assert meta["status"] == "accepted"


def test_band_guard_ignores_harder_rewrites(tmp_path, monkeypatch):
    meta, _ = _run(
        tmp_path, monkeypatch, direction="harder", harder_expected="12 of 12"
    )
    assert meta["status"] == "accepted"
