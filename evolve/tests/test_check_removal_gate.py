# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""A rewrite that keeps the instruction but drops tests or checks
(check_removal_gate.py, wired into evolve_ondella.handle)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import check_removal_gate as gate
import evolve_ondella as od
import test_evolve_lineage as tl

FULL = '''
import subprocess

def test_api():
    assert get("/tasks") == 200
    assert "id" in body()

def test_ports():
    assert listening(8001) and listening(8002)

def test_restarts():
    assert restarts() <= 3

class TestNginx:
    def test_foreground(self):
        self.assertIn("daemon off", conf())
        with pytest.raises(ValueError):
            parse("")
'''
FEWER = '''
def test_api():
    assert get("/tasks") == 200
'''
RENAMED = FULL.replace("def test_ports", "def test_ports_open")


def _pkg(path: Path, instruction: str, tests: str | None = None, test_sh: str = "pytest\n") -> Path:
    (path / "tests").mkdir(parents=True)
    (path / "instruction.md").write_text(instruction)
    (path / "tests" / "test.sh").write_text(test_sh)
    if tests is not None:
        (path / "tests" / "test_outputs.py").write_text(tests)
    return path


def test_inventory_counts_functions_and_checks(tmp_path):
    inv = gate.inventory(_pkg(tmp_path / "p", "x", FULL))
    assert set(inv["functions"]) == {
        "tests/test_outputs.py::test_api",
        "tests/test_outputs.py::test_ports",
        "tests/test_outputs.py::test_restarts",
        "tests/test_outputs.py::TestNginx.test_foreground",
    }
    assert inv["checks"] == 6  # 4 asserts, assertIn, pytest.raises


def test_same_instruction_fewer_tests_is_a_removal(tmp_path):
    parent = _pkg(tmp_path / "p", "Set up the stack.\n", FULL)
    rewrite = _pkg(tmp_path / "r", "Set up   the stack.", FEWER)  # whitespace only
    v = gate.check(rewrite, parent=parent)
    assert v["ok"] is False
    assert v["parent"]["tests"] == [4, 1] and v["parent"]["checks"] == [6, 1]
    assert "tests/test_outputs.py::test_ports" in v["parent"]["removed"]


def test_changed_instruction_may_narrow_the_tests(tmp_path):
    parent = _pkg(tmp_path / "p", "Set up the stack.\n", FULL)
    rewrite = _pkg(tmp_path / "r", "Set up only the /tasks API.\n", FEWER)
    v = gate.check(rewrite, parent=parent)
    assert v["ok"] is True and v["parent"]["skipped"] == "instruction_changed"


def test_merged_tests_or_one_dropped_assert_pass(tmp_path):
    parent = _pkg(tmp_path / "p", "x", FULL)
    merged = "def test_all():\n" + "".join(f"    assert c{i}\n" for i in range(6))
    assert gate.check(_pkg(tmp_path / "m", "x", merged), parent=parent)["ok"] is True
    many = "def test_a():\n" + "".join(f"    assert c{i}\n" for i in range(30))
    fewer = "def test_a():\n" + "".join(f"    assert c{i}\n" for i in range(29))
    big = _pkg(tmp_path / "b", "x", many)
    assert gate.check(_pkg(tmp_path / "f", "x", fewer), parent=big)["ok"] is True


def test_rename_or_added_tests_pass(tmp_path):
    parent = _pkg(tmp_path / "p", "x", FULL)
    assert gate.check(_pkg(tmp_path / "a", "x", RENAMED), parent=parent)["ok"] is True
    more = FULL + "\ndef test_extra():\n    assert True\n"
    assert gate.check(_pkg(tmp_path / "b", "x", more), parent=parent)["ok"] is True


def test_removal_spread_over_revisions_is_caught_against_the_original(tmp_path):
    original = _pkg(tmp_path / "r0", "x", FULL)
    parent = _pkg(tmp_path / "r1", "y", FEWER)  # r1 changed the text and narrowed
    rewrite = _pkg(tmp_path / "r2", "x", FEWER)  # r2 restored r0's text, kept r1's tests
    v = gate.check(rewrite, parent=parent, original=original)
    assert v["parent"]["skipped"] == "instruction_changed"
    assert v["ok"] is False and v["why"].startswith("vs original")


def test_non_python_or_unparsable_tests_are_never_rejected(tmp_path):
    parent = _pkg(tmp_path / "p", "x", None, test_sh="grep -q ok out\ngrep -q two out\n")
    rewrite = _pkg(tmp_path / "r", "x", None, test_sh="true\n")
    assert gate.check(rewrite, parent=parent)["parent"]["skipped"] == "unparsed"
    broken = _pkg(tmp_path / "b", "x", "def test_(:\n")
    v = gate.check(broken, parent=_pkg(tmp_path / "q", "x", FULL))
    assert v["ok"] is True and v["parent"]["skipped"] == "unparsed"


def test_mode(monkeypatch):
    monkeypatch.delenv(gate.ENV, raising=False)
    assert gate.mode() == ""
    monkeypatch.setenv(gate.ENV, "0")
    assert gate.mode() == ""
    monkeypatch.setenv(gate.ENV, "reject")
    assert gate.mode() == "reject"
    monkeypatch.setenv(gate.ENV, "yes")
    with pytest.raises(ValueError):
        gate.mode()


def _loop(tmp_path, monkeypatch, *, instruction: str | None, tests: str, mode: str):
    """A root whose r0 has FULL tests, and an easier rewrite writing ``tests``
    (and ``instruction`` when given) through the real handle()."""
    root = tl._root(tmp_path, monkeypatch)
    monkeypatch.setenv("SWE_POLICY_CANARY_K", "0")
    monkeypatch.setattr(od, "EASIER_GRADER_REPLAY", False)
    monkeypatch.setattr(od, "TEST_REMOVAL_GATE", mode)
    seed = root.data / "sources" / "tw-extract" / "tasks" / "tw_a"
    (seed / "tests" / "test_outputs.py").write_text(FULL)
    tl._signal(root, direction="easier")
    tl._stub(monkeypatch)
    accept = od.fb.process_one

    def rewrite(rw, *args, **kwargs):
        rec = accept(rw, *args, **kwargs)
        (rw.package / "tests" / "test_outputs.py").write_text(tests)
        # The stub rewrites the instruction; put back the seed's unless told otherwise.
        (rw.package / "instruction.md").write_text(
            instruction if instruction is not None else tl.SEED["instruction.md"]
        )
        return rec

    monkeypatch.setattr(od.fb, "process_one", rewrite)
    return od.handle(root, od._replay_signal(root, f"{tl.RUN}/tw_a--g7"), declared={})


def test_loop_rejects_a_removal_with_reject(tmp_path, monkeypatch):
    h = _loop(tmp_path, monkeypatch, instruction=None, tests=FEWER, mode="reject")
    assert h["status"] == "rejected" and h["meta"]["stage"] == "tests_removed"
    assert h["meta"]["test_removal"]["parent"]["tests"] == [4, 1]


def test_loop_record_only_keeps_the_rewrite(tmp_path, monkeypatch):
    h = _loop(tmp_path, monkeypatch, instruction=None, tests=FEWER, mode="record")
    assert h["status"] == "accepted" and h["meta"]["test_removal"]["ok"] is False


def test_loop_accepts_a_narrowed_instruction(tmp_path, monkeypatch):
    h = _loop(tmp_path, monkeypatch, instruction="Only the API.\n", tests=FEWER, mode="reject")
    assert h["status"] == "accepted"


def test_loop_off_by_default(tmp_path, monkeypatch):
    h = _loop(tmp_path, monkeypatch, instruction=None, tests=FEWER, mode="")
    assert h["status"] == "accepted" and "test_removal" not in h["meta"]


def test_pytest_ini_patterns_and_helper_checks_count(tmp_path):
    parent = _pkg(tmp_path / "p", "x", FULL)
    checks_style = (
        "def _helper():\n    assert a\n    assert b\n    assert c\n    assert d\n    assert e\n    assert f\n"
        + "".join(f"\ndef check_{i}():\n    _helper()\n" for i in range(4))
    )
    rewrite = _pkg(tmp_path / "r", "x", checks_style)
    (rewrite / "tests" / "pytest.ini").write_text("[pytest]\npython_functions = check_*\n")
    assert gate.inventory(rewrite)["checks"] == 6
    assert gate.check(rewrite, parent=parent)["ok"] is True


def test_script_style_rewrite_is_recorded_not_rejected(tmp_path):
    parent = _pkg(tmp_path / "p", "x", FULL)
    rewrite = _pkg(tmp_path / "r", "x", "def main():\n    import sys\n    sys.exit(0)\n")
    v = gate.check(rewrite, parent=parent)
    assert v["ok"] is True and v["parent"]["skipped"] == "restructured"


HEALTH = '''
def test_health_endpoint():
    assert get("/health") == 200

def test_report_written():
    assert open("/app/report.json").read()
'''


def test_changed_instruction_records_a_dropped_test_it_still_names(tmp_path):
    parent = _pkg(tmp_path / "p", "Serve /health and write the report.\n", HEALTH)
    rewrite = _pkg(
        tmp_path / "r",
        "Serve the health endpoint, then write /app/report.json.\n",
        "def test_other():\n    assert x\n",
    )
    v = gate.check(rewrite, parent=parent)
    assert v["ok"] is True  # never rejected
    assert v["changed_instruction_flag"] == ["parent"]
    tests = {h["test"]: h["mentioned"] for h in v["parent"]["mentioned_removed"]}
    assert tests["tests/test_outputs.py::test_health_endpoint"] == ["health_endpoint"]
    assert tests["tests/test_outputs.py::test_report_written"] == ["/app/report.json"]


def test_changed_instruction_dropping_what_it_no_longer_asks_is_quiet(tmp_path):
    parent = _pkg(tmp_path / "p", "Serve /health and write the report.\n", HEALTH)
    rewrite = _pkg(tmp_path / "r", "Only print OK.\n", "def test_ok():\n    assert x\n")
    v = gate.check(rewrite, parent=parent)
    assert v["ok"] is True and "changed_instruction_flag" not in v
