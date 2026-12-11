# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""EVOLVE_EASIER_PROXY_STUDENT (opus_short loop; default off): the proxy student's package
hides everything a student would not see, and the gate message formats."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import rewriter_v2new as v2  # noqa: E402


def test_off_by_default(monkeypatch):
    monkeypatch.delenv("EVOLVE_EASIER_PROXY_STUDENT", raising=False)
    assert not v2._proxy_student()
    monkeypatch.setenv("EVOLVE_EASIER_PROXY_STUDENT", "1")
    assert v2._proxy_student()


def test_the_proxy_package_hides_solution_tests_traces_and_notes(tmp_path):
    pkg, ppkg = tmp_path / "pkg", tmp_path / "proxy"
    for rel in ("instruction.md", "task.toml", "environment/Dockerfile", "environment/data/x.csv",
                "solution/solve.sh", "tests/test_outputs.py", "traces/attempt-00.jsonl", "AGENTS.md",
                "run/diagnosis.md", "run/change.json", "run/resources.json", "sandbox"):
        (pkg / rel).parent.mkdir(parents=True, exist_ok=True)
        (pkg / rel).write_text(rel)
    v2._proxy_layout(pkg, ppkg)
    have = {str(p.relative_to(ppkg)) for p in ppkg.rglob("*") if p.is_file()}
    assert {"instruction.md", "task.toml", "environment/Dockerfile", "environment/data/x.csv",
            "run/resources.json", "sandbox", "tests/test.sh"} == have
    assert (ppkg / "sandbox").read_text() == v2.ec.SANDBOX.read_text()
    stub = (ppkg / "tests/test.sh").read_text()
    assert "exit 1" in stub and "echo 0 >" in stub  # a stub grader that always fails, never the author's
    assert "reward.txt" in stub  # the sandbox refuses a verifier that names no reward file
    v2._proxy_grader(pkg, ppkg)
    assert (ppkg / "tests/test_outputs.py").read_text() == "tests/test_outputs.py"
    assert not (ppkg / "tests/test.sh").exists()


def test_protected_paths_reach_the_proxy_at_boot(tmp_path):
    pkg, ppkg = tmp_path / "pkg", tmp_path / "proxy"
    (pkg / "tests").mkdir(parents=True)
    (pkg / "tests/protected_paths.json").write_text('["/app/x"]')
    (pkg / "tests/test.sh").write_text("real grader")
    v2._proxy_layout(pkg, ppkg)
    assert (ppkg / "tests/protected_paths.json").read_text() == '["/app/x"]'
    assert (ppkg / "tests/test.sh").read_text() != "real grader"


def test_grade_parsing_and_gate_message():
    assert v2._grade_reward("booting\ngrade: reward=0.0\n") == 0.0
    assert v2._grade_reward("grade: reward=1.0") == 1.0
    assert v2._grade_reward("sandbox error: boom") is None
    msg = v2._PROXY_FAILED.format(minutes=20, reward=0.0, note="STUCK: the parser")
    assert "reward=0.0" in msg and "STUCK: the parser" in msg and "./sandbox check" in msg
    assert "{" not in v2._PROXY_ROLE.format(calls=60, minutes=20)


def test_a_probe_that_crashes_never_raises(tmp_path, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("no deadline")
    monkeypatch.setattr(v2.ec, "_session_timeout", boom)
    out = v2._proxy_attempt(SimpleNamespace(package=tmp_path), deadline=None)
    assert "error" in out and "reward" not in out
