# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""EVOLVE_NO_HISTORY (EvolveBench no-horizon control, default off): with the flag on the author is
shown no earlier rewrite of the task; off, staging and prompts are unchanged."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import evolve_ondella as eo  # noqa: E402
import rewriter_v2new as v2  # noqa: E402


def test_the_flag_is_off_by_default(monkeypatch):
    monkeypatch.delenv("EVOLVE_NO_HISTORY", raising=False)
    assert not eo.no_history()
    monkeypatch.setenv("EVOLVE_NO_HISTORY", "1")
    assert eo.no_history()


def test_fallback_is_unchanged_when_off(monkeypatch):
    monkeypatch.delenv("EVOLVE_NO_HISTORY", raising=False)
    for job in ("easier", "harder"):
        assert v2._fallback(job) == v2._FALLBACK[job]


def test_fallback_drops_the_history_pointer_when_on(monkeypatch):
    monkeypatch.setenv("EVOLVE_NO_HISTORY", "1")
    assert "traces/history" not in v2._fallback("harder")
    assert "withdraw help an earlier simplification added; or" in v2._fallback("harder")
    assert v2._fallback("easier") == v2._FALLBACK["easier"]


def test_staging_skips_history_record_and_horizon_when_on():
    # The rewrite path gates every history writer on no_history(job) (EVOLVE_HISTORY_HARDER passes the
    # job through); keep the gates in place.
    src = Path(eo.__file__).read_text()
    assert "n_history = 0 if no_history(job) else _write_history(" in src
    assert "if not no_history(job):\n        _write_record(root, task, rewrite)" in src
    assert 'if hier_memory() and job in ("harder", "easier") and not no_history(job):' in src


class _Task:
    def __init__(self, root: Path, dirs=("a", "b")):
        self.root, self.dirs = root, list(dirs)

    def rewrite_dirs(self):
        return self.dirs

    def rev(self, n: int) -> Path:
        return self.root / f"r{n}"


def test_context_staging_follows_no_history(monkeypatch):
    monkeypatch.setenv("EVOLVE_REWRITE_CONTEXT", "1")
    monkeypatch.delenv("EVOLVE_NO_HISTORY", raising=False)
    assert eo._stage_context_enabled()
    monkeypatch.setenv("EVOLVE_NO_HISTORY", "1")
    assert not eo._stage_context_enabled()
    monkeypatch.delenv("EVOLVE_REWRITE_CONTEXT", raising=False)
    monkeypatch.delenv("EVOLVE_NO_HISTORY", raising=False)
    assert not eo._stage_context_enabled()


def test_previous_simplify_scan_follows_no_history(monkeypatch, tmp_path):
    task = _Task(tmp_path)
    monkeypatch.delenv("EVOLVE_NO_HISTORY", raising=False)
    assert eo._previous_rewrites(task, False) == ["a", "b"]
    assert eo._previous_rewrites(task, True) == []
    monkeypatch.setenv("EVOLVE_NO_HISTORY", "1")
    assert eo._previous_rewrites(task, False) == []


def _harder_signal():
    return {"run": "r", "group": 1, "rev": 1, "solved": 4, "total": 4}


def test_student_feedback_previous_revision_follows_no_history(monkeypatch, tmp_path):
    (tmp_path / "r0").mkdir()
    (tmp_path / "r0" / "instruction.md").write_text("old instruction")
    task = _Task(tmp_path)
    monkeypatch.delenv("EVOLVE_NO_HISTORY", raising=False)
    sig = _harder_signal()
    eo._attach_student_feedback(sig, task, job="harder", rev=1)
    assert sig["student_feedback"]["previous_revision"] == {"rev": 0, "instruction": "old instruction"}
    monkeypatch.setenv("EVOLVE_NO_HISTORY", "1")
    sig = _harder_signal()
    eo._attach_student_feedback(sig, task, job="harder", rev=1)
    assert "previous_revision" not in sig["student_feedback"]
    assert sig["student_feedback"]["measurement"]["solved"] == 4
