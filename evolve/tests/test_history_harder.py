# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""EVOLVE_HISTORY_HARDER (with EVOLVE_NO_HISTORY; default off): a "harder" rewrite gets the full
history, as with EVOLVE_NO_HISTORY off; "easier" keeps the no-history behaviour. Without
EVOLVE_NO_HISTORY it is a no-op with one warning; with EVOLVE_HISTORY_OUTCOME_ONLY it is refused."""

from __future__ import annotations

import inspect
import logging
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import evolve_ondella as eo  # noqa: E402
import rewriter_v2new as v2  # noqa: E402
import test_history_outcome_only as oo  # noqa: E402

FLAGS = (*oo.FLAGS, "EVOLVE_HISTORY_HARDER", "EVOLVE_HARDER_RETRACT_SCAFFOLD")


def _clean(monkeypatch, **env):
    for f in FLAGS:
        monkeypatch.delenv(f, raising=False)
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    monkeypatch.setattr(eo, "_outcome_only_warned", False)
    monkeypatch.setattr(eo, "_history_harder_warned", False)


def _stage(tmp_path, name, job):
    root, task, now, d = oo._lineage(tmp_path / name)
    eo._stage_earlier_rewrites(root, task, now, d, job=job)
    return now


def _prompt(monkeypatch, now, job):
    monkeypatch.setattr(v2.ts, "size_of", lambda *a, **k: {"solution_lines": 10, "verifier_asserts": 5})
    return v2._job_prompt(now, {"solve_sh": "", "test_state_py": ""}, job, 12, 12, 600,
                          {"test_state_py": "tests/test_outputs.py", "solve_sh": "solution/solve.sh"})


def _reference(tmp_path, monkeypatch, job, **env):
    """Staged tree and prompt for ``job`` under ``env`` alone."""
    _clean(monkeypatch, **env)
    now = _stage(tmp_path, f"ref-{job}-{'-'.join(env) or 'off'}", job)
    return oo._tree(now.traces), _prompt(monkeypatch, now, job)


class _Task:
    def __init__(self, root: Path):
        self.root = root

    def rewrite_dirs(self):
        return ["a", "b"]

    def rev(self, n: int) -> Path:
        return self.root / f"r{n}"


def _feedback(task, job):
    sig = {"run": "r", "group": 1, "rev": 1, "solved": 4, "total": 4}
    eo._attach_student_feedback(sig, task, job=job, rev=1)
    return sig.get("student_feedback") or {}


def test_off_is_unchanged(tmp_path, monkeypatch):
    for job in ("harder", "easier"):
        tree, prompt = _reference(tmp_path, monkeypatch, job)
        _clean(monkeypatch, EVOLVE_HISTORY_HARDER="0")
        now = _stage(tmp_path, f"zero-{job}", job)
        assert oo._tree(now.traces) == tree and _prompt(monkeypatch, now, job) == prompt
        nh_tree, nh_prompt = _reference(tmp_path, monkeypatch, job, EVOLVE_NO_HISTORY="1")
        _clean(monkeypatch, EVOLVE_NO_HISTORY="1", EVOLVE_HISTORY_HARDER="0")
        now = _stage(tmp_path, f"zero-nh-{job}", job)
        assert oo._tree(now.traces) == nh_tree and _prompt(monkeypatch, now, job) == nh_prompt
        assert not eo.history_harder() and eo.no_history(job)


def test_both_on_harder_gets_the_full_history(tmp_path, monkeypatch):
    tree, prompt = _reference(tmp_path, monkeypatch, "harder")
    assert "history/summary.md" in tree and "record.md" in tree
    _clean(monkeypatch, EVOLVE_NO_HISTORY="1", EVOLVE_HISTORY_HARDER="1")
    now = _stage(tmp_path, "both", "harder")
    assert oo._tree(now.traces) == tree
    got = _prompt(monkeypatch, now, "harder")
    assert got == prompt and v2._HISTORY in got
    assert v2._fallback("harder") == v2._FALLBACK["harder"]  # keeps "(traces/history)"
    assert not eo.no_history("harder") and eo.no_history() and eo.no_history("easier")
    monkeypatch.setenv("EVOLVE_REWRITE_CONTEXT", "1")
    assert eo._stage_context_enabled("harder")
    task = _Task(tmp_path)
    assert eo._previous_rewrites(task, False, "harder") == ["a", "b"]
    (tmp_path / "r0").mkdir()
    (tmp_path / "r0" / "instruction.md").write_text("old instruction")
    assert _feedback(task, "harder")["previous_revision"] == {"rev": 0, "instruction": "old instruction"}


def test_both_on_easier_stays_without_history(tmp_path, monkeypatch):
    nh_tree, nh_prompt = _reference(tmp_path, monkeypatch, "easier", EVOLVE_NO_HISTORY="1")
    assert nh_tree == {}
    _clean(monkeypatch, EVOLVE_NO_HISTORY="1", EVOLVE_HISTORY_HARDER="1")
    now = _stage(tmp_path, "both", "easier")
    assert oo._tree(now.traces) == {}
    got = _prompt(monkeypatch, now, "easier")
    assert got == nh_prompt and "traces/history" not in got
    assert v2._fallback("easier") == v2._FALLBACK["easier"]
    monkeypatch.setenv("EVOLVE_REWRITE_CONTEXT", "1")
    assert not eo._stage_context_enabled("easier") and not eo._stage_context_enabled()
    assert eo._previous_rewrites(_Task(tmp_path), False, "easier") == []
    assert eo._previous_rewrites(_Task(tmp_path), False) == []  # no job: the plain switch


def test_without_no_history_is_a_noop_with_one_warning(tmp_path, monkeypatch, caplog):
    refs = {job: _reference(tmp_path, monkeypatch, job) for job in ("harder", "easier")}
    _clean(monkeypatch, EVOLVE_HISTORY_HARDER="1")
    with caplog.at_level(logging.WARNING, logger="evolve"):
        for job in ("harder", "easier"):
            now = _stage(tmp_path, f"alone-{job}", job)
            assert (oo._tree(now.traces), _prompt(monkeypatch, now, job)) == refs[job]
        assert not eo.history_harder()
    warnings = [r for r in caplog.records if "EVOLVE_HISTORY_HARDER" in r.getMessage()]
    assert len(warnings) == 1


def test_with_outcome_only_is_refused(tmp_path, monkeypatch):
    for env in ({}, {"EVOLVE_NO_HISTORY": "1"}):
        _clean(monkeypatch, EVOLVE_HISTORY_HARDER="1", EVOLVE_HISTORY_OUTCOME_ONLY="1", **env)
        with pytest.raises(ValueError, match="cannot be combined"):
            eo.check_history_flags()
        with pytest.raises(ValueError, match="cannot be combined"):
            eo.history_harder()
    # At startup: main() checks before it touches the root, the lock or the log.
    monkeypatch.setattr(sys, "argv", ["evolve_ondella", "--once"])
    with pytest.raises(ValueError, match="EVOLVE_HISTORY_OUTCOME_ONLY"):
        eo.main()


def test_every_history_writer_is_gated_on_the_job():
    # Each writer of earlier-rewrite information in the staging step sits behind a job-aware gate.
    src = inspect.getsource(eo._stage_earlier_rewrites)
    lines = src.splitlines()
    for writer in ("_write_history(", "_write_record(", "_write_horizon(", "_stage_rewrite_context("):
        i = next(n for n, line in enumerate(lines) if writer in line and "def " not in line)
        gate = lines[i] + lines[i - 1]
        assert "no_history(job)" in gate or "_stage_context_enabled(job)" in gate, writer
    # Outside the staging step only the whole-run outcome-only switch reads no_history() without a job.
    whole = Path(eo.__file__).read_text()
    bare = [line for line in whole.splitlines() if "no_history()" in line and '"""' not in line
            and not line.lstrip().startswith(("EVOLVE_", "history,", "earlier"))]
    assert len(bare) == 1 and "outcome-only is whole-run" in bare[0], bare
    assert "ec.no_history_for(job)" in inspect.getsource(v2._fallback)
