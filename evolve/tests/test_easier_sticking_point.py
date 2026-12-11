# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""EVOLVE_EASIER_STICKING_POINT (opus_short loop; default off): only an easier signal (0 solved) on a
revision made by an accepted easier rewrite gets the sticking-point paragraph; every other prompt is unchanged."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import evolve_ondella as eo  # noqa: E402
import feedback_loop  # noqa: E402,F401  (the signal field is carried by feedback_loop.process_one)
import rewriter_v2new as v2  # noqa: E402

FLAGS = ("EVOLVE_EASIER_STICKING_POINT", "EVOLVE_EASIER_WEAK_GUARD", "EVOLVE_EASIER_AIM_CALIBRATED",
         "EVOLVE_HIER_MEMORY", "EVOLVE_NO_HISTORY")


def _clean(monkeypatch):
    monkeypatch.setenv("EVOLVE_REWRITER", "opus_short")
    for f in FLAGS:
        monkeypatch.delenv(f, raising=False)


def _traces(tmp_path):
    traces = tmp_path / "traces"
    traces.mkdir()
    for i in range(12):
        (traces / f"attempt-{i:02d}.jsonl").write_text(
            json.dumps({"reward": 0.0, "finish_reason": "submitted"}) + "\n"
            + json.dumps({"turn": 1, "keystrokes": "ls", "output": ""}) + "\n")
    return SimpleNamespace(traces=traces)


class _Task:
    def __init__(self, root: Path, metas):
        self.dirs = []
        for i, m in enumerate(metas):
            d = root / f"rw{i}"
            d.mkdir(parents=True)
            (d / "rewrite.json").write_text(json.dumps(m))
            self.dirs.append(SimpleNamespace(meta=d / "rewrite.json"))

    def rewrite_dirs(self):
        return self.dirs


def test_prompt_changes_only_in_the_flagged_case(tmp_path, monkeypatch):
    _clean(monkeypatch)
    rw = _traces(tmp_path)
    base = v2._job_prompt(rw, {"_parent_easier_missed": True}, "easier", 0, 12, 600, {})
    monkeypatch.setenv("EVOLVE_EASIER_STICKING_POINT", "1")
    plain = v2._job_prompt(rw, {}, "easier", 0, 12, 600, {})
    on = v2._job_prompt(rw, {"_parent_easier_missed": True}, "easier", 0, 12, 600, {})
    assert plain == base  # flag on, but not the case: unchanged
    assert on.replace(v2._STICKING_POINT.format(attempts=12), "") == base
    assert "MISSED THE STICKING POINT" in on and "BLOCKED: CORE" in on
    monkeypatch.setenv("EVOLVE_EASIER_WEAK_GUARD", "1")  # stacks with the guard (MRG config)
    both = v2._job_prompt(rw, {"_parent_easier_missed": True}, "easier", 0, 12, 600, {})
    assert v2._WEAK_GUARD in both and "MISSED THE STICKING POINT" in both


def test_the_case_is_an_accepted_easier_parent_and_zero_solved(tmp_path, monkeypatch):
    _clean(monkeypatch)
    easier_parent = _Task(tmp_path / "a", [{"status": "accepted", "result_rev": 2, "job": "easier"}])
    harder_parent = _Task(tmp_path / "b", [{"status": "accepted", "result_rev": 2, "job": "harder"}])
    rejected = _Task(tmp_path / "c", [{"status": "rejected", "result_rev": 2, "job": "easier"}])
    assert eo.parent_easier_missed(easier_parent, job="easier", rev=2, solved=0)
    assert not eo.parent_easier_missed(easier_parent, job="harder", rev=2, solved=12)
    assert not eo.parent_easier_missed(easier_parent, job="easier", rev=2, solved=3)
    assert not eo.parent_easier_missed(easier_parent, job="easier", rev=0, solved=0)
    assert not eo.parent_easier_missed(harder_parent, job="easier", rev=2, solved=0)
    assert not eo.parent_easier_missed(rejected, job="easier", rev=2, solved=0)
    monkeypatch.setenv("EVOLVE_NO_HISTORY", "1")
    assert not eo.parent_easier_missed(easier_parent, job="easier", rev=2, solved=0)


def test_signal_field_reaches_the_task():
    src = Path(feedback_loop.__file__).read_text()
    assert 'if signal.get("parent_easier_missed"):\n            task["_parent_easier_missed"] = True' in src
