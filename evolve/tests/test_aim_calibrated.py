# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""EVOLVE_EASIER_AIM_CALIBRATED / EVOLVE_HARDER_AIM_CALIBRATED / EVOLVE_HARDER_REPLAY_N (opus_short loop;
default off): with every switch off the job prompt is unchanged."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import rewriter_v2new as v2  # noqa: E402

FLAGS = ("EVOLVE_EASIER_AIM_CALIBRATED", "EVOLVE_HARDER_AIM_CALIBRATED", "EVOLVE_HARDER_REPLAY_N", "EVOLVE_REQUIRE_REPLAY",
         "EVOLVE_EASIER_WEAK_GUARD", "EVOLVE_HARDER_TWO_DECISIONS")


def _traces(tmp_path, reward):
    traces = tmp_path / "traces"
    traces.mkdir()
    for i in range(12):
        (traces / f"attempt-{i:02d}.jsonl").write_text(
            json.dumps({"reward": reward, "finish_reason": "submitted"}) + "\n"
            + json.dumps({"turn": 1, "keystrokes": "ls", "output": ""}) + "\n"
        )
    return SimpleNamespace(traces=traces)


def _harder(monkeypatch, rw):
    monkeypatch.setattr(v2.ts, "size_of", lambda *a, **k: {"solution_lines": 10, "verifier_asserts": 5})
    return v2._job_prompt(rw, {"solve_sh": "", "test_state_py": ""}, "harder", 12, 12, 600,
                          {"test_state_py": "tests/test_outputs.py", "solve_sh": "solution/solve.sh"})


def _clean(monkeypatch):
    monkeypatch.setenv("EVOLVE_REWRITER", "opus_short")
    for f in FLAGS:
        monkeypatch.delenv(f, raising=False)


def test_easier_aim_moves_up_only_with_the_switch(tmp_path, monkeypatch):
    _clean(monkeypatch)
    rw = _traces(tmp_path, 0.0)
    off = v2._job_prompt(rw, {}, "easier", 0, 12, 600, {})
    monkeypatch.setenv("EVOLVE_HARDER_AIM_CALIBRATED", "1")
    monkeypatch.setenv("EVOLVE_HARDER_REPLAY_N", "6")
    assert v2._job_prompt(rw, {}, "easier", 0, 12, 600, {}) == off  # harder switches leave easier alone
    monkeypatch.setenv("EVOLVE_EASIER_AIM_CALIBRATED", "1")
    on = v2._job_prompt(rw, {}, "easier", 0, 12, 600, {})
    assert v2._EASIER_AIM_SHORT in off and v2._EASIER_AIM_SHORT not in on
    assert on == off.replace(v2._EASIER_AIM_SHORT, v2._EASIER_AIM_CAL)


def test_harder_aim_and_replay_count(tmp_path, monkeypatch):
    _clean(monkeypatch)
    rw = _traces(tmp_path, 1.0)
    off = _harder(monkeypatch, rw)
    monkeypatch.setenv("EVOLVE_EASIER_AIM_CALIBRATED", "1")
    assert _harder(monkeypatch, rw) == off
    monkeypatch.setenv("EVOLVE_HARDER_AIM_CALIBRATED", "1")
    aim = _harder(monkeypatch, rw)
    assert aim == off.replace(v2._HARDER_AIM_SHORT, v2._HARDER_AIM_CAL)
    monkeypatch.setenv("EVOLVE_HARDER_REPLAY_N", "6")
    six = _harder(monkeypatch, rw)
    assert "replay the commands of 6 passing attempts" in six and "replay the commands of 6" not in aim
    monkeypatch.setenv("EVOLVE_REQUIRE_REPLAY", "1")
    gated = _harder(monkeypatch, rw)
    assert "(not three)" not in gated and "replay the commands of 6 passing attempt(s)" in gated


def test_replay_n_never_exceeds_the_passing_attempts(tmp_path, monkeypatch):
    _clean(monkeypatch)
    rw = _traces(tmp_path, 1.0)
    for p in sorted(rw.traces.glob("attempt-*.jsonl"))[4:]:
        p.write_text(json.dumps({"reward": 0.0}) + "\n")
    monkeypatch.setenv("EVOLVE_HARDER_REPLAY_N", "6")
    assert "replay the commands of 4 passing attempts" in _harder(monkeypatch, rw)


def test_weak_guard_reaches_easier_only(tmp_path, monkeypatch):
    _clean(monkeypatch)
    rw = _traces(tmp_path, 0.0)
    off = v2._job_prompt(rw, {}, "easier", 0, 12, 600, {})
    monkeypatch.setenv("EVOLVE_EASIER_WEAK_GUARD", "1")
    on = v2._job_prompt(rw, {}, "easier", 0, 12, 600, {})
    assert "KEEP THE DECISIVE STEP" not in off and "run/weak-check.md" in on
    assert on.replace(v2._WEAK_GUARD, "") == off
    monkeypatch.setenv("EVOLVE_EASIER_AIM_CALIBRATED", "1")  # stacks with the calibrated aim
    both = v2._job_prompt(rw, {}, "easier", 0, 12, 600, {})
    assert v2._EASIER_AIM_CAL in both and v2._WEAK_GUARD in both


def test_two_decisions_reaches_harder_only(tmp_path, monkeypatch):
    _clean(monkeypatch)
    rw = _traces(tmp_path, 1.0)
    off = _harder(monkeypatch, rw)
    monkeypatch.setenv("EVOLVE_HARDER_TWO_DECISIONS", "1")
    on = _harder(monkeypatch, rw)
    assert on.replace(v2._TWO_DECISIONS, "") == off and "Never more than two" in on
    e = _traces(tmp_path / "e", 0.0) if (tmp_path / "e").mkdir() is None else None
    assert "ONE OR TWO DECISIONS" not in v2._job_prompt(e, {}, "easier", 0, 12, 600, {})


def test_dose_aim_is_a_second_value_of_the_same_switch(tmp_path, monkeypatch):
    _clean(monkeypatch)
    rw = _traces(tmp_path, 0.0)
    off = v2._job_prompt(rw, {}, "easier", 0, 12, 600, {})
    monkeypatch.setenv("EVOLVE_EASIER_AIM_CALIBRATED", "2")
    dose = v2._job_prompt(rw, {}, "easier", 0, 12, 600, {})
    assert dose == off.replace(v2._EASIER_AIM_SHORT, v2._EASIER_AIM_CAL2) and "6 to 10 of 12" in dose
    monkeypatch.setenv("EVOLVE_EASIER_AIM_CALIBRATED", "1")
    assert "6 to 10 of 12" not in v2._job_prompt(rw, {}, "easier", 0, 12, 600, {})
