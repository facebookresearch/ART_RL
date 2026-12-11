# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""EVOLVE_EASIER_TIME_PATH (default off): an easier signal the time-budget check
would drop is rewritten instead and its easier prompt gains the time-path paragraph; every other
signal and prompt is unchanged."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import evolve_ondella as od  # noqa: E402
import rewriter_v2new as v2  # noqa: E402
import test_evolve_lineage as tl  # noqa: E402
import test_evolve_time_budget as tb  # noqa: E402

FMAP = {"test_state_py": "tests/test_outputs.py", "solve_sh": "solution/solve.sh"}


def test_flag_off_still_drops_the_timed_out_easier_signal(tmp_path, monkeypatch):
    monkeypatch.delenv("EVOLVE_EASIER_TIME_PATH", raising=False)
    root = tl._root(tmp_path, monkeypatch)
    seen = tl._stub(monkeypatch, status="kept")
    sid = tl._signal(root, direction="easier", n=12, records=tb._records(10))
    result = od.run_round(root, workers=1)
    assert result["dropped"] == 1 and not seen
    assert tb._by_signal(root)[sid]["reason"] == "time_budget"


def test_flag_on_rewrites_the_timed_out_easier_signal_with_its_profile(tmp_path, monkeypatch):
    monkeypatch.setenv("EVOLVE_EASIER_TIME_PATH", "1")
    root = tl._root(tmp_path, monkeypatch)
    seen = tl._stub(monkeypatch, status="kept")
    sid = tl._signal(root, direction="easier", n=12, records=tb._records(10))
    result = od.run_round(root, workers=1)
    assert result["handled"] == 1 and result["dropped"] == 0
    assert [h["job"] for h in seen] == ["easier"]
    assert "10/12 attempts hit the time budget" in seen[0]["signal"]["time_path"]
    assert tb._by_signal(root)[sid]["outcome"] == "handled"
    assert not (root.evolution.path / "time_budget.jsonl").exists()


def test_flag_on_leaves_other_signals_without_a_time_path(tmp_path, monkeypatch):
    monkeypatch.setenv("EVOLVE_EASIER_TIME_PATH", "1")
    root = tl._root(tmp_path, monkeypatch)
    seen = tl._stub(monkeypatch, status="kept")
    tl._signal(root, direction="easier", n=12, records=tb._records(3))
    od.run_round(root, workers=1)
    assert [h["job"] for h in seen] == ["easier"] and "time_path" not in seen[0]["signal"]


def _traces(tmp_path: Path, reward: float) -> SimpleNamespace:
    traces = tmp_path / "traces"
    traces.mkdir(parents=True)
    for i in range(12):
        (traces / f"attempt-{i:02d}.jsonl").write_text(
            json.dumps({"reward": reward, "finish_reason": "hit_time_budget"}) + "\n"
            + json.dumps({"turn": 1, "keystrokes": "ls", "output": ""}) + "\n")
    return SimpleNamespace(traces=traces)


def test_only_a_flagged_easier_prompt_with_a_time_path_changes(tmp_path, monkeypatch):
    monkeypatch.setenv("EVOLVE_REWRITER", "opus_short")
    for f in ("EVOLVE_EASIER_TIME_PATH", "EVOLVE_EASIER_WEAK_GUARD", "EVOLVE_NO_HISTORY", "EVOLVE_HIER_MEMORY"):
        monkeypatch.delenv(f, raising=False)
    easier, harder = _traces(tmp_path / "e", 0.0), _traces(tmp_path / "h", 1.0)
    plain = {"solve_sh": "", "test_state_py": ""}
    timed = {**plain, "_time_path": "10/12 attempts hit the time budget"}
    off = v2._job_prompt(easier, dict(timed), "easier", 0, 12, 600, FMAP)
    base = v2._job_prompt(easier, dict(plain), "easier", 0, 12, 600, FMAP)
    harder_off = v2._job_prompt(harder, dict(timed), "harder", 12, 12, 600, FMAP)
    assert off == base  # flag off: the field alone changes nothing
    monkeypatch.setenv("EVOLVE_EASIER_TIME_PATH", "1")
    on = v2._job_prompt(easier, dict(timed), "easier", 0, 12, 600, FMAP)
    assert v2._job_prompt(easier, dict(plain), "easier", 0, 12, 600, FMAP) == base
    assert v2._job_prompt(harder, dict(timed), "harder", 12, 12, 600, FMAP) == harder_off
    assert on.replace(v2._TIME_PATH.format(detail=timed["_time_path"]), "") == base
    assert "THE STUDENT RUNS OUT OF TIME" in on
