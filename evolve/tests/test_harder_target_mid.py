# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""EVOLVE_HARDER_TARGET_MID (MRHT; default off): a harder prompt gains one sentence after its
aim; easier prompts and the flag-off harder prompt are unchanged."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import rewriter_v2new as v2  # noqa: E402

FMAP = {"test_state_py": "tests/test_outputs.py", "solve_sh": "solution/solve.sh"}
TASK = {"solve_sh": "", "test_state_py": ""}
FLAGS = ("EVOLVE_HARDER_TARGET_MID", "EVOLVE_HARDER_AIM_CALIBRATED", "EVOLVE_EASIER_AIM_CALIBRATED",
         "EVOLVE_EASIER_WEAK_GUARD", "EVOLVE_HIER_MEMORY", "EVOLVE_NO_HISTORY")


def _traces(tmp_path: Path, reward: float) -> SimpleNamespace:
    traces = tmp_path / "traces"
    traces.mkdir(parents=True)
    for i in range(12):
        (traces / f"attempt-{i:02d}.jsonl").write_text(
            json.dumps({"reward": reward, "finish_reason": "submitted"}) + "\n"
            + json.dumps({"turn": 1, "keystrokes": "ls", "output": ""}) + "\n")
    return SimpleNamespace(traces=traces)


def _prompt(rw, job: str) -> str:
    solved = 12 if job == "harder" else 0
    return v2._job_prompt(rw, dict(TASK), job, solved, 12, 600, FMAP)


@pytest.mark.parametrize("rewriter", ["opus_short", "v2new"])
def test_flag_adds_one_sentence_to_the_harder_prompt_only(tmp_path, monkeypatch, rewriter):
    monkeypatch.setenv("EVOLVE_REWRITER", rewriter)
    for f in FLAGS:
        monkeypatch.delenv(f, raising=False)
    harder_rw = _traces(tmp_path / "h", 1.0)
    easier_rw = _traces(tmp_path / "e", 0.0)
    harder_off, easier_off = _prompt(harder_rw, "harder"), _prompt(easier_rw, "easier")
    monkeypatch.setenv("EVOLVE_HARDER_TARGET_MID", "1")
    harder_on, easier_on = _prompt(harder_rw, "harder"), _prompt(easier_rw, "easier")
    assert easier_on == easier_off
    assert harder_on != harder_off
    assert harder_on.count(v2._HARDER_TARGET_MID) == 1
    assert harder_on.replace(" " + v2._HARDER_TARGET_MID, "") == harder_off


def test_flag_is_off_unless_set_to_1(monkeypatch):
    monkeypatch.delenv("EVOLVE_HARDER_TARGET_MID", raising=False)
    assert not v2._harder_target_mid()
    monkeypatch.setenv("EVOLVE_HARDER_TARGET_MID", "0")
    assert not v2._harder_target_mid()
    monkeypatch.setenv("EVOLVE_HARDER_TARGET_MID", "1")
    assert v2._harder_target_mid()
