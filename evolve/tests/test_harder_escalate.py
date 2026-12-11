# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""EVOLVE_HARDER_ESCALATE (W1; default off): a harder rewrite of a revision that an accepted harder
rewrite produced gets traces/escalate/ and the ESCALATE block; every other rewrite is unchanged."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import evolve_ondella as eo  # noqa: E402
import rewriter_v2new as v2  # noqa: E402

FMAP = {"test_state_py": "tests/test_outputs.py", "solve_sh": "solution/solve.sh"}
TASK = {"solve_sh": "", "test_state_py": ""}
HEAD = "ESCALATE."


def _traces(tmp_path: Path, reward: float) -> SimpleNamespace:
    traces = tmp_path / "traces"
    traces.mkdir(parents=True)
    for i in range(12):
        (traces / f"attempt-{i:02d}.jsonl").write_text(
            json.dumps({"reward": reward, "finish_reason": "submitted"}) + "\n"
            + json.dumps({"turn": 1, "keystrokes": "ls", "output": ""}) + "\n")
    return SimpleNamespace(traces=traces)


def _task(tmp_path: Path, rewrites: list[dict]) -> SimpleNamespace:
    """A task dir with r0..r3 on disk and one rewrite dir per meta."""
    base = tmp_path / "task"
    for r in range(4):
        (base / f"r{r}" / "environment").mkdir(parents=True)
        (base / f"r{r}" / "environment" / "f.txt").write_text(f"rev {r}\n")
    dirs = []
    for i, meta in enumerate(rewrites):
        d = base / "rewrites" / f"rw{i}"
        d.mkdir(parents=True)
        (d / "rewrite.json").write_text(json.dumps(meta))
        dirs.append(SimpleNamespace(meta=d / "rewrite.json"))
    return SimpleNamespace(path=base, rewrite_dirs=lambda: dirs, rev=lambda r: base / f"r{r}")


HARDER_1_2 = {"status": "accepted", "job": "harder", "input_rev": 1, "result_rev": 2,
              "summary": {"change": "rounded totals to cents", "expected": "about 6 of 12"}}
EASIER_2_3 = {"status": "accepted", "job": "easier", "input_rev": 2, "result_rev": 3}


def test_case_only_for_a_harder_parent(tmp_path, monkeypatch):
    task = _task(tmp_path, [HARDER_1_2, EASIER_2_3, {**HARDER_1_2, "status": "rejected", "result_rev": 1}])
    monkeypatch.delenv("EVOLVE_HARDER_ESCALATE", raising=False)
    assert eo.harder_escalate_case(task, job="harder", rev=2) is None
    monkeypatch.setenv("EVOLVE_HARDER_ESCALATE", "1")
    case = eo.harder_escalate_case(task, job="harder", rev=2)
    assert case and case["from"] == 1 and case["rev"] == 2
    assert eo.harder_escalate_case(task, job="easier", rev=2) is None
    assert eo.harder_escalate_case(task, job="harder", rev=3) is None  # produced by an easier rewrite
    assert eo.harder_escalate_case(task, job="harder", rev=1) is None  # only a rejected rewrite made it
    assert eo.harder_escalate_case(task, job="harder", rev=0) is None


def test_stage_writes_diff_and_intent(tmp_path, monkeypatch):
    monkeypatch.setenv("EVOLVE_HARDER_ESCALATE", "1")
    task = _task(tmp_path, [HARDER_1_2])
    case = eo.harder_escalate_case(task, job="harder", rev=2)
    dest = eo.stage_escalate(task, tmp_path / "traces", case)
    assert sorted(p.name for p in dest.iterdir()) == ["index.md", "intent.md", "r2.diff"]
    assert "rev 2" in (dest / "r2.diff").read_text()
    assert "rounded totals to cents" in (dest / "intent.md").read_text()


@pytest.mark.parametrize("rewriter", ["opus_short", "v2new"])
def test_prompt_block_only_with_flag_and_case(tmp_path, monkeypatch, rewriter):
    monkeypatch.setenv("EVOLVE_REWRITER", rewriter)
    monkeypatch.delenv("EVOLVE_HARDER_ESCALATE", raising=False)
    rw = _traces(tmp_path / "h", 1.0)
    case = {"_harder_escalate": {"from": 1, "rev": 2, "path": "traces/escalate"}}
    off = v2._job_prompt(rw, {**TASK, **case}, "harder", 12, 12, 600, FMAP)
    assert HEAD not in off
    monkeypatch.setenv("EVOLVE_HARDER_ESCALATE", "1")
    no_case = v2._job_prompt(rw, dict(TASK), "harder", 12, 12, 600, FMAP)
    assert no_case == off
    on = v2._job_prompt(rw, {**TASK, **case}, "harder", 12, 12, 600, FMAP)
    assert on.count(HEAD) == 1 and "r1 -> r2" in on and "12 of 12" in on
    assert "plausible-looking wrong values" in on
    easier = v2._job_prompt(_traces(tmp_path / "e", 0.0), {**TASK, **case}, "easier", 0, 12, 600, FMAP)
    assert HEAD not in easier


def test_flag_is_logged():
    assert "EVOLVE_HARDER_ESCALATE" in eo.REWRITER_FLAGS
