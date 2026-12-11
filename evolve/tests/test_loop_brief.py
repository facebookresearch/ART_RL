# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""EVOLVE_EASIER_LOOP_BRIEF (EvolveBench B2): limit-bound attempts get the fix-run-fail loop
measurements in the easier job prompt; submit-bound tasks and the flag off are unchanged."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import evolve_codex as ec  # noqa: E402


def _attempt(path: Path, reason: str, loops: int = 4) -> None:
    turns = [{"turn": 1, "keystrokes": ["ls /app\n"], "output": "a.py", "think": "x" * 100}]
    for i in range(loops):
        turns.append({"turn": 2 + 2 * i, "keystrokes": ["cat > /app/a.py << 'EOF'\nprint(1)\nEOF\n"], "output": "", "think": "y" * 900})
        turns.append({"turn": 3 + 2 * i, "keystrokes": ["python /app/a.py\n"], "output": "FAIL", "think": "z" * 900})
    path.write_text("\n".join(json.dumps(x) for x in [{"reward": 0.0, "finish_reason": reason}] + turns) + "\n")


def test_limit_bound_attempts_get_the_loop_measurements(tmp_path):
    for i in range(12):
        _attempt(tmp_path / f"attempt-{i:02d}.jsonl", "hit_context_limit" if i < 10 else "submit")
    brief = ec._loop_brief(tmp_path)
    assert "10 of 12 scored attempts ended at a context, turn or time limit" in brief
    assert "median turns per attempt: 9" in brief
    assert "turns that repeat an earlier command: 67%" in brief
    assert "written whole (median over attempts): 4" in brief and "/app/a.py" in brief
    assert "never the expected value" in brief


def test_submit_bound_attempts_get_nothing(tmp_path):
    for i in range(12):
        _attempt(tmp_path / f"attempt-{i:02d}.jsonl", "submit" if i < 7 else "hit_context_limit")
    assert ec._loop_brief(tmp_path) == ""


def test_infra_failed_and_rule_terminated_records_are_not_scored(tmp_path):
    for i in range(4):
        _attempt(tmp_path / f"attempt-{i:02d}.jsonl", "submit")
    for i in range(4, 8):
        (tmp_path / f"attempt-{i:02d}.jsonl").write_text(json.dumps({"infra_failed": True, "finish_reason": "hit_context_limit"}) + "\n")
    for i in range(8, 12):
        _attempt(tmp_path / f"attempt-{i:02d}.jsonl", "format_error")
    assert ec._loop_brief(tmp_path) == ""


def test_the_flag_is_off_by_default(monkeypatch):
    monkeypatch.delenv("EVOLVE_EASIER_LOOP_BRIEF", raising=False)
    assert not ec._easier_loop_brief()


def test_the_opus_short_easier_prompt_carries_the_brief_only_when_on(tmp_path, monkeypatch):
    import rewriter_v2new as v2

    traces = tmp_path / "traces"
    traces.mkdir()
    for i in range(12):
        _attempt(traces / f"attempt-{i:02d}.jsonl", "hit_context_limit")
    rw = SimpleNamespace(traces=traces)
    monkeypatch.setenv("EVOLVE_REWRITER", "opus_short")
    monkeypatch.delenv("EVOLVE_EASIER_LOOP_BRIEF", raising=False)
    off = v2._job_prompt(rw, {}, "easier", 0, 12, 600, {})
    monkeypatch.setenv("EVOLVE_EASIER_LOOP_BRIEF", "1")
    on = v2._job_prompt(rw, {}, "easier", 0, 12, 600, {})
    assert "LOOP BRIEF" not in off and "LOOP BRIEF" in on
    assert on.replace(ec._loop_brief(traces) + "\n", "") == off
