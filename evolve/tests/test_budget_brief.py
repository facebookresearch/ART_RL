# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""EVOLVE_EASIER_BUDGET_BRIEF: a pre-visible trigger. Budget-bound attempts get a
measured brief in the easier job prompt; other tasks and the flag off are unchanged."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import evolve_codex as ec  # noqa: E402


def _attempt(path: Path, reason: str, writes: int = 0) -> None:
    turns = [{"turn": 1, "keystrokes": ["cat /app/big.csv\n"], "output": "x" * 5000}]
    turns += [{"turn": 2 + i, "keystrokes": ["cat > /app/fix.py << 'EOF'\nprint(1)\nEOF\n"], "output": "ok"} for i in range(writes)]
    path.write_text("\n".join(json.dumps(x) for x in [{"reward": 0.0, "finish_reason": reason}] + turns) + "\n")


def test_budget_bound_attempts_get_the_brief(tmp_path):
    for i in range(12):
        _attempt(tmp_path / f"attempt-{i:02d}.jsonl", "hit_context_limit" if i < 9 else "submit", writes=3)
    brief = ec._budget_brief(tmp_path)
    assert "9 of 12 scored attempts ended at a context, turn or time limit" in brief
    assert "cat /app/big.csv" in brief and "written whole 3 or more times" in brief


def test_attempts_that_mostly_submit_get_nothing(tmp_path):
    for i in range(12):
        _attempt(tmp_path / f"attempt-{i:02d}.jsonl", "submit" if i < 7 else "hit_context_limit")
    assert ec._budget_brief(tmp_path) == ""


def test_infra_failed_records_are_not_scored(tmp_path):
    for i in range(4):
        _attempt(tmp_path / f"attempt-{i:02d}.jsonl", "submit")
    for i in range(4, 12):
        (tmp_path / f"attempt-{i:02d}.jsonl").write_text(json.dumps({"infra_failed": True, "finish_reason": "hit_context_limit"}) + "\n")
    assert ec._budget_brief(tmp_path) == ""


def test_the_flag_is_off_by_default(monkeypatch):
    monkeypatch.delenv("EVOLVE_EASIER_BUDGET_BRIEF", raising=False)
    assert not ec._easier_budget_brief()


def test_the_v2new_easier_job_prompt_carries_the_brief(tmp_path, monkeypatch):
    import rewriter_v2new as v2
    from types import SimpleNamespace
    traces = tmp_path / "traces"
    traces.mkdir()
    for i in range(12):
        _attempt(traces / f"attempt-{i:02d}.jsonl", "hit_context_limit", writes=2)
    rw = SimpleNamespace(traces=traces)
    monkeypatch.setenv("EVOLVE_REWRITER", "opus_short")
    monkeypatch.delenv("EVOLVE_EASIER_BUDGET_BRIEF", raising=False)
    off = v2._job_prompt(rw, {}, "easier", 0, 12, 600, {})
    monkeypatch.setenv("EVOLVE_EASIER_BUDGET_BRIEF", "1")
    on = v2._job_prompt(rw, {}, "easier", 0, 12, 600, {})
    assert "BUDGET BRIEF" not in off and "BUDGET BRIEF" in on
    assert on.replace(ec._budget_brief(traces) + "\n", "") == off
def _graded(path: Path, reason: str, passed: int, failed: list[str], reward: float = 0.0) -> None:
    tail = "\n".join(f"FAILED tests/test_outputs.py::{n} - AssertionError" for n in failed)
    tail += f"\n{len(failed)} failed, {passed} passed in 1.0s"
    head = {"reward": reward, "finish_reason": reason, "verifier": {"shadow": {"output_tail": tail}}}
    path.write_text(json.dumps(head) + "\n" + json.dumps({"turn": 1, "keystrokes": "ls", "output": ""}) + "\n")


def test_submitting_attempts_get_the_failing_checks_brief(tmp_path):
    for i in range(12):
        _graded(tmp_path / f"attempt-{i:02d}.jsonl", "submit", 3, ["test_all_forced_mines_found"])
    brief = ec._failing_checks_brief(tmp_path)
    assert "12 of 12 scored attempts submitted an answer and failed" in brief
    assert "12  test_all_forced_mines_found" in brief and "never the expected values" in brief


def test_a_near_miss_triggers_it_even_when_most_attempts_hit_the_limit(tmp_path):
    for i in range(11):
        _graded(tmp_path / f"attempt-{i:02d}.jsonl", "hit_context_limit", 1, ["test_a", "test_b"])
    _graded(tmp_path / "attempt-11.jsonl", "hit_context_limit", 42, ["test_counter_closure", "test_a", "test_b"])
    brief = ec._failing_checks_brief(tmp_path)
    assert "1 passed at least three" in brief and "test_counter_closure" in brief


def test_limit_bound_attempts_without_a_near_miss_get_nothing(tmp_path):
    for i in range(12):
        _graded(tmp_path / f"attempt-{i:02d}.jsonl", "hit_context_limit", 1, ["test_a", "test_b", "test_c"])
    assert ec._failing_checks_brief(tmp_path) == ""
    assert not ec._easier_failing_checks_brief()


def test_the_contract_audit_lists_every_original_check_and_is_off_by_default(tmp_path, monkeypatch):
    import rewriter_v2new as v2
    from types import SimpleNamespace
    seed = tmp_path / "seed"
    (seed / "tests").mkdir(parents=True)
    (seed / "tests" / "test_outputs.py").write_text(
        'def test_counter_closure():\n    """define updates the nearest existing binding."""\n    assert True\n\n'
        "def test_plain():\n    assert True\n"
    )
    audit = v2._contract_audit_job(seed)
    assert "- test_counter_closure: define updates the nearest existing binding." in audit
    assert "- test_plain" in audit and "UNSTATED" in audit and "never the" in audit
    traces = tmp_path / "traces"
    traces.mkdir()
    rw = SimpleNamespace(traces=traces)
    monkeypatch.setenv("EVOLVE_REWRITER", "opus_short")
    monkeypatch.delenv("EVOLVE_EASIER_CONTRACT_AUDIT", raising=False)
    off = v2._job_prompt(rw, {"_seed_dir": str(seed)}, "easier", 0, 12, 600, {})
    monkeypatch.setenv("EVOLVE_EASIER_CONTRACT_AUDIT", "1")
    on = v2._job_prompt(rw, {"_seed_dir": str(seed)}, "easier", 0, 12, 600, {})
    assert "CONTRACT AUDIT" not in off and "CONTRACT AUDIT" in on
    assert on.replace(audit, "") == off


def test_the_pass_path_brief_shows_the_shortest_passing_attempts(tmp_path, monkeypatch):
    import rewriter_v2new as v2
    from types import SimpleNamespace
    for i, n in enumerate([5, 2, 9, 3]):
        turns = [{"turn": j + 1, "keystrokes": [f"cmd{i}_{j}\n"], "output": ""} for j in range(n)]
        (tmp_path / f"attempt-{i:02d}.jsonl").write_text(
            "\n".join(json.dumps(x) for x in [{"reward": 1.0, "finish_reason": "submit"}] + turns) + "\n")
    brief = v2._pass_path_job(tmp_path)
    assert "3 shortest of 4 passing attempts" in brief
    assert "attempt-01.jsonl (2 commands)" in brief and "attempt-02.jsonl" not in brief
    rw = SimpleNamespace(traces=tmp_path)
    monkeypatch.setenv("EVOLVE_REWRITER", "opus_short")
    monkeypatch.delenv("EVOLVE_HARDER_PASS_PATH_BRIEF", raising=False)
    assert "PASSING PATHS" not in v2._job_prompt(rw, {}, "easier", 12, 12, 600, {})


def test_separate_help_triggers_on_whole_file_rewrites_and_visible_miss_is_off_by_default(tmp_path, monkeypatch):
    import rewriter_v2new as v2
    from types import SimpleNamespace
    for i in range(12):
        _attempt(tmp_path / f"attempt-{i:02d}.jsonl", "hit_context_limit", writes=3 if i < 8 else 0)
    job = v2._separate_help_job(tmp_path)
    assert "/app/fix.py x24" in job and "about 40 lines" in job
    quiet = tmp_path / "quiet"
    quiet.mkdir()
    for i in range(12):
        _attempt(quiet / f"attempt-{i:02d}.jsonl", "submit", writes=1)
    assert v2._separate_help_job(quiet) == ""
    rw = SimpleNamespace(traces=tmp_path)
    monkeypatch.setenv("EVOLVE_REWRITER", "opus_short")
    for k in ("EVOLVE_EASIER_SEPARATE_HELP", "EVOLVE_EASIER_VISIBLE_MISS"):
        monkeypatch.delenv(k, raising=False)
    off = v2._job_prompt(rw, {}, "easier", 0, 12, 600, {})
    monkeypatch.setenv("EVOLVE_EASIER_VISIBLE_MISS", "1")
    on = v2._job_prompt(rw, {}, "easier", 0, 12, 600, {})
    assert "VISIBLE MISS" not in off and on.replace(v2._VISIBLE_MISS, "") == off


def test_skill_size_and_reasoning_load_triggers(tmp_path, monkeypatch):
    import rewriter_v2new as v2
    for i in range(12):
        _graded(tmp_path / f"attempt-{i:02d}.jsonl", "submit", 3, ["test_all_forced_mines_found"] if i < 9 else [])
    assert "test_all_forced_mines_found failed in 9 of 12" in v2._skill_size_job(tmp_path)
    spread = tmp_path / "spread"
    spread.mkdir()
    for i in range(12):
        _graded(spread / f"attempt-{i:02d}.jsonl", "submit", 3, [f"test_{i}"])
    assert v2._skill_size_job(spread) == ""
    heavy = tmp_path / "heavy"
    heavy.mkdir()
    for i in range(4):
        (heavy / f"attempt-{i}.jsonl").write_text(json.dumps({"reward": 0}) + "\n" + json.dumps({"turn": 1, "think": "x" * 900, "output": "y" * 100}) + "\n")
    assert "thinking was 90%" in v2._reasoning_load_job(heavy)
    assert v2._reasoning_load_job(spread) == ""
    for k in ("EVOLVE_EASIER_SKILL_SIZE", "EVOLVE_EASIER_REASONING_LOAD"):
        monkeypatch.delenv(k, raising=False)
    assert not v2._skill_size() and not v2._reasoning_load()


def test_failing_checks_all_drops_the_trigger(tmp_path, monkeypatch):
    for i in range(12):
        _graded(tmp_path / f"attempt-{i:02d}.jsonl", "hit_context_limit", 1, ["test_a", "test_b", "test_c"])
    monkeypatch.delenv("EVOLVE_EASIER_FAILING_CHECKS_ALL", raising=False)
    assert ec._failing_checks_brief(tmp_path) == ""
    monkeypatch.setenv("EVOLVE_EASIER_FAILING_CHECKS_ALL", "1")
    assert "12  test_a" in ec._failing_checks_brief(tmp_path)
