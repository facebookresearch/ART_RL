# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""EVOLVE_HISTORY_OUTCOME_ONLY (with EVOLVE_NO_HISTORY; default off): traces/history holds only
outcomes.md -- each earlier version's rewrite direction and measured solve count -- and the prompt
names it in one line; off, or without EVOLVE_NO_HISTORY, staging and prompts are unchanged."""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import evolve_codex as ec  # noqa: E402
import evolve_ondella as eo  # noqa: E402
import rewriter_v2new as v2  # noqa: E402
from tmax import layout  # noqa: E402

RUN = "tmax-9b--20260904-181500Z"
SEED = {
    "instruction.md": "Write the report to /app/report.txt.\n",
    "environment/Dockerfile": "FROM scratch\nWORKDIR /app\n",
    "solution/solve.sh": "#!/bin/sh\n",
    "tests/test.sh": "echo 1 > /app/reward.txt\n",
}
FLAGS = ("EVOLVE_NO_HISTORY", "EVOLVE_HISTORY_OUTCOME_ONLY", "EVOLVE_HIER_MEMORY",
         "EVOLVE_REWRITE_CONTEXT", "EVOLVE_HORIZON_ROOTS", "EVOLVE_REQUIRE_REPLAY", "EVOLVE_DEEP_RESEARCH")
POINTER = ("traces/history/outcomes.md lists each earlier version of this task with only "
           "its rewrite direction and measured solve count.\n")


def _package(path: Path, files: dict[str, str]) -> None:
    for rel, text in files.items():
        (path / rel).parent.mkdir(parents=True, exist_ok=True)
        (path / rel).write_text(text)


def _clean(monkeypatch, **env):
    for f in FLAGS:
        monkeypatch.delenv(f, raising=False)
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    monkeypatch.setattr(eo, "_outcome_only_warned", False)


def _lineage(tmp_path):
    """r0 -easier-> r1 (accepted), a rejected harder on r1, r1 -harder-> r2 (accepted), now harder on r2."""
    root = layout.Root(tmp_path / "root")
    task = root.evolution.task("tw_a")
    _package(task.rev(0), SEED)
    _package(task.rev(1), {**SEED, "instruction.md": SEED["instruction.md"] + "Hint: sort first.\n"})
    _package(task.rev(2), {**SEED, "instruction.md": "Write the sorted report to /app/report.txt.\n"})
    signals = root.run(RUN).signals
    signals.mkdir(parents=True)
    (signals / "tw_a--g7.json").write_text(json.dumps(
        {"run": RUN, "group": 7, "rev": 1, "solved": 12, "total": 12}))

    first = layout.RewriteDir(task.rewrites / "20260901-000000Z--easier")
    _package(first.package, {**SEED, "run/simplify.json": '{"expected": "6 of 12"}'})
    layout.write_json_atomic(first.meta, {
        "job": "easier", "input_rev": 0, "result_rev": 1, "status": "accepted",
        "reason": "SECRET-ACCEPT-REASON",
        "student_feedback": {"measurement": {"run": RUN, "group": 3, "rev": 0, "solved": 0, "total": 12}}})
    rejected = layout.RewriteDir(task.rewrites / "20260902-000000Z--harder")
    _package(rejected.package, {**SEED, "run/failure.txt": "SECRET-FAILURE\n"})
    layout.write_json_atomic(rejected.meta, {
        "job": "harder", "input_rev": 1, "result_rev": None, "status": "rejected",
        "stage": "oracle", "reason": "SECRET-REJECT-REASON",
        "student_feedback": {"measurement": {"solved": 11, "total": 12}}})
    second = layout.RewriteDir(task.rewrites / "20260903-000000Z--harder")
    _package(second.package, {**SEED, "run/hardening.md": "SECRET-NOTES\n"})
    layout.write_json_atomic(second.meta, {
        "job": "harder", "input_rev": 1, "result_rev": 2, "status": "accepted",
        "signal": f"{RUN}/tw_a--g7"})
    now = layout.RewriteDir(task.rewrites / "20260904-000000Z--harder")
    now.traces.mkdir(parents=True)
    d = {"task": "tw_a", "run": RUN, "group": 9, "rev": 2, "solved": 5, "total": 12}
    return root, task, now, d


def _tree(path: Path) -> dict[str, bytes]:
    """Every staged file; record.md names the root's absolute path, so it is made relative."""
    root = str(path.parents[6]).encode()
    return {str(p.relative_to(path)): p.read_bytes().replace(root, b"<root>")
            for p in sorted(path.rglob("*")) if p.is_file()}


def _stage(tmp_path, name="a"):
    root, task, now, d = _lineage(tmp_path / name)
    eo._stage_earlier_rewrites(root, task, now, d, job="harder")
    return now


def _prompt(monkeypatch, now):
    monkeypatch.setattr(v2.ts, "size_of", lambda *a, **k: {"solution_lines": 10, "verifier_asserts": 5})
    return v2._job_prompt(now, {"solve_sh": "", "test_state_py": ""}, "harder", 12, 12, 600,
                          {"test_state_py": "tests/test_outputs.py", "solve_sh": "solution/solve.sh"})


def test_off_staging_and_prompt_are_unchanged_with_history(tmp_path, monkeypatch):
    _clean(monkeypatch)
    off = _stage(tmp_path, "off")
    tree = _tree(off.traces)
    assert "history/summary.md" in tree and "record.md" in tree
    assert "history/outcomes.md" not in tree
    # Exactly what the history and record writers stage on their own.
    root, task, ref, d = _lineage(tmp_path / "ref")
    eo._write_history(root, task, ref, current=d)
    eo._write_record(root, task, ref)
    assert _tree(ref.traces) == tree
    prompt = _prompt(monkeypatch, off)
    assert v2._HISTORY in prompt and POINTER not in prompt
    _clean(monkeypatch, EVOLVE_HISTORY_OUTCOME_ONLY="0")
    assert _tree(_stage(tmp_path, "zero").traces) == tree
    assert _prompt(monkeypatch, off) == prompt


def test_off_staging_and_prompt_are_unchanged_under_no_history(tmp_path, monkeypatch):
    _clean(monkeypatch, EVOLVE_NO_HISTORY="1")
    now = _stage(tmp_path)
    assert _tree(now.traces) == {}
    prompt = _prompt(monkeypatch, now)
    assert "traces/history" not in prompt and POINTER not in prompt
    assert v2._fallback("harder") == v2._FALLBACK["harder"].replace(" (traces/history)", "")


def test_outcome_only_stages_only_the_outcomes_page(tmp_path, monkeypatch):
    _clean(monkeypatch, EVOLVE_NO_HISTORY="1", EVOLVE_HISTORY_OUTCOME_ONLY="1")
    now = _stage(tmp_path)
    assert sorted(_tree(now.traces)) == ["history/outcomes.md"]
    page = (now.traces / "history" / "outcomes.md").read_text()
    assert page == (
        "# Earlier versions of this task\n\n"
        "One line per version, oldest first: the rewrite direction that made it and the "
        "solve count training measured on it.\n\n"
        "r0 (original): 0/12 measured\n"
        "r1 (easier from r0): 12/12 measured\n"
        "r2 (harder from r1): 5/12 measured (the revision you are rewriting now)\n"
    )
    assert "SECRET" not in page and "11/12" not in page  # the rejected rewrite made no version
    prompt = _prompt(monkeypatch, now)
    assert prompt.count(POINTER) == 1 and "\n" + POINTER in prompt
    assert v2._HISTORY not in prompt and "summary.md" not in prompt
    # Everything else as under NO_HISTORY alone: the prompt differs by the pointer line only.
    monkeypatch.delenv("EVOLVE_HISTORY_OUTCOME_ONLY")
    assert _prompt(monkeypatch, _stage(tmp_path, "nohist")) == prompt.replace("\n" + POINTER, "")


def test_outcome_only_pointer_on_the_agentic_path_and_in_memory(tmp_path, monkeypatch):
    _clean(monkeypatch, EVOLVE_NO_HISTORY="1", EVOLVE_HISTORY_OUTCOME_ONLY="1")
    now = _stage(tmp_path)
    assert ec.history_outcomes_staged(now.traces)
    assert ec.HISTORY_OUTCOMES_POINTER == POINTER
    memory = v2._memory_job(now.traces)
    assert "- " + POINTER in memory and "first rewrite" not in memory
    monkeypatch.delenv("EVOLVE_HISTORY_OUTCOME_ONLY")
    assert not ec.history_outcomes_staged(now.traces)


def test_outcome_only_without_no_history_is_ignored_with_one_warning(tmp_path, monkeypatch, caplog):
    _clean(monkeypatch)
    plain = _tree(_stage(tmp_path, "plain").traces)
    _clean(monkeypatch, EVOLVE_HISTORY_OUTCOME_ONLY="1")
    with caplog.at_level(logging.WARNING, logger="evolve"):
        now = _stage(tmp_path, "ignored")
        _stage(tmp_path, "again")
    assert _tree(now.traces) == plain
    warnings = [r for r in caplog.records if "EVOLVE_HISTORY_OUTCOME_ONLY" in r.getMessage()]
    assert len(warnings) == 1
    assert not eo.history_outcome_only() and not ec.history_outcome_only()
    prompt = _prompt(monkeypatch, now)
    assert v2._HISTORY in prompt and POINTER not in prompt


def test_no_earlier_version_means_no_page_and_no_pointer(tmp_path, monkeypatch):
    _clean(monkeypatch, EVOLVE_NO_HISTORY="1", EVOLVE_HISTORY_OUTCOME_ONLY="1")
    root, task, now, d = _lineage(tmp_path)
    d = {**d, "rev": 0, "solved": 0}  # the original: no accepted rewrite made it
    eo._stage_earlier_rewrites(root, task, now, d, job="easier")
    assert not (now.traces / "history").exists()
    assert POINTER not in _prompt(monkeypatch, now)
    # A task with no rewrites at all.
    fresh = layout.Root(tmp_path / "fresh")
    t = fresh.evolution.task("tw_b")
    rw = layout.RewriteDir(t.rewrites / "20260901-000000Z--easier")
    rw.traces.mkdir(parents=True)
    assert eo._write_history_outcomes(fresh, t, rw, current={"rev": 0, "solved": 0, "total": 12}) == 0
    assert not (rw.traces / "history").exists()
