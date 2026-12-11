# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""EVOLVE_EASIER_OUTCOME_FACT (MREZ, with EVOLVE_NO_HISTORY; default off): an easier rewrite whose revision
descends from earlier accepted easier rewrites gets one fact line per such rewrite (its own measured count)
and the no-stacking rule in its prompt; nothing is staged, every other prompt is MRGN's. Without
EVOLVE_NO_HISTORY it is a no-op with one warning; with EVOLVE_HISTORY_HARDER or EVOLVE_HISTORY_OUTCOME_ONLY
it is refused."""

from __future__ import annotations

import inspect
import logging
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import evolve_codex as ec  # noqa: E402
import evolve_ondella as eo  # noqa: E402
import feedback_loop  # noqa: E402
import rewriter_v2new as v2  # noqa: E402
import test_history_outcome_only as oo  # noqa: E402
from tmax import layout  # noqa: E402

FLAGS = (*oo.FLAGS, "EVOLVE_HISTORY_HARDER", "EVOLVE_EASIER_OUTCOME_FACT", "EVOLVE_EASIER_STICKING_POINT")
RULE = ("do not add help on top of the previous easier version: start from the pre-easier revision's "
        "sticking point and add the single smallest help that targets it; never pre-solve or hand over a key step")


def _clean(monkeypatch, **env):
    monkeypatch.setenv("EVOLVE_REWRITER", "opus_short")
    for f in FLAGS:
        monkeypatch.delenv(f, raising=False)
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    monkeypatch.setattr(eo, "_outcome_only_warned", False)
    monkeypatch.setattr(eo, "_history_harder_warned", False)
    monkeypatch.setattr(eo, "_easier_outcome_fact_warned", False)


def _accepted(task, name, job, input_rev, result_rev, measured=None):
    rw = layout.RewriteDir(task.rewrites / name)
    oo._package(rw.package, oo.SEED)
    meta = {"job": job, "input_rev": input_rev, "result_rev": result_rev, "status": "accepted",
            "reason": "SECRET-REASON"}
    if measured:
        meta["student_feedback"] = {"measurement": {"run": oo.RUN, "rev": input_rev, **measured}}
    layout.write_json_atomic(rw.meta, meta)


def _easier_lineage(tmp_path, name):
    """r0 -easier-> r1 (measured 1/12 on r1), a rejected easier on r1, r1 -easier-> r2, now easier on r2 at 0/12."""
    root = layout.Root(tmp_path / name / "root")
    task = root.evolution.task("tw_a")
    for r in range(3):
        oo._package(task.rev(r), {**oo.SEED, "instruction.md": f"Version {r}.\n"})
    _accepted(task, "20260901-000000Z--easier", "easier", 0, 1, {"solved": 0, "total": 12})
    rejected = layout.RewriteDir(task.rewrites / "20260902-000000Z--easier")
    oo._package(rejected.package, oo.SEED)
    layout.write_json_atomic(rejected.meta, {"job": "easier", "input_rev": 1, "result_rev": None,
                                             "status": "rejected", "student_feedback": {
                                                 "measurement": {"solved": 7, "total": 12}}})
    _accepted(task, "20260903-000000Z--easier", "easier", 1, 2, {"solved": 1, "total": 12})
    now = layout.RewriteDir(task.rewrites / "20260904-000000Z--easier")
    now.traces.mkdir(parents=True)
    d = {"task": "tw_a", "run": oo.RUN, "group": 9, "rev": 2, "solved": 0, "total": 12}
    return root, task, now, d


def _harder_only_lineage(tmp_path, name):
    """r0 -harder-> r1, now easier on r1 at 0/12: no earlier easier rewrite."""
    root = layout.Root(tmp_path / name / "root")
    task = root.evolution.task("tw_a")
    for r in range(2):
        oo._package(task.rev(r), {**oo.SEED, "instruction.md": f"Version {r}.\n"})
    _accepted(task, "20260901-000000Z--harder", "harder", 0, 1, {"solved": 12, "total": 12})
    now = layout.RewriteDir(task.rewrites / "20260904-000000Z--easier")
    now.traces.mkdir(parents=True)
    d = {"task": "tw_a", "run": oo.RUN, "group": 9, "rev": 1, "solved": 0, "total": 12}
    return root, task, now, d


def _run(tmp_path, monkeypatch, lineage, name, job):
    """Stage and prompt as handle() and feedback_loop.process_one do: the facts ride on the signal."""
    root, task, now, d = lineage(tmp_path, name)
    eo._stage_earlier_rewrites(root, task, now, d, job=job)
    facts = eo.easier_outcome_facts(root, task, job=job, current=d)
    t = {"solve_sh": "", "test_state_py": ""}
    if facts:
        t["_easier_outcome_facts"] = facts
    monkeypatch.setattr(v2.ts, "size_of", lambda *a, **k: {"solution_lines": 10, "verifier_asserts": 5})
    prompt = v2._job_prompt(now, t, job, d["solved"], 12, 600,
                            {"test_state_py": "tests/test_outputs.py", "solve_sh": "solution/solve.sh"})
    return oo._tree(now.traces), prompt, facts


def test_off_is_unchanged(tmp_path, monkeypatch):
    for lineage in (_easier_lineage, _harder_only_lineage):
        for job in ("easier", "harder"):
            for base in ({}, {"EVOLVE_NO_HISTORY": "1"}):
                _clean(monkeypatch, **base)
                ref = _run(tmp_path, monkeypatch, lineage, f"ref-{lineage.__name__}-{job}-{len(base)}", job)
                _clean(monkeypatch, EVOLVE_EASIER_OUTCOME_FACT="0", **base)
                got = _run(tmp_path, monkeypatch, lineage, f"zero-{lineage.__name__}-{job}-{len(base)}", job)
                assert got == ref and got[2] == []
                assert "EARLIER EASIER REWRITES" not in got[1] and RULE not in got[1]


def test_easier_with_earlier_easier_gets_facts_and_rule_only(tmp_path, monkeypatch):
    _clean(monkeypatch, EVOLVE_NO_HISTORY="1")
    mrgn_tree, mrgn_prompt, _ = _run(tmp_path, monkeypatch, _easier_lineage, "mrgn", "easier")
    _clean(monkeypatch, EVOLVE_NO_HISTORY="1", EVOLVE_EASIER_OUTCOME_FACT="1")
    tree, prompt, facts = _run(tmp_path, monkeypatch, _easier_lineage, "mrez", "easier")
    # r1's own measurement is the next accepted rewrite's input (1/12); r2's is the signal now (0/12).
    assert facts == ["easier rewrite r1: still 1/12 on its own measurement",
                     "easier rewrite r2: still 0/12 on its own measurement"]
    assert tree == mrgn_tree == {}  # nothing staged beyond MRGN
    block = v2._EASIER_NO_STACKING.format(facts="- " + "\n- ".join(facts))
    assert prompt.count(block) == 1 and RULE in block
    assert "- easier rewrite r1: still 1/12 on its own measurement\n" in prompt
    assert prompt.replace(block, "") == mrgn_prompt
    assert "SECRET" not in prompt and "7/12" not in prompt and "traces/history" not in prompt


def test_easier_without_earlier_easier_is_mrgn(tmp_path, monkeypatch):
    _clean(monkeypatch, EVOLVE_NO_HISTORY="1")
    ref = _run(tmp_path, monkeypatch, _harder_only_lineage, "mrgn", "easier")
    _clean(monkeypatch, EVOLVE_NO_HISTORY="1", EVOLVE_EASIER_OUTCOME_FACT="1")
    got = _run(tmp_path, monkeypatch, _harder_only_lineage, "mrez", "easier")
    assert got == ref and got[2] == []
    # The original revision: no rewrite made it.
    root, task, now, d = _easier_lineage(tmp_path, "orig")
    assert eo.easier_outcome_facts(root, task, job="easier", current={**d, "rev": 0}) == []


def test_harder_is_mrgn(tmp_path, monkeypatch):
    for lineage in (_easier_lineage, _harder_only_lineage):
        _clean(monkeypatch, EVOLVE_NO_HISTORY="1")
        ref = _run(tmp_path, monkeypatch, lineage, f"mrgn-{lineage.__name__}", "harder")
        _clean(monkeypatch, EVOLVE_NO_HISTORY="1", EVOLVE_EASIER_OUTCOME_FACT="1")
        got = _run(tmp_path, monkeypatch, lineage, f"mrez-{lineage.__name__}", "harder")
        assert got == ref and got[2] == []
    # Even a task dict carrying facts leaves a harder prompt alone.
    root, task, now, d = _easier_lineage(tmp_path, "carry")
    monkeypatch.setattr(v2.ts, "size_of", lambda *a, **k: {"solution_lines": 10, "verifier_asserts": 5})
    fmap = {"test_state_py": "tests/test_outputs.py", "solve_sh": "solution/solve.sh"}
    plain = v2._job_prompt(now, {"solve_sh": "", "test_state_py": ""}, "harder", 12, 12, 600, fmap)
    carried = v2._job_prompt(now, {"solve_sh": "", "test_state_py": "", "_easier_outcome_facts": ["x"]},
                             "harder", 12, 12, 600, fmap)
    assert carried == plain


def test_memory_paragraph_names_the_facts_instead_of_first_rewrite(tmp_path, monkeypatch):
    _clean(monkeypatch, EVOLVE_NO_HISTORY="1", EVOLVE_EASIER_OUTCOME_FACT="1")
    traces = tmp_path / "traces"
    traces.mkdir()
    assert v2._memory_job(traces) == v2._memory_job(traces, 0)
    assert "first rewrite" in v2._memory_job(traces)
    named = v2._memory_job(traces, 2)
    assert "first rewrite" not in named and "the 2 earlier easier rewrite(s)" in named


def test_conflicting_flags_are_refused(tmp_path, monkeypatch):
    for other in ("EVOLVE_HISTORY_HARDER", "EVOLVE_HISTORY_OUTCOME_ONLY"):
        for env in ({}, {"EVOLVE_NO_HISTORY": "1"}):
            _clean(monkeypatch, EVOLVE_EASIER_OUTCOME_FACT="1", **{other: "1"}, **env)
            with pytest.raises(ValueError, match=f"EVOLVE_EASIER_OUTCOME_FACT=1 and {other}=1"):
                eo.check_history_flags()
            with pytest.raises(ValueError, match="cannot be combined"):
                eo.easier_outcome_fact()
    # The existing pair keeps its own message.
    _clean(monkeypatch, EVOLVE_HISTORY_HARDER="1", EVOLVE_HISTORY_OUTCOME_ONLY="1")
    with pytest.raises(ValueError, match="EVOLVE_HISTORY_HARDER=1 and EVOLVE_HISTORY_OUTCOME_ONLY=1"):
        eo.check_history_flags()
    _clean(monkeypatch, EVOLVE_NO_HISTORY="1", EVOLVE_EASIER_OUTCOME_FACT="1")
    eo.check_history_flags()  # alone it is fine
    # At startup: main() checks before it touches the root, the lock or the log.
    _clean(monkeypatch, EVOLVE_EASIER_OUTCOME_FACT="1", EVOLVE_HISTORY_HARDER="1")
    monkeypatch.setattr(sys, "argv", ["evolve_ondella", "--once"])
    with pytest.raises(ValueError, match="EVOLVE_EASIER_OUTCOME_FACT"):
        eo.main()


def test_without_no_history_is_a_noop_with_one_warning(tmp_path, monkeypatch, caplog):
    refs = {}
    for job in ("easier", "harder"):
        _clean(monkeypatch)
        refs[job] = _run(tmp_path, monkeypatch, _easier_lineage, f"ref-{job}", job)
    _clean(monkeypatch, EVOLVE_EASIER_OUTCOME_FACT="1")
    with caplog.at_level(logging.WARNING, logger="evolve"):
        for job in ("easier", "harder"):
            assert _run(tmp_path, monkeypatch, _easier_lineage, f"alone-{job}", job) == refs[job]
        assert not eo.easier_outcome_fact() and not ec.easier_outcome_fact()
    warnings = [r for r in caplog.records if "EVOLVE_EASIER_OUTCOME_FACT" in r.getMessage()]
    assert len(warnings) == 1


def test_the_facts_ride_on_the_signal():
    # handle() puts them on the signal; process_one hands them to the rewriter's task dict.
    assert 'd["easier_outcome_facts"] = facts' in inspect.getsource(eo.handle)
    assert 'task["_easier_outcome_facts"] = signal["easier_outcome_facts"]' in inspect.getsource(
        feedback_loop.process_one)
