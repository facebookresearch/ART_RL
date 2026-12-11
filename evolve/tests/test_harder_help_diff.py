# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""EVOLVE_HARDER_HELP_DIFF (MRHD, with EVOLVE_NO_HISTORY; default off): a harder rewrite whose revision
descends from accepted easier rewrites gets traces/help-added/ (one rN.diff per easier rewrite over
instruction.md, environment/ and tests/, plus index.md) and the HELP ADDED block in its prompt; every
other rewrite is MRGN's. Without EVOLVE_NO_HISTORY it is a no-op with one warning; with another
history arm or EVOLVE_HARDER_RETRACT_SCAFFOLD it is refused."""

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

FLAGS = (*oo.FLAGS, "EVOLVE_HISTORY_HARDER", "EVOLVE_EASIER_OUTCOME_FACT", "EVOLVE_HARDER_RETRACT_SCAFFOLD",
         "EVOLVE_HARDER_HELP_DIFF")
HEAD = "HELP ADDED BY EARLIER EASIER REWRITES."
FMAP = {"test_state_py": "tests/test_outputs.py", "solve_sh": "solution/solve.sh"}


def _clean(monkeypatch, **env):
    monkeypatch.setenv("EVOLVE_REWRITER", "opus_short")
    monkeypatch.setenv("EVOLVE_HIER_MEMORY", "1")
    for f in FLAGS:
        if f != "EVOLVE_HIER_MEMORY":
            monkeypatch.delenv(f, raising=False)
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    monkeypatch.setattr(eo, "_outcome_only_warned", False)
    monkeypatch.setattr(eo, "_history_harder_warned", False)
    monkeypatch.setattr(eo, "_easier_outcome_fact_warned", False)
    monkeypatch.setattr(eo, "_harder_help_diff_warned", False)


def _accepted(task, name, job, input_rev, result_rev):
    rw = layout.RewriteDir(task.rewrites / name)
    oo._package(rw.package, oo.SEED)
    layout.write_json_atomic(rw.meta, {"job": job, "input_rev": input_rev, "result_rev": result_rev,
                                       "status": "accepted", "reason": "SECRET-REASON"})


def _rev(task, r, **changes):
    oo._package(task.rev(r), {**oo.SEED, **changes})


def _easier_lineage(tmp_path, name):
    """r0 -easier-> r1 (instruction hint + env helper), a rejected easier on r1, r1 -harder-> r2,
    r2 -easier-> r3 (test helper + solution change), now harder on r3 at 12/12."""
    root = layout.Root(tmp_path / name / "root")
    task = root.evolution.task("tw_a")
    _rev(task, 0)
    _rev(task, 1, **{"instruction.md": oo.SEED["instruction.md"] + "Hint: sort first.\n",
                     "environment/helper.py": "def sort_rows(rows):\n    return sorted(rows)\n"})
    _rev(task, 2, **{"instruction.md": "Write the sorted, deduplicated report to /app/report.txt.\n"
                                       "Hint: sort first.\n",
                     "environment/helper.py": "def sort_rows(rows):\n    return sorted(rows)\n"})
    _rev(task, 3, **{"instruction.md": "Write the sorted, deduplicated report to /app/report.txt.\n"
                                       "Hint: sort first.\nHint: use set().\n",
                     "environment/helper.py": "def sort_rows(rows):\n    return sorted(rows)\n",
                     "tests/test.sh": "echo 1 > /app/reward.txt\n# lenient\n",
                     "solution/solve.sh": "#!/bin/sh\nSOLUTION-SECRET\n"})
    _accepted(task, "20260901-000000Z--easier", "easier", 0, 1)
    rejected = layout.RewriteDir(task.rewrites / "20260902-000000Z--easier")
    oo._package(rejected.package, oo.SEED)
    layout.write_json_atomic(rejected.meta, {"job": "easier", "input_rev": 1, "result_rev": None,
                                             "status": "rejected"})
    _accepted(task, "20260903-000000Z--harder", "harder", 1, 2)
    _accepted(task, "20260904-000000Z--easier", "easier", 2, 3)
    now = layout.RewriteDir(task.rewrites / "20260905-000000Z--harder")
    now.traces.mkdir(parents=True)
    d = {"task": "tw_a", "run": oo.RUN, "group": 9, "rev": 3, "solved": 12, "total": 12}
    return root, task, now, d


def _harder_only_lineage(tmp_path, name):
    """r0 -harder-> r1, now harder (or easier) on r1: no earlier easier rewrite."""
    root = layout.Root(tmp_path / name / "root")
    task = root.evolution.task("tw_a")
    _rev(task, 0)
    _rev(task, 1, **{"instruction.md": "Version 1.\n"})
    _accepted(task, "20260901-000000Z--harder", "harder", 0, 1)
    now = layout.RewriteDir(task.rewrites / "20260904-000000Z--harder")
    now.traces.mkdir(parents=True)
    d = {"task": "tw_a", "run": oo.RUN, "group": 9, "rev": 1, "solved": 12, "total": 12}
    return root, task, now, d


def _run(tmp_path, monkeypatch, lineage, name, job):
    """Stage and prompt as handle() and feedback_loop.process_one do: the case rides on the signal."""
    root, task, now, d = lineage(tmp_path, name)
    eo._stage_earlier_rewrites(root, task, now, d, job=job)
    steps = eo.harder_help_case(task, job=job, rev=d["rev"])
    t = {"solve_sh": "", "test_state_py": ""}
    if steps:
        eo.stage_help_added(task, now.traces, steps)
        t["_harder_help_diff"] = {"easier": [list(s) for s in steps], "revs": [n for _, n in steps],
                                  "path": "traces/help-added"}
    monkeypatch.setattr(v2.ts, "size_of", lambda *a, **k: {"solution_lines": 10, "verifier_asserts": 5})
    solved = 12 if job == "harder" else 0
    prompt = v2._job_prompt(now, t, job, solved, 12, 600, FMAP)
    return oo._tree(now.traces), prompt, steps


def test_off_is_unchanged(tmp_path, monkeypatch):
    for lineage in (_easier_lineage, _harder_only_lineage):
        for job in ("easier", "harder"):
            for base in ({}, {"EVOLVE_NO_HISTORY": "1"}):
                _clean(monkeypatch, **base)
                ref = _run(tmp_path, monkeypatch, lineage, f"ref-{lineage.__name__}-{job}-{len(base)}", job)
                _clean(monkeypatch, EVOLVE_HARDER_HELP_DIFF="0", **base)
                got = _run(tmp_path, monkeypatch, lineage, f"zero-{lineage.__name__}-{job}-{len(base)}", job)
                assert got == ref and got[2] == []
                assert HEAD not in got[1] and "help-added" not in str(got[0])


def test_harder_on_easier_lineage_gets_diffs_and_block(tmp_path, monkeypatch):
    _clean(monkeypatch, EVOLVE_NO_HISTORY="1")
    mrgn_tree, mrgn_prompt, _ = _run(tmp_path, monkeypatch, _easier_lineage, "mrgn", "harder")
    _clean(monkeypatch, EVOLVE_NO_HISTORY="1", EVOLVE_HARDER_HELP_DIFF="1")
    tree, prompt, steps = _run(tmp_path, monkeypatch, _easier_lineage, "mrhd", "harder")
    assert steps == [(0, 1), (2, 3)]  # oldest first; the harder r1 -> r2 is not help
    staged = {k: v for k, v in tree.items() if k.startswith("help-added/")}
    assert set(staged) == {"help-added/r1.diff", "help-added/r3.diff", "help-added/index.md"}
    assert {k: v for k, v in tree.items() if not k.startswith("help-added/")} == mrgn_tree
    r1, r3, index = (staged[f"help-added/{f}"].decode() for f in ("r1.diff", "r3.diff", "index.md"))
    assert "--- r0/instruction.md" in r1 and "+++ r1/instruction.md" in r1 and "+Hint: sort first." in r1
    assert "+++ r1/environment/helper.py" in r1 and "+def sort_rows(rows):" in r1
    assert "tests/" not in r1  # unchanged tests produce no hunk
    assert "--- r2/instruction.md" in r3 and "+Hint: use set()." in r3 and "+# lenient" in r3
    assert "+++ r3/tests/test.sh" in r3
    assert "solution" not in r1 + r3 and "SOLUTION-SECRET" not in r1 + r3
    assert index.splitlines()[-2:] == ["- r1.diff: easier rewrite r0 -> r1", "- r3.diff: easier rewrite r2 -> r3"]
    block = v2._HELP_ADDED.format(revs="r1, r3", attempts=12)
    assert prompt.count(block) == 1 and "(revisions r1, r3)" in block and "passes 12 of 12" in block
    assert prompt.replace(block, "") == mrgn_prompt
    assert "SECRET-REASON" not in prompt and "traces/history" not in prompt


def test_diff_is_capped(tmp_path, monkeypatch):
    _clean(monkeypatch, EVOLVE_NO_HISTORY="1", EVOLVE_HARDER_HELP_DIFF="1")
    task = layout.Root(tmp_path / "root").evolution.task("tw_a")
    _rev(task, 0)
    _rev(task, 1, **{"environment/big.txt": "".join(f"line {i}\n" for i in range(1000))})
    text = eo._help_diff(task, 0, 1)
    lines = text.splitlines()
    assert len(lines) == eo.HELP_DIFF_MAX_LINES + 1
    assert lines[-1].startswith("... ") and lines[-1].endswith(" more lines cut")
    assert int(lines[-1].split()[1]) > 600


def test_harder_without_easier_lineage_is_mrgn(tmp_path, monkeypatch):
    _clean(monkeypatch, EVOLVE_NO_HISTORY="1")
    ref = _run(tmp_path, monkeypatch, _harder_only_lineage, "mrgn", "harder")
    _clean(monkeypatch, EVOLVE_NO_HISTORY="1", EVOLVE_HARDER_HELP_DIFF="1")
    got = _run(tmp_path, monkeypatch, _harder_only_lineage, "mrhd", "harder")
    assert got == ref and got[2] == []
    # The original revision: no rewrite made it.
    root, task, now, d = _easier_lineage(tmp_path, "orig")
    assert eo.harder_help_case(task, job="harder", rev=0) == []


def test_easier_is_mrgn(tmp_path, monkeypatch):
    for lineage in (_easier_lineage, _harder_only_lineage):
        _clean(monkeypatch, EVOLVE_NO_HISTORY="1")
        ref = _run(tmp_path, monkeypatch, lineage, f"mrgn-{lineage.__name__}", "easier")
        _clean(monkeypatch, EVOLVE_NO_HISTORY="1", EVOLVE_HARDER_HELP_DIFF="1")
        got = _run(tmp_path, monkeypatch, lineage, f"mrhd-{lineage.__name__}", "easier")
        assert got == ref and got[2] == []
    # Even a task dict carrying the case leaves an easier prompt alone.
    root, task, now, d = _easier_lineage(tmp_path, "carry")
    monkeypatch.setattr(v2.ts, "size_of", lambda *a, **k: {"solution_lines": 10, "verifier_asserts": 5})
    plain = v2._job_prompt(now, {"solve_sh": "", "test_state_py": ""}, "easier", 0, 12, 600, FMAP)
    carried = v2._job_prompt(now, {"solve_sh": "", "test_state_py": "", "_harder_help_diff": {"revs": [1]}},
                             "easier", 0, 12, 600, FMAP)
    assert carried == plain


@pytest.mark.parametrize("other,value", [("EVOLVE_HISTORY_HARDER", "1"), ("EVOLVE_HISTORY_OUTCOME_ONLY", "1"),
                                         ("EVOLVE_EASIER_OUTCOME_FACT", "1"),
                                         ("EVOLVE_HARDER_RETRACT_SCAFFOLD", "1"),
                                         ("EVOLVE_HARDER_RETRACT_SCAFFOLD", "start_pre_easier")])
def test_conflicting_flags_are_refused(monkeypatch, other, value):
    for env in ({}, {"EVOLVE_NO_HISTORY": "1"}):
        _clean(monkeypatch, EVOLVE_HARDER_HELP_DIFF="1", **{other: value}, **env)
        with pytest.raises(ValueError, match="cannot be combined"):
            eo.check_history_flags()
        with pytest.raises(ValueError, match="cannot be combined"):
            eo.harder_help_diff()
    _clean(monkeypatch, EVOLVE_HARDER_HELP_DIFF="1", **{other: value})
    monkeypatch.setattr(sys, "argv", ["evolve_ondella", "--once"])
    with pytest.raises(ValueError, match="cannot be combined"):
        eo.main()


def test_alone_is_accepted(monkeypatch):
    _clean(monkeypatch, EVOLVE_NO_HISTORY="1", EVOLVE_HARDER_HELP_DIFF="1")
    eo.check_history_flags()
    assert eo.harder_help_diff() and ec.harder_help_diff()
    _clean(monkeypatch, EVOLVE_NO_HISTORY="1", EVOLVE_HARDER_RETRACT_SCAFFOLD="1")
    eo.check_history_flags()  # retract alone is untouched


def test_without_no_history_is_a_noop_with_one_warning(tmp_path, monkeypatch, caplog):
    refs = {}
    for job in ("easier", "harder"):
        _clean(monkeypatch)
        refs[job] = _run(tmp_path, monkeypatch, _easier_lineage, f"ref-{job}", job)
    _clean(monkeypatch, EVOLVE_HARDER_HELP_DIFF="1")
    with caplog.at_level(logging.WARNING, logger="evolve"):
        for job in ("easier", "harder"):
            assert _run(tmp_path, monkeypatch, _easier_lineage, f"alone-{job}", job) == refs[job]
        assert not eo.harder_help_diff() and not ec.harder_help_diff()
    warnings = [r for r in caplog.records if "EVOLVE_HARDER_HELP_DIFF" in r.getMessage()]
    assert len(warnings) == 1


def test_a0_rewriter_warns_once(monkeypatch, caplog):
    _clean(monkeypatch, EVOLVE_NO_HISTORY="1", EVOLVE_HARDER_HELP_DIFF="1", EVOLVE_REWRITER="")
    with caplog.at_level(logging.WARNING, logger="evolve"):
        assert eo.harder_help_diff() and eo.harder_help_diff()
    warnings = [r for r in caplog.records if "EVOLVE_HARDER_HELP_DIFF" in r.getMessage()]
    assert len(warnings) == 1 and "v2new/opus_short" in warnings[0].getMessage()


def test_the_case_rides_on_the_signal():
    # handle() stages traces/help-added and puts the case on the signal; process_one hands it to the task dict.
    src = inspect.getsource(eo.handle)
    assert "stage_help_added(task, rewrite.traces, help_steps)" in src and 'd["harder_help_diff"]' in src
    assert 'task["_harder_help_diff"] = signal["harder_help_diff"]' in inspect.getsource(feedback_loop.process_one)
    assert "harder_help_diff" not in inspect.getsource(eo.easier_lineage)
