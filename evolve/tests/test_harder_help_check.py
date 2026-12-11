# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""EVOLVE_HARDER_HELP_CHECK (with EVOLVE_NO_HISTORY; default off): a harder rewrite on a revision that
accepted easier rewrites made gets, after its first finished attempt, one revision turn listing the lines
those easier rewrites added that its package still contains. No prompt text up front; easier jobs and
harder jobs without easier lineage are untouched. Without EVOLVE_NO_HISTORY it is a no-op with one warning;
with another history arm or EVOLVE_HARDER_RETRACT_SCAFFOLD it is refused."""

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
import help_check as hc  # noqa: E402
import test_blind_verifier as tb  # noqa: E402
import test_history_outcome_only as oo  # noqa: E402
import test_rewriter_v2new as trv  # noqa: E402
from tmax import layout  # noqa: E402

FLAGS = (*oo.FLAGS, "EVOLVE_HISTORY_HARDER", "EVOLVE_EASIER_OUTCOME_FACT", "EVOLVE_HARDER_RETRACT_SCAFFOLD",
         "EVOLVE_HARDER_HELP_CHECK")
HELP = "Hint: gendiff prints a unified diff; redirect it with >."


def _clean(monkeypatch, **env):
    monkeypatch.setenv("EVOLVE_REWRITER", "opus_short")
    for f in FLAGS:
        monkeypatch.delenv(f, raising=False)
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    monkeypatch.setattr(eo, "_harder_help_check_warned", False)
    monkeypatch.setattr(eo, "_easier_outcome_fact_warned", False)
    monkeypatch.setattr(eo, "_history_harder_warned", False)


# --------------------------------------------------------------------------
# Help lines and kept lines
# --------------------------------------------------------------------------


def test_added_lines_drop_trivial_lines_and_the_solution(tmp_path):
    before, after = tmp_path / "r0", tmp_path / "r1"
    oo._package(before, oo.SEED)
    oo._package(after, {
        **oo.SEED,
        "instruction.md": oo.SEED["instruction.md"] + "\n```\n}\n----------\n" + f"  {HELP}  \nshort\n",
        "environment/notes/help.md": "The input is sorted by key already.\n",
        "tests/test.sh": oo.SEED["tests/test.sh"] + "# checks /app/report.txt only\n",
        "solution/solve.sh": "#!/bin/sh\necho the whole answer > /app/report.txt\n",
    })
    got = hc.added_lines(before, after)
    assert got == [
        {"path": "environment/notes/help.md", "line": "The input is sorted by key already."},
        {"path": "instruction.md", "line": HELP},
        {"path": "tests/test.sh", "line": "# checks /app/report.txt only"},
    ]
    assert not hc.nontrivial("```  ") and not hc.nontrivial("{ } [ ] ( ) ** --") and not hc.nontrivial("short")
    assert hc.nontrivial("echo 1 > x") and hc.nontrivial("12345678")


def test_kept_lines_are_per_path_and_verbatim_after_strip(tmp_path):
    pkg = tmp_path / "pkg"
    oo._package(pkg, {**oo.SEED, "instruction.md": f"Intro.\n    {HELP}\n",
                      "environment/other.md": "The input is sorted by key already.\n"})
    help_lines = [
        {"path": "instruction.md", "line": HELP},
        {"path": "environment/notes/help.md", "line": "The input is sorted by key already."},  # moved path
        {"path": "tests/test.sh", "line": "# checks /app/report.txt only"},  # removed
    ]
    assert hc.kept_lines(help_lines, pkg) == help_lines[:1]


def test_revision_message_lists_at_most_60_lines():
    kept = [{"path": "instruction.md", "line": f"help line number {i}"} for i in range(65)]
    msg = hc.revision_message(kept)
    assert msg.startswith(hc.MESSAGE + "\n\n- instruction.md: help line number 0\n")
    assert "help line number 59\n" in msg and "help line number 60" not in msg
    assert msg.endswith("... 5 more\n")
    assert hc.revision_message(kept[:2]).endswith("- instruction.md: help line number 1\n")


# --------------------------------------------------------------------------
# Lineage (evolve_ondella)
# --------------------------------------------------------------------------


def _accepted(task, name, job, input_rev, result_rev):
    rw = layout.RewriteDir(task.rewrites / name)
    rw.path.mkdir(parents=True)
    layout.write_json_atomic(rw.meta, {"job": job, "input_rev": input_rev, "result_rev": result_rev,
                                       "status": "accepted"})


def _lineage(tmp_path, name, jobs):
    """r0 -jobs[0]-> r1 -jobs[1]-> r2 ...; each rewrite adds one line to instruction.md and one to solve.sh."""
    task = layout.Root(tmp_path / name / "root").evolution.task("tw_a")
    files = dict(oo.SEED)
    oo._package(task.rev(0), files)
    for i, job in enumerate(jobs, start=1):
        files = {**files, "instruction.md": files["instruction.md"] + f"Added by {job} rewrite r{i}.\n",
                 "solution/solve.sh": files["solution/solve.sh"] + f"echo solution step {i}\n"}
        oo._package(task.rev(i), files)
        _accepted(task, f"2026090{i}-000000Z--{job}", job, i - 1, i)
    return task


def test_lineage_help_lines_come_from_the_easier_rewrites_only(tmp_path, monkeypatch):
    _clean(monkeypatch, EVOLVE_NO_HISTORY="1", EVOLVE_HARDER_HELP_CHECK="1")
    task = _lineage(tmp_path, "mixed", ["easier", "harder", "easier"])
    assert eo.harder_help_lines(task, job="harder", rev=3) == [
        {"path": "instruction.md", "line": "Added by easier rewrite r1."},
        {"path": "instruction.md", "line": "Added by easier rewrite r3."},
    ]
    # Easier jobs, harder without easier lineage, the original revision: no check.
    assert eo.harder_help_lines(task, job="easier", rev=3) is None
    assert eo.harder_help_lines(task, job="harder", rev=0) is None
    assert eo.harder_help_lines(_lineage(tmp_path, "h", ["harder", "harder"]), job="harder", rev=2) is None


def test_flag_off_stages_nothing(tmp_path, monkeypatch):
    task = _lineage(tmp_path, "off", ["easier"])
    for env in ({}, {"EVOLVE_NO_HISTORY": "1"}, {"EVOLVE_NO_HISTORY": "1", "EVOLVE_HARDER_HELP_CHECK": "0"}):
        _clean(monkeypatch, **env)
        assert eo.harder_help_lines(task, job="harder", rev=1) is None
    assert 'd["harder_help_lines"] = help_lines' in inspect.getsource(eo.handle)
    assert 'task["_harder_help_lines"] = signal["harder_help_lines"]' in inspect.getsource(
        feedback_loop.process_one)
    assert 'rec["help_check"] = new["_help_check"]' in inspect.getsource(feedback_loop.process_one)


@pytest.mark.parametrize("other,value", [
    ("EVOLVE_HISTORY_HARDER", "1"), ("EVOLVE_HISTORY_OUTCOME_ONLY", "1"), ("EVOLVE_EASIER_OUTCOME_FACT", "1"),
    ("EVOLVE_HARDER_RETRACT_SCAFFOLD", "1"), ("EVOLVE_HARDER_RETRACT_SCAFFOLD", "start_pre_easier"),
])
def test_conflicting_flags_are_refused(monkeypatch, other, value):
    for env in ({}, {"EVOLVE_NO_HISTORY": "1"}):
        _clean(monkeypatch, EVOLVE_HARDER_HELP_CHECK="1", **{other: value}, **env)
        with pytest.raises(ValueError, match=f"EVOLVE_HARDER_HELP_CHECK=1 and {other} cannot be combined"):
            eo.check_history_flags()
        with pytest.raises(ValueError, match="cannot be combined"):
            eo.harder_help_check()
    _clean(monkeypatch, EVOLVE_NO_HISTORY="1", EVOLVE_HARDER_HELP_CHECK="1", EVOLVE_HIER_MEMORY="1")
    eo.check_history_flags()  # alone it is fine
    _clean(monkeypatch, EVOLVE_HARDER_HELP_CHECK="1", **{other: value})
    monkeypatch.setattr(sys, "argv", ["evolve_ondella", "--once"])
    with pytest.raises(ValueError, match="EVOLVE_HARDER_HELP_CHECK"):
        eo.main()  # at startup, before the root, the lock or the log


def test_without_no_history_is_a_noop_with_one_warning(tmp_path, monkeypatch, caplog):
    task = _lineage(tmp_path, "alone", ["easier"])
    _clean(monkeypatch, EVOLVE_HARDER_HELP_CHECK="1")
    with caplog.at_level(logging.WARNING, logger="evolve"):
        for _ in range(3):
            assert eo.harder_help_lines(task, job="harder", rev=1) is None
        assert not eo.harder_help_check()
    assert len([r for r in caplog.records if "EVOLVE_HARDER_HELP_CHECK" in r.getMessage()]) == 1


def test_other_rewriters_get_one_warning(monkeypatch, caplog):
    _clean(monkeypatch, EVOLVE_NO_HISTORY="1", EVOLVE_HARDER_HELP_CHECK="1")
    monkeypatch.delenv("EVOLVE_REWRITER")
    with caplog.at_level(logging.WARNING, logger="evolve"):
        assert eo.harder_help_check() and eo.harder_help_check()
    assert len([r for r in caplog.records if "only the v2new/opus_short" in r.getMessage()]) == 1


# --------------------------------------------------------------------------
# The revision turn (rewriter_v2new.evolve, fake sessions)
# --------------------------------------------------------------------------

SEED_LINE = tb.SEED["instruction"].strip()  # the fake author keeps it: it rewrites the instruction as SEED + 1 line


def _evolve(tmp_path, monkeypatch, job, help_lines, *, env, author_edit=None):
    rw, sessions, _, checks, task = trv._run_v2(
        tmp_path, monkeypatch, job, change={"requirements_changed": True}, author_edit=author_edit,
    )
    _clean(monkeypatch, **env)
    monkeypatch.setenv("EVOLVE_REWRITER", "v2new")
    if help_lines is not None:
        task["_harder_help_lines"] = help_lines
    out = ec.evolve_agentic(rw, task, job)
    return out, sessions, checks


ON = {"EVOLVE_NO_HISTORY": "1", "EVOLVE_HIER_MEMORY": "1", "EVOLVE_HARDER_HELP_CHECK": "1"}
MRGN = {"EVOLVE_NO_HISTORY": "1", "EVOLVE_HIER_MEMORY": "1"}
KEPT = [{"path": "instruction.md", "line": SEED_LINE},
        {"path": "environment/Dockerfile", "line": "WORKDIR /app"},
        {"path": "tests/test_state.py", "line": "this line is gone from the package"}]


def test_kept_lines_get_exactly_one_revision_turn(tmp_path, monkeypatch):
    out, sessions, checks = _evolve(tmp_path, monkeypatch, "harder", KEPT, env=ON)
    assert [s["role"] for s in sessions] == ["author", "author", "verifier"]
    msg = sessions[1]["prompt"]
    assert msg.startswith(hc.MESSAGE + "\n\n")
    assert f"- instruction.md: {SEED_LINE}\n" in msg and "- environment/Dockerfile: WORKDIR /app\n" in msg
    assert "this line is gone" not in msg and sessions[1]["resume"] == "sid"
    # The fake author keeps both lines: the help check never asks a second time.
    assert out["_help_check"] == {"help_lines": 3, "kept_before": 2, "kept_after": 2, "revised": True}
    assert out["_v2new"]["gates"] == ["help_check"]
    # The first prompt is MRGN's: the check adds nothing up front.
    _, ref, _ = _evolve(tmp_path / "ref", monkeypatch, "harder", None, env=MRGN)
    assert trv._norm(sessions[0]["prompt"], tmp_path) == trv._norm(ref[0]["prompt"], tmp_path / "ref")


def test_revision_that_removes_the_lines_records_kept_after(tmp_path, monkeypatch):
    def edit(cwd, resume):
        if resume:
            (cwd / "instruction.md").write_text("Write the comparison with gendiff into /app/out.txt.\n")
            (cwd / "environment" / "Dockerfile").write_text("FROM python:3.11-slim\nWORKDIR /srv\n")

    out, sessions, _ = _evolve(tmp_path, monkeypatch, "harder", KEPT, env=ON, author_edit=edit)
    assert [s["role"] for s in sessions] == ["author", "author", "verifier"]
    assert out["_help_check"] == {"help_lines": 3, "kept_before": 2, "kept_after": 0, "revised": True}


def test_a_failing_revision_takes_the_failure_path(tmp_path, monkeypatch):
    def edit(cwd, resume):
        if resume:
            (cwd / "run" / "checks.jsonl").write_text('{"verdict": "fail", "reward": 0.0}\n')

    with pytest.raises(ec.AgentValidationError, match="did not pass"):
        _evolve(tmp_path, monkeypatch, "harder", KEPT, env=ON, author_edit=edit)


def test_nothing_kept_records_without_a_turn(tmp_path, monkeypatch):
    out, sessions, _ = _evolve(tmp_path, monkeypatch, "harder", KEPT[2:], env=ON)
    assert [s["role"] for s in sessions] == ["author", "verifier"]
    assert out["_help_check"] == {"help_lines": 1, "kept_before": 0, "kept_after": 0, "revised": False}
    assert out["_v2new"]["gates"] == []
    out, _, _ = _evolve(tmp_path / "empty", monkeypatch, "harder", [], env=ON)
    assert out["_help_check"] == {"help_lines": 0, "kept_before": 0, "kept_after": 0, "revised": False}


def _strip(out):
    return {k: v for k, v in out.items() if k not in ("_session", "_verifier_session", "_seed_dir")}


@pytest.mark.parametrize("job,help_lines,env", [
    ("harder", KEPT, {}),  # flag off, even with lines on the task dict
    ("harder", KEPT, {"EVOLVE_HARDER_HELP_CHECK": "1", "EVOLVE_HIER_MEMORY": "1"}),  # no NO_HISTORY
    ("harder", None, ON),  # harder without easier lineage: nothing staged
    ("easier", KEPT, ON),  # easier jobs are untouched
])
def test_unaffected_runs_are_unchanged(tmp_path, monkeypatch, job, help_lines, env):
    out, sessions, checks = _evolve(tmp_path / "got", monkeypatch, job, help_lines, env=env)
    base = {k: v for k, v in env.items() if k != "EVOLVE_HARDER_HELP_CHECK"}
    ref, ref_sessions, ref_checks = _evolve(tmp_path / "ref", monkeypatch, job, None, env=base)
    assert "_help_check" not in out and "help_check" not in out["_v2new"]["gates"]
    assert [s["role"] for s in sessions] == [s["role"] for s in ref_sessions] == ["author", "verifier"]
    assert [trv._norm(s["prompt"], tmp_path / "got") for s in sessions] == [
        trv._norm(s["prompt"], tmp_path / "ref") for s in ref_sessions]
    assert checks == ref_checks
    assert {k: v for k, v in _strip(out).items() if not k.startswith("_harder_help")} == {
        k: v for k, v in _strip(ref).items()}
