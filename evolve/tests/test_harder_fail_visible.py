# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""EVOLVE_HARDER_FAIL_VISIBLE (S6FV; default off): S6DBL's gate V (bold_guard.py) on the
S6DR line, without the bold level and without gate X: the prompt gains the visible-check paragraph after STATED
CLASSES ONLY (DEEP_REQ still after it); after the replay gate the passing finals are graded by the `Visible check:`
commands only, one revision turn when none fails them (or the reference fails them), then recorded. Off: S6DR's
prompt and no gate."""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import bold_guard as bg  # noqa: E402
import evolve_ondella as eo  # noqa: E402
import grader_replay  # noqa: E402
import rewriter_v2new as v2  # noqa: E402
import test_harder_escalate as he  # noqa: E402
import test_xck as tx  # noqa: E402

S6DR = ("EVOLVE_HARDER_CROSSCHECK", "EVOLVE_HARDER_STATED_ONLY", "EVOLVE_HARDER_DEEP_REQ", "EVOLVE_HARDER_CLASS_K")


def _prompt(tmp_path, monkeypatch, fv, on=S6DR):
    tx._clean(monkeypatch)
    for f in S6DR + ("EVOLVE_HARDER_FAIL_VISIBLE", "EVOLVE_HARDER_BOLD_GUARD"):
        monkeypatch.delenv(f, raising=False)
    for f in on:
        monkeypatch.setenv(f, "1")
    if fv is not None:
        monkeypatch.setenv("EVOLVE_HARDER_FAIL_VISIBLE", fv)
    return v2._job_prompt(he._traces(tmp_path, 1.0), dict(he.TASK), "harder", 12, 12, 600, he.FMAP)


# ---- prompt -----------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("on", [S6DR, ("EVOLVE_HARDER_STATED_ONLY",), ()])
def test_off_is_unchanged(tmp_path, monkeypatch, on):
    base = _prompt(tmp_path / "base", monkeypatch, None, on)
    assert _prompt(tmp_path / "zero", monkeypatch, "0", on) == base
    monkeypatch.setenv("EVOLVE_HARDER_BOLD_GUARD", "1")  # S6DBL's flag does nothing here
    assert v2._job_prompt(he._traces(tmp_path / "bg", 1.0), dict(he.TASK), "harder", 12, 12, 600, he.FMAP) == base


def test_on_adds_only_the_paragraph_after_stated_only(tmp_path, monkeypatch):
    base = _prompt(tmp_path / "base", monkeypatch, None)
    on = _prompt(tmp_path / "on", monkeypatch, "1")
    assert on.count(v2._FAIL_VISIBLE) == 1 and on.replace(v2._FAIL_VISIBLE, "", 1) == base
    i = on.index(v2._FAIL_VISIBLE)
    assert on[:i].endswith(v2._STATED_ONLY) and on[i + len(v2._FAIL_VISIBLE):].startswith(v2._DEEP_REQ)
    # TB classes on, stated-only off: the paragraph still goes in, once
    tb = ("EVOLVE_HARDER_CROSSCHECK", "EVOLVE_HARDER_CLASS_K")
    base2 = _prompt(tmp_path / "b2", monkeypatch, None, tb)
    on2 = _prompt(tmp_path / "o2", monkeypatch, "1", tb)
    assert on2.count(v2._FAIL_VISIBLE) == 1 and on2.replace(v2._FAIL_VISIBLE, "", 1) == base2


def test_easier_untouched(tmp_path, monkeypatch):
    tx._clean(monkeypatch)
    easier = he._traces(tmp_path / "e", 0.0)
    base = v2._job_prompt(easier, dict(he.TASK), "easier", 0, 12, 600, he.FMAP)
    monkeypatch.setenv("EVOLVE_HARDER_FAIL_VISIBLE", "1")
    assert v2._job_prompt(easier, dict(he.TASK), "easier", 0, 12, 600, he.FMAP) == base


def test_text_and_flag():
    for k in ("Visible check:", "one command reveals and a", "substantive change", "at least\n  one final must fail"):
        assert k in v2._FAIL_VISIBLE
    for k in ("{hits}", "(a) make it discoverable", "(b) do NOT turn it into a pit", "substantive change"):
        assert k in v2._FAIL_VISIBLE_HIT
    assert "budget" not in v2._FAIL_VISIBLE and "budget" not in v2._FAIL_VISIBLE_HIT  # gate X is not ported
    assert all(len(line) <= 118 for line in v2._FAIL_VISIBLE.splitlines())
    assert "EVOLVE_HARDER_FAIL_VISIBLE" in eo.REWRITER_FLAGS


# ---- bold_guard.run as used here: V gated, X recorded only ------------------------------------------------------


def _gpkg(tmp_path, lines=(), instruction="Write /app/out.txt.\n"):
    pkg = tmp_path / "pkg"
    for d in ("run", "tests", "solution", "environment", "traces"):
        (pkg / d).mkdir(parents=True, exist_ok=True)
    (pkg / "run" / "class.md").write_text("Chosen: Q\n" + "".join(line + "\n" for line in lines))
    (pkg / "instruction.md").write_text(instruction)
    (pkg / "tests" / "test.sh").write_text("hidden grader\n")
    (pkg / "solution" / "solve.sh").write_text("echo ref\n")
    return pkg


def _fake(monkeypatch, verdicts):
    monkeypatch.setattr(grader_replay, "actions_from_record", lambda p: [{"final": p.name}])

    def stage(base, dest, *, solution_dir=None, actions=None):
        shutil.copytree(base, dest)
        (dest / "who").write_text(actions[0]["final"])
        return dest

    monkeypatch.setattr(grader_replay, "stage_package", stage)
    seen = []

    def probe(work, resources=None, pretest_file=None):
        who = (work / "who").read_text() if (work / "who").exists() else "reference"
        seen.append((who, (work / "tests" / "test.sh").read_text()))
        return verdicts[who]
    return probe, seen


def _rewrite(tmp_path, lines, n_finals):
    pkg = _gpkg(tmp_path, lines)
    traces = tmp_path / "traces"
    traces.mkdir()
    for i in range(n_finals):
        (traces / f"attempt-0{i + 1}.jsonl").write_text("{}\n")

    class RW:
        package = pkg
        path = tmp_path
        pretest = tmp_path / "missing-pretest"
    RW.traces = traces
    return RW


REF_BIG = {"ok": True, "stage": "daytona_oracle", "reward": 1.0,
           "transcript": [{"prompt": "o" * 140000, "response": "{}"}]}
FAIL = {"ok": False, "stage": "daytona_oracle", "reward": 0.0, "tail": "visible check 1 failed: exit 1"}
PASS = {"ok": True, "stage": "daytona_oracle", "reward": 1.0}


def test_run_keeps_v_drops_x(tmp_path, monkeypatch):
    import feedback_loop as fb  # noqa: PLC0415
    monkeypatch.setattr(v2, "_passing_attempts", lambda traces: sorted(traces.glob("attempt-*.jsonl")))
    rw = _rewrite(tmp_path / "a", ["Visible check: python3 /app/check.py"], 2)
    probe, seen = _fake(monkeypatch, {"reference": REF_BIG, "attempt-01.jsonl": PASS, "attempt-02.jsonl": FAIL})
    monkeypatch.setattr(fb, "daytona_probe", probe)
    out = v2._fail_visible_run(rw, {}, "1")
    assert out["hits"] == [] and out["finals_failing_visible"] == 1
    assert [h[:3] for h in out["context_hits_not_gated"]] == ["X1:"]  # over budget: recorded, not gated
    assert len(seen) == 3 and all("python3 /app/check.py" in sh and "hidden grader" not in sh for _, sh in seen)
    rw = _rewrite(tmp_path / "b", ["Visible check: python3 /app/check.py"], 2)
    probe, _ = _fake(monkeypatch, {"reference": REF_BIG, "attempt-01.jsonl": PASS, "attempt-02.jsonl": PASS})
    monkeypatch.setattr(fb, "daytona_probe", probe)
    out = v2._fail_visible_run(rw, {}, "1")
    assert out["hits"] == ["V3: all 2 replayed passing final(s) pass every visible check"]
    rw = _rewrite(tmp_path / "c", [], 1)
    probe, _ = _fake(monkeypatch, {"reference": PASS})
    monkeypatch.setattr(fb, "daytona_probe", probe)
    assert v2._fail_visible_run(rw, {}, "1")["hits"] == ["V0: run/class.md has no `Visible check:` line"]


def test_visible_test_sh_is_bold_guards():
    sh = bg.visible_test_sh(["python3 /app/check.py"])
    assert "python3 /app/check.py" in sh and "reward.txt" in sh


# ---- Gate FV wiring ---------------------------------------------------------------------------------------------


def _gate_evolve(tmp_path, monkeypatch, results, on=True):
    import evolve_codex as ec  # noqa: PLC0415
    import test_rewriter_v2new as trv  # noqa: PLC0415
    rw, sessions, _, _, task = trv._run_v2(tmp_path, monkeypatch, "harder", change={"requirements_changed": True})
    monkeypatch.setenv("EVOLVE_REWRITER", "v2new")
    monkeypatch.setattr(v2, "_harder_fail_visible", lambda: on)
    calls = []

    def fake(rewrite, task, tag):
        calls.append(tag)
        return results[len(calls) - 1]

    monkeypatch.setattr(v2, "_fail_visible_run", fake)
    return ec.evolve_agentic(rw, task, "harder"), sessions, calls, rw


def test_gate_one_turn_then_recorded(tmp_path, monkeypatch):
    out, sessions, calls, rw = _gate_evolve(tmp_path, monkeypatch, [{"hits": ["V3: all 8 replayed"]},
                                                                    {"hits": ["V3: still"]}])
    assert calls == ["1", "2"] and [s["role"] for s in sessions] == ["author", "author", "verifier"]
    assert "V3: all 8 replayed" in sessions[1]["prompt"] and "(b) do NOT turn it into a pit" in sessions[1]["prompt"]
    assert out["_v2new"]["gates"] == ["fail_visible"]
    assert out["_v2new"]["fail_visible"] == {"first": ["V3: all 8 replayed"], "after_fix": ["V3: still"]}
    saved = json.loads((rw.package.parent / "fail-visible.json").read_text())
    assert saved["first"]["hits"] == ["V3: all 8 replayed"]


def test_gate_clean_and_off(tmp_path, monkeypatch):
    out, sessions, calls, _ = _gate_evolve(tmp_path / "a", monkeypatch, [{"hits": []}])
    assert calls == ["1"] and [s["role"] for s in sessions] == ["author", "verifier"] and out["_v2new"]["gates"] == []
    out, sessions, calls, _ = _gate_evolve(tmp_path / "b", monkeypatch, [], on=False)
    assert calls == [] and "fail_visible" not in out["_v2new"]
