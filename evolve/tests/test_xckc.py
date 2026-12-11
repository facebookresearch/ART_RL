# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""XCKC (default off): EVOLVE_HARDER_XCK_CALIB keeps everything EVOLVE_HARDER_CROSSCHECK does, appends the
CALIBRATE THE CROSS-CHECK block (EXPO's replay measurement, run/expose.md) and runs the EXPO gate (E1-E3) on harder
jobs: one revision turn, then accepted with the hits recorded. Requires CROSSCHECK; easier untouched."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import evolve_codex as ec  # noqa: E402
import evolve_ondella as eo  # noqa: E402
import rewriter_v2new as v2  # noqa: E402
import test_expose as te  # noqa: E402
import test_harder_escalate as he  # noqa: E402
import test_rewriter_v2new as trv  # noqa: E402
import test_xck as tx  # noqa: E402

FLAGS = (*te.FLAGS, "EVOLVE_HARDER_XCK_CALIB", "EVOLVE_EASIER_CTX9")
XCK = {"EVOLVE_HARDER_CROSSCHECK": "1"}
XCKC = {**XCK, "EVOLVE_HARDER_XCK_CALIB": "1"}


def _clean(monkeypatch, **env):
    monkeypatch.setenv("EVOLVE_REWRITER", "opus_short")
    for f in FLAGS:
        monkeypatch.delenv(f, raising=False)
    for k, v in env.items():
        monkeypatch.setenv(k, v)


def test_prompt_block_after_crosscheck(tmp_path, monkeypatch):
    hrw, erw = he._traces(tmp_path / "h", 1.0), he._traces(tmp_path / "e", 0.0)
    _clean(monkeypatch, **XCK)
    h_xck = v2._job_prompt(hrw, dict(he.TASK), "harder", 12, 12, 600, he.FMAP)
    e_xck = v2._job_prompt(erw, dict(he.TASK), "easier", 0, 12, 600, he.FMAP)
    _clean(monkeypatch, **XCKC)
    h_on = v2._job_prompt(hrw, dict(he.TASK), "harder", 12, 12, 600, he.FMAP)
    e_on = v2._job_prompt(erw, dict(he.TASK), "easier", 0, 12, 600, he.FMAP)
    cross = v2._CROSSCHECK.format(context=v2.so.STUDENT_CONTEXT)
    assert e_on == e_xck and h_on.count("CALIBRATE THE CROSS-CHECK.") == 1
    assert h_on.replace(v2._XCK_CALIB, "") == h_xck and cross + v2._XCK_CALIB in h_on
    assert "own sandbox" in v2._XCK_CALIB and "symptom: yes|no; grade <reward>" in v2._XCK_CALIB


def test_default_off_byte_identical(tmp_path, monkeypatch):
    hrw = he._traces(tmp_path / "h", 1.0)
    _clean(monkeypatch)
    off = v2._job_prompt(hrw, dict(he.TASK), "harder", 12, 12, 600, he.FMAP)
    _clean(monkeypatch, EVOLVE_HARDER_XCK_CALIB="0")
    assert v2._job_prompt(hrw, dict(he.TASK), "harder", 12, 12, 600, he.FMAP) == off
    assert "CALIBRATE THE CROSS-CHECK." not in off


def test_record_format_parses(tmp_path, monkeypatch):
    pkg = tx._pkg(tmp_path / "p", "Write the report to /app/out.txt.\n", {})
    _clean(monkeypatch, **XCKC)
    change = {"requirements_changed": False}
    assert v2._script_gate_hits("harder", None, pkg, None, change) == ["E1: run/expose.md does not exist"]
    (pkg / "run" / "expose.md").write_text(te._md(5))
    assert v2._script_gate_hits("harder", None, pkg, None, change) == []
    (pkg / "run" / "expose.md").write_text(te._md(0))
    assert v2._script_gate_hits("harder", None, pkg, None, change)[0].startswith("E2: k = 0")
    assert v2._script_gate_hits("easier", None, pkg, None, change) == []
    _clean(monkeypatch, **XCK)
    assert v2._script_gate_hits("harder", None, pkg, None, change) == []


def _evolve(tmp_path, monkeypatch, job, env, author_edit=None):
    rw, sessions, roles, checks, task = trv._run_v2(
        tmp_path, monkeypatch, job, change={"requirements_changed": False}, author_edit=author_edit)
    _clean(monkeypatch, **env)
    out = ec.evolve_agentic(rw, task, job)
    return out, sessions, roles


def test_gate_turn_then_recorded(tmp_path, monkeypatch):
    def edit(cwd, resume):
        (cwd / "instruction.md").write_text("Changed.\n")
        if resume:
            (cwd / "run" / "expose.md").write_text(te._md(4))

    out, sessions, roles = _evolve(tmp_path, monkeypatch, "harder", XCKC, edit)
    assert [s["role"] for s in sessions][:2] == ["author", "author"]
    assert "E1: run/expose.md does not exist" in sessions[1]["prompt"]
    assert out["_v2new"]["script_gate"]["after_fix"] == []
    assert v2._ROLE_RULE2_XCK in roles[0] and v2._ROLE_RULE5_XCK in roles[0] and v2._ROLE_RULE2 not in roles[0]
    assert "CROSS-CHECK, NOT A VISIBLE FAILURE." in sessions[0]["prompt"]
    assert "CALIBRATE THE CROSS-CHECK." in sessions[0]["prompt"]

    out, _, _ = _evolve(tmp_path / "b", monkeypatch, "harder", XCKC)
    assert out["_v2new"]["script_gate"]["after_fix"] == ["E1: run/expose.md does not exist"]


def test_xck_alone_has_no_gate(tmp_path, monkeypatch):
    out, _, _ = _evolve(tmp_path, monkeypatch, "harder", XCK)
    assert "script_gate" not in out["_v2new"]


def test_easier_untouched(tmp_path, monkeypatch):
    out, sessions, _ = _evolve(tmp_path / "a", monkeypatch, "easier", XCKC)
    ref, ref_sessions, _ = _evolve(tmp_path / "b", monkeypatch, "easier", XCK)
    assert "script_gate" not in out["_v2new"]
    assert [trv._norm(s["prompt"], tmp_path / "a") for s in sessions] == [
        trv._norm(s["prompt"], tmp_path / "b") for s in ref_sessions]


def test_requires_crosscheck(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="requires EVOLVE_HARDER_CROSSCHECK"):
        _evolve(tmp_path, monkeypatch, "harder", {"EVOLVE_HARDER_XCK_CALIB": "1"})


def test_expose_crosscheck_still_exclusive(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="alternatives"):
        _evolve(tmp_path, monkeypatch, "harder", {**XCKC, "EVOLVE_HARDER_EXPOSE": "1"})


def test_flag_logged():
    assert "EVOLVE_HARDER_XCK_CALIB" in eo.REWRITER_FLAGS
