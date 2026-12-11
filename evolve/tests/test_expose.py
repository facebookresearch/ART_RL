# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""EXPO (default off): EVOLVE_HARDER_EXPOSE replaces opus_short's harder rules 2 and 5, adds the EXPOSURE block
(the author replays >= 6 passing attempts in its own sandbox and records k), and runs the EXPO gate (E1 record, E2
2 <= k <= 9, E3 instruction-grounded quotes): one revision turn, then accepted with the hits recorded. Easier untouched."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import evolve_codex as ec  # noqa: E402
import evolve_ondella as eo  # noqa: E402
import rewriter_v2new as v2  # noqa: E402
import test_harder_escalate as he  # noqa: E402
import test_rewriter_v2new as trv  # noqa: E402
import test_xck as tx  # noqa: E402

FLAGS = (*tx.FLAGS, "EVOLVE_HARDER_EXPOSE", "EVOLVE_EASIER_FIT9")


def _md(k, n=6, symptom="yes"):
    rows = "".join(f"- attempt-0{i}.jsonl: `pytest -q` -> symptom: {symptom if i % 2 else 'no'}; grade 0.0\n" for i in range(1, n + 1))
    return rows + f"k = {k}\n"


def _clean(monkeypatch, **env):
    monkeypatch.setenv("EVOLVE_REWRITER", "opus_short")
    for f in FLAGS:
        monkeypatch.delenv(f, raising=False)
    for k, v in env.items():
        monkeypatch.setenv(k, v)


def test_prompt_only_on_harder(tmp_path, monkeypatch):
    _clean(monkeypatch)
    hrw, erw = he._traces(tmp_path / "h", 1.0), he._traces(tmp_path / "e", 0.0)
    h_off = v2._job_prompt(hrw, dict(he.TASK), "harder", 12, 12, 600, he.FMAP)
    e_off = v2._job_prompt(erw, dict(he.TASK), "easier", 0, 12, 600, he.FMAP)
    _clean(monkeypatch, EVOLVE_HARDER_EXPOSE="1")
    h_on = v2._job_prompt(hrw, dict(he.TASK), "harder", 12, 12, 600, he.FMAP)
    e_on = v2._job_prompt(erw, dict(he.TASK), "easier", 0, 12, 600, he.FMAP)
    assert e_on == e_off and h_on.count("EXPOSURE, CALIBRATED.") == 1 and h_on.replace(v2._EXPOSE, "") == h_off
    assert "own sandbox" in v2._EXPOSE


def test_expose_hits(tmp_path):
    pkg = tx._pkg(tmp_path / "p", "Write the report to /app/out.txt.\n", {})
    assert v2._expose_hits(pkg, {"requirements_changed": False}) == ["E1: run/expose.md does not exist"]
    (pkg / "run" / "expose.md").write_text(_md(4, n=4))
    assert v2._expose_hits(pkg, {"requirements_changed": False})[0].startswith("E1: run/expose.md has 4 replay line(s)")
    (pkg / "run" / "expose.md").write_text(_md(6))
    assert v2._expose_hits(pkg, {"requirements_changed": False}) == []
    (pkg / "run" / "expose.md").write_text(_md(0))
    assert v2._expose_hits(pkg, {"requirements_changed": False})[0].startswith("E2: k = 0")
    (pkg / "run" / "expose.md").write_text(_md(12))
    assert v2._expose_hits(pkg, {"requirements_changed": False})[0].startswith("E2: k = 12")
    (pkg / "run" / "expose.md").write_text(_md(5))
    (pkg / "run" / "checked-behaviours.json").write_text(json.dumps([{"behaviour": "b", "quote": "Write the report to /app/out.txt."}]))
    assert v2._expose_hits(pkg, {"requirements_changed": True}) == []
    (pkg / "run" / "checked-behaviours.json").write_text(json.dumps([{"behaviour": "b", "quote": "Use version 1.0.0."}]))
    assert v2._expose_hits(pkg, {"requirements_changed": True})[0].startswith("E3:")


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
            (cwd / "run" / "expose.md").write_text(_md(5))

    out, sessions, roles = _evolve(tmp_path, monkeypatch, "harder", {"EVOLVE_HARDER_EXPOSE": "1"}, edit)
    assert [s["role"] for s in sessions][:2] == ["author", "author"]
    assert "E1: run/expose.md does not exist" in sessions[1]["prompt"]
    assert out["_v2new"]["script_gate"]["after_fix"] == []
    assert v2._ROLE_RULE2_EXPO in roles[0] and v2._ROLE_RULE2 not in roles[0]

    def edit0(cwd, resume):
        (cwd / "instruction.md").write_text("Changed.\n")
        (cwd / "run" / "expose.md").write_text(_md(0))

    out, sessions, _ = _evolve(tmp_path / "b", monkeypatch, "harder", {"EVOLVE_HARDER_EXPOSE": "1"}, edit0)
    assert out["_v2new"]["script_gate"]["after_fix"][0].startswith("E2: k = 0")


def test_easier_untouched(tmp_path, monkeypatch):
    out, sessions, _ = _evolve(tmp_path / "a", monkeypatch, "easier", {"EVOLVE_HARDER_EXPOSE": "1"})
    ref, ref_sessions, _ = _evolve(tmp_path / "b", monkeypatch, "easier", {})
    assert "script_gate" not in out["_v2new"]
    assert [trv._norm(s["prompt"], tmp_path / "a") for s in sessions] == [
        trv._norm(s["prompt"], tmp_path / "b") for s in ref_sessions]


def test_exclusive_with_crosscheck(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="alternatives"):
        _evolve(tmp_path, monkeypatch, "harder", {"EVOLVE_HARDER_EXPOSE": "1", "EVOLVE_HARDER_CROSSCHECK": "1"})


def test_flag_logged():
    assert "EVOLVE_HARDER_EXPOSE" in eo.REWRITER_FLAGS
