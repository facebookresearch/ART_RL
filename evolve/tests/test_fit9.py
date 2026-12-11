# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""FIT9 (default off): EVOLVE_EASIER_FIT9 adds the FIT9 block and a WEAK-guard note to easier prompts, relaxes the
easier pointer sentence, and runs the FIT9 gate (run/fit.md sections; checker-only change on a missing fact): one
revision turn, then accepted with the hits recorded. Harder jobs are untouched."""

from __future__ import annotations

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

FLAGS = (*tx.FLAGS, "EVOLVE_EASIER_FIT9", "EVOLVE_EASIER_WEAK_GUARD")
FIT_MD = "## Class -- never reached the fact: attempt-01 turn 7\n## Change -- doc excerpt in the image\n## Output -- one line\n"


def _clean(monkeypatch, **env):
    monkeypatch.setenv("EVOLVE_REWRITER", "opus_short")
    for f in FLAGS:
        monkeypatch.delenv(f, raising=False)
    for k, v in env.items():
        monkeypatch.setenv(k, v)


def test_role_sentence_exists():
    assert v2.OPUS_SHORT_SPEC.read_text().count(v2._ROLE_EASIER_POINTER) == 1


@pytest.mark.parametrize("guard", ["0", "1"])
def test_prompt_only_on_easier(tmp_path, monkeypatch, guard):
    _clean(monkeypatch, EVOLVE_EASIER_WEAK_GUARD=guard)
    erw, hrw = he._traces(tmp_path / "e", 0.0), he._traces(tmp_path / "h", 1.0)
    e_off = v2._job_prompt(erw, dict(he.TASK), "easier", 0, 12, 600, he.FMAP)
    h_off = v2._job_prompt(hrw, dict(he.TASK), "harder", 12, 12, 600, he.FMAP)
    _clean(monkeypatch, EVOLVE_EASIER_WEAK_GUARD=guard, EVOLVE_EASIER_FIT9="1")
    e_on = v2._job_prompt(erw, dict(he.TASK), "easier", 0, 12, 600, he.FMAP)
    h_on = v2._job_prompt(hrw, dict(he.TASK), "harder", 12, 12, 600, he.FMAP)
    assert h_on == h_off and e_on.count("FIT9: FIT THE CHANGE") == 1
    stripped = e_on.replace(v2._FIT9, "").replace(v2._WEAK_FIT9, "")
    assert stripped == e_off and (v2._WEAK_FIT9 in e_on) == (guard == "1")


def _pkg(root, instruction, env):
    return tx._pkg(root, instruction, env)


def test_fit9_hits(tmp_path):
    seed = _pkg(tmp_path / "s", "Fix the server.\n", {"Dockerfile": "FROM py\n"})
    pkg = _pkg(tmp_path / "p", "Fix the server.\n", {"Dockerfile": "FROM py\n", "check_server.py": "print('PASS')\n"})
    assert v2._fit9_hits(seed, pkg) == ["F1: run/fit.md does not exist"]
    (pkg / "run" / "fit.md").write_text("## Class -- x\n")
    assert v2._fit9_hits(seed, pkg) == ["F1: run/fit.md lacks section(s): ## Change, ## Output"]
    (pkg / "run" / "fit.md").write_text(FIT_MD)
    assert v2._fit9_hits(seed, pkg) == ["F2: the class is a missing fact, but the change only adds checker/compare scripts: check_server.py"]
    (pkg / "environment" / "MANUAL.txt").write_text("receivepack\n")
    assert v2._fit9_hits(seed, pkg) == []
    (pkg / "run" / "fit.md").write_text(FIT_MD.replace("never reached the fact", "ran out of context"))
    (pkg / "environment" / "MANUAL.txt").unlink()
    assert v2._fit9_hits(seed, pkg) == []


def _evolve(tmp_path, monkeypatch, job, env, author_edit=None):
    rw, sessions, roles, checks, task = trv._run_v2(
        tmp_path, monkeypatch, job, change={"requirements_changed": True}, author_edit=author_edit)
    _clean(monkeypatch, **env)
    out = ec.evolve_agentic(rw, task, job)
    return out, sessions, roles


def test_gate_turn_then_recorded(tmp_path, monkeypatch):
    def edit(cwd, resume):
        if resume:
            (cwd / "run" / "fit.md").write_text(FIT_MD.replace("never reached the fact", "died at the step"))

    out, sessions, roles = _evolve(tmp_path, monkeypatch, "easier", {"EVOLVE_EASIER_FIT9": "1"}, edit)
    assert [s["role"] for s in sessions] == ["author", "author", "verifier"]
    assert "F1: run/fit.md does not exist" in sessions[1]["prompt"]
    assert out["_v2new"]["gates"] == ["script_gate"] and out["_v2new"]["script_gate"]["after_fix"] == []
    assert v2._ROLE_EASIER_POINTER_FIT9 in roles[0] and "FIT9: FIT THE CHANGE" in sessions[0]["prompt"]
    out, sessions, _ = _evolve(tmp_path / "b", monkeypatch, "easier", {"EVOLVE_EASIER_FIT9": "1"})
    assert out["_v2new"]["script_gate"]["after_fix"] == ["F1: run/fit.md does not exist"]


def test_harder_untouched(tmp_path, monkeypatch):
    out, sessions, roles = _evolve(tmp_path / "a", monkeypatch, "harder", {"EVOLVE_EASIER_FIT9": "1"})
    ref, ref_sessions, ref_roles = _evolve(tmp_path / "b", monkeypatch, "harder", {})
    assert [s["role"] for s in sessions] == [s["role"] for s in ref_sessions]
    assert "script_gate" not in out["_v2new"]
    assert [trv._norm(s["prompt"], tmp_path / "a") for s in sessions] == [
        trv._norm(s["prompt"], tmp_path / "b") for s in ref_sessions]


def test_exclusive_with_missing_fact(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="alternatives"):
        _evolve(tmp_path, monkeypatch, "easier", {"EVOLVE_EASIER_FIT9": "1", "EVOLVE_EASIER_MISSING_FACT": "1"})


def test_flag_logged():
    assert "EVOLVE_EASIER_FIT9" in eo.REWRITER_FLAGS
