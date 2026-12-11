# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""XCK (default off): EVOLVE_HARDER_CROSSCHECK replaces opus_short's harder rules 2 and 5 and adds the
CROSS-CHECK block; EVOLVE_EASIER_MISSING_FACT relaxes the easier pointer sentence and adds MISSING FACT;
EVOLVE_SCRIPT_GATE runs G1-G3 after the author's last passing check, gives one revision turn on a hit, and
accepts with the hits recorded."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import evolve_codex as ec  # noqa: E402
import evolve_ondella as eo  # noqa: E402
import rewriter_v2new as v2  # noqa: E402
import test_harder_escalate as he  # noqa: E402
import test_rewriter_v2new as trv  # noqa: E402

FLAGS = ("EVOLVE_HARDER_CROSSCHECK", "EVOLVE_EASIER_MISSING_FACT", "EVOLVE_SCRIPT_GATE", "EVOLVE_HARDER_CALIBRATE",
         "EVOLVE_HARDER_TRAP", "EVOLVE_HARDER_ESCALATE", "EVOLVE_HARDER_TWO_DECISIONS", "EVOLVE_DEEP_RESEARCH")
CROSSCHECK_MD = ("## Routine check -- attempt-01.jsonl `wc -l out.csv` -> 15\n## Cross-check -- per-region counts\n"
                 "## Change type -- (a) stale index\n## Context -- unchanged\n")


def _clean(monkeypatch, rewriter="opus_short", **env):
    monkeypatch.setenv("EVOLVE_REWRITER", rewriter)
    for f in FLAGS:
        monkeypatch.delenv(f, raising=False)
    for k, v in env.items():
        monkeypatch.setenv(k, v)


def test_role_rules_exist_verbatim():
    text = v2.OPUS_SHORT_SPEC.read_text()
    for old in (v2._ROLE_RULE2, v2._ROLE_RULE5, v2._ROLE_EASIER_POINTER):
        assert text.count(old) == 1


@pytest.mark.parametrize("job", ["harder", "easier"])
def test_prompt_blocks_only_with_their_flag(tmp_path, monkeypatch, job):
    _clean(monkeypatch)
    rw = he._traces(tmp_path, 1.0 if job == "harder" else 0.0)
    solved = 12 if job == "harder" else 0
    off = v2._job_prompt(rw, dict(he.TASK), job, solved, 12, 600, he.FMAP)
    _clean(monkeypatch, EVOLVE_HARDER_CROSSCHECK="1", EVOLVE_EASIER_MISSING_FACT="1", EVOLVE_SCRIPT_GATE="1")
    on = v2._job_prompt(rw, dict(he.TASK), job, solved, 12, 600, he.FMAP)
    if job == "harder":
        block = v2._CROSSCHECK.format(context=v2.so.STUDENT_CONTEXT)
        assert on.count("CROSS-CHECK, NOT A VISIBLE FAILURE.") == 1 and "MISSING FACT." not in on
        assert "{" not in block
    else:
        block = v2._MISSING_FACT
        assert on.count("MISSING FACT.") == 1 and "CROSS-CHECK" not in on
    assert on.replace(block, "") == off


def _pkg(root: Path, instruction: str, env: dict[str, str]) -> Path:
    (root / "environment").mkdir(parents=True)
    (root / "run").mkdir()
    (root / "instruction.md").write_text(instruction)
    for rel, text in env.items():
        (root / "environment" / rel).write_text(text)
    return root


def test_g1(tmp_path):
    seed = _pkg(tmp_path / "s", "Summarise sales per region into /app/out.csv.\n", {"Dockerfile": "FROM py\n"})
    pkg = _pkg(tmp_path / "p", "Summarise sales per region into /app/out.csv.\nNote: stale_index.db may be old.\n",
               {"Dockerfile": "FROM py\nCOPY stale_index.db /app/\n", "stale_index.db": "x\n"})
    hits = v2._g1_hits(seed, pkg, requirements_changed=False)
    assert len(hits) == 1 and "stale_index.db" in hits[0]
    quiet = _pkg(tmp_path / "q", "Summarise sales per region into /app/out.csv.\n",
                 {"Dockerfile": "FROM py\nCOPY stale_index.db /app/\n", "stale_index.db": "x\n"})
    assert v2._g1_hits(seed, quiet, requirements_changed=False) == []
    long = _pkg(tmp_path / "l", "Summarise sales per region into /app/out.csv.\nA.\nB.\nC.\n", {"Dockerfile": "FROM py\n"})
    assert len(v2._g1_hits(seed, long, requirements_changed=False)) == 1
    assert v2._g1_hits(seed, long, requirements_changed=True) == []
    assert v2._g1_hits(None, pkg, requirements_changed=False) == []


def test_g2_and_g3(tmp_path, monkeypatch):
    pkg = _pkg(tmp_path / "p", "x\n", {})
    (pkg / "run" / "change.json").write_text(json.dumps({"change": "region gets a trailing space", "requirements_changed": False}))
    stdout = tmp_path / "stdout.txt"
    stdout.write_text(json.dumps({"type": "result", "result": "The stray row is visible if a student looks closely."}) + "\n")
    session = SimpleNamespace(stdout=stdout)
    assert v2._g2_hits(session, pkg) == ["G2: your summary or run/change.json describes the failure as: visible"]
    stdout.write_text(json.dumps({"type": "result", "result": "The totals still agree."}) + "\n")
    assert v2._g2_hits(session, pkg) == []
    assert v2._g2_hits(SimpleNamespace(stdout=tmp_path / "missing"), pkg) == []
    _clean(monkeypatch)
    assert v2._g3_hits("harder", pkg) == []


def test_g3_records(tmp_path, monkeypatch):
    pkg = _pkg(tmp_path / "p", "x\n", {})
    _clean(monkeypatch, EVOLVE_HARDER_CROSSCHECK="1", EVOLVE_EASIER_MISSING_FACT="1")
    assert v2._g3_hits("harder", pkg) == ["G3: run/crosscheck.md does not exist"]
    (pkg / "run" / "crosscheck.md").write_text("## Routine check -- a\n## Cross-check -- b\n")
    assert v2._g3_hits("harder", pkg) == ["G3: run/crosscheck.md lacks section(s): ## Change type, ## Context"]
    (pkg / "run" / "crosscheck.md").write_text(CROSSCHECK_MD)
    assert v2._g3_hits("harder", pkg) == []
    (pkg / "run" / "missing-fact.md").write_text("## Stuck\nstep 4\n## Missing -- the CSV delimiter\n## Change\nstated\n")
    assert v2._g3_hits("easier", pkg) == []


def _evolve(tmp_path, monkeypatch, job, env, author_edit=None):
    rw, sessions, roles, checks, task = trv._run_v2(
        tmp_path, monkeypatch, job, change={"requirements_changed": True}, author_edit=author_edit)
    _clean(monkeypatch, **env)
    out = ec.evolve_agentic(rw, task, job)
    return out, sessions, roles, rw


def test_gate_hit_gets_one_turn_then_recorded(tmp_path, monkeypatch):
    def edit(cwd, resume):
        if resume:
            (cwd / "run" / "crosscheck.md").write_text(CROSSCHECK_MD)

    env = {"EVOLVE_HARDER_CROSSCHECK": "1", "EVOLVE_SCRIPT_GATE": "1"}
    out, sessions, roles, rw = _evolve(tmp_path, monkeypatch, "harder", env, edit)
    assert [s["role"] for s in sessions] == ["author", "author", "verifier"]
    assert sessions[1]["prompt"].startswith("Before this rewrite is accepted, a script check flagged it:")
    assert "G3: run/crosscheck.md does not exist" in sessions[1]["prompt"]
    assert out["_v2new"]["gates"] == ["script_gate"]
    assert out["_v2new"]["script_gate"]["after_fix"] == []
    assert v2._ROLE_RULE2_XCK in roles[0] and v2._ROLE_RULE2 not in roles[0]
    assert "CROSS-CHECK, NOT A VISIBLE FAILURE." in sessions[0]["prompt"]


def test_hit_after_the_turn_is_accepted(tmp_path, monkeypatch):
    env = {"EVOLVE_HARDER_CROSSCHECK": "1", "EVOLVE_SCRIPT_GATE": "1"}
    out, sessions, _, _ = _evolve(tmp_path, monkeypatch, "harder", env)
    assert [s["role"] for s in sessions] == ["author", "author", "verifier"]
    assert out["_v2new"]["script_gate"]["after_fix"] == ["G3: run/crosscheck.md does not exist"]


def test_flags_off_unchanged(tmp_path, monkeypatch):
    out, sessions, roles, _ = _evolve(tmp_path / "a", monkeypatch, "harder", {})
    ref, ref_sessions, ref_roles, _ = _evolve(tmp_path / "b", monkeypatch, "harder", {})
    assert "script_gate" not in out["_v2new"] and out["_v2new"]["gates"] == []
    assert v2._ROLE_RULE2 in roles[0]
    assert [trv._norm(s["prompt"], tmp_path / "a") for s in sessions] == [
        trv._norm(s["prompt"], tmp_path / "b") for s in ref_sessions]


def test_flags_logged():
    assert {"EVOLVE_HARDER_CROSSCHECK", "EVOLVE_EASIER_MISSING_FACT", "EVOLVE_SCRIPT_GATE"} <= set(eo.REWRITER_FLAGS)
