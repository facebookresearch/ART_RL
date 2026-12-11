# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""CTX9 (default off): EVOLVE_EASIER_CTX9 appends the measured context-limit share of the failed attempts after
FIT9 and, when it is at least half, adds C1-C3 to the FIT9 gate (Class names context, <= 2 added instruction lines,
Output gives a number). Requires FIT9; harder untouched."""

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
import test_fit9 as tf  # noqa: E402
import test_harder_escalate as he  # noqa: E402
import test_rewriter_v2new as trv  # noqa: E402
import test_xckc as txc  # noqa: E402

FIT9 = {"EVOLVE_EASIER_FIT9": "1"}
CTX9 = {**FIT9, "EVOLVE_EASIER_CTX9": "1"}
FIT_CTX = ("## Class -- ran out of context: attempt-01 turn 30\n## Change -- capped the build log\n"
           "## Output -- 48213 bytes before, 1210 after\n")


def _clean(monkeypatch, **env):
    txc._clean(monkeypatch, **env)


def _ends(traces: Path, ends: list[str], reward: float = 0.0) -> None:
    for p in traces.glob("attempt-*.jsonl"):
        p.unlink()
    for i, end in enumerate(ends):
        (traces / f"attempt-{i:02d}.jsonl").write_text(
            json.dumps({"reward": reward, "finish_reason": end}) + "\n" + json.dumps({"turn": 1}) + "\n")


def test_counts(tmp_path):
    t = tmp_path / "traces"
    t.mkdir()
    _ends(t, ["hit_context_limit"] * 3 + ["submit", "hit_time_budget"])
    (t / "attempt-90.jsonl").write_text("not json\n")
    (t / "attempt-91.jsonl").write_text("")
    (t / "attempt-92.jsonl").write_text(json.dumps({"reward": 1.0, "finish_reason": "hit_context_limit"}) + "\n")
    (t / "attempt-93.jsonl").write_text(json.dumps({"infra_failed": True, "finish_reason": "hit_context_limit"}) + "\n")
    assert v2._ctx9_counts(t) == (3, 7)
    assert v2._ctx9_counts(tmp_path / "missing") == (0, 0)


def test_prompt_only_on_easier(tmp_path, monkeypatch):
    erw, hrw = he._traces(tmp_path / "e", 0.0), he._traces(tmp_path / "h", 1.0)
    _ends(erw.traces, ["hit_context_limit"] * 8 + ["submit"] * 4)
    _clean(monkeypatch, **FIT9)
    e_off = v2._job_prompt(erw, dict(he.TASK), "easier", 0, 12, 600, he.FMAP)
    h_off = v2._job_prompt(hrw, dict(he.TASK), "harder", 12, 12, 600, he.FMAP)
    _clean(monkeypatch, **CTX9)
    e_on = v2._job_prompt(erw, dict(he.TASK), "easier", 0, 12, 600, he.FMAP)
    h_on = v2._job_prompt(hrw, dict(he.TASK), "harder", 12, 12, 600, he.FMAP)
    block = v2._CTX9_HEAD.format(n_ctx=8, n_fail=12) + v2._CTX9_BOUND
    assert h_on == h_off and e_on.count("CTX9: CONTEXT MEASURED.") == 1
    assert v2._FIT9 + block in e_on and e_on.replace(block, "") == e_off
    assert "8 of 12 failed attempts ended at the context limit" in " ".join(e_on.split())


def test_prompt_under_half(tmp_path, monkeypatch):
    erw = he._traces(tmp_path / "e", 0.0)
    _ends(erw.traces, ["hit_context_limit"] * 5 + ["submit"] * 7)
    _clean(monkeypatch, **CTX9)
    e_on = v2._job_prompt(erw, dict(he.TASK), "easier", 0, 12, 600, he.FMAP)
    assert v2._CTX9_HEAD.format(n_ctx=5, n_fail=12) + v2._CTX9_FREE in e_on and v2._CTX9_BOUND not in e_on


def test_default_off_byte_identical(tmp_path, monkeypatch):
    erw = he._traces(tmp_path / "e", 0.0)
    _clean(monkeypatch)
    off = v2._job_prompt(erw, dict(he.TASK), "easier", 0, 12, 600, he.FMAP)
    _clean(monkeypatch, EVOLVE_EASIER_CTX9="0")
    assert v2._job_prompt(erw, dict(he.TASK), "easier", 0, 12, 600, he.FMAP) == off and "CTX9" not in off


def test_ctx9_hits(tmp_path):
    t = tmp_path / "traces"
    t.mkdir()
    _ends(t, ["hit_context_limit"] * 6 + ["submit"] * 6)
    seed = tf._pkg(tmp_path / "s", "Fix the server.\n", {})
    pkg = tf._pkg(tmp_path / "p", "Fix the server.\n", {})
    (pkg / "run" / "fit.md").write_text(FIT_CTX)
    assert v2._ctx9_hits(seed, pkg, t) == []
    (pkg / "run" / "fit.md").write_text(FIT_CTX.replace("ran out of context", "never reached the fact"))
    assert v2._ctx9_hits(seed, pkg, t)[0].startswith("C1: 6 of 12 failed attempts")
    (pkg / "run" / "fit.md").write_text(FIT_CTX.replace("48213 bytes before, 1210 after", "much less"))
    assert v2._ctx9_hits(seed, pkg, t)[0].startswith("C3:")
    (pkg / "run" / "fit.md").write_text(FIT_CTX)
    (pkg / "instruction.md").write_text("Fix the server.\nA.\nB.\n")
    assert v2._ctx9_hits(seed, pkg, t) == []
    (pkg / "instruction.md").write_text("Fix the server.\nA.\n\nB.\nC.\n")
    assert v2._ctx9_hits(seed, pkg, t) == ["C2: 3 lines were added to instruction.md (at most 2 on a context-bound task)"]
    _ends(t, ["hit_context_limit"] * 5 + ["submit"] * 7)
    assert v2._ctx9_hits(seed, pkg, t) == []


def _evolve(tmp_path, monkeypatch, env, ends, author_edit=None):
    rw, sessions, roles, checks, task = trv._run_v2(
        tmp_path, monkeypatch, "easier", change={"requirements_changed": True}, author_edit=author_edit)
    _ends(rw.traces, ends)
    _clean(monkeypatch, **env)
    out = ec.evolve_agentic(rw, task, "easier")
    return out, sessions


def test_gate_turn_then_recorded(tmp_path, monkeypatch):
    def edit(cwd, resume):
        (cwd / "run" / "fit.md").write_text(FIT_CTX if resume else tf.FIT_MD)

    bound = ["hit_context_limit"] * 9 + ["submit"] * 3
    out, sessions = _evolve(tmp_path, monkeypatch, CTX9, bound, edit)
    assert [s["role"] for s in sessions] == ["author", "author", "verifier"]
    assert "C1: 9 of 12 failed attempts" in sessions[1]["prompt"]
    assert "9 of 12 failed attempts ended at the context limit" in " ".join(sessions[0]["prompt"].split())
    assert out["_v2new"]["script_gate"]["after_fix"] == []

    def fit_only(cwd, resume):
        (cwd / "run" / "fit.md").write_text(tf.FIT_MD)

    out, sessions = _evolve(tmp_path / "b", monkeypatch, CTX9, ["submit"] * 12, fit_only)
    assert out["_v2new"]["script_gate"]["first"] == []
    out, _ = _evolve(tmp_path / "c", monkeypatch, FIT9, bound, fit_only)
    assert out["_v2new"]["script_gate"]["first"] == []


def test_requires_fit9(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="requires EVOLVE_EASIER_FIT9"):
        _evolve(tmp_path, monkeypatch, {"EVOLVE_EASIER_CTX9": "1"}, ["submit"] * 12)


def test_harder_untouched(tmp_path, monkeypatch):
    out, sessions, _ = txc._evolve(tmp_path / "a", monkeypatch, "harder", CTX9)
    ref, ref_sessions, _ = txc._evolve(tmp_path / "b", monkeypatch, "harder", FIT9)
    assert "script_gate" not in out["_v2new"]
    assert [trv._norm(s["prompt"], tmp_path / "a") for s in sessions] == [
        trv._norm(s["prompt"], tmp_path / "b") for s in ref_sessions]


def test_flag_logged():
    assert "EVOLVE_EASIER_CTX9" in eo.REWRITER_FLAGS
