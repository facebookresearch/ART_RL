# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""EVOLVE_REWRITER=v2new selects the from-scratch rewriter (rewriter_v2new.py).

Unset, A0 is byte-identical: every session prompt the harder and easier jobs
send (author and blind verifier) and the role files they install match the
goldens under golden_rewriter_a0/, captured at d8525a2b1d (canonical, before
v2new existed) with REWRITER_A0_WRITE_GOLDEN=<dir>."""

from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import evolve_codex as ec
import test_blind_verifier as tb

GOLDEN = Path(__file__).resolve().parent / "golden_rewriter_a0"


def _attempts(rw, reward: float, n: int = 12) -> None:
    rw.traces.mkdir(parents=True, exist_ok=True)
    for i in range(1, n + 1):
        lines = [json.dumps({"reward": reward, "finish_reason": "submit", "turns": 3})]
        for t in range(1, 4):
            lines.append(json.dumps({"turn": t, "keystrokes": ["ls\n"], "output": "o"}))
        (rw.traces / f"attempt-{i:02d}.jsonl").write_text("\n".join(lines) + "\n")


def _norm(text: str, tmp_path) -> str:
    text = text.replace(str(tmp_path), "<TMP>")
    return re.sub(r"ended at [^\n]*?\(\d+ minutes? from now\)", "ended at <CLOCK>", text)


def _run_a0(tmp_path, monkeypatch, job):
    monkeypatch.delenv("EVOLVE_REWRITER", raising=False)
    rw = tb._rewrite(tmp_path, monkeypatch)
    sessions: list = []
    roles: list = []
    tb._wire(monkeypatch, sessions, [])
    real = ec._run_codex

    def spy(run, cwd, prompt, resume=None):
        roles.append((cwd / "AGENTS.md").read_text() if (cwd / "AGENTS.md").is_file() else "")
        return real(run, cwd, prompt, resume)

    monkeypatch.setattr(ec, "_run_codex", spy)
    if job == "easier":
        monkeypatch.setattr(
            ec.so, "read_decision",
            lambda *a: {"operator": "test_simplification", "retained_skill": "x"},
        )
    _attempts(rw, 1.0 if job == "harder" else 0.0)
    ec.evolve_agentic(rw, dict(tb.SEED), job)
    return sessions, roles


@pytest.mark.parametrize("job", ["harder", "easier"])
def test_a0_is_byte_identical_with_the_switch_off(tmp_path, monkeypatch, job) -> None:
    sessions, roles = _run_a0(tmp_path, monkeypatch, job)
    assert [s["role"] for s in sessions] == ["author", "verifier"]
    got = {
        f"{job}_{s['role']}_prompt.txt": _norm(s["prompt"], tmp_path) for s in sessions
    }
    got.update({
        f"{job}_{s['role']}_role.md": role for s, role in zip(sessions, roles)
    })
    out = os.environ.get("REWRITER_A0_WRITE_GOLDEN")
    if out:
        Path(out).mkdir(parents=True, exist_ok=True)
        for name, text in got.items():
            (Path(out) / name).write_text(text)
        return
    for name, text in got.items():
        assert text == (GOLDEN / name).read_text(), name


# --------------------------------------------------------------------------
# v2new itself, on the same fake sessions
# --------------------------------------------------------------------------


def _seed_dir(tmp_path) -> Path:
    seed = tmp_path / "seed"
    for key, rel in ec.ev.file_map(tb.SEED).items():
        (seed / rel).parent.mkdir(parents=True, exist_ok=True)
        (seed / rel).write_text(tb.SEED[key])
    return seed


def _run_v2(tmp_path, monkeypatch, job, *, change, author_edit=None, verdicts=()):
    monkeypatch.setenv("EVOLVE_REWRITER", "v2new")
    rw = tb._rewrite(tmp_path, monkeypatch)
    sessions: list = []
    checks: list = []
    tb._wire(monkeypatch, sessions, checks)
    real = ec._run_codex
    roles: list = []
    verdicts = list(verdicts)

    def spy(run, cwd, prompt, resume=None):
        roles.append((cwd / "AGENTS.md").read_text())
        p = real(run, cwd, prompt, resume)
        if (cwd / "solution").exists():
            (cwd / "run" / "change.json").write_text(json.dumps(change))
            if author_edit:
                author_edit(cwd, resume)
            if verdicts:
                v = verdicts.pop(0)
                if v:
                    (cwd / "run" / "verdict.txt").write_text(v)
        return p

    monkeypatch.setattr(ec, "_run_codex", spy)
    monkeypatch.setattr(ec, "_session_id", lambda _sd: "sid")
    _attempts(rw, 1.0 if job == "harder" else 0.0)
    task = dict(tb.SEED, _seed_dir=str(_seed_dir(tmp_path)))
    return rw, sessions, roles, checks, task


@pytest.mark.parametrize("job", ["harder", "easier"])
def test_v2new_changed_requirements_runs_its_own_author_and_blind_verifier(
    tmp_path, monkeypatch, job
) -> None:
    rw, sessions, roles, checks, task = _run_v2(
        tmp_path, monkeypatch, job, change={"requirements_changed": True}
    )
    out = ec.evolve_agentic(rw, task, job)
    assert [s["role"] for s in sessions] == ["author", "verifier"]
    assert "Retuning one training task" in roles[0]
    assert "without the solution" in roles[1]
    assert sessions[1]["saw_solution"] is False
    assert ("easier (all-fail)" if job == "easier" else "harder (all-pass)") in sessions[0]["prompt"]
    assert "Instruction diff" in sessions[1]["prompt"]
    assert checks == ["check.v2blind1"]
    assert out["_rewriter"] == "v2new" and out["_verifier_author"] == "blind"
    assert out["test_state_py"] == tb.NEW_VERIFIER and out["instruction"] == tb.NEW_INSTRUCTION


def test_v2new_unchanged_requirements_ship_the_previous_verifier(tmp_path, monkeypatch) -> None:
    def scribble(cwd, resume):
        (cwd / "tests" / "test_state.py").write_text("scratch\n")

    rw, sessions, _, checks, task = _run_v2(
        tmp_path, monkeypatch, "easier",
        change={"requirements_changed": False}, author_edit=scribble,
    )
    monkeypatch.setattr(ec, "_harness_check", lambda pkg, name="check", **kw: (
        checks.append(name), tb._pass(pkg))[1] or "VERDICT: pass")
    out = ec.evolve_agentic(rw, task, "easier")
    assert [s["role"] for s in sessions] == ["author"]
    assert out["test_state_py"] == tb.SEED["test_state_py"]
    assert checks == ["check.v2keep"]
    assert "_verifier_author" not in out


def test_v2new_grader_only_harder_goes_back_to_the_author(tmp_path, monkeypatch) -> None:
    def edit(cwd, resume):
        # First session: only the grader moved. The resume changes the task.
        (cwd / "instruction.md").write_text(
            tb.SEED["instruction"] if not resume else tb.NEW_INSTRUCTION
        )

    rw, sessions, _, _, task = _run_v2(
        tmp_path, monkeypatch, "harder", change={"requirements_changed": True},
        author_edit=edit,
    )
    out = ec.evolve_agentic(rw, task, "harder")
    assert [s["role"] for s in sessions] == ["author", "author", "verifier"]
    assert "grader-tightening-only" in sessions[1]["prompt"]
    assert out["_v2new"]["gates"] == ["grader_only"]


def test_v2new_give_up_is_challenged_once(tmp_path, monkeypatch) -> None:
    rw, sessions, _, _, task = _run_v2(
        tmp_path, monkeypatch, "easier", change={"requirements_changed": True},
        verdicts=["GIVE UP: nothing fits", None],
    )
    out = ec.evolve_agentic(rw, task, "easier")
    assert [s["role"] for s in sessions] == ["author", "author", "verifier"]
    assert "shrink the instance" in sessions[1]["prompt"]
    assert out["_v2new"]["gates"] == ["challenged_give_up"]


def test_v2new_second_give_up_leaves_the_task(tmp_path, monkeypatch) -> None:
    rw, sessions, _, _, task = _run_v2(
        tmp_path, monkeypatch, "harder", change={"requirements_changed": True},
        verdicts=["GIVE UP: a", "GIVE UP: b"],
    )
    with pytest.raises(ec.Blocked):
        ec.evolve_agentic(rw, task, "harder")
    assert [s["role"] for s in sessions] == ["author", "author"]


def test_v2new1_lowers_only_the_easier_aim(tmp_path, monkeypatch) -> None:
    rw, sessions, roles, _, task = _run_v2(
        tmp_path, monkeypatch, "easier", change={"requirements_changed": True}
    )
    monkeypatch.setenv("EVOLVE_REWRITER", "v2new1")
    out = ec.evolve_agentic(rw, task, "easier")
    assert "Aim for 3 to 6 of 12" in sessions[0]["prompt"]
    assert "Aim for **3 to 6 of 12**" in roles[0] and "6 to 9" not in roles[0]
    assert out["_rewriter"] == "v2new1"


@pytest.mark.parametrize("job", ["harder", "easier"])
def test_opus_short_uses_its_own_short_role(tmp_path, monkeypatch, job) -> None:
    rw, sessions, roles, _, task = _run_v2(
        tmp_path, monkeypatch, job, change={"requirements_changed": True}
    )
    monkeypatch.setenv("EVOLVE_REWRITER", "opus_short")
    out = ec.evolve_agentic(rw, task, job)
    assert roles[0].startswith("# Retune one task")
    assert "Retuning one training task" not in sessions[0]["prompt"]
    assert ("3 to 8" if job == "easier" else "4 to 8") in sessions[0]["prompt"]
    assert "without the solution" in roles[1]
    assert out["_rewriter"] == "opus_short"


def test_require_replay_off_leaves_the_prompt_alone(tmp_path, monkeypatch) -> None:
    monkeypatch.delenv("EVOLVE_REQUIRE_REPLAY", raising=False)
    rw, sessions, _, _, task = _run_v2(
        tmp_path, monkeypatch, "harder", change={"requirements_changed": True}
    )
    monkeypatch.setenv("EVOLVE_REWRITER", "opus_short")
    ec.evolve_agentic(rw, task, "harder")
    assert "REPLAY IS REQUIRED" not in sessions[0]["prompt"]


def test_require_replay_sends_back_an_author_without_graded_replays(tmp_path, monkeypatch) -> None:
    def selftest(cwd, resume):
        lines = "notes only\n" if not resume else "".join(
            f"replay attempt-0{i}.jsonl: reward=0.0 -- wrong output\n" for i in (1, 2, 3)
        )
        (cwd / "run" / "selftest.md").write_text(lines)

    rw, sessions, _, _, task = _run_v2(
        tmp_path, monkeypatch, "harder", change={"requirements_changed": True},
        author_edit=selftest,
    )
    monkeypatch.setenv("EVOLVE_REWRITER", "opus_short")
    monkeypatch.setenv("EVOLVE_REQUIRE_REPLAY", "1")
    out = ec.evolve_agentic(rw, task, "harder")
    assert "REPLAY IS REQUIRED" in sessions[0]["prompt"]
    assert [s["role"] for s in sessions] == ["author", "author", "verifier"]
    assert "0 graded replay line(s), 3 required" in sessions[1]["prompt"]
    assert out["_v2new"]["gates"] == ["replay_missing"]


def test_require_replay_rejects_a_gate_that_still_passes(tmp_path, monkeypatch) -> None:
    def selftest(cwd, resume):
        (cwd / "run" / "selftest.md").write_text(
            "replay attempt-01.jsonl: reward=1.0 -- still passes\n" * 3
        )

    rw, sessions, _, _, task = _run_v2(
        tmp_path, monkeypatch, "harder", change={"requirements_changed": True},
        author_edit=selftest,
    )
    monkeypatch.setenv("EVOLVE_REWRITER", "opus_short")
    monkeypatch.setenv("EVOLVE_REQUIRE_REPLAY", "1")
    with pytest.raises(RuntimeError, match="still grades reward=1"):
        ec.evolve_agentic(rw, task, "harder")
