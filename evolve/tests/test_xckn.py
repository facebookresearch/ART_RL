# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""XCKN (default off): EVOLVE_HARDER_XCK_NOTICE needs EVOLVE_HARDER_XCK_CALIB. It replaces XCKC's k definition
and record format with "the attempt's own check fails" (exit code / error line quoted) and runs the N gate (N1-N3)
instead of E1/E2 on harder jobs; E3 stays. Off is byte-identical to XCKC."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import evolve_ondella as eo  # noqa: E402
import rewriter_v2new as v2  # noqa: E402
import test_expose as te  # noqa: E402
import test_harder_escalate as he  # noqa: E402
import test_xck as tx  # noqa: E402
import test_xckc as tc  # noqa: E402

FLAGS = (*tc.FLAGS, "EVOLVE_HARDER_XCK_NOTICE")
XCKC = tc.XCKC
XCKN = {**XCKC, "EVOLVE_HARDER_XCK_NOTICE": "1"}
NOCHANGE = {"requirements_changed": False}
_N = iter(range(10**6))


def _clean(monkeypatch, **env):
    monkeypatch.setenv("EVOLVE_REWRITER", "opus_short")
    for f in FLAGS:
        monkeypatch.delenv(f, raising=False)
    for k, v in env.items():
        monkeypatch.setenv(k, v)


def _md(k, yes=(1, 3, 5), n=6, why="exit 1"):
    rows = "".join(
        f"- attempt-0{i}.jsonl: `python run.py` -> fails: {'yes' if i in yes else 'no'} "
        f"({why if i in yes else 'exit 0'}); grade {0.0 if i in yes else 1.0}\n" for i in range(1, n + 1))
    return rows + f"k = {k}\n"


def _gate(tmp_path, monkeypatch, text, env=XCKN, job="harder", change=NOCHANGE):
    pkg = tx._pkg(tmp_path / f"p{next(_N)}", "Write the report to /app/out.txt.\n", {})
    if text is not None:
        (pkg / "run" / "expose.md").write_text(text)
    _clean(monkeypatch, **env)
    return v2._script_gate_hits(job, None, pkg, None, change)


def _prompt(tmp_path, monkeypatch, env, job="harder"):
    rw = he._traces(tmp_path / f"{job}{next(_N)}", 1.0 if job == "harder" else 0.0)
    _clean(monkeypatch, **env)
    return v2._job_prompt(rw, dict(he.TASK), job, 12 if job == "harder" else 0, 12, 600, he.FMAP)


# --- prompt -----------------------------------------------------------------------------------------------------


def test_default_off_byte_identical(tmp_path, monkeypatch):
    for env in ({}, XCKC):
        ref = _prompt(tmp_path, monkeypatch, env)
        assert _prompt(tmp_path, monkeypatch, {**env, "EVOLVE_HARDER_XCK_NOTICE": "0"}) == ref
        assert "NOTICED, NOT JUST SHOWN." not in ref
    assert v2._XCK_CALIB in _prompt(tmp_path, monkeypatch, XCKC)


def test_prompt_has_notice_block(tmp_path, monkeypatch):
    off = _prompt(tmp_path, monkeypatch, XCKC)
    on = _prompt(tmp_path, monkeypatch, XCKN)
    assert on.count("NOTICED, NOT JUST SHOWN.") == 1 and on.count("CALIBRATE THE CROSS-CHECK.") == 1
    assert v2._XCK_CALIB not in on and v2._XCK_CALIB_HEAD + v2._XCK_NOTICE in on
    assert on.replace(v2._XCK_CALIB_HEAD + v2._XCK_NOTICE, v2._XCK_CALIB) == off
    assert "symptom: yes|no" not in on
    assert "fails: yes|no (<exit code or the quoted error line>); grade <reward>" in on
    assert "3 <= k <= 9" in on and "Traceback" in on and "expected X got Y" in on
    assert _prompt(tmp_path, monkeypatch, XCKN, "easier") == _prompt(tmp_path, monkeypatch, XCKC, "easier")


# --- gate -------------------------------------------------------------------------------------------------------


def test_gate_pass(tmp_path, monkeypatch):
    assert _gate(tmp_path, monkeypatch, _md(6)) == []
    assert _gate(tmp_path, monkeypatch, _md(5, why='"AssertionError: rows (3) != 4"')) == []
    assert _gate(tmp_path, monkeypatch, _md(7, yes=(1, 2, 3, 4), n=7, why="exit code 2")) == []  # 6.86 of 12
    assert _gate(tmp_path, monkeypatch, _md(6), job="easier") == []


def test_n1(tmp_path, monkeypatch):
    assert _gate(tmp_path, monkeypatch, None) == ["N1: run/expose.md does not exist"]
    hits = _gate(tmp_path, monkeypatch, _md(6, yes=(1, 3), n=5))
    assert hits[0].startswith("N1: run/expose.md has 5 `fails: yes|no` replay line(s)")
    hits = _gate(tmp_path, monkeypatch, _md(6).replace("k = 6\n", ""))
    assert hits == ["N1: run/expose.md has 6 `fails: yes|no` replay line(s) (need 6) and no `k = ` line"]
    # XCKC's symptom format does not satisfy XCKN
    assert _gate(tmp_path, monkeypatch, te._md(6))[0].startswith("N1: run/expose.md has 0")


def test_n2(tmp_path, monkeypatch):
    for why in ("output has one extra line", "exit 0", "returned [[1, 2]] instead of [1, 2]", "no failure",
                "0 errors, all good", "checksum mismatch", "exit code 0", "the value is wrong, not an error"):
        hits = _gate(tmp_path, monkeypatch, _md(6, why=why))
        assert hits == ["N2: `fails: yes` without a nonzero exit code or a quoted error/FAIL/Traceback/assert/"
                        "expected line in the parentheses: attempt-01, attempt-03, attempt-05"], why
    no_paren = _md(6).replace("fails: yes (exit 1)", "fails: yes")
    assert _gate(tmp_path, monkeypatch, no_paren)[0].startswith("N2:")
    for why in ("Traceback (most recent call last)", "FAILED test_x", "expected 4 got 3", "exit code 2", "rc=3",
                "AssertionError: rows (3) != 4", "FAIL: test_rows", "assertion failed: n == 4", "ValueError: bad header"):
        assert _gate(tmp_path, monkeypatch, _md(6, why=why)) == [], why


def test_n3(tmp_path, monkeypatch):
    hits = _gate(tmp_path, monkeypatch, _md(2, yes=(1,)))
    assert hits == ["N3: k = 2 is outside 3..9 (counting only attempts whose own check fails)"]
    hits = _gate(tmp_path, monkeypatch, _md(10, yes=(1, 2, 3, 4, 5)))
    assert hits == ["N3: k = 10 is outside 3..9 (counting only attempts whose own check fails)"]
    hits = _gate(tmp_path, monkeypatch, _md(8))  # 3 of 6 = 6 of 12
    assert hits == ["N3: k = 8 does not match 3 of 6 `fails: yes` lines (= 6.0 of 12)"]
    assert _gate(tmp_path, monkeypatch, _md(5)) == [] and _gate(tmp_path, monkeypatch, _md(7)) == []


def test_e3_kept_and_xckc_gate_unchanged(tmp_path, monkeypatch):
    pkg = tx._pkg(tmp_path / "q", "Write the report to /app/out.txt.\n", {})
    (pkg / "run" / "expose.md").write_text(_md(6))
    (pkg / "run" / "checked-behaviours.json").write_text('[{"quote": "not in the instruction"}]')
    _clean(monkeypatch, **XCKN)
    assert v2._script_gate_hits("harder", None, pkg, None, {"requirements_changed": True}) == [
        "E3: checked behaviours quote text that is not in instruction.md: not in the instruction"]
    # XCKC alone still uses E1/E2 on the symptom format
    assert _gate(tmp_path, monkeypatch, te._md(5), env=XCKC) == []
    assert _gate(tmp_path, monkeypatch, _md(6), env=XCKC)[0].startswith("E1:")


# --- wiring -----------------------------------------------------------------------------------------------------


def test_gate_turn_then_recorded(tmp_path, monkeypatch):
    def edit(cwd, resume):
        (cwd / "instruction.md").write_text("Changed.\n")
        if resume:
            (cwd / "run" / "expose.md").write_text(_md(6))

    out, sessions, _ = tc._evolve(tmp_path, monkeypatch, "harder", XCKN, edit)
    assert "N1: run/expose.md does not exist" in sessions[1]["prompt"]
    assert "NOTICED, NOT JUST SHOWN." in sessions[0]["prompt"]
    assert out["_v2new"]["script_gate"]["after_fix"] == []


def test_requires_xck_calib(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="EVOLVE_HARDER_XCK_NOTICE requires EVOLVE_HARDER_XCK_CALIB"):
        tc._evolve(tmp_path, monkeypatch, "harder", {"EVOLVE_HARDER_CROSSCHECK": "1", "EVOLVE_HARDER_XCK_NOTICE": "1"})


def test_flag_logged():
    assert "EVOLVE_HARDER_XCK_NOTICE" in eo.REWRITER_FLAGS
