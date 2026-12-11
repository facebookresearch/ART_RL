# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""EVOLVE_HARDER_NO_STALE_STATE and EVOLVE_HARDER_STATE_REQS (S6NS; default off): the cross-check
block drops suggestion (a), and the instruction-silence rule becomes "state every requirement the tests check" in
the cross-check block and the script gate's revision text, with G1 skipped."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import evolve_ondella as eo  # noqa: E402
import rewriter_v2new as v2  # noqa: E402

FLAGS = ("EVOLVE_HARDER_NO_STALE_STATE", "EVOLVE_HARDER_STATE_REQS")
XLQ1 = v2._CROSSCHECK.replace(", a shadowed config or\n  executable,", ",\n ")


def _set(monkeypatch, *on):
    for f in FLAGS:
        if f in on:
            monkeypatch.setenv(f, "1")
        else:
            monkeypatch.delenv(f, raising=False)


@pytest.mark.parametrize("block", [v2._CROSSCHECK, XLQ1])
def test_off_leaves_the_blocks_unchanged(monkeypatch, block):
    _set(monkeypatch)
    assert v2._xck_text(block) == block
    assert v2._gate_hit_text() == v2._SCRIPT_GATE_HIT


@pytest.mark.parametrize("block", [v2._CROSSCHECK, XLQ1])
def test_no_stale_state_drops_only_suggestion_a(monkeypatch, block):
    _set(monkeypatch, "EVOLVE_HARDER_NO_STALE_STATE")
    out = v2._xck_text(block)
    assert "stale" not in out and "(a)" not in out
    assert "Prefer a two-step chain" in out and v2._XCK_TYPE_B in out
    assert v2._XCK_SILENT in out  # the instruction rule is the other switch
    assert v2._gate_hit_text() == v2._SCRIPT_GATE_HIT
    # everything outside the (a)/(b) bullet and the change-type line is byte-identical
    def strip(t):
        t = v2._XCK_PREFER_A.sub("", t.replace(v2._XCK_PREFER_B, ""))
        return t.replace(v2._XCK_TYPE_A, "").replace(v2._XCK_TYPE_B, "")

    assert strip(out) == strip(block)


def test_state_reqs_replaces_the_instruction_rule(monkeypatch):
    _set(monkeypatch, "EVOLVE_HARDER_STATE_REQS")
    out = v2._xck_text(v2._CROSSCHECK)
    assert v2._XCK_SILENT not in out and v2._XCK_STATED in out
    assert "no new requirement aimed at it" not in out
    assert out.replace(v2._XCK_STATED, v2._XCK_SILENT) == v2._CROSSCHECK
    gate = v2._gate_hit_text()
    assert "keep the failure out of the\ninstruction" not in gate and "stays stated in the\ninstruction" in gate
    assert gate.replace(v2._GATE_STATED, v2._GATE_SILENT) == v2._SCRIPT_GATE_HIT


def test_both_on_render(monkeypatch):
    _set(monkeypatch, *FLAGS)
    out = v2._xck_text(v2._CROSSCHECK).format(context=90112)
    assert "stale" not in out and v2._XCK_STATED in out and "90112" in out


def test_missing_text_is_refused(monkeypatch):
    _set(monkeypatch, *FLAGS)
    with pytest.raises(RuntimeError, match="NO_STALE_STATE"):
        v2._xck_text("no cross-check here\n")
    monkeypatch.setattr(v2, "_SCRIPT_GATE_HIT", "no rule here {hits}\n")
    with pytest.raises(RuntimeError, match="script gate"):
        v2._gate_hit_text()


@pytest.mark.parametrize("on", [False, True])
def test_g1_skipped_only_with_state_reqs(monkeypatch, tmp_path, on):
    _set(monkeypatch, *(("EVOLVE_HARDER_STATE_REQS",) if on else ()))
    monkeypatch.setenv("EVOLVE_SCRIPT_GATE", "1")
    for f in ("EVOLVE_HARDER_CLASS_K", "EVOLVE_HARDER_XCK_CALIB", "EVOLVE_HARDER_EXPOSE"):
        monkeypatch.delenv(f, raising=False)
    monkeypatch.setattr(v2, "_g1_hits", lambda *a, **k: ["G1: x"])
    monkeypatch.setattr(v2, "_g2_hits", lambda *a, **k: ["G2: y"])
    monkeypatch.setattr(v2, "_g3_hits", lambda *a, **k: [])
    hits = v2._script_gate_hits("harder", tmp_path, tmp_path, None, {})
    assert hits == (["G2: y"] if on else ["G1: x", "G2: y"])


def test_flags_are_logged():
    assert all(f in eo.REWRITER_FLAGS for f in FLAGS)
