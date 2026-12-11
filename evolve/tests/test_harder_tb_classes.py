# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""EVOLVE_HARDER_TB_CLASSES (default off) adds the TB2.1 difficulty-class paragraph after XCK's block
of the harder prompt and asks for "class" in run/change.json. Easier and flag-off prompts unchanged."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import evolve_ondella as eo  # noqa: E402
import rewriter_v2new as v2  # noqa: E402
import test_harder_escalate as he  # noqa: E402
import test_xck as tx  # noqa: E402

FLAG = "EVOLVE_HARDER_TB_CLASSES"
XNKA = {"EVOLVE_HARDER_CROSSCHECK": "1", "EVOLVE_SCRIPT_GATE": "1", "EVOLVE_HARDER_XCK_CALIB": "1", "EVOLVE_HARDER_XCK_NOTICE": "1"}


def _prompt(tmp_path, monkeypatch, env, job="harder"):
    monkeypatch.delenv(FLAG, raising=False)
    for k in ("EVOLVE_HARDER_XCK_CALIB", "EVOLVE_HARDER_XCK_NOTICE"):
        monkeypatch.delenv(k, raising=False)
    tx._clean(monkeypatch, **env)
    rw = he._traces(tmp_path / job, 1.0 if job == "harder" else 0.0)
    return v2._job_prompt(rw, dict(he.TASK), job, 12 if job == "harder" else 0, 12, 600, he.FMAP)


def test_default_off(monkeypatch):
    monkeypatch.delenv(FLAG, raising=False)
    assert not v2._harder_tb_classes()


def test_harder_gains_only_the_paragraph_after_xck(tmp_path, monkeypatch):
    off = _prompt(tmp_path / "a", monkeypatch, XNKA)
    on = _prompt(tmp_path / "b", monkeypatch, {**XNKA, FLAG: "1"})
    blk = v2._xck_calib_block()
    assert on == off.replace(blk, blk + v2._TB_CLASSES, 1) and on.count(v2._TB_CLASSES) == 1


def test_easier_unchanged(tmp_path, monkeypatch):
    assert _prompt(tmp_path / "a", monkeypatch, XNKA, "easier") == _prompt(tmp_path / "b", monkeypatch, {**XNKA, FLAG: "1"}, "easier")


def test_paragraph_has_all_classes_and_change_json_field():
    for c in ("- K:", "- S:", "- E:", "- G:", "- C:", "- Q:", "- L/D:", "- P:", "Do not:"):
        assert c in v2._TB_CLASSES
    assert 'run/change.json as "class"' in v2._TB_CLASSES


def test_needs_crosscheck_and_logged(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="EVOLVE_HARDER_TB_CLASSES"):
        tx._evolve(tmp_path, monkeypatch, "harder", {FLAG: "1"})
    assert FLAG in eo.REWRITER_FLAGS
