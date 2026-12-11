# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""EVOLVE_HARDER_STATED_ONLY (S6PB) and EVOLVE_HARDER_ROBUST_TESTS (S6PB, S6RG); default off: the class
must be Q, S or L/D (K2 flags another), and added tests must vary their inputs at test time."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import evolve_ondella as eo  # noqa: E402
import rewriter_v2new as v2  # noqa: E402

FLAGS = ("EVOLVE_HARDER_STATED_ONLY", "EVOLVE_HARDER_ROBUST_TESTS")


def _set(monkeypatch, *on):
    for f in FLAGS:
        if f in on:
            monkeypatch.setenv(f, "1")
        else:
            monkeypatch.delenv(f, raising=False)


def _pkg(tmp_path, chosen):
    (tmp_path / "run").mkdir(exist_ok=True)
    lines = [f"- {c}: feasible -- r" for c in ("K", "S", "E", "G", "C", "Q", "L/D", "P")]
    (tmp_path / "run" / "class.md").write_text("\n".join(lines + [f"Chosen: {chosen}"]) + "\n")
    return tmp_path, {"class": chosen}


@pytest.mark.parametrize("chosen", ["Q", "S", "L", "D"])
def test_stated_class_passes(tmp_path, monkeypatch, chosen):
    _set(monkeypatch, "EVOLVE_HARDER_STATED_ONLY")
    pkg, change = _pkg(tmp_path, chosen)
    assert v2._class_hits(pkg, change) == []


@pytest.mark.parametrize("chosen", ["K", "E", "G", "C", "P"])
def test_other_class_is_flagged_only_when_on(tmp_path, monkeypatch, chosen):
    pkg, change = _pkg(tmp_path, chosen)
    _set(monkeypatch)
    assert v2._class_hits(pkg, change) == []
    _set(monkeypatch, "EVOLVE_HARDER_STATED_ONLY")
    hits = v2._class_hits(pkg, change)
    assert len(hits) == 1 and hits[0].startswith("K2:")


def test_text_blocks():
    assert "Q, S or L/D" in v2._STATED_ONLY and "environment" in v2._STATED_ONLY
    assert "test time" in v2._ROBUST_TESTS and '"varied"' in v2._ROBUST_TESTS
    assert "literals" in v2._ROBUST_TESTS


def test_switches_default_off(monkeypatch):
    _set(monkeypatch)
    assert not v2._harder_stated_only() and not v2._harder_robust_tests()
    _set(monkeypatch, *FLAGS)
    assert v2._harder_stated_only() and v2._harder_robust_tests()


def test_flags_are_logged():
    assert all(f in eo.REWRITER_FLAGS for f in FLAGS)


def test_change_json_roundtrip(tmp_path, monkeypatch):
    # change.json's class is what K1/K2 compare against run/class.md
    _set(monkeypatch, "EVOLVE_HARDER_STATED_ONLY")
    pkg, _ = _pkg(tmp_path, "Q")
    assert v2._class_hits(pkg, json.loads('{"class": "Q"}')) == []
    assert v2._class_hits(pkg, json.loads('{"class": "K"}'))[0].startswith("K1:")
