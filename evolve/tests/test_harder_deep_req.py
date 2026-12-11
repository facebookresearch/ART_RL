# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""EVOLVE_HARDER_DEEP_REQ (S6DR; default off): K3 wants Kind / Obvious attempt / Why it fails in
run/class.md, and the prompt block follows the stated-classes block."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import evolve_ondella as eo  # noqa: E402
import rewriter_v2new as v2  # noqa: E402

FLAGS = ("EVOLVE_HARDER_STATED_ONLY", "EVOLVE_HARDER_DEEP_REQ")
GOOD = ["Kind: 4", "Obvious attempt: a plain breadth-first walk over the listed edges",
        "Why it fails: the cyclic input loops forever and the timeout says nothing about cycles"]


def _set(monkeypatch, *on):
    for f in FLAGS:
        if f in on:
            monkeypatch.setenv(f, "1")
        else:
            monkeypatch.delenv(f, raising=False)


def _pkg(tmp_path, extra):
    (tmp_path / "run").mkdir(exist_ok=True)
    lines = [f"- {c}: feasible -- r" for c in ("K", "S", "E", "G", "C", "Q", "L/D", "P")]
    (tmp_path / "run" / "class.md").write_text("\n".join(lines + ["Chosen: Q"] + extra) + "\n")
    return tmp_path, {"class": "Q"}


def test_complete_lines_pass(tmp_path, monkeypatch):
    _set(monkeypatch, *FLAGS)
    assert v2._class_hits(*_pkg(tmp_path, GOOD)) == []


@pytest.mark.parametrize("drop", [0, 1, 2])
def test_missing_line_flagged_only_when_on(tmp_path, monkeypatch, drop):
    pkg, change = _pkg(tmp_path, [l for i, l in enumerate(GOOD) if i != drop])
    _set(monkeypatch, "EVOLVE_HARDER_STATED_ONLY")
    assert v2._class_hits(pkg, change) == []
    _set(monkeypatch, *FLAGS)
    hits = v2._class_hits(pkg, change)
    assert len(hits) == 1 and hits[0].startswith("K3:")


def test_kind_out_of_range_and_short_lines(tmp_path, monkeypatch):
    _set(monkeypatch, *FLAGS)
    hits = v2._class_hits(*_pkg(tmp_path, ["Kind: 7", "Obvious attempt: loop", "Why it fails: slow"]))
    assert len(hits) == 3 and all(h.startswith("K3:") for h in hits)


def test_text_and_defaults(monkeypatch):
    for k in ("1.", "2.", "3.", "4.", "5.", "Kind: <1-5>", "Obvious attempt:", "Why it fails:", "one command"):
        assert k in v2._DEEP_REQ
    _set(monkeypatch)
    assert not v2._harder_deep_req()
    _set(monkeypatch, *FLAGS)
    assert v2._harder_deep_req()
    assert "EVOLVE_HARDER_DEEP_REQ" in eo.REWRITER_FLAGS
