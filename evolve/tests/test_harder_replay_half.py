# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""EVOLVE_HARDER_REPLAY_HALF (S6RH; default off): the opus_short role's hard gate asks that at
least half of the replayed passing attempts fail instead of all of them; nothing else in the role changes."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import evolve_ondella as eo  # noqa: E402
import rewriter_v2new as v2  # noqa: E402


def _role(tmp_path, monkeypatch, on, spec=None):
    pkg = tmp_path / ("on" if on else "off")
    pkg.mkdir()
    if on:
        monkeypatch.setenv("EVOLVE_HARDER_REPLAY_HALF", "1")
    else:
        monkeypatch.delenv("EVOLVE_HARDER_REPLAY_HALF", raising=False)
    monkeypatch.delenv("SWE_VERIFIER_AUTHOR", raising=False)
    v2._install(pkg, spec or v2.OPUS_SHORT_SPEC)
    return (pkg / "AGENTS.md").read_text()


def test_off_installs_the_role_unchanged(tmp_path, monkeypatch):
    assert _role(tmp_path, monkeypatch, False) == v2.OPUS_SHORT_SPEC.read_text()


def test_on_replaces_only_the_hard_gate_item(tmp_path, monkeypatch):
    off, on = _role(tmp_path, monkeypatch, False), _role(tmp_path, monkeypatch, True)
    assert v2._HARD_GATE_ALL in off and v2._HARD_GATE_ALL not in on
    assert "At least half of them must grade 0.0" in on
    assert on.replace(v2._HARD_GATE_HALF, v2._HARD_GATE_ALL) == off


def test_other_roles_are_untouched(tmp_path, monkeypatch):
    spec = v2.AUTHOR_SPEC
    assert _role(tmp_path, monkeypatch, True, spec) == spec.read_text()


def test_a_role_without_the_item_is_refused(tmp_path, monkeypatch):
    fake = tmp_path / "role.md"
    fake.write_text("no hard gate here\n")
    monkeypatch.setattr(v2, "OPUS_SHORT_SPEC", fake)
    with pytest.raises(RuntimeError, match="hard-gate item was not found"):
        _role(tmp_path, monkeypatch, True, fake)


def test_flag_is_logged():
    assert "EVOLVE_HARDER_REPLAY_HALF" in eo.REWRITER_FLAGS
