# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""EVOLVE_REPAIR_NOTE: the v2new/opus_short author is asked to declare repaired defects (reward hacks
included) in run/repair.json when EVOLVE_REPAIR_NOTE=1 (default off), and the result carries them."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import rewriter_v2new as v2  # noqa: E402


def _role(tmp_path, monkeypatch, *, agent="codex", forced=None, spec=None):
    pkg = tmp_path / f"{agent}-{forced}-{(spec or v2.OPUS_SHORT_SPEC).stem}"
    pkg.mkdir()
    monkeypatch.setattr(v2.ec, "EVOLVE_AGENT", agent)
    if forced is None:
        monkeypatch.delenv("EVOLVE_REPAIR_NOTE", raising=False)
    else:
        monkeypatch.setenv("EVOLVE_REPAIR_NOTE", forced)
    monkeypatch.delenv("EVOLVE_HARDER_REPLAY_HALF", raising=False)
    monkeypatch.delenv("SWE_VERIFIER_AUTHOR", raising=False)
    v2._install(pkg, spec or v2.OPUS_SHORT_SPEC)
    return (pkg / "AGENTS.md").read_text()


@pytest.mark.parametrize("agent", ["codex", "claude"])
def test_default_off_leaves_role_unchanged(tmp_path, monkeypatch, agent):
    assert _role(tmp_path, monkeypatch, agent=agent) == v2.OPUS_SHORT_SPEC.read_text()


@pytest.mark.parametrize("agent", ["codex", "claude"])
def test_on_appends_note(tmp_path, monkeypatch, agent):
    role = _role(tmp_path, monkeypatch, agent=agent, forced="1")
    assert role.startswith(v2.OPUS_SHORT_SPEC.read_text().rstrip("\n"))
    assert "run/repair.json" in role and '"reward_hack"' in role


def test_on_applies_to_v2new_author_too(tmp_path, monkeypatch):
    assert "run/repair.json" in _role(tmp_path, monkeypatch, forced="1", spec=v2.AUTHOR_SPEC)


def test_verifier_role_never_gets_note(tmp_path, monkeypatch):
    role = _role(tmp_path, monkeypatch, forced="1", spec=v2.VERIFIER_SPEC)
    assert "run/repair.json" not in role


def _pkg(tmp_path, body):
    pkg = tmp_path / "pkg"
    (pkg / "run").mkdir(parents=True)
    if body is not None:
        (pkg / "run" / "repair.json").write_text(body)
    return pkg


def test_attach_repairs_carries_declaration(tmp_path):
    rep = [{"defect": "hard-coded answer", "evidence": "attempt-03 turn 12", "change": "compute it", "kind": "reward_hack"}]
    out = {}
    v2._attach_repairs(_pkg(tmp_path, json.dumps(rep)), out)
    assert out["_repair"] == rep


@pytest.mark.parametrize("body", [None, "[]", '[{"defect": "x"}]', "not json"])
def test_attach_repairs_absent_or_malformed_adds_nothing(tmp_path, body):
    out = {}
    v2._attach_repairs(_pkg(tmp_path, body), out)
    assert "_repair" not in out
