# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""SWE_VERIFIER_AUTHOR=same in the v2new / opus_short rewriter (paper ablation "blind verifier off")."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import rewriter_v2new as rv  # noqa: E402


@pytest.mark.parametrize("spec", [rv.OPUS_SHORT_SPEC, rv.AUTHOR_SPEC])
def test_same_author_role_drops_the_blind_paragraph(spec):
    text = spec.read_text()
    out = rv._same_author_role(text)
    assert "A blind\n  session writes the real one" not in out
    assert "A separate session that never sees your solution" not in out
    assert "is the real grader and you write it" in out or "is the grader that ships" in out
    assert "run/checked-behaviours.json" in out


def test_role_paragraph_missing_raises():
    with pytest.raises(RuntimeError):
        rv._same_author_role("no grader paragraph here\n")


def test_mode_validation(monkeypatch):
    monkeypatch.delenv("SWE_VERIFIER_AUTHOR", raising=False)
    assert rv._verifier_author() == "blind"
    monkeypatch.setenv("SWE_VERIFIER_AUTHOR", "same")
    assert rv._verifier_author() == "same"
    monkeypatch.setenv("SWE_VERIFIER_AUTHOR", "teacher")
    with pytest.raises(ValueError):
        rv._verifier_author()


def test_install_rewrites_author_role_only(tmp_path, monkeypatch):
    monkeypatch.setenv("SWE_VERIFIER_AUTHOR", "same")
    rv._install(tmp_path, rv.OPUS_SHORT_SPEC)
    assert "is the real grader and you write it" in (tmp_path / "AGENTS.md").read_text()
    v = tmp_path / "v"; v.mkdir()
    rv._install(v, rv.VERIFIER_SPEC)
    assert (v / "AGENTS.md").read_text() == rv.VERIFIER_SPEC.read_text()
    monkeypatch.setenv("SWE_VERIFIER_AUTHOR", "blind")
    b = tmp_path / "b"; b.mkdir()
    rv._install(b, rv.OPUS_SHORT_SPEC)
    assert (b / "AGENTS.md").read_text() == rv.OPUS_SHORT_SPEC.read_text()
