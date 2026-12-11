# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""EVOLVE_HARDER_CALIBRATE (ESC-CAL; default off): every harder prompt gains the CALIBRATE block; easier
prompts and the flag-off harder prompt are unchanged. EVOLVE_HARDER_REPLAY_RECORD is a logged switch."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import evolve_ondella as eo  # noqa: E402
import rewriter_v2new as v2  # noqa: E402
import test_harder_escalate as he  # noqa: E402

HEAD = "CALIBRATE THE STEP."


@pytest.mark.parametrize("rewriter", ["opus_short", "v2new"])
def test_calibrate_block_only_on_harder_with_flag(tmp_path, monkeypatch, rewriter):
    monkeypatch.setenv("EVOLVE_REWRITER", rewriter)
    for f in ("EVOLVE_HARDER_CALIBRATE", "EVOLVE_HARDER_TRAP", "EVOLVE_HARDER_ESCALATE", "EVOLVE_HARDER_TWO_DECISIONS"):
        monkeypatch.delenv(f, raising=False)
    hrw, erw = he._traces(tmp_path / "h", 1.0), he._traces(tmp_path / "e", 0.0)
    h_off = v2._job_prompt(hrw, dict(he.TASK), "harder", 12, 12, 600, he.FMAP)
    e_off = v2._job_prompt(erw, dict(he.TASK), "easier", 0, 12, 600, he.FMAP)
    monkeypatch.setenv("EVOLVE_HARDER_CALIBRATE", "1")
    h_on = v2._job_prompt(hrw, dict(he.TASK), "harder", 12, 12, 600, he.FMAP)
    e_on = v2._job_prompt(erw, dict(he.TASK), "easier", 0, 12, 600, he.FMAP)
    assert HEAD not in h_off and e_on == e_off
    assert h_on.count(HEAD) == 1 and "plausible-looking wrong values" in h_on
    assert h_on.replace(v2._CALIBRATE, "") == h_off


def test_replay_record_switch(monkeypatch):
    monkeypatch.delenv("EVOLVE_HARDER_REPLAY_RECORD", raising=False)
    assert not v2._harder_replay_record()
    monkeypatch.setenv("EVOLVE_HARDER_REPLAY_RECORD", "1")
    assert v2._harder_replay_record()


def test_flags_logged():
    assert {"EVOLVE_HARDER_CALIBRATE", "EVOLVE_HARDER_REPLAY_RECORD"} <= set(eo.REWRITER_FLAGS)
