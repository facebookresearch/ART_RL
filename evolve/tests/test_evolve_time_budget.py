# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""An easier signal whose attempts mostly ran out the agent time budget is
closed as `dropped` (reason `time_budget`) instead of rewritten easier."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import evolve_ondella as od
import test_evolve_lineage as tl
from tmax import layout


def _records(n_timeout: int, n: int = 12) -> list[dict]:
    """`n_timeout` attempts that hit the 2600 s budget after 38 turns, the rest
    submitted after 10 turns; exec time is 2% of wall clock throughout."""
    out = []
    for i in range(n):
        if i < n_timeout:
            rec = {"finish_reason": "hit_time_budget", "turns": 38, "wall": 2600.0}
        else:
            rec = {"finish_reason": "submit", "turns": 10, "wall": 500.0}
        wall = rec.pop("wall")
        rec["timing"] = {"agent_secs": wall, "agent_exec_secs": wall * 0.02}
        out.append(rec)
    return out


def _by_signal(root: layout.Root) -> dict[str, dict]:
    return {line["signal"]: line for line in tl._ledger(root)}


def test_mostly_timed_out_easier_signal_is_dropped_with_its_time_profile(
    tmp_path, monkeypatch
):
    root = tl._root(tmp_path, monkeypatch)
    seen = tl._stub(monkeypatch, status="kept")
    sid = tl._signal(root, direction="easier", n=12, records=_records(10))

    result = od.run_round(root, workers=1)

    assert result["dropped"] == 1 and result["handled"] == 0 and not seen
    line = _by_signal(root)[sid]
    assert line["outcome"] == "dropped" and line["reason"] == "time_budget"
    profile = line["time_budget"]
    assert (profile["n_timeout"], profile["n"]) == (10, 12)
    assert profile["median_turns"] == 38
    assert profile["median_sec_per_turn"] == pytest.approx(2600 / 38, abs=0.1)
    assert profile["median_gen_sec_per_turn"] == pytest.approx(2548 / 38, abs=0.1)
    assert profile["exec_share"] == pytest.approx(0.02)
    assert "10/12 attempts hit the time budget" in line["detail"]
    assert "exec 2.0% of wall clock" in line["detail"]
    assert line["endings"]["time"] == 10
    assert not list(root.evolution.task("tw_a").rewrites.glob("*"))
    listed = layout.read_jsonl(root.evolution.path / "time_budget.jsonl")
    assert [e["signal"] for e in listed] == [sid]
    status = od.rebuild_status(root)
    assert status["dropped"] == 1
    assert status["dropped_reasons"] == {"time_budget": 1}


def test_a_minority_of_timeouts_still_runs_the_easier_rewrite(tmp_path, monkeypatch):
    root = tl._root(tmp_path, monkeypatch)
    seen = tl._stub(monkeypatch, status="kept")
    sid = tl._signal(root, direction="easier", n=12, records=_records(3))

    result = od.run_round(root, workers=1)

    assert result["handled"] == 1 and result["dropped"] == 0
    assert [h["job"] for h in seen] == ["easier"]
    assert _by_signal(root)[sid]["outcome"] == "handled"
    assert not (root.evolution.path / "time_budget.jsonl").exists()


def test_a_harder_signal_is_never_checked(tmp_path, monkeypatch):
    root = tl._root(tmp_path, monkeypatch)
    seen = tl._stub(monkeypatch, status="kept")
    records = _records(12)
    for rec in records:
        rec["reward"] = 1.0
    tl._signal(root, direction="harder", n=12, records=records)

    result = od.run_round(root, workers=1)

    assert result["handled"] == 1 and result["dropped"] == 0
    assert [h["job"] for h in seen] == ["harder"]


@pytest.mark.parametrize("value", ["", "1.5"])
def test_empty_or_above_one_turns_the_check_off(tmp_path, monkeypatch, value):
    root = tl._root(tmp_path, monkeypatch)
    seen = tl._stub(monkeypatch, status="kept")
    monkeypatch.setenv("EVOLVE_EASIER_TIMEOUT_FRAC", value)
    tl._signal(root, direction="easier", n=12, records=_records(12))

    result = od.run_round(root, workers=1)

    assert result["handled"] == 1 and result["dropped"] == 0
    assert [h["job"] for h in seen] == ["easier"]


def test_the_threshold_comes_from_the_env(tmp_path, monkeypatch):
    root = tl._root(tmp_path, monkeypatch)
    tl._stub(monkeypatch, status="kept")
    monkeypatch.setenv("EVOLVE_EASIER_TIMEOUT_FRAC", "0.25")
    sid = tl._signal(root, direction="easier", n=12, records=_records(3))

    assert od.run_round(root, workers=1)["dropped"] == 1
    assert _by_signal(root)[sid]["reason"] == "time_budget"
    monkeypatch.setenv("EVOLVE_EASIER_TIMEOUT_FRAC", "-0.1")
    with pytest.raises(ValueError):
        od.easier_timeout_frac()


def test_unreadable_records_fail_open(tmp_path, monkeypatch):
    root = tl._root(tmp_path, monkeypatch)
    seen = tl._stub(monkeypatch, status="kept")
    sid = tl._signal(root, direction="easier", n=12, records=_records(12))
    signal = json.loads(root.run(tl.RUN).signal("tw_a", 7).read_text())
    for rel in signal["attempts"]:
        (root.run(tl.RUN).path / rel).write_text("not json\n")

    result = od.run_round(root, workers=1)

    assert result["handled"] == 1 and result["dropped"] == 0
    assert [h["job"] for h in seen] == ["easier"]
    assert _by_signal(root)[sid]["outcome"] == "handled"


def test_records_without_timing_still_count_timeouts(tmp_path, monkeypatch):
    root = tl._root(tmp_path, monkeypatch)
    tl._stub(monkeypatch, status="kept")
    records = [{"finish_reason": "hit_time_budget"}] * 10 + [{}] * 2
    sid = tl._signal(root, direction="easier", n=12, records=records)

    assert od.run_round(root, workers=1)["dropped"] == 1
    line = _by_signal(root)[sid]
    assert line["time_budget"]["exec_share"] is None
    assert "10/12 attempts" in line["detail"] and "? s/turn generating" in line["detail"]
