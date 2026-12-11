# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""No rewrites while training has stalled, and at most one per
(task, group). Both close the signal as `dropped` with the reason."""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import evolve_ondella as od
import test_evolve_lineage as tl
from tmax import layout

ATTEMPT = f"{tl.RUN}--attempt-20260904-200000Z--sess1"


def _step_logged(root: layout.Root, age_min: float) -> None:
    """The trainer's last completed step, `age_min` minutes ago."""
    flow = root.run(tl.RUN).evolution_flow
    layout.append_jsonl(flow, {"step": 33, "flow": {}})
    t = time.time() - age_min * 60
    os.utime(flow, (t, t))


def _launched(root: layout.Root, run: str, age_min: float) -> None:
    path = root.run(run).launch_json
    layout.write_json_atomic(path, {"profile": "example"})
    t = time.time() - age_min * 60
    os.utime(path, (t, t))


def _by_signal(root: layout.Root) -> dict[str, dict]:
    return {line["signal"]: line for line in tl._ledger(root)}


def test_a_stalled_trainer_drops_signals_and_a_new_step_resumes(tmp_path, monkeypatch):
    root = tl._root(tmp_path, monkeypatch)
    seen = tl._stub(monkeypatch, status="kept")
    _step_logged(root, age_min=90)
    stalled = tl._signal(root, group=7)

    result = od.run_round(root, workers=1)

    assert result["dropped"] == 1 and result["handled"] == 0 and not seen
    line = _by_signal(root)[stalled]
    assert line["outcome"] == "dropped" and line["reason"] == "training_stalled"
    assert "evolution_flow.jsonl" in line["detail"] and "90 min" in line["detail"]
    assert od.rebuild_status(root)["dropped"] == 1

    _step_logged(root, age_min=1)
    fresh = tl._signal(root, group=8, created="20260904-190000Z")
    result = od.run_round(root, workers=1)

    assert result["handled"] == 1 and result["dropped"] == 0
    assert [h["signal"]["group"] for h in seen] == [8]
    lines = _by_signal(root)
    assert lines[fresh]["outcome"] == "handled"
    assert lines[stalled]["outcome"] == "dropped"


def test_the_stall_limit_comes_from_the_env_and_zero_turns_it_off(tmp_path, monkeypatch):
    root = tl._root(tmp_path, monkeypatch)
    seen = tl._stub(monkeypatch, status="kept")
    _step_logged(root, age_min=30)
    tl._signal(root, group=7)
    monkeypatch.setenv("EVOLVE_TRAINING_STALL_MIN", "45")
    assert od.training_stalled(root) is None
    monkeypatch.setenv("EVOLVE_TRAINING_STALL_MIN", "10")
    assert od.training_stalled(root) is not None
    monkeypatch.setenv("EVOLVE_TRAINING_STALL_MIN", "0")
    assert od.run_round(root, workers=1)["handled"] == 1 and len(seen) == 1


def test_a_root_without_a_step_counts_from_its_launch(tmp_path, monkeypatch):
    root = tl._root(tmp_path, monkeypatch)
    # No trainer ever ran here: nothing to judge.
    assert od.last_training_step(root) is None
    assert od.training_stalled(root) is None
    # A fresh run before its first step.
    _launched(root, tl.RUN, age_min=5)
    assert od.training_stalled(root) is None
    _launched(root, tl.RUN, age_min=65)
    assert "launch.json" in od.training_stalled(root)


def test_a_restart_gets_n_minutes_to_its_first_step(tmp_path, monkeypatch):
    root = tl._root(tmp_path, monkeypatch)
    seen = tl._stub(monkeypatch, status="kept")
    restart = "tmax-9b--20260904-210000Z"
    _step_logged(root, age_min=180)
    _launched(root, tl.RUN, age_min=240)
    # Restarted 45 min ago (a normal restart), no step yet: the resumed policy's signals count.
    _launched(root, restart, age_min=45)
    accepted = tl._signal(root, run=restart, group=40, created="20260904-210500Z")
    assert od.run_round(root, workers=1)["handled"] == 1 and len(seen) == 1
    assert _by_signal(root)[accepted]["outcome"] == "handled"
    # 65 min after the restart and still no step: stalled.
    _launched(root, restart, age_min=65)
    late = tl._signal(root, run=restart, group=41, created="20260904-212500Z")
    result = od.run_round(root, workers=1)
    assert result["dropped"] == 1 and len(seen) == 1
    line = _by_signal(root)[late]
    assert line["reason"] == "training_stalled" and restart in line["detail"]


def test_one_group_reported_twice_gets_one_rewrite(tmp_path, monkeypatch):
    root = tl._root(tmp_path, monkeypatch)
    seen = tl._stub(monkeypatch, status="kept")
    first = tl._signal(root, group=7, created="20260904-183012Z")
    # The restarted trainer replays g7 in an attempt directory.
    replay = tl._signal(root, run=ATTEMPT, group=7, created="20260904-200500Z")

    result = od.run_round(root, workers=1)

    assert result["handled"] == 1 and result["dropped"] == 1
    assert [h["signal"]["run"] for h in seen] == [tl.RUN]
    lines = _by_signal(root)
    assert lines[first]["outcome"] == "handled"
    assert lines[replay]["outcome"] == "dropped"
    assert lines[replay]["reason"] == "duplicate_group"
    assert lines[replay]["duplicate_of"] == first

    # A later report of the same group is matched against the ledger.
    again = tl._signal(
        root, run=f"{tl.RUN}--attempt-20260904-220000Z--sess2", group=7,
        created="20260904-220500Z",
    )
    result = od.run_round(root, workers=1)
    assert result["handled"] == 0 and result["dropped"] == 1 and len(seen) == 1
    assert _by_signal(root)[again]["reason"] == "duplicate_group"


def test_another_group_of_the_same_task_is_not_a_duplicate(tmp_path, monkeypatch):
    root = tl._root(tmp_path, monkeypatch)
    tl._stub(monkeypatch, status="kept")
    tl._signal(root, group=7)
    od.run_round(root, workers=1)
    later = tl._signal(root, group=9, created="20260904-190000Z")
    assert od.run_round(root, workers=1)["handled"] == 1
    assert _by_signal(root)[later]["outcome"] == "handled"


def test_a_growing_flow_file_counts_even_when_its_mtime_stays_old(tmp_path, monkeypatch):
    root = tl._root(tmp_path, monkeypatch)
    monkeypatch.setattr(od, "_SIZE_SEEN", {})
    _step_logged(root, age_min=90)
    assert od.training_stalled(root) is not None

    flow = root.run(tl.RUN).evolution_flow
    old = flow.stat().st_mtime
    layout.append_jsonl(flow, {"step": 34, "flow": {}})
    os.utime(flow, (old, old))

    assert od.training_stalled(root) is None


def _append_stamped_step(flow: Path, step: int, mtime: float) -> None:
    """A step logged now, with the file's mtime left at `mtime` (the shared mount)."""
    layout.append_jsonl(flow, {"step": step, "stamp": layout.stamp(), "flow": {}})
    os.utime(flow, (mtime, mtime))


def test_a_stamped_step_counts_although_the_mtime_stays_old(tmp_path, monkeypatch):
    root = tl._root(tmp_path, monkeypatch)
    monkeypatch.setattr(od, "_SIZE_SEEN", {})
    _step_logged(root, age_min=90)
    flow = root.run(tl.RUN).evolution_flow
    _append_stamped_step(flow, 34, flow.stat().st_mtime)

    assert od.training_stalled(root) is None


def test_a_restarted_loop_reads_the_stamp_on_its_first_round(tmp_path, monkeypatch):
    root = tl._root(tmp_path, monkeypatch)
    _step_logged(root, age_min=90)
    flow = root.run(tl.RUN).evolution_flow
    _append_stamped_step(flow, 34, flow.stat().st_mtime)
    # A fresh evolve process has seen no file size yet.
    monkeypatch.setattr(od, "_SIZE_SEEN", {})

    assert od.training_stalled(root) is None


def test_an_old_stamp_is_a_stall_whatever_the_mtime(tmp_path, monkeypatch):
    root = tl._root(tmp_path, monkeypatch)
    monkeypatch.setattr(od, "_SIZE_SEEN", {})
    flow = root.run(tl.RUN).evolution_flow
    layout.append_jsonl(
        flow, {"step": 34, "stamp": layout.stamp(time.time() - 90 * 60), "flow": {}}
    )

    assert "90 min" in od.training_stalled(root)


def test_a_half_written_last_line_falls_back_to_the_line_before(tmp_path, monkeypatch):
    root = tl._root(tmp_path, monkeypatch)
    monkeypatch.setattr(od, "_SIZE_SEEN", {})
    _step_logged(root, age_min=90)
    flow = root.run(tl.RUN).evolution_flow
    _append_stamped_step(flow, 34, flow.stat().st_mtime)
    with flow.open("a") as f:
        f.write('{"step": 35, "sta')
    old = time.time() - 90 * 60
    os.utime(flow, (old, old))

    assert od.training_stalled(root) is None


def test_unstamped_lines_keep_the_size_and_mtime_rule(tmp_path, monkeypatch):
    root = tl._root(tmp_path, monkeypatch)
    _step_logged(root, age_min=90)
    flow = root.run(tl.RUN).evolution_flow
    old = flow.stat().st_mtime
    layout.append_jsonl(flow, {"step": 34, "flow": {}})
    os.utime(flow, (old, old))
    # Unstamped, a restarted loop has only the old mtime to go on.
    monkeypatch.setattr(od, "_SIZE_SEEN", {})
    assert od.training_stalled(root) is not None
    layout.append_jsonl(flow, {"step": 35, "flow": {}})
    os.utime(flow, (old, old))
    assert od.training_stalled(root) is None


def _replayed_after(root, monkeypatch, status, reopen, **extra):
    """g7 rewritten once with `status`, then reported again by a re-stage."""
    if reopen:
        monkeypatch.setenv("EVOLVE_DEDUP_REOPEN", "1")
    else:
        monkeypatch.delenv("EVOLVE_DEDUP_REOPEN", raising=False)
    seen = tl._stub(monkeypatch, status=status, **extra)
    tl._signal(root, group=7, created="20260904-183012Z")
    od.run_round(root, workers=1)
    again = tl._signal(
        root, run=f"{tl.RUN}--attempt-20260904-220000Z--sess2", group=7,
        created="20260904-220500Z",
    )
    return seen, again, od.run_round(root, workers=1)


def test_reopen_lets_a_restage_retry_a_group_lost_to_the_provider(tmp_path, monkeypatch):
    root = tl._root(tmp_path, monkeypatch)
    reason = "AgentSessionError: codex session failed (provider_rate_limit, exit 1)"
    seen, again, result = _replayed_after(root, monkeypatch, "failed", True, reason=reason)
    assert result["handled"] == 1 and result["dropped"] == 0 and len(seen) == 2
    assert _by_signal(root)[again]["outcome"] == "handled"


def test_without_reopen_a_provider_loss_still_closes_the_group(tmp_path, monkeypatch):
    root = tl._root(tmp_path, monkeypatch)
    reason = "AgentSessionError: codex session failed (provider_rate_limit, exit 1)"
    seen, again, result = _replayed_after(root, monkeypatch, "failed", False, reason=reason)
    assert result["handled"] == 0 and result["dropped"] == 1 and len(seen) == 1
    assert _by_signal(root)[again]["reason"] == "duplicate_group"


def test_reopen_retries_interrupted_and_infra_failed_rewrites(tmp_path, monkeypatch):
    for status in ("interrupted", "infra_failed"):
        root = tl._root(tmp_path / status, monkeypatch)
        seen, again, result = _replayed_after(root, monkeypatch, status, True)
        assert result["handled"] == 1 and len(seen) == 2, status


def test_reopen_keeps_a_real_verdict_closed(tmp_path, monkeypatch):
    root = tl._root(tmp_path, monkeypatch)
    seen, again, result = _replayed_after(root, monkeypatch, "kept", True)
    assert result["handled"] == 0 and result["dropped"] == 1 and len(seen) == 1
    seen, again, result = _replayed_after(
        tl._root(tmp_path / "failed", monkeypatch), monkeypatch, "failed", True,
        reason="probe found the task unsolvable",
    )
    assert result["dropped"] == 1 and len(seen) == 1


def test_reopen_a_duplicate_line_does_not_close_the_group(tmp_path, monkeypatch):
    """A duplicate line closes nothing under reopen (the chain that ate a whole
    re-staged root), and still does without it."""
    monkeypatch.setenv("EVOLVE_DEDUP_REOPEN", "1")
    root = tl._root(tmp_path, monkeypatch)
    ledger = {"s2": {"task": "t", "group": 7, "outcome": "dropped", "reason": "duplicate_group"}}
    assert not od._closes_group(root, ledger["s2"])
    monkeypatch.delenv("EVOLVE_DEDUP_REOPEN")
    assert od._closes_group(root, ledger["s2"])
