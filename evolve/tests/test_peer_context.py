# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""peer_context: other in-band tasks staged under traces/peers as the
student-ability reference (vertical memory, EVOLVE_HIER_MEMORY)."""

from __future__ import annotations

import json
import sys
import threading
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import peer_context as pc
from tmax import layout, rollout_record

RUN = "run--20261105-000000Z"


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    for name in ("EVOLVE_HIER_MEMORY", "EVOLVE_HARDER_TARGET"):
        monkeypatch.delenv(name, raising=False)
    pc._cache.clear()
    pc._index.clear()
    pc._live.clear()


def _group(root, task, group, solved, total=12, rev=0):
    run = root.run(RUN)
    for i in range(total):
        reward = 1.0 if i < solved else 0.0
        rollout_record.write_record(
            run.rollout_record(task, group, i),
            {"task": task, "rev": rev, "run": RUN, "group": group, "rollout": i,
             "reward": reward, "agent": "terminus"},
            [{"turn": 1, "keystrokes": [f"echo {task}-{i}\n"], "output": "SECRET OUTPUT"},
             {"turn": 2, "keystrokes": [], "task_complete": True, "output": ""}],
        )


def _instruction(root, task, rev=0):
    d = root.evolution.task(task).rev(rev)
    d.mkdir(parents=True, exist_ok=True)
    (d / "instruction.md").write_text(f"Do {task}.\n")


def test_stage_picks_newest_in_band_groups_and_skips_the_current_task(tmp_path):
    root = layout.Root(tmp_path)
    _group(root, "easy", 50, 12)     # all solved: out of band
    _group(root, "hard", 49, 0)      # none solved: out of band
    _group(root, "self", 48, 5)      # in band, but it is the task being rewritten
    _group(root, "p1", 47, 4)
    _group(root, "p1", 10, 12)       # older group of p1 is ignored
    _group(root, "p2", 46, 8)
    _group(root, "p3", 45, 3, rev=2)
    for t in ("p1", "p2"):
        _instruction(root, t)
    _instruction(root, "p3", rev=2)
    traces = tmp_path / "traces"
    n = pc.stage(root, "self", traces, {"run": RUN})
    assert n == 3
    staged = json.loads((traces / "peers" / "index.json").read_text())
    assert staged["root"] == str(root.path)
    index = staged["peers"]
    assert [(p["task"], p["group"], p["solved"], p["total"]) for p in index] == [
        ("p1", 47, 4, 12), ("p2", 46, 8, 12), ("p3", 45, 3, 12)]
    p1 = traces / "peers" / "peer-1"
    assert (p1 / "instruction.md").read_text() == "Do p1.\n"
    assert (traces / "peers" / "peer-3" / "instruction.md").read_text() == "Do p3.\n"
    solved = (p1 / "solved.md").read_text()
    assert "echo p1-0" in solved and "(submitted)" in solved
    assert "SECRET OUTPUT" not in solved
    assert "echo p1-4" in (p1 / "failed.md").read_text()


def test_band_follows_harder_target(tmp_path, monkeypatch):
    root = layout.Root(tmp_path)
    _group(root, "p1", 47, 4)
    _group(root, "p2", 46, 8)
    monkeypatch.setenv("EVOLVE_HARDER_TARGET", "6-9")
    assert [p["task"] for p in pc.select(root.run(RUN))] == ["p2"]


def test_stage_count_is_capped(tmp_path):
    root = layout.Root(tmp_path)
    for i in range(pc.PEER_COUNT + 3):
        _group(root, f"p{i}", 100 - i, 6)
    assert pc.stage(root, "self", tmp_path / "traces", {"run": RUN}) == pc.PEER_COUNT


def test_no_peers_still_stages_the_root_pointer(tmp_path):
    root = layout.Root(tmp_path)
    traces = tmp_path / "traces"
    assert pc.stage(root, "self", traces, {"run": RUN}) == 0
    assert json.loads((traces / "peers" / "index.json").read_text()) == {
        "root": str(root.path), "peers": []}


def test_stage_never_raises(tmp_path):
    root = layout.Root(tmp_path)
    assert pc.stage(root, "self", tmp_path / "traces", {}) == 0  # no run: logged, skipped
    assert not (tmp_path / "traces" / "peers").exists()


def test_long_commands_are_cut(tmp_path):
    path = tmp_path / "r.jsonl"
    rollout_record.write_record(
        path, {"agent": "terminus"},
        [{"turn": t, "keystrokes": ["x" * 1000], "output": ""} for t in range(1, 40)])
    text = pc.commands(path)
    assert "[cut]" in text and text.endswith("[cut: 39 turns in all]\n")
    assert len(text) < pc.COMMANDS_CHARS + 100


# -- wiring: the loop stages it under EVOLVE_HIER_MEMORY ---

import evolve_ondella as od  # noqa: E402
import test_evolve_lineage as tl  # noqa: E402


@pytest.mark.parametrize("flag", [False, True])
def test_loop_stages_peers_only_under_the_flag(tmp_path, monkeypatch, flag):
    root = tl._root(tmp_path, monkeypatch)
    monkeypatch.setenv("SWE_POLICY_CANARY_K", "0")
    if flag:
        monkeypatch.setenv("EVOLVE_HIER_MEMORY", "1")
    tl._stub(monkeypatch)
    run = root.run(tl.RUN)
    for i in range(12):
        rollout_record.write_record(
            run.rollout_record("tw_peer", 5, i),
            {"task": "tw_peer", "rev": 0, "run": tl.RUN, "group": 5, "rollout": i,
             "reward": 1.0 if i < 6 else 0.0},
            [{"turn": 1, "keystrokes": ["make\n"], "output": ""}])
    seen = []
    stub = od.fb.process_one

    def wrapped(rewrite, signal, **kw):
        index = rewrite.traces / "peers" / "index.json"
        seen.append(json.loads(index.read_text()) if index.exists() else None)
        return stub(rewrite, signal, **kw)

    monkeypatch.setattr(od.fb, "process_one", wrapped)
    tl._signal(root, group=7, rev=0)
    od.handle(root, od._replay_signal(root, f"{tl.RUN}/tw_a--g7"), declared={})
    if not flag:
        assert seen == [None]
        return
    [index] = seen
    assert index["root"] == str(root.path)
    assert [(p["task"], p["solved"], p["total"]) for p in index["peers"]] == [
        ("tw_peer", 6, 12)]


def _counting_listdir(monkeypatch, delay=0.0):
    calls = []
    real = pc.os.listdir

    def listdir(path):
        calls.append(path)
        time.sleep(delay)
        return real(path)

    monkeypatch.setattr(pc.os, "listdir", listdir)
    return calls


def _clock(monkeypatch):
    now = [1000.0]
    monkeypatch.setattr(pc.time, "monotonic", lambda: now[0])
    return now


def test_live_listing_is_reused_within_its_ttl(tmp_path, monkeypatch):
    root = layout.Root(tmp_path)
    _group(root, "a", 5, 6)
    _group(root, "b", 7, 6)
    calls = _counting_listdir(monkeypatch)
    now = _clock(monkeypatch)
    run = root.run(RUN)
    first = pc._latest_groups(run)
    assert calls.count(run.rollouts) == 1
    _group(root, "c", 9, 6)
    now[0] += pc.LIVE_LISTING_TTL_SEC - 1
    assert pc._latest_groups(run) == first
    assert calls.count(run.rollouts) == 1


def test_live_listing_is_read_again_after_its_ttl(tmp_path, monkeypatch):
    root = layout.Root(tmp_path)
    _group(root, "a", 5, 6)
    calls = _counting_listdir(monkeypatch)
    now = _clock(monkeypatch)
    run = root.run(RUN)
    assert [g for g, _ in pc._latest_groups(run)] == [5]
    _group(root, "c", 9, 6)
    now[0] += pc.LIVE_LISTING_TTL_SEC
    assert [g for g, _ in pc._latest_groups(run)] == [9, 5]
    assert calls.count(run.rollouts) == 2


def test_concurrent_workers_share_one_live_listing(tmp_path, monkeypatch):
    root = layout.Root(tmp_path)
    _group(root, "a", 5, 6)
    calls = _counting_listdir(monkeypatch, delay=0.2)
    run = root.run(RUN)
    results = []
    workers = [threading.Thread(target=lambda: results.append(pc._latest_groups(run)))
               for _ in range(8)]
    for w in workers:
        w.start()
    for w in workers:
        w.join()
    assert calls.count(run.rollouts) == 1
    assert len(results) == 8 and all(r == results[0] for r in results)


def test_finished_run_listing_is_still_read_once_and_kept(tmp_path, monkeypatch):
    root = layout.Root(tmp_path)
    _group(root, "a", 5, 6)
    calls = _counting_listdir(monkeypatch)
    now = _clock(monkeypatch)
    run = root.run(RUN)
    assert [g for g, _ in pc._latest_groups(run, fixed=True)] == [5]
    _group(root, "c", 9, 6)
    now[0] += 10 * pc.LIVE_LISTING_TTL_SEC
    assert [g for g, _ in pc._latest_groups(run, fixed=True)] == [5]
    assert calls.count(run.rollouts) == 1
    assert run.path in pc._index and run.path not in pc._live
