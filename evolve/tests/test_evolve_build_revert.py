# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""A ``revert`` signal: training could not build a rewritten revision,
so the loop takes the task back to the latest earlier revision that builds,
as a new mix version, and marks the failed one ``build_failed`` in the
lineage. Nothing is deleted, and the task is rewritten as usual afterwards."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import evolve_ondella as od
import pytest
import lineage_policy as lp
import test_evolve_lineage as tl
from tmax import layout, rollout_record

BUILD_ERROR = "Step 4/9 : RUN pip install foo\nERROR: No matching distribution found for foo\n"


def _revert_signal(root: layout.Root, *, group: int, rev: int, run: str = tl.RUN) -> str:
    """A whole group that failed at sandbox setup, and the revert signal the
    trainer writes for it: the same keys as any signal, nothing scored."""
    r = root.run(run)
    for i in range(2):
        rollout_record.write_record(
            r.rollout_record("tw_a", group, i),
            {"task": "tw_a", "rev": rev, "run": run, "group": group, "rollout": i,
             "reward": None, "infra_failed": True, "error": "DaytonaError: BUILD_FAILED"},
            [],
        )
    layout.write_json_atomic(
        r.signal("tw_a", group),
        {"task": "tw_a", "rev": rev, "version": None, "run": run, "group": group,
         "direction": "revert", "solved": 0, "total": 0, "created": "20260905-101500Z",
         "attempts": [], "reason": "build_failed", "failed_groups": [group - 1, group],
         "build_error_tail": BUILD_ERROR},
    )
    return layout.signal_id(run, "tw_a", group)


def _harder_to_r1(root: layout.Root) -> dict:
    tl._signal(root, group=7, rev=0)
    h = od.handle(root, od._replay_signal(root, f"{tl.RUN}/tw_a--g7"), declared={})
    od.fold(root, [h])
    od._close(root, h, dry=False)
    assert root.evolution.task("tw_a").latest_rev() == 1
    return h


def _history(root: layout.Root) -> dict[str, bytes]:
    return {p.name: p.read_bytes() for p in sorted(root.mix.history.iterdir())}


def _assert_reverted(root: layout.Root, before: dict[str, bytes], harder: dict, sid: str) -> None:
    task = root.evolution.task("tw_a")
    # The mix: a new version whose row is r2, a copy of r0's package.
    assert task.latest_rev() == 2
    assert (task.rev(2) / "instruction.md").read_text() == tl.SEED["instruction.md"]
    row = json.loads(root.mix.read_live())
    assert row["metadata"]["rev"] == 2
    assert row["prompt"] == tl.SEED["instruction.md"]
    version, path = root.mix.live_version()
    assert version == 3
    # live.jsonl is a fresh hardlink to the new history file.
    assert root.mix.live.stat().st_ino == path.stat().st_ino
    # Every earlier version is byte for byte what it was.
    after = _history(root)
    assert {k: after[k] for k in before} == before
    # Evidence stays: r1, and the rewrite that produced it.
    assert (task.rev(1) / "instruction.md").read_text() == "harder\n"
    assert harder["rewrite"].path.is_dir()
    assert json.loads(harder["rewrite"].meta.read_text())["status"] == "accepted"
    # The lineage marks r1 and the harder rewrite build_failed, beside the fold.
    lineage = layout.read_jsonl(task.lineage)
    fold = [e for e in lineage if e.get("event") == "fold"][-1]
    assert fold["from_rev"] == 1 and fold["to_rev"] == 2
    assert fold["reverted_to"] == 0 and fold["route"] == "build_failed"
    (bf,) = [e for e in lineage if e.get("event") == "build_failed"]
    assert bf["rev"] == 1
    assert bf["rewrite"] == f"rewrites/{harder['rewrite'].path.name}"
    assert bf["signal"] == sid
    assert bf["mix_version"] == 3
    assert bf["reverted_by"] == fold["rewrite"]
    meta = json.loads((task.path / fold["rewrite"] / "rewrite.json").read_text())
    assert meta["job"] == "revert" and meta["status"] == "accepted"
    assert meta["build_failed"] == 1 and meta["result_rev"] == 2
    assert meta["build_error_tail"] == BUILD_ERROR
    assert meta["signal_reason"] == "build_failed"
    assert meta["failed_groups"] == bf["failed_groups"] == [int(sid.rsplit("g", 1)[1]) - 1, int(sid.rsplit("g", 1)[1])]
    assert bf["reason"] == "build_failed"
    # The ledger closes the signal on the revert.
    line = od.load_ledger(root)[sid]
    assert line["outcome"] == "handled" and line["direction"] == "revert"
    assert line["rewrite"] == f"tasks/tw_a/{fold['rewrite']}"


def test_revert_signal_goes_back_to_the_last_revision_that_builds(tmp_path, monkeypatch):
    root = tl._root(tmp_path, monkeypatch)
    monkeypatch.setenv("SWE_POLICY_CANARY_K", "0")
    tl._stub(monkeypatch)
    harder = _harder_to_r1(root)
    before = _history(root)
    live_inode = root.mix.live.stat().st_ino

    sid = _revert_signal(root, group=20, rev=1)
    s = od._replay_signal(root, sid)
    assert od._defer_reason(root, s) is None
    h = od.handle(root, s, declared={})
    assert h["meta"]["job"] == "revert" and h["meta"]["reverted_to"] == 0
    od.fold(root, [h])
    od._close(root, h, dry=False)

    assert root.mix.live.stat().st_ino != live_inode
    _assert_reverted(root, before, harder, sid)

    # Not paused: the next signal on r2 is rewritten as usual, even with the
    # retire rule on (its pause applies to retire copies only).
    monkeypatch.setenv("EVOLVE_RETIRE_AFTER_MISSES", "3")
    tl._signal(root, group=30, rev=2)
    nxt = od._replay_signal(root, f"{tl.RUN}/tw_a--g30")
    assert od._defer_reason(root, nxt) is None
    h2 = od.handle(root, nxt, declared={})
    assert h2["meta"]["job"] == "harder" and h2["meta"]["input_rev"] == 2


def test_revert_target_skips_revisions_that_failed_to_build() -> None:
    def fold(to, rewrite, **kw):
        return {"event": "fold", "from_rev": to - 1, "to_rev": to, "rewrite": rewrite, **kw}

    lineage = [fold(1, "rewrites/a--harder"), fold(2, "rewrites/b--harder")]
    assert lp.build_revert_target(lineage, 2) == 1
    assert lp.build_revert_target(lineage[:1], 1) == 0
    assert lp.folded_by(lineage, 2) == "rewrites/b--harder"
    # r2 failed and went back to r1 as r3; r4, a rewrite of r3, fails too.
    lineage += [
        fold(3, "rewrites/c--revert", reverted_to=1, route="build_failed"),
        {"event": "build_failed", "rev": 2},
        fold(4, "rewrites/d--harder"),
    ]
    assert lp.build_revert_target(lineage, 4) == 3
    # r3, the copy of r1, fails itself: r1 is the same package, so r0.
    assert lp.build_revert_target(lineage[:4], 3) == 0
    assert lp.copy_source(lineage, 3) == 1
    assert lp.build_failed_revs(lineage + [{"event": "build_failed", "rev": 3}]) == {1, 2, 3}
    # A build revert is no retire.
    assert lp.reverted_at(lineage, 3) is None
    # r5, another copy of r1 (a retire), is the same package as r3: skipped.
    retire = fold(5, "rewrites/f--revert", reverted_to=1, route="retire")
    failed3 = [{"event": "build_failed", "rev": 3}]
    assert lp.build_revert_target(lineage + [retire, fold(6, "rewrites/g--harder")] + failed3, 6) == 4
    assert lp.reverted_at([fold(3, "rewrites/e--revert", reverted_to=1, route="retire")], 3) == 1


def test_revert_signal_with_nothing_to_go_back_to_is_deferred(tmp_path, monkeypatch):
    root = tl._root(tmp_path, monkeypatch)
    monkeypatch.setenv("SWE_POLICY_CANARY_K", "0")
    tl._stub(monkeypatch)
    assert od._defer_reason(root, od._replay_signal(root, _revert_signal(root, group=5, rev=0))) == (
        "revert: r0 has no earlier revision"
    )
    _harder_to_r1(root)
    h = od.handle(root, od._replay_signal(root, _revert_signal(root, group=20, rev=1)), declared={})
    od.fold(root, [h])
    od._close(root, h, dry=False)
    # r2 is the copy of r0 and fails as well: r0 is the same package.
    s = od._replay_signal(root, _revert_signal(root, group=40, rev=2))
    assert od._defer_reason(root, s) == (
        "revert: r2 already holds r0's package and no other earlier revision builds"
    )


def test_read_signal_accepts_revert(tmp_path, monkeypatch):
    root = tl._root(tmp_path, monkeypatch)
    sid = _revert_signal(root, group=20, rev=1)
    data, junk = od.read_signal(root.run(tl.RUN).signal("tw_a", 20))
    assert junk is None and data["direction"] == "revert", sid


def test_round_handles_a_revert_signal_and_drops_duplicate(tmp_path, monkeypatch):
    """Smoke: one loop round (what ``evolve_ondella.py --once`` runs) handles a
    revert signal through discovery, the stall gate, dedupe, the fold and the
    closer, and drops a duplicate replay of the same group."""
    root = tl._root(tmp_path, monkeypatch)
    monkeypatch.setenv("SWE_POLICY_CANARY_K", "0")
    seen = tl._stub(monkeypatch)
    harder = _harder_to_r1(root)
    before = _history(root)

    staged = "staged-1"
    sid = _revert_signal(root, group=20, rev=1, run=staged)
    (root.run(staged).path / "launch.json").write_text("{}")

    result = od.run_round(root, workers=1)

    assert result["handled"] == 1 and result["accepted"] == 1
    assert len(seen) == 1  # only the harder rewrite ran an agent; the revert did not
    _assert_reverted(root, before, harder, sid)
    status = od.rebuild_status(root)
    assert status["routes"]["build_failed"] == {"accepted": 1}

    # The same group reported again (a restarted trainer replaying it) is
    # dropped as a duplicate, not reverted a second time.
    _revert_signal(root, group=20, rev=2, run="staged-2")
    again = od.run_round(root, workers=1)
    assert again["handled"] == 0 and again["dropped"] == 1
    assert root.evolution.task("tw_a").latest_rev() == 2


def test_revert_signal_is_dropped_while_training_is_stalled(tmp_path, monkeypatch):
    root = tl._root(tmp_path, monkeypatch)
    monkeypatch.setenv("SWE_POLICY_CANARY_K", "0")
    tl._stub(monkeypatch)
    _harder_to_r1(root)
    monkeypatch.setenv("EVOLVE_TRAINING_STALL_MIN", "1")
    sid = _revert_signal(root, group=20, rev=1)
    launch = root.run(tl.RUN).path / "launch.json"
    launch.write_text("{}")
    old = 1_700_000_000
    os.utime(launch, (old, old))
    result = od.run_round(root, workers=1)
    assert result["handled"] == 0 and result["dropped"] == 1
    assert od.load_ledger(root)[sid]["reason"] == "training_stalled"
    assert root.evolution.task("tw_a").latest_rev() == 1


SEED_HOOK = {"pre_test_sh": "pin seed\n", "pretest_env_identity": "image:seed"}


def _edit_live_row(root: layout.Root, **md) -> None:
    """A tool's edit of the task's live row (resources, pin hook), published
    as the next version the way every mix change is."""
    row = json.loads(root.mix.read_live())
    tmax = md.pop("tmax", None)
    row["metadata"].update(md)
    if tmax is not None:
        row["metadata"]["tmax"] = {**row["metadata"].get("tmax", {}), **tmax}
    layout.write_mix(root.mix.live, [json.dumps(row)])


@pytest.mark.parametrize("target", [0, 1])
def test_revert_row_takes_resources_and_pin_hook_from_the_target_as_published(
    tmp_path, monkeypatch, target
):
    """The reverted row is sized and pinned like r<target> was when it was
    published, not like the row it replaces (which a rewrite or a tool may
    have resized or re-pinned since)."""
    root = tl._root(tmp_path, monkeypatch, tmax=SEED_HOOK)
    monkeypatch.setenv("SWE_POLICY_CANARY_K", "0")
    tl._stub(monkeypatch)
    _harder_to_r1(root)  # r1: the stub measures cpu 2 / mem 4 / disk 2
    r1_row = json.loads(root.mix.read_live())["metadata"]
    current = 1
    if target == 1:
        tl._signal(root, group=8, rev=1)
        h = od.handle(root, od._replay_signal(root, f"{tl.RUN}/tw_a--g8"), declared={})
        od.fold(root, [h])
        od._close(root, h, dry=False)
        current = 2
    # The row being replaced is resized and re-pinned by hand.
    _edit_live_row(
        root, daytona_cpu=8, daytona_mem_gb=32, daytona_disk_gb=40,
        tmax={"pre_test_sh": "pin edited\n", "pretest_env_identity": "image:edited"},
    )

    h = od.handle(root, od._replay_signal(root, _revert_signal(root, group=20, rev=current)), declared={})
    od.fold(root, [h])
    od._close(root, h, dry=False)

    md = json.loads(root.mix.read_live())["metadata"]
    assert md["rev"] == current + 1
    want = (
        {"daytona_cpu": 1, "daytona_mem_gb": 2, "daytona_disk_gb": 2}
        if target == 0
        else {k: r1_row[k] for k in ("daytona_cpu", "daytona_mem_gb", "daytona_disk_gb")}
    )
    assert {k: md[k] for k in want} == want
    if target == 1:
        assert want == {"daytona_cpu": 2, "daytona_mem_gb": 4, "daytona_disk_gb": 2}
    assert md["tmax"]["pre_test_sh"] == SEED_HOOK["pre_test_sh"]
    assert md["tmax"]["pretest_env_identity"] == SEED_HOOK["pretest_env_identity"]


# The signal rollouter._track_build_failure writes, as eb73185b
# writes it and its test_two_in_a_row_raise_one_revert asserts it: two groups
# of r1 (here) failed to build, the second raised the revert.
RECORDED_BUILD_ERROR = (
    "DaytonaError: Failed to create sandbox: Failure during waiting for sandbox "
    "to start: Sandbox 7b7f failed to start with state: SandboxState.BUILD_FAILED, "
    'error reason: process "/bin/sh -c curl -fsSL https://github.com/x/y" did '
    "not complete successfully: exit code: 22 (The requested URL returned error: "
    "503)"
)


def _build_failed_signal(root: layout.Root, *, rev: int, groups: list[int]) -> str:
    run = root.run(tl.RUN)
    records = [f"rollouts/tw_a/g{groups[-1]}-r{i}.jsonl" for i in range(4)]
    layout.write_json_atomic(
        run.signal("tw_a", groups[-1]),
        {
            "task": "tw_a",
            "rev": rev,
            "version": "v7",
            "run": run.name,
            "group": groups[-1],
            "direction": "revert",
            "reason": "build_failed",
            "consecutive_build_failures": len(groups),
            "failed_groups": groups,
            "build_error_tail": RECORDED_BUILD_ERROR[-2000:],
            "solved": 0,
            "total": 0,
            "attempts": [],
            "infra_failed": len(records),
            "records": records,
            "created": layout.stamp(),
        },
    )
    return layout.signal_id(tl.RUN, "tw_a", groups[-1])


def test_trainer_revert_signal_is_read_and_reverted(tmp_path, monkeypatch):
    root = tl._root(tmp_path, monkeypatch)
    monkeypatch.setenv("SWE_POLICY_CANARY_K", "0")
    tl._stub(monkeypatch)
    harder = _harder_to_r1(root)
    sid = _build_failed_signal(root, rev=1, groups=[10, 11])

    data, junk = od.read_signal(root.run(tl.RUN).signal("tw_a", 11))
    assert junk is None and data["direction"] == "revert"
    result = od.run_round(root, workers=1)

    assert result["handled"] == 1 and result["accepted"] == 1
    task = root.evolution.task("tw_a")
    assert task.latest_rev() == 2
    assert json.loads(root.mix.read_live())["metadata"]["rev"] == 2
    assert (task.rev(2) / "instruction.md").read_text() == tl.SEED["instruction.md"]
    (bf,) = [e for e in layout.read_jsonl(task.lineage) if e.get("event") == "build_failed"]
    assert bf == {
        **bf,
        "rev": 1,
        "rewrite": f"rewrites/{harder['rewrite'].path.name}",
        "signal": sid,
        "reason": "build_failed",
        "failed_groups": [10, 11],
    }
    meta = json.loads((task.path / bf["reverted_by"] / "rewrite.json").read_text())
    assert meta["build_error_tail"] == RECORDED_BUILD_ERROR
    assert meta["failed_groups"] == [10, 11]


def test_revert_signal_with_an_unknown_reason_is_junk(tmp_path, monkeypatch):
    root = tl._root(tmp_path, monkeypatch)
    _build_failed_signal(root, rev=1, groups=[10, 11])
    path = root.run(tl.RUN).signal("tw_a", 11)
    layout.write_json_atomic(path, {**json.loads(path.read_text()), "reason": "something_else"})
    data, junk = od.read_signal(path)
    assert data is None and junk == "unknown revert reason 'something_else'"
