# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Streaming validation (validation_stream.py): off by default, the same
per-attempt output as the batch pass, and refill driven by the gate backlog."""

from __future__ import annotations

import asyncio
import dataclasses
import json
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from backbone.torchtitan.rl import controller as controller_mod
from backbone.torchtitan.rl.actors.generator import SamplingConfig
from backbone.torchtitan.rl.controller import (
    AsyncLoopConfig,
    Controller,
    ValidationConfig,
)
from backbone.torchtitan.rl.eval_trace_recorder import ValidationTraceRecorder
from backbone.torchtitan.rl.rollout import (
    Rollout,
    RolloutGroup,
    RolloutStatus,
    RolloutTurn,
)
from backbone.torchtitan.rl.types import RolloutTurnID
from backbone.torchtitan.rl.validation_stream import (
    is_capacity_failure,
    StreamQueue,
    ValidationStreamConfig,
)


def _decode(token_ids: list[int]) -> str:
    return " ".join(f"t{t}" for t in token_ids)


def _group(group_id: int, rewards: list[float]) -> RolloutGroup:
    rollouts = []
    for i, reward in enumerate(rewards):
        turn = RolloutTurn(
            rollout_id=RolloutTurnID(group_id=group_id, rollout_id=i, turn_id=0),
            prompt_token_ids=[1, 2],
            completion_token_ids=[3],
            completion_logprobs=[0.0],
            min_policy_version=0,
            prompt_messages=[{"role": "user", "content": "task"}],
            completion_message={"role": "assistant", "content": "ls"},
            env_messages=[],
        )
        rollouts.append(
            Rollout(
                group_id=group_id,
                rollout_id=i,
                status=RolloutStatus.COMPLETED,
                reward=reward,
                reward_breakdown={"tmax": reward},
                diagnostics={"finish_reason": "submit"},
                turns=[turn],
            )
        )
    return RolloutGroup(group_id=group_id, rollouts=rollouts)


def _write_batch(queue_dir: Path, name: str, task_ids: list[str]) -> None:
    batches = queue_dir / "batches"
    batches.mkdir(parents=True, exist_ok=True)
    tmp = batches / f".{name}.tmp"
    tmp.write_text("".join(json.dumps({"id": t}) + "\n" for t in task_ids))
    os.replace(tmp, batches / f"{name}.jsonl")


# ---------------------------------------------------------------- config


def test_stream_is_off_by_default() -> None:
    assert not ValidationConfig().stream.enabled
    assert not ValidationStreamConfig().enabled


def test_stream_needs_trace_recorder_and_zero_steps() -> None:
    stream = ValidationStreamConfig(queue_dir="/q")
    with pytest.raises(ValueError, match="trace"):
        ValidationConfig(stream=stream)
    validation = ValidationConfig(
        stream=stream, trace=ValidationTraceRecorder.Config(enable=True)
    )
    AsyncLoopConfig(num_training_steps=0, validation=validation)
    with pytest.raises(ValueError, match="0-step"):
        AsyncLoopConfig(num_training_steps=3, validation=validation)


# ---------------------------------------------------------------- queue


def test_queue_reads_whole_batches_in_name_order(tmp_path: Path) -> None:
    queue = StreamQueue(tmp_path)
    assert queue.poll() == []
    _write_batch(tmp_path, "b2", ["c"])
    _write_batch(tmp_path, "b1", ["a", "b"])
    (tmp_path / "batches" / ".b3.tmp").write_text('{"id": "x"}\n')
    assert queue.poll() == ["b1", "b2"]
    assert queue.poll() == []
    got = [queue.pop() for _ in range(queue.num_pending())]
    assert [(i.batch, i.row_index, i.row["id"]) for i in got] == [
        ("b1", 0, "a"),
        ("b1", 1, "b"),
        ("b2", 0, "c"),
    ]
    assert not queue.closed()
    (tmp_path / "CLOSED").touch()
    assert queue.closed()


# ---------------------------------------------------------------- recorder


def test_stream_report_matches_batch_report(tmp_path: Path) -> None:
    """Per-group trace writing plus write_report gives the batch pass's
    index.json and summary counts for the same groups."""
    recorder = ValidationTraceRecorder(
        ValidationTraceRecorder.Config(enable=True), dump_dir=str(tmp_path / "a")
    )
    groups = [_group(-1, [1.0, 0.0]), _group(-2, [0.0, 0.0])]
    summary = recorder.record(
        policy_version=0,
        groups=groups,
        task_ids=["t1", "t2"],
        decode=_decode,
        expected_num_tasks=2,
        expected_num_trials=4,
    )
    batch_dir = tmp_path / "a" / "validation_traces" / "step-0"

    stream_dir = tmp_path / "b"
    rows = []
    for task_id, group in zip(["t1", "t2"], groups):
        rows += recorder.record_group_traces(
            report_dir=stream_dir, task_id=task_id, group=group, decode=_decode
        )
    stream_summary = recorder.write_report(
        report_dir=stream_dir,
        policy_version=0,
        num_tasks=2,
        rows=rows,
        expected_num_tasks=2,
        expected_num_trials=4,
    )
    assert json.loads((stream_dir / "index.json").read_text()) == json.loads(
        (batch_dir / "index.json").read_text()
    )
    assert dataclasses.replace(stream_summary, report_dir="") == dataclasses.replace(
        summary, report_dir=""
    )
    for row in rows:
        assert (stream_dir / row["path"]).read_text() == (
            batch_dir / row["path"]
        ).read_text()


# ---------------------------------------------------------------- controller


class _FakeGate:
    """Counts attempts as the tmax gate would: k per started group, freed
    when the group finishes."""

    def __init__(self, capacity: int) -> None:
        self.capacity = capacity
        self.running = 0
        self.max_running = 0

    def backlog(self) -> int:
        return self.running - self.capacity


def _stream_controller(
    tmp_path: Path, *, group_size: int, capacity: int, fail_task: str | None = None
):
    controller = object.__new__(Controller)
    validation = ValidationConfig(
        num_samples=1,
        group_size=group_size,
        temperature=1.0,
        trace=ValidationTraceRecorder.Config(enable=True),
        stream=ValidationStreamConfig(
            queue_dir=str(tmp_path / "queue"),
            poll_interval_sec=0.01,
            idle_exit_sec=0,
            engine_check_interval_sec=0,
        ),
    )
    controller.config = SimpleNamespace(
        dump_folder=str(tmp_path / "dump"),
        num_eval_generators=0,
        async_loop=SimpleNamespace(validation=validation),
    )
    controller._sampling = SamplingConfig(temperature=0.0, top_p=1.0, max_tokens=64)
    controller._eval_rollout_workers = []
    controller._next_validation_group_id = -1
    controller.rollout_recorder = MagicMock()
    controller.validation_trace_recorder = ValidationTraceRecorder(
        validation.trace, dump_dir=str(tmp_path / "dump")
    )
    controller.renderer = SimpleNamespace(_tokenizer=SimpleNamespace(decode=_decode))
    gate = _FakeGate(capacity)
    controller._rollouter = SimpleNamespace(
        validation_sample_from_row=lambda row, source="": SimpleNamespace(
            instance_id=row["id"], source=source
        ),
        rollout_backlog=gate.backlog,
    )
    seen = []

    async def run_group(*, sample, group_id, group_size, sampling, worker):
        seen.append((sample.instance_id, group_id, sampling))
        gate.running += group_size
        gate.max_running = max(gate.max_running, gate.running)
        try:
            # A task's number sets its duration, so groups finish out of order.
            await asyncio.sleep(0.01 * (1 + int(sample.instance_id[1:]) % 3))
            if sample.instance_id == fail_task:
                raise RuntimeError("sandbox create failed")
            rewards = [float((int(sample.instance_id[1:]) + i) % 2) for i in range(group_size)]
            return _group(group_id, rewards)
        finally:
            gate.running -= group_size

    controller._run_validation_group = run_group
    return controller, gate, seen


def test_stream_scores_every_queued_group_and_writes_batch_reports(
    tmp_path: Path,
) -> None:
    controller, gate, seen = _stream_controller(
        tmp_path, group_size=2, capacity=4, fail_task="t3"
    )
    queue = tmp_path / "queue"
    _write_batch(queue, "b0", ["t0", "t1", "t2", "t3"])
    _write_batch(queue, "b1", ["t4", "t5"])
    (queue / "CLOSED").touch()

    metrics = asyncio.run(controller.validate(step=0))

    assert sorted(t for t, _, _ in seen) == ["t0", "t1", "t2", "t3", "t4", "t5"]
    # Distinct negative group ids, as the batch pass allocates them.
    assert sorted(g for _, g, _ in seen) == [-6, -5, -4, -3, -2, -1]
    # The validation sampling, not the generator's training sampling.
    assert all(s.temperature == 1.0 and s.num_topk_logprobs == 0 for _, _, s in seen)
    # Refill keeps at most one group's attempts beyond the gate's capacity.
    assert gate.max_running <= 4 + 2 - 1 + 2
    out = tmp_path / "dump" / "validation_stream"
    g = json.loads((out / "groups" / "b0" / "00003.json").read_text())
    assert g["task"] == "t3" and g["rows"] == [] and "sandbox create failed" in g["failed"]
    g = json.loads((out / "groups" / "b1" / "00001.json").read_text())
    assert g["task"] == "t5" and [r["state"] for r in g["rows"]] == ["PASS", "FAIL"]
    index = json.loads((out / "batches" / "b0" / "index.json").read_text())
    # File order, not finishing order; the failed group has no rows.
    assert [r["task"] for r in index] == ["t0", "t0", "t1", "t1", "t2", "t2"]
    summary = json.loads((out / "batches" / "b0" / "summary.json").read_text())
    assert summary["expected_num_tasks"] == 4 and summary["num_tasks"] == 3
    assert summary["valid"] is False
    summary = json.loads((out / "batches" / "b1" / "summary.json").read_text())
    assert summary["valid"] is True and summary["num_trials"] == 4
    by_key = {metric.key: metric for metric in metrics}
    assert "validation/stream_groups" in by_key
    assert controller.rollout_recorder.record.call_count == 5


def test_stream_picks_up_batches_added_while_running(tmp_path: Path) -> None:
    controller, _, seen = _stream_controller(tmp_path, group_size=1, capacity=2)
    queue = tmp_path / "queue"
    _write_batch(queue, "b0", ["t0", "t1"])

    async def feed() -> None:
        while len(seen) < 2:
            await asyncio.sleep(0.005)
        _write_batch(queue, "b1", ["t2"])
        while len(seen) < 3:
            await asyncio.sleep(0.005)
        (queue / "CLOSED").touch()

    async def run() -> None:
        await asyncio.gather(controller.validate(step=0), feed())

    asyncio.run(run())
    out = tmp_path / "dump" / "validation_stream" / "batches"
    assert (out / "b0" / "index.json").exists() and (out / "b1" / "index.json").exists()


def test_stream_exits_when_idle_without_close(tmp_path: Path) -> None:
    controller, _, seen = _stream_controller(tmp_path, group_size=1, capacity=2)
    controller.config.async_loop.validation.stream.idle_exit_sec = 0.05
    asyncio.run(asyncio.wait_for(controller.validate(step=0), timeout=5))
    assert seen == []


def _restart_after_partial_run(tmp_path: Path, *, step: int, resume: bool = True):
    """A first attempt scores b0 fully and b1's first row, then the job restarts
    in the same output directory and reads the whole queue again."""
    queue = tmp_path / "queue"
    _write_batch(queue, "b0", ["t0", "t1"])
    _write_batch(queue, "b1", ["t2", "t3"])
    (queue / "CLOSED").touch()
    first, _, _ = _stream_controller(tmp_path, group_size=2, capacity=4)
    asyncio.run(first.validate(step=0))
    out = tmp_path / "dump" / "validation_stream"
    (out / "groups" / "b1" / "00001.json").unlink()
    (out / "batches" / "b1" / "index.json").unlink()
    again, _, seen = _stream_controller(tmp_path, group_size=2, capacity=4)
    again.config.async_loop.validation.stream.resume = resume
    asyncio.run(again.validate(step=step))
    return out, seen


def test_stream_resume_runs_only_rows_without_a_record(tmp_path: Path) -> None:
    out, seen = _restart_after_partial_run(tmp_path, step=0)
    assert [t for t, _, _ in seen] == ["t3"]
    index = json.loads((out / "batches" / "b1" / "index.json").read_text())
    # The restored row and the rerun row both land in the batch report.
    assert [r["task"] for r in index] == ["t2", "t2", "t3", "t3"]
    summary = json.loads((out / "batches" / "b1" / "summary.json").read_text())
    assert summary["valid"] is True and summary["num_tasks"] == 2


def test_stream_resume_reruns_records_from_another_policy_version(
    tmp_path: Path,
) -> None:
    _, seen = _restart_after_partial_run(tmp_path, step=5)
    assert sorted(t for t, _, _ in seen) == ["t0", "t1", "t2", "t3"]


def test_stream_resume_off_reruns_every_row(tmp_path: Path) -> None:
    _, seen = _restart_after_partial_run(tmp_path, step=0, resume=False)
    assert sorted(t for t, _, _ in seen) == ["t0", "t1", "t2", "t3"]


def test_queue_drop_pending_keeps_order(tmp_path: Path) -> None:
    _write_batch(tmp_path, "b0", ["t0", "t1", "t2"])
    queue = StreamQueue(tmp_path)
    queue.poll()
    assert queue.drop_pending(lambda item: item.row["id"] != "t1") == 1
    assert [queue.pop().row["id"], queue.pop().row["id"]] == ["t0", "t2"]


def test_batch_pass_unchanged_when_stream_off(tmp_path: Path) -> None:
    """With the stream off, validate() goes through the batch collector."""
    controller, _, _ = _stream_controller(tmp_path, group_size=1, capacity=2)
    controller.config.async_loop.validation = ValidationConfig(num_samples=2)
    called = {}

    async def _collect(*, num_groups, group_size, sampling, step):
        called["n"] = num_groups
        return [], [], []

    controller._collect_validation_rollouts = _collect
    controller.validation_trace_recorder = SimpleNamespace(enabled=False)
    asyncio.run(controller.validate(step=0))
    assert called == {"n": 2}
    assert not (tmp_path / "dump" / "validation_stream").exists()


def test_tmax_gate_backlog_counts_live_waiters_minus_free_slots() -> None:
    from backbone.torchtitan.tmax.rollouter import _RolloutIssueGate

    async def run() -> None:
        gate = _RolloutIssueGate(2)
        assert gate.backlog() == -2
        await gate.acquire_sibling((-1, 0))
        assert gate.backlog() == -1
        await gate.acquire_sibling((-1, 1))
        assert gate.backlog() == 0
        waiters = [
            asyncio.create_task(gate.acquire_sibling((-2, i))) for i in range(3)
        ]
        await asyncio.sleep(0)
        assert gate.backlog() == 3
        waiters[0].cancel()
        await asyncio.sleep(0)
        assert gate.backlog() == 2
        gate.release()
        await asyncio.sleep(0)
        assert gate.backlog() == 1
        for w in waiters[1:]:
            w.cancel()
        await asyncio.gather(*waiters, return_exceptions=True)

    asyncio.run(run())


def _infra_group(group_id: int, size: int) -> RolloutGroup:
    group = _group(group_id, [0.0] * size)
    for r in group.rollouts:
        r.diagnostics["infra_failed"] = True
    return group


def test_stream_aborts_after_consecutive_all_infra_groups(tmp_path: Path) -> None:
    """A dead generator fails every attempt at once; the stream must stop
    instead of feeding it the rest of the queue."""
    controller, _, seen = _stream_controller(tmp_path, group_size=2, capacity=2)
    controller.config.async_loop.validation.stream.max_consecutive_failed_groups = 2

    async def run_group(*, sample, group_id, group_size, sampling, worker):
        seen.append((sample.instance_id, group_id, sampling))
        await asyncio.sleep(0.01)
        return _infra_group(group_id, group_size)

    controller._run_validation_group = run_group
    queue = tmp_path / "queue"
    _write_batch(queue, "b0", [f"t{i}" for i in range(20)])
    (queue / "CLOSED").touch()
    with pytest.raises(RuntimeError, match="infra-failed"):
        asyncio.run(controller.validate(step=0))
    assert len(seen) < 20
    out = tmp_path / "dump" / "validation_stream"
    assert not (out / "batches" / "b0" / "index.json").exists()


_QUOTA = (
    "DaytonaValidationError: Failed to create sandbox: Total CPU limit exceeded. "
    "Maximum allowed: 20000."
)


def _quota_group(group_id: int, size: int) -> RolloutGroup:
    group = _infra_group(group_id, size)
    for r in group.rollouts:
        r.diagnostics["failure"] = {"error": _QUOTA, "stage": "setup"}
    return group


def test_is_capacity_failure_needs_every_attempt_quota_refused() -> None:
    assert is_capacity_failure(_quota_group(0, 2))
    assert not is_capacity_failure(_infra_group(0, 2))
    mixed = _quota_group(0, 2)
    mixed.rollouts[1].diagnostics["infra_failed"] = False
    assert not is_capacity_failure(mixed)
    assert not is_capacity_failure(RuntimeError(_QUOTA))
    throttled = _infra_group(0, 1)
    throttled.rollouts[0].diagnostics["failure"] = {
        "error": "DaytonaRateLimitError: Failed to create sandbox: "
        "ThrottlerException: Too Many Requests"
    }
    assert is_capacity_failure(throttled)


def test_stream_waits_out_sandbox_quota_instead_of_aborting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With capacity_retry_max_sec set, quota-refused groups are requeued and
    rerun after a pause; none is scored failed and the stream does not abort."""
    monkeypatch.setattr(controller_mod, "_CAPACITY_BACKOFF_START_SEC", 0.01)
    monkeypatch.setattr(controller_mod, "_CAPACITY_BACKOFF_MAX_SEC", 0.02)
    controller, _, seen = _stream_controller(tmp_path, group_size=2, capacity=2)
    stream = controller.config.async_loop.validation.stream
    stream.max_consecutive_failed_groups = 2
    stream.capacity_retry_max_sec = 60.0
    refusals = {"left": 6}

    async def run_group(*, sample, group_id, group_size, sampling, worker):
        seen.append((sample.instance_id, group_id, sampling))
        await asyncio.sleep(0.01)
        if refusals["left"] > 0:
            refusals["left"] -= 1
            return _quota_group(group_id, group_size)
        return _group(group_id, [1.0] * group_size)

    controller._run_validation_group = run_group
    queue = tmp_path / "queue"
    _write_batch(queue, "b0", ["t0", "t1", "t2"])
    (queue / "CLOSED").touch()
    asyncio.run(controller.validate(step=0))
    out = tmp_path / "dump" / "validation_stream"
    index = json.loads((out / "batches" / "b0" / "index.json").read_text())
    assert [r["task"] for r in index] == ["t0", "t0", "t1", "t1", "t2", "t2"]
    assert all(r["state"] == "PASS" for r in index)
    assert not list((out / "groups" / "b0").glob("*.json")) or all(
        "failed" not in json.loads(f.read_text())
        for f in (out / "groups" / "b0").glob("*.json")
    )
    assert sorted({t for t, _, _ in seen}) == ["t0", "t1", "t2"]
    assert len(seen) == 3 + 6


def test_stream_quota_wait_is_bounded_then_aborts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(controller_mod, "_CAPACITY_BACKOFF_START_SEC", 0.01)
    monkeypatch.setattr(controller_mod, "_CAPACITY_BACKOFF_MAX_SEC", 0.01)
    controller, _, seen = _stream_controller(tmp_path, group_size=1, capacity=2)
    stream = controller.config.async_loop.validation.stream
    stream.max_consecutive_failed_groups = 2
    stream.capacity_retry_max_sec = 0.2

    async def run_group(*, sample, group_id, group_size, sampling, worker):
        seen.append((sample.instance_id, group_id, sampling))
        await asyncio.sleep(0.01)
        return _quota_group(group_id, group_size)

    controller._run_validation_group = run_group
    queue = tmp_path / "queue"
    _write_batch(queue, "b0", ["t0", "t1"])
    (queue / "CLOSED").touch()
    with pytest.raises(RuntimeError, match="infra-failed"):
        asyncio.run(controller.validate(step=0))


def test_stream_quota_refusals_abort_as_before_when_retry_is_off(
    tmp_path: Path,
) -> None:
    controller, _, seen = _stream_controller(tmp_path, group_size=1, capacity=2)
    controller.config.async_loop.validation.stream.max_consecutive_failed_groups = 2

    async def run_group(*, sample, group_id, group_size, sampling, worker):
        seen.append((sample.instance_id, group_id, sampling))
        await asyncio.sleep(0.01)
        return _quota_group(group_id, group_size)

    controller._run_validation_group = run_group
    queue = tmp_path / "queue"
    _write_batch(queue, "b0", [f"t{i}" for i in range(20)])
    (queue / "CLOSED").touch()
    with pytest.raises(RuntimeError, match="infra-failed"):
        asyncio.run(controller.validate(step=0))
    assert len({t for t, _, _ in seen}) == len(seen)


def test_stream_aborts_when_a_generator_engine_stops(tmp_path: Path) -> None:
    controller, _, seen = _stream_controller(tmp_path, group_size=1, capacity=2)
    stream = controller.config.async_loop.validation.stream
    stream.engine_check_interval_sec = 0.05
    stream.max_consecutive_failed_groups = 0

    class _Mesh:
        def __init__(self, v):
            self.v = v

        def get(self, rank):
            return self.v

    calls = []

    async def fanout(method, return_exceptions=False):
        calls.append(method)
        return [_Mesh(True), _Mesh(len(calls) < 3)]

    controller.generator_router = SimpleNamespace(fanout=fanout)

    async def run_group(*, sample, group_id, group_size, sampling, worker):
        seen.append(sample.instance_id)
        await asyncio.sleep(0.05)
        return _group(group_id, [1.0])

    controller._run_validation_group = run_group
    _write_batch(tmp_path / "queue", "b0", [f"t{i}" for i in range(200)])
    with pytest.raises(RuntimeError, match=r"engine\(s\) stopped: \[1\]"):
        asyncio.run(asyncio.wait_for(controller.validate(step=0), timeout=30))
    assert set(calls) == {"engine_alive"}
    assert len(seen) < 200
