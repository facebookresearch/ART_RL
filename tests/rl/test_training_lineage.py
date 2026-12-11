# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass
from types import SimpleNamespace

import pytest

from backbone.torchtitan.rl.controller import Controller
from backbone.torchtitan.rl.training_lineage import TrainingLineageRecorder


@dataclass
class _Sample:
    instance_id: str
    prompt: str


def _jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_recorder_appends_events_and_deduplicates_complete_inputs(tmp_path) -> None:
    recorder = TrainingLineageRecorder(dump_dir=str(tmp_path))
    sample = _Sample(instance_id="task-a", prompt="full prompt")
    lineage = recorder.describe_sample(sample=sample, group_id=4)

    recorder.record_sample(lineage=lineage, sample=sample)
    recorder.record_sample(lineage=lineage, sample=sample)
    recorder.record_event("admitted", lineage=lineage)
    recorder.record_event("trained", lineage=lineage, train_step=9)

    samples = _jsonl(recorder.samples_path)
    events = _jsonl(recorder.events_path)
    assert len(samples) == 1
    assert samples[0]["input"] == {
        "instance_id": "task-a",
        "prompt": "full prompt",
    }
    assert [event["event"] for event in events] == [
        "session_started",
        "admitted",
        "trained",
    ]
    assert events[-1]["train_step"] == 9
    assert events[-1]["occurrence_id"] == lineage["occurrence_id"]


def test_recorder_atomically_marks_optimization_complete(tmp_path) -> None:
    recorder = TrainingLineageRecorder(dump_dir=str(tmp_path))

    recorder.record_optimization_complete(
        policy_version=150,
        requested_training_steps=150,
    )

    marker = json.loads(recorder.optimization_complete_path.read_text())
    assert marker["event"] == "optimization_complete"
    assert marker["record_type"] == "optimization_complete"
    assert marker["policy_version"] == 150
    assert marker["requested_training_steps"] == 150
    assert not list(recorder.root.glob(".optimization_complete.json.*.tmp"))


def test_disabled_pending_tracking_preserves_generic_lineage_contract(tmp_path):
    recorder = TrainingLineageRecorder(dump_dir=str(tmp_path))
    recorder.record_event("dropped", lineage={"task_id": "task"})
    assert _jsonl(recorder.events_path)[-1]["task_id"] == "task"
    assert not recorder.pending_inputs


@pytest.mark.parametrize("crash", [False, True])
def test_controller_heartbeat_closes_on_success_or_interruption(tmp_path, crash):
    async def run():
        controller = object.__new__(Controller)
        controller.config = SimpleNamespace(
            training_heartbeat_interval_sec=0.01, rollout_worker_ping_interval_sec=0
        )
        controller.training_lineage = TrainingLineageRecorder(dump_dir=str(tmp_path))
        controller._training_activity_phase = "starting"
        controller._trainer_policy_version = 3

        async def training():
            controller._training_activity_phase = "training"
            path = controller.training_lineage.training_activity_path
            # Wait for a beat rather than a fixed time: a loaded host can take
            # longer than a few intervals to run the writer thread.
            for _ in range(500):
                await asyncio.sleep(0.01)
                if path.exists() and json.loads(path.read_text())["phase"] == "training":
                    break
            heartbeat = json.loads(path.read_text())
            assert heartbeat["phase"] == "training"
            assert heartbeat["policy_version"] == 3
            if crash:
                raise RuntimeError("preempted")
            controller._training_activity_phase = "complete"

        controller._run = training
        if crash:
            with pytest.raises(RuntimeError, match="preempted"):
                await controller.run()
        else:
            await controller.run()
        heartbeat = json.loads(
            controller.training_lineage.training_activity_path.read_text()
        )
        assert heartbeat["phase"] == ("interrupted" if crash else "complete")
        assert not list(
            controller.training_lineage.root.glob(".training_activity.json.*.tmp")
        )

    asyncio.run(run())


def test_next_unused_group_id_ignores_validation_and_other_counters(tmp_path):
    assert TrainingLineageRecorder(dump_dir=str(tmp_path)).next_unused_group_id == 0
    recorder = TrainingLineageRecorder(dump_dir=str(tmp_path))
    recorder.record_event("claimed", lineage={"group_id": 7, "task_id": "t"})
    recorder.record_event("claimed", lineage={"group_id": -40, "task_id": "v"})
    recorder.record_event("training_data_restored", next_group_id=99)
    with recorder.events_path.open("a") as f:
        f.write('{"event":"claimed","group_id":12')  # crash-truncated tail
    assert TrainingLineageRecorder(dump_dir=str(tmp_path)).next_unused_group_id == 13
