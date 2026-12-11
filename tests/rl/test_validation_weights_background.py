# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""``trainer.validation_weights_background``: the wait for an async full
checkpoint, or the weights-only copy, of a validated step runs on a background
thread, so the trainer loop is not held up; the pass starts once the copy is
complete.

Measured on multi-node 9B before this: the inline wait held the loop 88 s on a step
whose async checkpoint was still being written, and the inline copy 29 s.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import logging
import os
import threading
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
import torch
import torch.distributed.checkpoint as dcp

from backbone.torchtitan.rl.actors import trainer as trainer_mod
from backbone.torchtitan.rl.actors.trainer import PolicyTrainer
from backbone.torchtitan.rl.controller import Controller, ValidationConfig
from backbone.torchtitan.rl.validation_resume import (
    checkpoint_weights_source,
    plan_resume_validation,
    remove_validation_weights,
    validation_weights_dir,
    validation_weights_failed_marker,
    ValidationState,
)


class _TinyModel(torch.nn.Module):
    def __init__(self, value: float) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.full((3,), value))
        self.register_buffer("bias", torch.full((2,), value))


def _saver(calls: list | None = None, *, fail: bool = False, hold: threading.Event | None = None):
    def save(state_dict, *, checkpoint_id, process_group=None):
        if calls is not None:
            calls.append((checkpoint_id, time.monotonic()))
        if hold is not None:
            assert hold.wait(10)
        if fail:
            raise OSError("fsync failed")
        torch.distributed.checkpoint.state_dict_saver.save(
            state_dict, checkpoint_id=checkpoint_id, no_dist=True
        )

    return save


def _trainer(tmp_path, *, policy_version=25, pending=None, save_future=None, wait_sec=5.0):
    trainer = object.__new__(PolicyTrainer)
    trainer.model = _TinyModel(3.0)
    trainer._transfer_dtype = torch.bfloat16
    trainer.policy_version = policy_version
    trainer._pending_save_step = pending
    trainer.config = SimpleNamespace(
        validation_checkpoint_wait_sec=wait_sec, validation_weights_background=True
    )
    trainer.checkpointer = SimpleNamespace(
        folder=str(tmp_path), enable=True, load_only=False, save_future=save_future
    )
    trainer._valweights_executor = None
    trainer._valweights_pg = None
    trainer._valweights_jobs = {}
    return trainer


def _queue(trainer, step) -> bool:
    return asyncio.run(PolicyTrainer.save_validation_weights._method(trainer, step))


def _pin(tmp_path, step) -> ValidationState:
    state = ValidationState(str(tmp_path))
    state.mark_started(step)
    return state


def test_copy_is_written_in_the_background_from_a_snapshot(tmp_path, monkeypatch) -> None:
    hold = threading.Event()
    monkeypatch.setattr(trainer_mod.dcp, "save", _saver(hold=hold))
    _pin(tmp_path, 25)
    trainer = _trainer(tmp_path)
    begin = time.monotonic()
    assert _queue(trainer, 25)
    # Returned while the write is still blocked: the loop is not held up.
    assert time.monotonic() - begin < 5
    assert checkpoint_weights_source(str(tmp_path), 25) is None
    with torch.no_grad():
        trainer.model.weight.fill_(9.0)  # the next optimizer step
    hold.set()
    assert trainer._valweights_jobs[25].result(10) == "written"
    path = validation_weights_dir(str(tmp_path), 25)
    assert checkpoint_weights_source(str(tmp_path), 25) == path
    loaded = {"weight": torch.zeros(3, dtype=torch.bfloat16), "bias": torch.zeros(2)}
    dcp.load(loaded, checkpoint_id=path, no_dist=True)
    assert torch.equal(loaded["weight"], torch.full((3,), 3.0, dtype=torch.bfloat16))
    assert torch.equal(loaded["bias"], torch.full((2,), 3.0))


@pytest.mark.parametrize("outcome", ["finishes", "fails", "times_out"])
def test_pending_full_checkpoint_is_awaited_in_the_background(
    tmp_path, monkeypatch, outcome
) -> None:
    calls: list = []
    monkeypatch.setattr(trainer_mod.dcp, "save", _saver(calls))
    _pin(tmp_path, 26)
    future: concurrent.futures.Future = concurrent.futures.Future()
    trainer = _trainer(
        tmp_path, policy_version=26, pending=26, save_future=future, wait_sec=1.0
    )
    assert _queue(trainer, 26)  # returns before the full save is done
    if outcome == "finishes":
        future.set_result(None)
    elif outcome == "fails":
        future.set_exception(OSError("fsync failed"))
    result = trainer._valweights_jobs[26].result(10)
    assert result == ("covered" if outcome == "finishes" else "written")
    assert bool(calls) is (outcome != "finishes")
    assert not future.cancelled()
    if outcome == "times_out":
        future.set_result(None)


def test_complete_full_checkpoint_queues_nothing(tmp_path, monkeypatch) -> None:
    saver = MagicMock()
    monkeypatch.setattr(trainer_mod.dcp, "save", saver)
    os.makedirs(tmp_path / "step-26")
    (tmp_path / "step-26" / ".metadata").write_bytes(b"")
    trainer = _trainer(tmp_path, policy_version=26)
    assert not _queue(trainer, 26)
    assert trainer._valweights_jobs == {}
    saver.assert_not_called()


def test_two_copies_are_written_one_at_a_time_in_order(tmp_path, monkeypatch) -> None:
    """A second pass comes due while the first copy is still being written."""
    calls: list = []
    hold = threading.Event()
    monkeypatch.setattr(trainer_mod.dcp, "save", _saver(calls, hold=hold))
    state = _pin(tmp_path, 25)
    state.mark_started(50)
    trainer = _trainer(tmp_path)
    assert _queue(trainer, 25)
    trainer.policy_version = 50
    with torch.no_grad():
        trainer.model.weight.fill_(5.0)
    assert _queue(trainer, 50)
    time.sleep(0.3)
    assert [c[0] for c in calls] == [validation_weights_dir(str(tmp_path), 25)]
    hold.set()
    assert trainer._valweights_jobs[25].result(10) == "written"
    assert trainer._valweights_jobs[50].result(10) == "written"
    assert [c[0] for c in calls] == [
        validation_weights_dir(str(tmp_path), 25),
        validation_weights_dir(str(tmp_path), 50),
    ]
    for step, value in ((25, 3.0), (50, 5.0)):
        loaded = {"weight": torch.zeros(3, dtype=torch.bfloat16), "bias": torch.zeros(2)}
        dcp.load(loaded, checkpoint_id=validation_weights_dir(str(tmp_path), step), no_dist=True)
        assert loaded["weight"][0].item() == value


def test_no_copy_when_the_pass_ended_before_the_job_ran(tmp_path, monkeypatch) -> None:
    saver = MagicMock()
    monkeypatch.setattr(trainer_mod.dcp, "save", saver)
    state = _pin(tmp_path, 25)
    state.mark_completed(25)
    trainer = _trainer(tmp_path)
    assert _queue(trainer, 25)
    assert trainer._valweights_jobs[25].result(10) == "ended"
    saver.assert_not_called()


def test_copy_removed_when_the_pass_ended_while_it_was_written(tmp_path, monkeypatch) -> None:
    state = _pin(tmp_path, 25)
    inner = _saver()

    def save(state_dict, *, checkpoint_id, process_group=None):
        inner(state_dict, checkpoint_id=checkpoint_id)
        ValidationState(str(tmp_path)).mark_completed(25)  # controller, meanwhile

    monkeypatch.setattr(trainer_mod.dcp, "save", save)
    trainer = _trainer(tmp_path)
    assert _queue(trainer, 25)
    assert trainer._valweights_jobs[25].result(10) == "written"
    assert not os.path.exists(validation_weights_dir(str(tmp_path), 25))
    del state


def test_failed_copy_leaves_a_marker(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(trainer_mod.dcp, "save", _saver(fail=True))
    _pin(tmp_path, 25)
    trainer = _trainer(tmp_path)
    assert _queue(trainer, 25)
    assert trainer._valweights_jobs[25].result(10) == "failed"
    assert os.path.exists(validation_weights_failed_marker(str(tmp_path), 25))
    assert checkpoint_weights_source(str(tmp_path), 25) is None


def test_kill_while_the_copy_is_written_abandons_the_pass_and_cleans_up(tmp_path) -> None:
    """A copy cut off by a kill has shards but no .metadata (DCP writes it last)."""
    partial = validation_weights_dir(str(tmp_path), 25)
    os.makedirs(partial)
    open(os.path.join(partial, "__0_0.distcp"), "wb").close()
    state = _pin(tmp_path, 25)
    assert checkpoint_weights_source(str(tmp_path), 25) is None
    plan = plan_resume_validation(
        start_step=30,
        initial_policy_version=0,
        num_training_steps=300,
        interval=25,
        num_samples=89,
        state=state,
        has_eval_generators=True,
        checkpoint_exists=lambda s: checkpoint_weights_source(str(tmp_path), s) is not None,
    )
    assert plan.replay_step is None and plan.abandon_steps == (25,)
    state.mark_abandoned(25)
    assert not os.path.exists(partial)
    assert remove_validation_weights(str(tmp_path)) == []


def test_close_cancels_queued_copies(tmp_path, monkeypatch) -> None:
    hold = threading.Event()
    monkeypatch.setattr(trainer_mod.dcp, "save", _saver(hold=hold))
    state = _pin(tmp_path, 25)
    state.mark_started(50)
    trainer = _trainer(tmp_path)
    assert _queue(trainer, 25)
    trainer.policy_version = 50
    assert _queue(trainer, 50)
    asyncio.run(PolicyTrainer.close._method(trainer))
    hold.set()
    assert trainer._valweights_jobs[50].cancelled()
    assert trainer._valweights_jobs[25].result(10) == "written"


# ------------------------------------------------------------------ controller


def _controller(tmp_path, timeout=30.0) -> Controller:
    controller = object.__new__(Controller)
    controller.config = SimpleNamespace(
        async_loop=SimpleNamespace(
            validation=ValidationConfig(
                num_samples=89, interval=25, run_async=True, weights_ready_timeout_sec=timeout
            )
        )
    )
    controller._validation_state = ValidationState(str(tmp_path))
    controller._validation_weights_staged = {}
    controller._validation_results = {}
    controller._trainer_policy_version = 25
    controller._get_rank_0_value = lambda values: values[0]
    return controller


def test_pass_waits_until_the_copy_is_complete(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(asyncio, "sleep", _fast_sleep())
    controller = _controller(tmp_path)
    controller.trainer = SimpleNamespace(
        save_validation_weights=SimpleNamespace(call=AsyncMock(return_value={0: True}))
    )
    order: list[str] = []

    async def validate(*, step):
        order.append("pass")
        return {}

    controller.validate = validate
    controller.metrics_processor = MagicMock()

    async def run() -> None:
        await controller._save_validation_weights(25)
        assert 25 in controller._validation_state.in_flight  # pinned before the job
        task = asyncio.create_task(controller._validate_and_log(step=25))
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        assert order == []
        path = validation_weights_dir(str(tmp_path), 25)
        os.makedirs(path)
        open(os.path.join(path, ".metadata"), "wb").close()
        order.append("copy complete")
        await asyncio.wait_for(task, 10)

    asyncio.run(run())
    assert order == ["copy complete", "pass"]
    assert controller._validation_state.completed == {25}
    assert not os.path.exists(validation_weights_dir(str(tmp_path), 25))


@pytest.mark.parametrize("case", ["covered", "failed", "timeout"])
def test_pass_does_not_wait_forever(tmp_path, monkeypatch, caplog, case) -> None:
    monkeypatch.setattr(asyncio, "sleep", _fast_sleep())
    controller = _controller(tmp_path, timeout=0.2)
    queued = case != "covered"
    controller.trainer = SimpleNamespace(
        save_validation_weights=SimpleNamespace(call=AsyncMock(return_value={0: queued}))
    )
    if case == "failed":
        os.makedirs(validation_weights_dir(str(tmp_path), 25))
        open(validation_weights_failed_marker(str(tmp_path), 25), "w").close()

    async def run() -> None:
        await controller._save_validation_weights(25)
        await asyncio.wait_for(controller._wait_for_validation_weights(25), 10)

    with caplog.at_level(logging.INFO):
        asyncio.run(run())
    text = caplog.text
    if case == "covered":
        assert "[validation-weights] pass at step 25" not in text
    else:
        assert ("failed" if case == "failed" else "not complete after") in text


def test_trainer_error_does_not_hold_the_pass(tmp_path) -> None:
    controller = _controller(tmp_path)
    controller.trainer = SimpleNamespace(
        save_validation_weights=SimpleNamespace(call=AsyncMock(side_effect=OSError("x")))
    )

    async def run() -> None:
        await controller._save_validation_weights(25)
        await asyncio.wait_for(controller._wait_for_validation_weights(25), 5)

    asyncio.run(run())


def _fast_sleep():
    real = asyncio.sleep

    async def sleep(delay, *args, **kwargs):
        return await real(min(delay, 0.01), *args, **kwargs)

    return sleep
