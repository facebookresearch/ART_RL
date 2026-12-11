# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""``validation.resume_pending_only``: a restart must not cost a validation point,
nor add one no other run has.

Observed: a run rescheduled while its step-25 background pass was running resumed
at step 34, scored step 34 (a version the static baseline never evaluates), and
could not score step 25 again because checkpoint rotation had deleted it. Now every
pass is recorded beside the checkpoints, rotation keeps the checkpoint of a pass
still running, and a resume re-scores the interrupted pass on that checkpoint
instead of scoring ``start_step``.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import json
import logging
import os
import queue
import re
import threading
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
import torch
import torch.distributed.checkpoint as dcp

from backbone.torchtitan.rl.actors import trainer as trainer_mod
from backbone.torchtitan.rl.actors.trainer import (
    _keep_milestone_checkpoints,
    PolicyTrainer,
)
from backbone.torchtitan.rl.controller import Controller, ValidationConfig
from backbone.torchtitan.rl.validation_resume import (
    checkpoint_weights_source,
    pinned_checkpoint_steps,
    plan_resume_validation,
    ResumeValidationPlan,
    VALIDATION_STATE_FILE,
    VALIDATION_WEIGHTS_DIR,
    validation_weights_dir,
    ValidationState,
)


# ---------------------------------------------------------------- state file


def test_state_round_trips_and_pins_only_passes_in_flight(tmp_path) -> None:
    state = ValidationState(str(tmp_path))
    assert not state.existed
    assert pinned_checkpoint_steps(str(tmp_path)) == set()

    state.mark_started(0)
    state.mark_completed(0)
    state.mark_started(25)
    assert pinned_checkpoint_steps(str(tmp_path)) == {25}

    reread = ValidationState(str(tmp_path))
    assert reread.existed
    assert reread.in_flight == {25}
    assert reread.completed == {0}

    reread.mark_abandoned(25)
    assert pinned_checkpoint_steps(str(tmp_path)) == set()
    assert ValidationState(str(tmp_path)).abandoned == {25}


def test_unreadable_state_pins_nothing(tmp_path) -> None:
    (tmp_path / VALIDATION_STATE_FILE).write_text("{not json")
    assert pinned_checkpoint_steps(str(tmp_path)) == set()
    assert not ValidationState(str(tmp_path)).existed


def test_state_file_is_not_taken_for_a_checkpoint() -> None:
    assert re.search(r"step-(\d+)", VALIDATION_STATE_FILE) is None


# ---------------------------------------------------------------------- plan


def _state(tmp_path, *, in_flight=(), completed=()) -> ValidationState:
    (tmp_path / VALIDATION_STATE_FILE).write_text(
        json.dumps({"in_flight": list(in_flight), "completed": list(completed)})
    )
    return ValidationState(str(tmp_path))


def _plan(state, **overrides) -> ResumeValidationPlan:
    kwargs = dict(
        start_step=34,
        initial_policy_version=0,
        num_training_steps=300,
        interval=25,
        num_samples=89,
        state=state,
        has_eval_generators=True,
        checkpoint_exists=lambda step: True,
    )
    kwargs.update(overrides)
    return plan_resume_validation(**kwargs)


def test_interrupted_pass_is_rescored_instead_of_start_step(tmp_path) -> None:
    """The incident: pass 25 cut off, resume at 34."""
    plan = _plan(_state(tmp_path, in_flight=[25], completed=[0]))
    assert plan == ResumeValidationPlan(run_start_step=False, replay_step=25)


@pytest.mark.parametrize(
    "overrides",
    [
        {"has_eval_generators": False},
        {"checkpoint_exists": lambda step: False},
    ],
)
def test_interrupted_pass_without_eval_generators_or_checkpoint_is_abandoned(
    tmp_path, overrides
) -> None:
    plan = _plan(_state(tmp_path, in_flight=[25]), **overrides)
    assert plan == ResumeValidationPlan(run_start_step=False, abandon_steps=(25,))


@pytest.mark.parametrize(
    "overrides",
    [
        {"start_step": 0},  # fresh run
        {"start_step": 20, "initial_policy_version": 20},  # warm start
        {"num_training_steps": 0},  # 0-step eval run
        {"num_samples": 0},
    ],
)
def test_runs_that_are_not_resumes_validate_start_step(tmp_path, overrides) -> None:
    plan = _plan(_state(tmp_path, in_flight=[25], completed=[34]), **overrides)
    assert plan == ResumeValidationPlan(run_start_step=True)


@pytest.mark.parametrize(
    "start_step, completed, with_state, expected",
    [
        (50, [], True, True),  # interval point never finished
        (50, [50], True, False),  # already scored before the restart
        (50, [], False, True),  # no record: cannot tell, so score it
        (34, [], False, False),  # not an interval point
        (300, [], True, False),  # final step: the post-training pass scores it
    ],
)
def test_resume_scores_start_step_only_when_it_is_owed(
    tmp_path, start_step, completed, with_state, expected
) -> None:
    state = _state(tmp_path, completed=completed) if with_state else None
    plan = _plan(state, start_step=start_step)
    assert plan.run_start_step is expected
    assert plan.replay_step is None


def test_interrupted_pass_at_start_step_is_scored_live_or_unpinned(tmp_path) -> None:
    plan = _plan(_state(tmp_path, in_flight=[50]), start_step=50)
    assert plan == ResumeValidationPlan(run_start_step=True)
    plan = _plan(_state(tmp_path, in_flight=[50], completed=[50]), start_step=50)
    assert plan == ResumeValidationPlan(run_start_step=False, abandon_steps=(50,))


def test_pass_past_the_resumed_version_is_abandoned(tmp_path) -> None:
    plan = _plan(_state(tmp_path, in_flight=[50]), start_step=40)
    assert plan == ResumeValidationPlan(run_start_step=False, abandon_steps=(50,))


# ------------------------------------------------------------------ rotation


def _checkpointer(tmp_path, steps, keep):
    for step in steps:
        (tmp_path / f"step-{step}").mkdir()
    stock = MagicMock()
    return SimpleNamespace(
        folder=str(tmp_path),
        keep_latest_k=keep,
        purge_queue=queue.Queue(),
        _should_purge=lambda: True,
        _purge_stale_checkpoints=stock,
    ), stock


def _queued(checkpointer) -> list[str]:
    items = []
    while not checkpointer.purge_queue.empty():
        items.append(checkpointer.purge_queue.get().rsplit("/", 1)[-1])
    return sorted(items, key=lambda name: int(name.split("-")[1]))


def test_rotation_without_pins_or_milestones_is_the_stock_purge(tmp_path) -> None:
    checkpointer, stock = _checkpointer(tmp_path, [10, 20, 30, 40], keep=2)
    _keep_milestone_checkpoints(checkpointer, 0)
    checkpointer._purge_stale_checkpoints()
    stock.assert_called_once_with()
    assert _queued(checkpointer) == []


def test_rotation_keeps_the_checkpoint_a_pass_is_scoring(tmp_path) -> None:
    checkpointer, stock = _checkpointer(tmp_path, [20, 25, 30, 35], keep=2)
    ValidationState(str(tmp_path)).mark_started(25)
    _keep_milestone_checkpoints(checkpointer, 0)
    checkpointer._purge_stale_checkpoints()
    stock.assert_not_called()
    assert _queued(checkpointer) == ["step-20"]

    # Once the pass ends nothing is pinned, and the stock purge takes over.
    ValidationState(str(tmp_path)).mark_completed(25)
    checkpointer._purge_stale_checkpoints()
    stock.assert_called_once_with()


def test_rotation_keeps_milestones_and_pins_together(tmp_path) -> None:
    checkpointer, _ = _checkpointer(tmp_path, [10, 15, 20, 25, 30, 35], keep=2)
    ValidationState(str(tmp_path)).mark_started(15)
    _keep_milestone_checkpoints(checkpointer, 10)
    checkpointer._purge_stale_checkpoints()
    assert _queued(checkpointer) == ["step-25"]


# ------------------------------------------------------------- pinned weights


class _TinyModel(torch.nn.Module):
    def __init__(self, value: float) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.full((3,), value))
        self.register_buffer("bias", torch.full((2,), value))


def test_trainer_pushes_checkpoint_weights_without_touching_the_live_model(
    tmp_path, monkeypatch
) -> None:
    # A checkpoint holds the model keys flattened beside the other training state.
    old = _TinyModel(1.0)
    dcp.save(
        {**old.state_dict(), "train_state": {"policy_version": 25}},
        checkpoint_id=str(tmp_path / "step-25"),
        no_dist=True,
    )
    trainer = object.__new__(PolicyTrainer)
    trainer.model = _TinyModel(7.0)
    trainer._transfer_dtype = torch.bfloat16
    trainer._pushed_once = False
    trainer.checkpointer = SimpleNamespace(folder=str(tmp_path))
    pushed = {}

    async def put_state_dict(state_dict, key, **kwargs):
        pushed[key] = state_dict

    monkeypatch.setattr(trainer_mod.ts, "put_state_dict", put_state_dict)
    monkeypatch.setattr(trainer_mod.dcp, "load", _no_dist_load)
    asyncio.run(PolicyTrainer.push_model_state_dict._method(trainer, checkpoint_step=25))

    sent = pushed["model_state_dict"]
    assert torch.equal(sent["weight"], torch.ones(3, dtype=torch.bfloat16))
    # Buffers keep their declared dtype (_cast_state_dict_parameters_for_transfer).
    assert torch.equal(sent["bias"], torch.ones(2))
    assert torch.equal(trainer.model.weight.detach(), torch.full((3,), 7.0))
    assert not trainer._pushed_once

    with pytest.raises(FileNotFoundError):
        trainer._read_checkpoint_model_state_dict(30)


def test_checkpoint_without_metadata_is_not_read(tmp_path, monkeypatch) -> None:
    """A folder whose save was cut off has shards but no ``.metadata``."""
    dcp.save(
        _TinyModel(1.0).state_dict(), checkpoint_id=str(tmp_path / "step-25"), no_dist=True
    )
    (tmp_path / "step-25" / ".metadata").unlink()
    trainer = object.__new__(PolicyTrainer)
    trainer.model = _TinyModel(7.0)
    trainer._transfer_dtype = None
    trainer.checkpointer = SimpleNamespace(folder=str(tmp_path))
    monkeypatch.setattr(trainer_mod.dcp, "load", _no_dist_load)
    with pytest.raises(FileNotFoundError, match=".metadata"):
        trainer._read_checkpoint_model_state_dict(25)
    assert checkpoint_weights_source(str(tmp_path), 25) is None


def _no_dist_load(state_dict, *, checkpoint_id):
    torch.distributed.checkpoint.state_dict_loader.load(
        state_dict, checkpoint_id=checkpoint_id, no_dist=True
    )


def _no_dist_save(state_dict, *, checkpoint_id):
    torch.distributed.checkpoint.state_dict_saver.save(
        state_dict, checkpoint_id=checkpoint_id, no_dist=True
    )


def _weights_trainer(
    tmp_path, *, policy_version=25, pending=None, save_future=None, wait_sec=300.0
):
    trainer = object.__new__(PolicyTrainer)
    trainer.model = _TinyModel(3.0)
    trainer._transfer_dtype = torch.bfloat16
    trainer._pushed_once = False
    trainer.policy_version = policy_version
    trainer._pending_save_step = pending
    trainer.config = SimpleNamespace(validation_checkpoint_wait_sec=wait_sec)
    trainer.checkpointer = SimpleNamespace(
        folder=str(tmp_path), enable=True, load_only=False, save_future=save_future
    )
    return trainer


@pytest.mark.parametrize("outcome", ["finishes", "times_out", "fails"])
def test_pending_async_save_is_awaited_before_deciding(
    tmp_path, monkeypatch, caplog, outcome
) -> None:
    """The full checkpoint of the validated step is still being written: wait for
    it, and write a weights-only copy only if it does not finish cleanly."""
    monkeypatch.setattr(trainer_mod.dcp, "save", _no_dist_save)
    future: concurrent.futures.Future = concurrent.futures.Future()
    if outcome == "finishes":
        threading.Timer(0.2, future.set_result, args=(None,)).start()
    elif outcome == "fails":
        future.set_exception(OSError("fsync failed"))
    trainer = _weights_trainer(
        tmp_path, policy_version=26, pending=26, save_future=future, wait_sec=2.0
    )
    with caplog.at_level(logging.INFO, logger=trainer_mod.logger.name):
        wrote = asyncio.run(PolicyTrainer.save_validation_weights._method(trainer, 26))
    assert wrote is (outcome != "finishes")
    copy = validation_weights_dir(str(tmp_path), 26)
    assert checkpoint_weights_source(str(tmp_path), 26) == (copy if wrote else None)
    waited = [r.getMessage() for r in caplog.records if "waited" in r.getMessage()]
    assert len(waited) == 1 and "async checkpoint save of step 26" in waited[0]
    assert {"finishes": "finished", "times_out": "timed out", "fails": "failed"}[
        outcome
    ] in waited[0]
    # A timeout leaves the save running: it is not cancelled.
    assert not future.cancelled()
    if outcome == "times_out":
        future.set_result(None)


def test_weights_only_copy_is_written_in_transfer_dtype_and_read_back(
    tmp_path, monkeypatch
) -> None:
    """Interval 2 and validation interval 25: step 25 has no full checkpoint."""
    monkeypatch.setattr(trainer_mod.dcp, "save", _no_dist_save)
    monkeypatch.setattr(trainer_mod.dcp, "load", _no_dist_load)
    trainer = _weights_trainer(tmp_path)
    save = PolicyTrainer.save_validation_weights._method
    assert asyncio.run(save(trainer, 25))
    path = validation_weights_dir(str(tmp_path), 25)
    assert checkpoint_weights_source(str(tmp_path), 25) == path
    # Only the model, parameters in bf16, buffers in their own dtype.
    metadata = dcp.FileSystemReader(path).read_metadata()
    assert set(metadata.state_dict_metadata) == {"weight", "bias"}
    assert metadata.state_dict_metadata["weight"].properties.dtype == torch.bfloat16
    assert metadata.state_dict_metadata["bias"].properties.dtype == torch.float32

    trainer.model = _TinyModel(9.0)  # training moved on
    pushed = {}

    async def put_state_dict(state_dict, key, **kwargs):
        pushed[key] = state_dict

    monkeypatch.setattr(trainer_mod.ts, "put_state_dict", put_state_dict)
    asyncio.run(PolicyTrainer.push_model_state_dict._method(trainer, checkpoint_step=25))
    sent = pushed["model_state_dict"]
    assert torch.equal(sent["weight"], torch.full((3,), 3.0, dtype=torch.bfloat16))
    assert torch.equal(sent["bias"], torch.full((2,), 3.0))


@pytest.mark.parametrize("covered_by", ["complete", "pending"])
def test_no_weights_only_copy_when_a_full_checkpoint_covers_the_step(
    tmp_path, monkeypatch, covered_by
) -> None:
    saver = MagicMock()
    monkeypatch.setattr(trainer_mod.dcp, "save", saver)
    if covered_by == "complete":
        (tmp_path / "step-26").mkdir()
        (tmp_path / "step-26" / ".metadata").write_bytes(b"")
        trainer = _weights_trainer(tmp_path, policy_version=26)
    else:  # async save of this step still being written
        trainer = _weights_trainer(tmp_path, policy_version=26, pending=26)
    assert not asyncio.run(PolicyTrainer.save_validation_weights._method(trainer, 26))
    saver.assert_not_called()


def test_weights_only_copy_refuses_other_weights(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(trainer_mod.dcp, "save", MagicMock())
    trainer = _weights_trainer(tmp_path, policy_version=26)
    with pytest.raises(ValueError):
        asyncio.run(PolicyTrainer.save_validation_weights._method(trainer, 25))


def test_weights_only_copy_is_deleted_when_its_pass_ends(tmp_path) -> None:
    for step in (25, 50):
        path = validation_weights_dir(str(tmp_path), step)
        os.makedirs(path)
        open(os.path.join(path, ".metadata"), "wb").close()
    state = ValidationState(str(tmp_path))
    state.mark_started(50)
    state.mark_completed(50)
    # 25 has no pass in flight either: an orphan, removed as well.
    assert not os.path.exists(validation_weights_dir(str(tmp_path), 50))
    assert not os.path.exists(validation_weights_dir(str(tmp_path), 25))
    assert re.search(r"step-(\d+)", VALIDATION_WEIGHTS_DIR) is None


# ------------------------------------------------------------------ controller


def _controller(tmp_path, *, eval_router=True, start_step=34) -> Controller:
    controller = object.__new__(Controller)
    controller.config = SimpleNamespace(
        async_loop=SimpleNamespace(
            num_training_steps=300,
            validation=ValidationConfig(num_samples=89, interval=25, run_async=True),
        ),
        trainer=SimpleNamespace(initial_policy_version=0),
    )
    controller.start_step = start_step
    controller.eval_generator_router = MagicMock() if eval_router else None
    controller._eval_generator_policy_version = None
    controller._eval_guard_failures = 0
    controller._validation_state = None
    controller._validation_plan = None
    return controller


def _complete(path) -> None:
    os.makedirs(path, exist_ok=True)
    open(os.path.join(path, ".metadata"), "wb").close()


@pytest.mark.parametrize("source", ["full", "weights_only"])
def test_resume_reloads_the_interrupted_pass_into_the_eval_generators(
    tmp_path, source
) -> None:
    _complete(
        str(tmp_path / "step-25")
        if source == "full"
        else validation_weights_dir(str(tmp_path), 25)
    )
    ValidationState(str(tmp_path)).mark_started(25)
    controller = _controller(tmp_path)
    controller._plan_validation_on_resume(str(tmp_path))
    assert controller._validation_plan == ResumeValidationPlan(
        run_start_step=False, replay_step=25
    )

    controller.trainer = SimpleNamespace(
        push_model_state_dict=SimpleNamespace(call=AsyncMock())
    )
    controller.eval_generator_router.pull_model_state_dict = AsyncMock()
    assert asyncio.run(controller._load_interrupted_validation_weights()) == 25
    controller.trainer.push_model_state_dict.call.assert_awaited_once_with(
        checkpoint_step=25
    )
    controller.eval_generator_router.pull_model_state_dict.assert_awaited_once_with(
        policy_version=25
    )
    assert controller._eval_generator_policy_version == 25
    assert pinned_checkpoint_steps(str(tmp_path)) == {25}


def test_failed_reload_abandons_the_pass_and_unpins_it(tmp_path) -> None:
    _complete(str(tmp_path / "step-25"))
    ValidationState(str(tmp_path)).mark_started(25)
    controller = _controller(tmp_path)
    controller._plan_validation_on_resume(str(tmp_path))
    controller.trainer = SimpleNamespace(
        push_model_state_dict=SimpleNamespace(
            call=AsyncMock(side_effect=RuntimeError("dcp read failed"))
        )
    )
    assert asyncio.run(controller._load_interrupted_validation_weights()) is None
    assert controller._validation_plan.replay_step is None
    assert pinned_checkpoint_steps(str(tmp_path)) == set()


def test_checkpoint_folder_without_metadata_abandons_the_pass(tmp_path) -> None:
    (tmp_path / "step-25").mkdir()  # a save cut off before its .metadata
    ValidationState(str(tmp_path)).mark_started(25)
    controller = _controller(tmp_path)
    controller._plan_validation_on_resume(str(tmp_path))
    assert controller._validation_plan.replay_step is None
    assert pinned_checkpoint_steps(str(tmp_path)) == set()


def test_resume_removes_orphan_weights_only_copies(tmp_path) -> None:
    _complete(validation_weights_dir(str(tmp_path), 25))
    _complete(validation_weights_dir(str(tmp_path), 50))
    ValidationState(str(tmp_path)).mark_started(25)
    controller = _controller(tmp_path, start_step=60)
    controller._plan_validation_on_resume(str(tmp_path))
    assert controller._validation_plan.replay_step == 25
    assert os.path.exists(validation_weights_dir(str(tmp_path), 25))
    assert not os.path.exists(validation_weights_dir(str(tmp_path), 50))


@pytest.mark.parametrize("pass_ended", [False, True])
def test_controller_saves_weights_for_a_started_pass(tmp_path, pass_ended) -> None:
    controller = _controller(tmp_path)
    controller._validation_state = ValidationState(str(tmp_path))
    controller._validation_state.mark_started(25)
    if pass_ended:
        controller._validation_state.mark_completed(25)

    async def save(step):
        _complete(validation_weights_dir(str(tmp_path), step))
        return {0: True}

    controller.trainer = SimpleNamespace(
        save_validation_weights=SimpleNamespace(call=AsyncMock(side_effect=save))
    )
    controller._get_rank_0_value = lambda values: values[0]
    asyncio.run(controller._save_validation_weights(25))
    controller.trainer.save_validation_weights.call.assert_awaited_once_with(25)
    # A pass that already ended leaves nothing behind to delete its copy.
    assert os.path.exists(validation_weights_dir(str(tmp_path), 25)) is not pass_ended


def test_controller_weight_save_failure_does_not_raise(tmp_path) -> None:
    controller = _controller(tmp_path)
    controller._validation_state = ValidationState(str(tmp_path))
    controller.trainer = SimpleNamespace(
        save_validation_weights=SimpleNamespace(
            call=AsyncMock(side_effect=OSError("disk full"))
        )
    )
    asyncio.run(controller._save_validation_weights(25))


def test_start_async_validation_reports_whether_a_pass_started() -> None:
    async def run() -> None:
        controller = object.__new__(Controller)
        controller.config = SimpleNamespace(
            async_loop=SimpleNamespace(validation=ValidationConfig())
        )
        controller._validation_task = None
        controller._validation_deferred = False
        controller._trace_report_tasks = set()
        controller.metrics_processor = MagicMock()
        controller.eval_generator_router = MagicMock()
        controller._eval_generator_policy_version = 24
        release = asyncio.Event()

        async def slow_validate(*, step):
            await release.wait()

        controller._validate_and_log = slow_validate
        assert not controller._start_async_validation(step=25)  # stale weights
        controller._eval_generator_policy_version = 25
        assert controller._start_async_validation(step=25)
        assert not controller._start_async_validation(step=50)  # one in flight
        release.set()
        await controller._await_pending_validation()

    asyncio.run(run())


def test_no_eval_generators_unpins_the_interrupted_pass(tmp_path) -> None:
    _complete(str(tmp_path / "step-25"))
    ValidationState(str(tmp_path)).mark_started(25)
    controller = _controller(tmp_path, eval_router=False)
    controller._plan_validation_on_resume(str(tmp_path))
    assert controller._validation_plan.replay_step is None
    assert pinned_checkpoint_steps(str(tmp_path)) == set()


@pytest.mark.parametrize("outcome", ["ok", "error", "cancel"])
def test_validate_and_log_records_the_pass(tmp_path, outcome) -> None:
    controller = object.__new__(Controller)
    controller._validation_state = ValidationState(str(tmp_path))
    controller._validation_results = {}
    controller._trainer_policy_version = 30
    controller.metrics_processor = MagicMock()
    started = asyncio.Event()

    async def validate(*, step):
        started.set()
        if outcome == "error":
            raise RuntimeError("eval generator died")
        if outcome == "cancel":
            await asyncio.Event().wait()
        return []

    controller.validate = validate

    async def run() -> None:
        task = asyncio.create_task(controller._validate_and_log(step=25))
        await started.wait()
        if outcome == "cancel":
            task.cancel()
        await asyncio.gather(task, return_exceptions=True)

    asyncio.run(run())
    state = ValidationState(str(tmp_path))
    if outcome == "ok":
        assert (state.in_flight, state.completed) == (set(), {25})
    elif outcome == "error":
        assert (state.in_flight, state.abandoned) == (set(), {25})
    else:
        # A restart kills the controller mid-pass: the pass stays pinned.
        assert state.in_flight == {25}
