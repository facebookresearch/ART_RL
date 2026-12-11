# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""The training controller with the student-try service (student_try.py) running beside it."""

from __future__ import annotations

import asyncio
import logging
import math
from dataclasses import dataclass, field
from pathlib import Path

from harness import turn_spool
from backbone.torchtitan.rl.controller import Controller
from tmax import layout
from backbone.torchtitan.tmax.student_try import (
    StudentTryConfig,
    StudentTryQueue,
    StudentTryService,
)
from backbone.torchtitan.rl.observability import metrics as m
from backbone.torchtitan.rl.types import RolloutTurnID

logger = logging.getLogger(__name__)

SPOOL_SUBDIR = Path("student_tries") / turn_spool.SPOOL_DIRNAME


def session_ids(group_id: int, k: int) -> dict[str, str]:
    """Each sibling's session id (its rollout id) -> its spool directory name."""
    return {
        RolloutTurnID(group_id=group_id, rollout_id=i, turn_id=0).to_string(
            include_turn=False
        ): str(i)
        for i in range(k)
    }


def session_result(index: int, rollout, fallback_version: int) -> dict:
    """One session's line in the response (INTERFACE.md item 4), plus the graded row."""
    diagnostics = rollout.diagnostics
    infra_failed = bool(diagnostics.get("infra_failed", False))
    reward = rollout.reward
    if reward is None or not math.isfinite(reward):
        reward = 0.0
    versions = [
        v
        for turn in rollout.turns
        for v in (turn.min_policy_version, turn.max_policy_version)
        if v is not None
    ]
    return {
        "session": index,
        "reward": float(reward),
        "finish_reason": "infra_failed"
        if infra_failed
        else str(diagnostics.get("finish_reason", "")),
        "turns": int(diagnostics.get("agent_turns", 0) or 0),
        "secs": float(diagnostics.get("secs", 0.0) or 0.0),
        "policy_version_min": int(min(versions, default=fallback_version)),
        "policy_version_max": int(max(versions, default=fallback_version)),
        "row": {
            # The verifier's verdict (binary training reward); infra failures FAIL
            # with infra_failed set.
            "state": "PASS" if not infra_failed and reward >= 1.0 else "FAIL",
            "infra_failed": infra_failed,
            "submitted": bool(diagnostics.get("submitted", False)),
            "verifier": diagnostics.get("verifier") or {},
            "failure": diagnostics.get("failure") or {},
            "record": diagnostics.get("record"),
        },
    }


class StudentTryController(Controller):
    @dataclass(kw_only=True, slots=True)
    class Config(Controller.Config):
        student_try: StudentTryConfig = field(default_factory=StudentTryConfig)
        student_try_root: str = ""

        def __post_init__(self) -> None:
            super(StudentTryController.Config, self).__post_init__()
            if not self.student_try.enabled:
                raise ValueError("StudentTryController requires SWE_STUDENT_TRY=1")
            if not Path(self.student_try_root).is_absolute():
                raise ValueError("student_try_root must be an absolute experiment root")

    async def _evaluate_student_try(self, request: dict, rid: str) -> list[dict]:
        sample = self._rollouter.training_sample_from_row(request["task_row"])
        k = request["k"]
        (group_id,) = self._allocate_validation_group_ids(1)
        sessions = session_ids(group_id, k)
        token, target = turn_spool.bind_sessions(
            Path(self.config.dump_folder) / SPOOL_SUBDIR / rid, sessions
        )
        base_generate = self._make_generate_fn(metrics_prefix="student_try_generator")

        async def generate(prompt_token_ids, *, request_id, routing_session_id=None, sampling_config=None):
            completion = await base_generate(
                prompt_token_ids,
                request_id=request_id,
                routing_session_id=routing_session_id,
                sampling_config=sampling_config,
            )
            if completion is not None and routing_session_id is not None:
                assert target.versions is not None
                target.versions[str(routing_session_id)] = (
                    int(completion.min_policy_version),
                    int(completion.max_policy_version),
                )
            return completion

        logger.info(
            f"[student-try] {rid}: task={sample.instance_id} k={k} group={group_id} "
            f"max_turns={request.get('max_turns')} pv={self._generator_policy_version}"
        )
        try:
            group = await self._rollouter.run_group_rollouts(
                generate_fn=generate,
                sample=sample,
                group_id=group_id,
                group_size=k,
                sampling=self._sampling,
                renderer=self.renderer,
                non_training=True,
                max_turns=request.get("max_turns"),
            )
        except BaseException:
            for sid in sessions:
                turn_spool.ensure_end(target, sid, finish_reason="stopped", turns=0)
            raise
        finally:
            turn_spool.unbind(token)
        results = [
            session_result(i, rollout, self._generator_policy_version)
            for i, rollout in enumerate(group.rollouts)
        ]
        for sid, result in zip(sessions, results, strict=True):
            turn_spool.ensure_end(
                target, sid, finish_reason=result["finish_reason"], turns=result["turns"]
            )
        await asyncio.to_thread(turn_spool.flush, 10.0)
        return results

    async def run(self) -> None:
        config = self.config
        assert isinstance(config, StudentTryController.Config)
        self._student_try_service = StudentTryService(
            StudentTryQueue(layout.Root(Path(config.student_try_root))),
            config=config.student_try,
            evaluate=self._evaluate_student_try,
        )
        self._student_try_task = asyncio.create_task(
            self._student_try_service.run(), name="student_tries"
        )

        def report_failure(task: asyncio.Task) -> None:
            if not task.cancelled() and task.exception() is not None:
                logger.error(
                    "student-try service stopped; tries go unanswered",
                    exc_info=task.exception(),
                )

        self._student_try_task.add_done_callback(report_failure)
        try:
            await super().run()
        finally:
            await self._stop_student_tries()

    async def _stop_student_tries(self) -> None:
        task = getattr(self, "_student_try_task", None)
        if task is not None:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    def _evolution_metrics(self, step: int | None = None) -> list[m.Metric]:
        service = getattr(self, "_student_try_service", None)
        if service is None:
            return super()._evolution_metrics(step)
        return [
            *super()._evolution_metrics(step),
            m.Metric("evolution/student_try/active", m.NoReduce(float(service.active_count))),
            m.Metric("evolution/student_try/waiting", m.NoReduce(float(service.waiting_count))),
            m.Metric(
                "evolution/student_try/concurrency/max",
                m.NoReduce(float(service.max_effective)),
            ),
        ]

    async def _trainer_loop(self, *args, **kwargs) -> None:
        try:
            await super()._trainer_loop(*args, **kwargs)
        finally:
            await self._stop_student_tries()
