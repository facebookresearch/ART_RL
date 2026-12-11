# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Kill-anywhere simulator for the async RL controller.

Runs the real ``Controller`` loops (data input, rollout lanes, batcher, trainer
loop, resume and journal code) and the real ``TMaxDataset``, work buffer,
sample builder and batcher, with three stand-ins for what needs GPUs or a
sandbox fleet:

* ``SimTrainer`` -- a checkpointing trainer whose "weights" are a hash chain
  over the batches it trained on. It keeps the exact list of trained dataset
  positions per step as part of its state, so the final checkpoint says what
  the run's history was.
* ``SimRollouter`` -- produces each group after a random delay. Prompt tokens
  encode the dataset position, so the trainer can read back what it trained
  on; rewards are a fixed function of the position, so whether a group is
  trainable is known without running it.
* a generator version counter bumped by each weight pull.

Every attempt runs in its own process and is SIGKILLed at a random moment
(``run_until_done``); the next attempt resumes from the same checkpoint folder.
``verify`` then checks the history the final checkpoint holds against what a
never-interrupted run must satisfy. Run directly for a fuzz campaign::

    python -m tests.rl.resume_sim --trials 50
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import multiprocessing
import os
import random
import shutil
import signal
import sys
import time
from collections import defaultdict, deque
from dataclasses import asdict, dataclass
from pathlib import Path
from types import SimpleNamespace

import torch

TOKEN_BASE = 10  # prompt token = TOKEN_BASE + dataset position; 0 is pad/eos
VERSION_BASE = 1_000_000  # completion token = VERSION_BASE + sampling policy version
WEIGHTS_BASE = 2_000_000  # completion token = WEIGHTS_BASE + id of the sampling weights


def weights_id(weights: str) -> int:
    return int(hashlib.sha256(weights.encode()).hexdigest()[:5], 16)


@dataclass
class SimConfig:
    num_training_steps: int = 24
    num_groups_per_train_step: int = 4
    group_size: int = 4
    max_offpolicy_steps: int = 3
    max_active_rollout_groups: int = 16
    initial_active_rollout_groups: int | None = None
    """Cold start, as in tmax: admit this many groups first and grow to the
    maximum as trainable groups arrive, so later prompts are admitted only after
    the policy has moved on."""
    checkpoint_interval: int = 5
    checkpoint_keep: int = 3
    num_tasks: int = 40
    rollout_sec: tuple[float, float] = (0.005, 0.06)
    seed: int = 0
    resume_journal: bool = True
    vary_layout_per_attempt: bool = False
    """Pack every attempt's batches for a different local batch size, as a resume
    onto another trainer layout does, so no journaled step can be replayed."""
    mutation: str = ""
    """A deliberate bug (see MUTATIONS), to prove ``verify`` catches it."""


# Each breaks one thing the resume path must get right; ``verify`` must flag every one.
MUTATIONS = {
    "no_data_state": "checkpoint holds no data cursor or pending prompts",
    "checkpoint_state_after_replay": (
        "after replaying journaled steps, restore the checkpoint's data snapshot "
        "instead of the last replayed step's"
    ),
    "reuse_future_policy": "reuse a spooled group even if sampled by a policy the resume rolled back past",
    "gc_unsettled_groups": "the commit deletes every spooled group, pending or not",
    "keep_rolled_back_groups": "a resume keeps groups sampled by versions it rolled back",
    "no_rollback_guard": "both of the above: nothing stops a rolled-back policy's groups",
}


def trainable(position: int) -> bool:
    """Whether the group at this dataset position gets mixed rewards."""
    return int(hashlib.sha256(str(position).encode()).hexdigest(), 16) % 3 != 0


def _append_json(path: Path, record: dict) -> None:
    with path.open("a") as f:
        f.write(json.dumps(record) + "\n")
        f.flush()


# -- stand-ins -----------------------------------------------------------------


class _Mesh:
    def __init__(self, value):
        self.value = value

    def get(self, rank):
        assert rank == 0
        return self.value


class _Endpoint:
    def __init__(self, fn):
        self.fn = fn

    async def call(self, *args, **kwargs):
        result = self.fn(*args, **kwargs)
        if asyncio.iscoroutine(result):
            result = await result
        return _Mesh(result)


class SimTrainer:
    """Checkpoint semantics of PolicyTrainer + CheckpointManager, on files."""

    def __init__(self, *, folder: Path, cfg: SimConfig, log: Path, attempt: int):
        self.folder = folder
        self.cfg = cfg
        self.log = log
        self.attempt = attempt
        self.folder.mkdir(parents=True, exist_ok=True)
        self.version = 0
        self.weights = "init" + "0" * 5
        self.history: list[dict] = []
        self.controller_data = b""
        self._pending: list[list[int]] = []
        self._newest_sampler = -1
        self._sampler_weights: set[int] = set()
        steps = sorted(
            int(p.name.split("-")[1])
            for p in self.folder.glob("step-*")
            if (p / ".metadata").exists()
        )
        if steps:
            state = torch.load(
                self.folder / f"step-{steps[-1]}" / "state.pt", weights_only=False
            )
            self.version = state["version"]
            self.weights = state["weights"]
            self.history = state["history"]
            self.controller_data = state["controller_data"]
        _append_json(
            log, {"event": "loaded", "attempt": attempt, "version": self.version}
        )
        for name in (
            "get_policy_version",
            "get_training_data_state",
            "get_checkpoint_folder",
            "forward_backward",
            "optim_step",
            "push_model_state_dict",
            "sync_log_step",
            "should_save_checkpoint",
            "checkpoint_save_policy",
            "save_checkpoint",
        ):
            setattr(self, name, _Endpoint(getattr(self, "_" + name)))

    def _get_policy_version(self):
        return self.version

    def _get_training_data_state(self):
        return self.controller_data

    def _get_checkpoint_folder(self):
        return str(self.folder)

    async def _forward_backward(self, microbatch, denominator, packed_valid):
        await asyncio.sleep(0.002)
        positions = set()
        for row in microbatch:
            for token in row.token_ids.flatten().tolist():
                if token >= WEIGHTS_BASE:
                    self._sampler_weights.add(token - WEIGHTS_BASE)
                elif token >= VERSION_BASE:
                    self._newest_sampler = max(
                        self._newest_sampler, token - VERSION_BASE
                    )
                elif token >= TOKEN_BASE:
                    positions.add(token - TOKEN_BASE)
        self._pending.append(sorted(positions))
        return {"loss/mean": 0.1}

    async def _optim_step(self):
        from backbone.torchtitan.rl.types import OptimStepOutput

        await asyncio.sleep(0.002)
        positions = sorted({p for mb in self._pending for p in mb})
        self._pending = []
        newest_sampler, self._newest_sampler = self._newest_sampler, -1
        known = {weights_id("init" + "0" * 5)} | {
            weights_id(h["weights"]) for h in self.history
        }
        foreign = sorted(self._sampler_weights - known)
        self._sampler_weights = set()
        if foreign:
            _append_json(
                self.log,
                {
                    "event": "trained_on_foreign_policy",
                    "attempt": self.attempt,
                    "step": self.version + 1,
                    "weights_ids": foreign,
                },
            )
        if newest_sampler >= self.version + 1:
            _append_json(
                self.log,
                {
                    "event": "trained_on_future_policy",
                    "attempt": self.attempt,
                    "step": self.version + 1,
                    "sampler_version": newest_sampler,
                },
            )
        self.version += 1
        self.weights = hashlib.sha256(
            (self.weights + json.dumps(positions)).encode()
        ).hexdigest()
        self.history.append(
            {"version": self.version, "positions": positions, "weights": self.weights}
        )
        _append_json(
            self.log,
            {
                "event": "optim",
                "attempt": self.attempt,
                "version": self.version,
                "positions": positions,
                "weights": self.weights,
            },
        )
        return OptimStepOutput(
            policy_version=self.version, metrics={"train/grad_norm/mean": 1.0}
        )

    def _push_model_state_dict(self):
        return None

    def _sync_log_step(self, step):
        return None

    def _should(self, step, last_step=False):
        return last_step or step % self.cfg.checkpoint_interval == 0

    def _should_save_checkpoint(self, step, last_step=False):
        return self._should(step, last_step)

    def _checkpoint_save_policy(self):
        return {
            "enabled": True,
            "first_step": False,
            "interval": self.cfg.checkpoint_interval,
        }

    async def _save_checkpoint(self, step, last_step=False, training_data_state=None):
        import pickle

        if not self._should(step, last_step):
            return False
        if training_data_state is not None:
            assert pickle.loads(training_data_state)["policy_version"] == self.version
        assert step == self.version
        self.controller_data = training_data_state or b""
        path = self.folder / f"step-{step}"
        shutil.rmtree(path, ignore_errors=True)
        path.mkdir()
        torch.save(
            {
                "version": self.version,
                "weights": self.weights,
                "history": self.history,
                "controller_data": self.controller_data,
            },
            path / "state.pt",
        )
        # DCP writes .metadata last; a kill in between leaves an unfinished save.
        await asyncio.sleep(0.003)
        (path / ".metadata").write_text("done")
        complete = sorted(
            int(p.name.split("-")[1])
            for p in self.folder.glob("step-*")
            if (p / ".metadata").exists()
        )
        for old in complete[: -self.cfg.checkpoint_keep]:
            shutil.rmtree(self.folder / f"step-{old}", ignore_errors=True)
        return True


class SimRollouter:
    def __init__(self, *, dataset, sim: SimpleNamespace, log: Path, attempt: int):
        self.dataset = dataset
        self.sim = sim
        self.log = log
        self.attempt = attempt
        self.get_training_sample = lambda: next(dataset)
        self.drain_training_data_events = dataset.drain_lineage_events
        self.training_data_state_dict = dataset.state_dict
        self.load_training_data_state_dict = dataset.load_state_dict
        self.rng = random.Random((sim.cfg.seed, attempt).__hash__())

    async def run_group_rollouts(
        self, *, generate_fn, sample, group_id, group_size, sampling, renderer
    ):
        from backbone.torchtitan.rl.rollout.types import (
            Rollout,
            RolloutGroup,
            RolloutStatus,
            RolloutTurn,
        )
        from backbone.torchtitan.rl.types import RolloutTurnID

        position = sample.lineage.stream_position
        v_min, w_min = self.sim.generator_version, self.sim.generator_weights
        await asyncio.sleep(self.rng.uniform(*self.sim.cfg.rollout_sec))
        v_max, w_max = self.sim.generator_version, self.sim.generator_weights
        rewards = (
            [float(i % 2) for i in range(group_size)]
            if trainable(position)
            else [0.0] * group_size
        )
        mean = sum(rewards) / len(rewards)
        rollouts = [
            Rollout(
                group_id=group_id,
                rollout_id=i,
                turns=[
                    RolloutTurn(
                        rollout_id=RolloutTurnID(
                            group_id=group_id, rollout_id=i, turn_id=0
                        ),
                        prompt_token_ids=[TOKEN_BASE + position] * 2,
                        completion_token_ids=[
                            VERSION_BASE + v_max,
                            WEIGHTS_BASE + weights_id(w_min),
                            WEIGHTS_BASE + weights_id(w_max),
                        ],
                        completion_logprobs=[-0.1, -0.2, -0.3],
                        min_policy_version=v_min,
                        max_policy_version=v_max,
                    )
                ],
                status=RolloutStatus.COMPLETED,
                reward=rewards[i],
                advantage=rewards[i] - mean,
            )
            for i in range(group_size)
        ]
        _append_json(
            self.log,
            {
                "event": "generated",
                "attempt": self.attempt,
                "position": position,
                "group_id": group_id,
                "v_max": v_max,
            },
        )
        return RolloutGroup(group_id=group_id, rollouts=rollouts, metrics=[])


def write_dataset(path: Path, num_tasks: int) -> None:
    path.write_text(
        "".join(
            json.dumps(
                {
                    "metadata": {
                        "instance_id": f"task-{i}",
                        "image": "example/image",
                        "tmax": {"test_sh": "true"},
                    }
                }
            )
            + "\n"
            for i in range(num_tasks)
        )
    )


def build_controller(*, workdir: Path, cfg: SimConfig, attempt: int):
    from backbone.torchtitan.rl.controller import AsyncLoopConfig, Controller
    from backbone.torchtitan.rl.resume_journal import ResumeJournal
    from backbone.torchtitan.rl.training_lineage import TrainingLineageRecorder
    from backbone.torchtitan.tmax.data import TMaxDataset

    attempt_dir = workdir / f"attempt-{attempt}"
    log = workdir / "sim_log.jsonl"
    sim = SimpleNamespace(
        cfg=cfg, generator_version=0, generator_weights="init" + "0" * 5
    )

    async_loop = AsyncLoopConfig(
        num_training_steps=cfg.num_training_steps,
        num_groups_per_train_step=cfg.num_groups_per_train_step,
        group_size=cfg.group_size,
        max_offpolicy_steps=cfg.max_offpolicy_steps,
        max_active_rollout_groups=cfg.max_active_rollout_groups,
        initial_active_rollout_groups=cfg.initial_active_rollout_groups,
    )
    async_loop.validation.num_samples = 0
    async_loop.batcher.batch.seq_len = 64
    async_loop.batcher.batch.local_batch_size = 4 + (
        attempt if cfg.vary_layout_per_attempt else 0
    )
    config = SimpleNamespace(
        async_loop=async_loop,
        async_bookkeeping=False,
        resume_journal=cfg.resume_journal and cfg.mutation != "no_data_state",
        send_trainer_microbatch_columns=False,
        eval_pull_only_before_validation=False,
        trainer=SimpleNamespace(
            checkpoint_training_data=cfg.mutation != "no_data_state",
            checkpoint=SimpleNamespace(enable=True),
            initial_policy_version=0,
        ),
    )

    c = object.__new__(Controller)
    c.config = config
    c.trainer = SimTrainer(
        folder=workdir / "checkpoints", cfg=cfg, log=log, attempt=attempt
    )
    c.trainer_dp_degree = 1
    c._trainer_by_dp_rank = None
    c.renderer = SimpleNamespace(_tokenizer=SimpleNamespace(eos_token_id=0))
    c._rollout_workers = []
    c._sampling = None
    c.rollout_recorder = SimpleNamespace(record=lambda **kwargs: None)
    c.metrics_processor = SimpleNamespace(log=lambda **kwargs: None)
    c.eval_generator_router = None
    c.training_lineage = TrainingLineageRecorder(
        dump_dir=str(attempt_dir), track_pending_inputs=True
    )
    c._training_data_lock = asyncio.Lock()
    c._next_training_group_id = c.training_lineage.next_unused_group_id
    c._replay_training_inputs = deque()
    c._resume_journal = None
    c._validation_deferred = False
    c._validation_results = {}
    c._weights_changed = False
    c._training_activity_phase = "starting"
    c.start_step = 0

    async def fanout(*args, **kwargs):
        return None

    async def pull(*, policy_version, include_eval=True):
        assert c.trainer.version == policy_version
        sim.generator_version = policy_version
        sim.generator_weights = c.trainer.weights

    async def no_validation(*, step):
        return {}

    async def nothing():
        return None

    c.generator_router = SimpleNamespace(fanout=fanout)
    c._pull_generator_weights = pull
    c._validate_and_log = no_validation
    c._start_async_validation = lambda *, step: None
    c._validation_pass_in_flight = lambda: False
    c._await_pending_validation = nothing
    c._evolution_metrics = lambda step=None: []
    c._log_reward_delta = lambda pre, post: None

    data_path = workdir / "mix.jsonl"
    dataset = TMaxDataset(
        TMaxDataset.Config(data_path=str(data_path), seed=42, shuffle=True)
    )
    c._rollouter = SimRollouter(dataset=dataset, sim=sim, log=log, attempt=attempt)

    # Log what was spooled, so the verifier can tell a finished group that a
    # later attempt generated again from one that was still running at the kill.
    original_spool = ResumeJournal.spool_group

    def spool_group(journal, group):
        written = original_spool(journal, group)
        _append_json(
            log,
            {
                "event": "spooled",
                "attempt": attempt,
                "group_id": group.group_id,
                "position": group.lineage["stream_position"],
            },
        )
        return written

    ResumeJournal.spool_group = spool_group
    _apply_mutation(c, cfg.mutation)
    return c, attempt_dir


def _apply_mutation(c, mutation: str) -> None:
    from backbone.torchtitan.rl.resume_journal import ResumeJournal

    if mutation in ("", "no_data_state"):
        return
    if mutation == "checkpoint_state_after_replay":
        original_replay = c._replay_journaled_steps

        async def replay(training_data_state):
            await original_replay(training_data_state)
            return training_data_state

        c._replay_journaled_steps = replay
        original_restore = c._restore_training_data_state

        def restore(payload):
            import pickle

            state = pickle.loads(payload)
            state["policy_version"] = c.start_step
            original_restore(pickle.dumps(state))

        c._restore_training_data_state = restore
    elif mutation in ("reuse_future_policy", "no_rollback_guard"):
        if mutation == "no_rollback_guard":
            ResumeJournal.discard_groups_sampled_after = (
                lambda journal, policy_version: None
            )
        original_take = ResumeJournal.take_group

        def take_group(journal, *, group_id, lineage, max_policy_version):
            return original_take(
                journal, group_id=group_id, lineage=lineage, max_policy_version=10**9
            )

        ResumeJournal.take_group = take_group
    elif mutation == "keep_rolled_back_groups":
        ResumeJournal.discard_groups_sampled_after = (
            lambda journal, policy_version: None
        )
    elif mutation == "gc_unsettled_groups":
        original_collect = ResumeJournal.collect

        def collect(journal, **kwargs):
            return original_collect(
                journal, pending_group_ids=set(), next_group_id=10**9
            )

        ResumeJournal.collect = collect
    else:
        raise ValueError(f"unknown mutation {mutation!r}")


async def run_attempt(*, workdir: Path, cfg: SimConfig, attempt: int, ready: Path):
    c, attempt_dir = build_controller(workdir=workdir, cfg=cfg, attempt=attempt)
    ready.write_text("ready")
    await c._resume_training_state()
    _append_json(
        workdir / "sim_log.jsonl",
        {"event": "resumed", "attempt": attempt, "version": c.start_step},
    )
    await c._pull_generator_weights(policy_version=c.start_step)
    await c._run()
    c.training_lineage.flush()
    summary = {
        "attempt": attempt,
        "stream_position": c._rollouter.dataset.state_dict()["stream_position"],
        "pending_positions": sorted(
            sample.lineage.stream_position
            for sample in c.training_lineage.pending_inputs.values()
        ),
    }
    # Atomic: a kill landing on this write must not leave an empty done.json.
    (workdir / "done.json.tmp").write_text(json.dumps(summary))
    os.replace(workdir / "done.json.tmp", workdir / "done.json")


def _child(workdir: str, cfg_json: str, attempt: int, ready: str) -> None:
    cfg = SimConfig(**json.loads(cfg_json))
    cfg.rollout_sec = tuple(cfg.rollout_sec)
    asyncio.run(
        run_attempt(workdir=Path(workdir), cfg=cfg, attempt=attempt, ready=Path(ready))
    )


def run_until_done(
    *,
    workdir: Path,
    cfg: SimConfig,
    kill_delays: list[float],
    max_attempts: int = 60,
) -> tuple[int, float]:
    """Run attempts, SIGKILLing attempt i kill_delays[i] seconds after it is
    ready (imports done), until one finishes. Returns the number of attempts and
    how long the finishing one ran after it was ready."""
    workdir.mkdir(parents=True, exist_ok=True)
    write_dataset(workdir / "mix.jsonl", cfg.num_tasks)
    # Fork from a parent that already imported the controller, so an attempt
    # starts in milliseconds instead of re-importing torch and torchtitan.
    import backbone.torchtitan.rl.controller  # noqa: F401

    ctx = multiprocessing.get_context("fork" if sys.platform == "linux" else "spawn")
    for attempt in range(max_attempts):
        ready = workdir / f"ready-{attempt}"
        process = ctx.Process(
            target=_child,
            args=(str(workdir), json.dumps(asdict(cfg)), attempt, str(ready)),
        )
        process.start()
        while not ready.exists() and process.is_alive():
            time.sleep(0.01)
        ready_at = time.monotonic()
        if attempt < len(kill_delays):
            process.join(kill_delays[attempt])
            if process.is_alive():
                os.kill(process.pid, signal.SIGKILL)
        process.join()
        if (workdir / "done.json").exists():
            return attempt + 1, time.monotonic() - ready_at
        if process.exitcode not in (0, -signal.SIGKILL):
            raise RuntimeError(
                f"attempt {attempt} crashed with exit code {process.exitcode}"
            )
    raise RuntimeError(f"no attempt finished in {max_attempts}")


# -- verification -------------------------------------------------------------


def _lineage_events(workdir: Path) -> dict[int, list[dict]]:
    events: dict[int, list[dict]] = {}
    for path in sorted(workdir.glob("attempt-*/training_lineage/events.jsonl")):
        attempt = int(path.parts[-3].split("-")[1])
        records = []
        for line in path.read_text().splitlines():
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:  # a kill can cut the final line
                pass
        events[attempt] = records
    return events


def verify(workdir: Path, cfg: SimConfig, *, allow_stale: bool) -> dict:
    """Check the finished run against what a never-interrupted run guarantees.

    1. The final checkpoint's history holds steps 1..N in order.
    2. No dataset position was trained twice.
    3. Every position the data cursor passed is accounted for exactly once:
       trained, untrainable (all rewards equal, dropped by design), still pending
       when training ended, or (with ``allow_stale``) dropped as stale.
    4. Every step of that history is the batch the run actually committed for it:
       the last attempt that committed step v trained exactly those positions.
    5. With the journal on, no finished group was generated again (unless a
       resume in between fell back to its checkpoint on a layout change): a position
       generated again in a later attempt was never spooled by an earlier one,
       unless the spooled copy used a policy newer than the one resumed from.
    6. No step trained on a group sampled by a policy newer than the one it was
       packed for (a rolled-back policy's samples reused after a resume).
    7. Every sample trained on was drawn by weights this run actually passed
       through; a version number alone does not say that, since a resume trains
       the rolled-back versions again on other batches.
    """
    log = []
    for line in (workdir / "sim_log.jsonl").read_text().splitlines():
        try:
            log.append(json.loads(line))
        except json.JSONDecodeError:  # a kill can cut a line short
            pass
    done = json.loads((workdir / "done.json").read_text())
    folder = workdir / "checkpoints"
    final = torch.load(
        folder / f"step-{cfg.num_training_steps}" / "state.pt", weights_only=False
    )
    history = final["history"]
    problems = []

    versions = [h["version"] for h in history]
    if versions != list(range(1, cfg.num_training_steps + 1)):
        problems.append(f"history versions {versions}")

    trained = [p for h in history for p in h["positions"]]
    duplicated = sorted({p for p in trained if trained.count(p) > 1})
    if duplicated:
        problems.append(f"trained twice: {duplicated}")
    trained_set = set(trained)
    untrainable_trained = sorted(p for p in trained_set if not trainable(p))
    if untrainable_trained:
        problems.append(f"trained untrainable positions: {untrainable_trained}")

    events = _lineage_events(workdir)
    stale = {
        e.get("stream_position")
        for records in events.values()
        for e in records
        if e.get("event") == "dropped" and e.get("reason") == "stale"
    }
    # The last durable state is the final checkpoint's data snapshot; positions
    # the live loop fetched while shutting down after it were never committed.
    import pickle

    final_data = (
        pickle.loads(final["controller_data"]) if final["controller_data"] else None
    )
    if final_data is not None:
        served = final_data["dataset"]["stream_position"]
        pending = {
            sample.lineage.stream_position for _, sample in final_data["pending_inputs"]
        }
    else:
        served, pending = done["stream_position"], set(done["pending_positions"])
    lost = []
    for position in range(served):
        if position in trained_set:
            continue
        if not trainable(position) or position in pending:
            continue
        if allow_stale and position in stale:
            continue
        lost.append(position)
    if lost:
        problems.append(f"positions lost (served, trainable, never trained): {lost}")

    # 4: committed batches. Map (attempt, group_id) -> position from lineage.
    committed: dict[int, tuple[int, list[int]]] = {}
    optim = defaultdict(dict)
    for record in log:
        if record["event"] == "optim":
            optim[record["attempt"]][record["version"]] = record["positions"]
    for attempt in sorted(events):
        for e in events[attempt]:
            if e.get("event") == "journal_committed":
                committed[e["train_step"]] = (attempt, optim[attempt][e["train_step"]])
    final_attempt = done["attempt"]
    for h in history:
        v = h["version"]
        expected = optim[final_attempt].get(v)
        if expected is None and v in committed:
            expected = committed[v][1]
        if expected is not None and sorted(expected) != h["positions"]:
            problems.append(f"step {v}: history {h['positions']} != trained {expected}")

    resumed = {r["attempt"]: r["version"] for r in log if r["event"] == "resumed"}
    # A resume that found another trainer layout starts from its checkpoint by
    # design, so the work after it is generated again.
    fell_back = {
        attempt
        for attempt, records in events.items()
        if any(e.get("event") == "journal_layout_mismatch" for e in records)
    }
    regenerated = []
    if cfg.resume_journal:
        spooled: dict[int, list[tuple[int, int]]] = defaultdict(list)
        generated_vmax = {}
        for record in log:
            if record["event"] == "generated":
                key = (record["attempt"], record["position"])
                generated_vmax[key] = record["v_max"]
                for earlier_attempt, earlier_vmax in spooled[record["position"]]:
                    # Reusable only if no resume in between rolled its policy back.
                    between = [
                        resumed.get(a, 0)
                        for a in range(earlier_attempt + 1, record["attempt"] + 1)
                    ]
                    if (
                        earlier_attempt < record["attempt"]
                        and earlier_vmax <= min(between)
                        and not fell_back
                        & set(range(earlier_attempt + 1, record["attempt"] + 1))
                    ):
                        regenerated.append((record["position"], record["attempt"]))
            elif record["event"] == "spooled":
                key = (record["attempt"], record["position"])
                spooled[record["position"]].append(
                    (record["attempt"], generated_vmax[key])
                )
        if regenerated:
            problems.append(f"finished groups generated again: {regenerated}")

    foreign = [r for r in log if r["event"] == "trained_on_foreign_policy"]
    if foreign:
        problems.append(
            "trained on samples from weights outside the run's history: "
            + str([(r["attempt"], r["step"]) for r in foreign])
        )
    future = [r for r in log if r["event"] == "trained_on_future_policy"]
    if future:
        problems.append(
            "trained on samples from a rolled-back policy: "
            + str([(r["attempt"], r["step"], r["sampler_version"]) for r in future])
        )

    num_generated = sum(1 for r in log if r["event"] == "generated")
    return {
        "problems": problems,
        "attempts": len(resumed),
        "generated": num_generated,
        "served": served,
        "trained": len(trained_set),
        "layout_mismatches": sum(
            1
            for records in events.values()
            for e in records
            if e.get("event") == "journal_layout_mismatch"
        ),
        "replayed_steps": sum(
            e["last_step"] - e["first_step"] + 1
            for records in events.values()
            for e in records
            if e.get("event") == "journal_replayed"
        ),
    }


def trial(workdir: Path, cfg: SimConfig, *, num_kills: int, allow_stale: bool) -> dict:
    rng = random.Random(cfg.seed)
    reference = workdir / "reference"
    _, duration = run_until_done(workdir=reference, cfg=cfg, kill_delays=[])
    shutil.rmtree(reference)
    run = workdir / "run"
    delays = [rng.uniform(0.0, duration * 0.6) for _ in range(num_kills)]
    # Cap the first kill well inside the run so a warm attempt faster than the
    # cold reference run still gets interrupted at least once.
    if delays:
        delays[0] = min(delays[0], duration * 0.25)
    run_until_done(workdir=run, cfg=cfg, kill_delays=delays)
    result = verify(run, cfg, allow_stale=allow_stale)
    result["kill_delays"] = [round(d, 3) for d in delays]
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--trials", type=int, default=20)
    parser.add_argument("--kills", type=int, default=6)
    parser.add_argument("--workdir", default="sim-runs")
    parser.add_argument("--no-journal", action="store_true")
    parser.add_argument("--max-offpolicy", type=int, default=3)
    parser.add_argument("--mutation", default="", choices=["", *MUTATIONS])
    parser.add_argument("--cold-start", type=int, default=None)
    parser.add_argument("--vary-layout", action="store_true")
    args = parser.parse_args()
    failures = 0
    for seed in range(args.trials):
        cfg = SimConfig(
            seed=seed,
            resume_journal=not args.no_journal,
            max_offpolicy_steps=args.max_offpolicy,
            mutation=args.mutation,
            initial_active_rollout_groups=args.cold_start,
            vary_layout_per_attempt=args.vary_layout,
        )
        workdir = Path(args.workdir) / f"trial-{seed}"
        shutil.rmtree(workdir, ignore_errors=True)
        try:
            result = trial(workdir, cfg, num_kills=args.kills, allow_stale=True)
        except Exception as error:  # a crash or a missing final checkpoint is a finding
            result = {"problems": [f"{type(error).__name__}: {error}"]}
        print(json.dumps({"seed": seed, **result}), flush=True)
        failures += bool(result["problems"])
    print(f"{failures}/{args.trials} trials failed", flush=True)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
