# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""rollout_worker_respawn without a Monarch runtime: the pool, its slots, the
fault-hook classification, and the controller lanes and watch on top of them.
rollout_worker_respawn_smoke.py runs the same pieces on real Monarch procs."""

from __future__ import annotations

import asyncio
import contextvars
import logging
import threading
from types import SimpleNamespace

import pytest

from backbone.torchtitan.rl.actors import worker_pool
from backbone.torchtitan.rl.actors.worker_pool import (
    RolloutWorkerPool,
    WorkerFaultHook,
    WorkerUnavailable,
)
from backbone.torchtitan.rl.components.work_buffer import (
    RolloutGroupWork,
    RolloutGroupWorkBuffer,
)
from backbone.torchtitan.rl.controller import Controller
from backbone.torchtitan.rl.rollout import RolloutGroup


class SupervisionError(RuntimeError):
    """Named like Monarch's; the pool recognises it by name."""


class _Endpoint:
    def __init__(self, fn):
        self._fn = fn

    async def call(self, *args, **kwargs):
        return await self._fn(*args, **kwargs)

    async def call_one(self, *args, **kwargs):
        return await self._fn(*args, **kwargs)


class _ValueMesh:
    def __init__(self, value):
        self._value = value

    def get(self, rank):
        assert rank == 0
        return self._value


class _FakeWorker:
    def __init__(self, label, *, setup_gate=None, setup_error=None):
        self.label = label
        self.dead = False
        self.calls = 0
        self.pings = 0
        self._setup_gate = setup_gate
        self._setup_error = setup_error
        self.setup = _Endpoint(self._setup)
        self.run_group = _Endpoint(self._run_group)
        self.ping = _Endpoint(self._ping)

    @property
    def _name(self):
        return asyncio.sleep(0, result=f"{self.label}-actor")

    async def _setup(self, generators):
        if self._setup_gate is not None:
            await self._setup_gate.wait()
        if self._setup_error is not None:
            raise self._setup_error

    async def _run_group(self, *, sample, group_id, **kwargs):
        self.calls += 1
        if self.dead:
            raise SupervisionError(f"Endpoint call {self.label}.run_group() failed")
        return _ValueMesh(RolloutGroup(group_id=group_id, rollouts=[]))

    async def _ping(self):
        self.pings += 1
        if self.dead:
            raise SupervisionError(f"Endpoint call {self.label}.ping() failed")
        return f"/tmp/{self.label}.txt"


class _FakeProcMesh:
    def __init__(self, name):
        self.name = name
        self.stopped = False

    async def stop(self):
        self.stopped = True


class _Spawner:
    """``spawn`` for the pool: one fake proc mesh + worker per call."""

    def __init__(self, *, failing_generations=(), gates=None):
        self.meshes: list[_FakeProcMesh] = []
        self.workers: list[_FakeWorker] = []
        self.failing_generations = set(failing_generations)
        self.gates = gates or {}

    def __call__(self, worker_id, proc_mesh_name):
        generation = int(proc_mesh_name.rsplit("_g", 1)[1])
        mesh = _FakeProcMesh(proc_mesh_name)
        worker = _FakeWorker(
            proc_mesh_name,
            setup_gate=self.gates.get(proc_mesh_name),
            setup_error=(
                RuntimeError("setup failed")
                if generation in self.failing_generations
                else None
            ),
        )
        self.meshes.append(mesh)
        self.workers.append(worker)
        return mesh, worker


async def _until(predicate, timeout: float = 5.0) -> None:
    deadline = asyncio.get_running_loop().time() + timeout
    while not predicate():
        assert asyncio.get_running_loop().time() < deadline, "timed out"
        await asyncio.sleep(0.01)


def _paused(pool, worker_id):
    return pool._workers[worker_id].state == worker_pool._PAUSED


def _fatal(failure):
    raise SystemExit(1)


def _pool(spawner, *, num_workers=2, fallback=False, hook=None, **overrides):
    kwargs = dict(
        setup_timeout_sec=5.0,
        max_respawn_attempts=3,
        respawn_backoff_sec=0.0,
        stop_timeout_sec=1.0,
    )
    kwargs.update(overrides)
    return RolloutWorkerPool(
        name="rollout_worker",
        num_workers=num_workers,
        spawn=spawner,
        setup=lambda worker: worker.setup.call([]),
        fault_hook=hook or WorkerFaultHook(_fatal, asyncio.get_running_loop()),
        fallback=fallback,
        **kwargs,
    )


def test_mark_dead_makes_get_wait_for_the_respawned_worker() -> None:
    async def scenario() -> None:
        gate = asyncio.Event()
        spawner = _Spawner(gates={"rollout_worker_procs_0_g1": gate})
        pool = _pool(spawner)
        await pool.start()
        first = pool.current(0)
        assert first.label == "rollout_worker_procs_0_g0"

        pool.mark_dead(0, 0, "test")
        assert pool.current(0) is None
        getter = asyncio.create_task(pool.get(0))
        ready = asyncio.create_task(pool.wait_ready(0))
        await asyncio.sleep(0.05)
        assert not getter.done() and not ready.done()
        assert pool.current(1).label == "rollout_worker_procs_1_g0"
        await _until(lambda: spawner.meshes[0].stopped)  # the dead worker's mesh

        gate.set()
        replacement = await asyncio.wait_for(getter, 1)
        await asyncio.wait_for(ready, 1)
        assert replacement.label == "rollout_worker_procs_0_g1"
        assert pool.current(0) is replacement
        assert pool.respawns(0) == 1

        await pool.close()
        assert all(mesh.stopped for mesh in spawner.meshes)

    asyncio.run(scenario())


def test_mark_dead_is_idempotent_and_ignores_stale_generations() -> None:
    async def scenario() -> None:
        spawner = _Spawner()
        pool = _pool(spawner)
        await pool.start()
        first = pool.current(0)

        pool.mark_dead(0, 0, "from the fault hook")
        pool.mark_dead(0, 0, "repeated failure")
        pool.call_failed(first, SupervisionError("lane saw it too"))
        await _until(lambda: pool.current(0) is not None)
        await asyncio.sleep(0.05)
        assert len(spawner.workers) == 3  # two at start, one respawn
        second = pool.current(0)
        assert second.label == "rollout_worker_procs_0_g1"

        # Monarch re-delivers the old mesh's failure; it must not kill gen 1.
        pool.mark_dead(0, 0, "re-delivered")
        pool.call_failed(first, SupervisionError("late answer from gen 0"))
        await asyncio.sleep(0.05)
        assert pool.current(0) is second and len(spawner.workers) == 3

        # An exception raised inside the endpoint is not a dead worker.
        pool.call_failed(second, ValueError("rollout bug"))
        assert pool.current(0) is second

        pool.call_failed(second, SupervisionError("gen 1 died"))
        assert pool.current(0) is None
        await _until(lambda: pool.current(0) is not None)
        assert pool.current(0).label == "rollout_worker_procs_0_g2"
        assert pool.respawns(0) == 2
        await pool.close()

    asyncio.run(scenario())


def test_respawn_failure_cap_leaves_lanes_paused(caplog) -> None:
    async def scenario() -> None:
        spawner = _Spawner(failing_generations={1, 2, 3})
        pool = _pool(spawner)
        await pool.start()
        pool.mark_dead(0, 0, "dead")
        await _until(lambda: _paused(pool, 0))
        await asyncio.sleep(0.05)

        assert len(spawner.workers) == 2 + 3  # capped at 3 attempts
        assert all(mesh.stopped for mesh in spawner.meshes[2:])
        with pytest.raises(WorkerUnavailable):
            await pool.get(0)
        with pytest.raises(WorkerUnavailable):
            await pool.slots[0].run_group.call(sample=None, group_id=1)
        # A lane parks instead of spinning.
        with pytest.raises(asyncio.TimeoutError):
            await asyncio.wait_for(pool.wait_ready(0), 0.1)
        assert pool.current(1) is not None and pool.num_live() == 1
        await pool.close()

    with caplog.at_level(logging.ERROR, logger=worker_pool.__name__):
        asyncio.run(scenario())
    assert any("could not be respawned" in r.getMessage() for r in caplog.records)


def test_lanes_raise_once_no_worker_is_left() -> None:
    """With every worker paused the run must end, not hang on parked lanes."""

    async def scenario() -> None:
        spawner = _Spawner(failing_generations={1})
        pool = _pool(spawner, max_respawn_attempts=1)
        await pool.start()
        controller = object.__new__(Controller)
        buffer = RolloutGroupWorkBuffer(
            RolloutGroupWorkBuffer.Config(), max_active_rollout_groups=1
        )
        pool.mark_dead(0, 0, "dead")
        lane = asyncio.create_task(
            controller._rollout_loop(
                group_buffer=buffer, generate_fn=None, worker=pool.slots[0]
            )
        )
        await _until(lambda: _paused(pool, 0))
        await asyncio.sleep(0.05)
        assert not lane.done()  # worker 1 is still up: lane 0 just waits
        pool.mark_dead(1, 0, "dead too")
        with pytest.raises(WorkerUnavailable):
            await asyncio.wait_for(lane, 1)
        with pytest.raises(WorkerUnavailable):
            await pool.wait_ready(1)
        await pool.close()

    asyncio.run(scenario())


def test_setup_timeout_counts_as_a_failed_attempt() -> None:
    async def scenario() -> None:
        never = asyncio.Event()
        spawner = _Spawner(
            gates={f"rollout_worker_procs_0_g{g}": never for g in (1, 2)}
        )
        pool = _pool(spawner, max_respawn_attempts=2, setup_timeout_sec=0.05)
        await pool.start()
        pool.mark_dead(0, 0, "wedged")
        await _until(lambda: _paused(pool, 0))
        await asyncio.sleep(0.05)
        with pytest.raises(WorkerUnavailable):
            await pool.get(0)
        assert [mesh.stopped for mesh in spawner.meshes[2:]] == [True, True]
        await pool.close()

    asyncio.run(scenario())


def test_fallback_pool_sends_a_paused_workers_calls_elsewhere() -> None:
    async def scenario() -> None:
        spawner = _Spawner(failing_generations={1})
        pool = _pool(spawner, fallback=True, max_respawn_attempts=1)
        await pool.start()
        pool.mark_dead(0, 0, "dead")
        await _until(lambda: _paused(pool, 0))
        assert (await pool.get(0)).label == "rollout_worker_procs_1_g0"
        result = await pool.slots[0].run_group.call(sample=None, group_id=7)
        assert result.get(0).group_id == 7
        pool.mark_dead(1, 0, "dead too")
        await _until(lambda: _paused(pool, 1))
        with pytest.raises(WorkerUnavailable):
            await pool.get(0)
        await pool.close()

    asyncio.run(scenario())


def test_slot_reports_a_dead_worker_and_waits_for_its_replacement() -> None:
    async def scenario() -> None:
        gate = asyncio.Event()
        spawner = _Spawner(gates={"rollout_worker_procs_0_g1": gate})
        pool = _pool(spawner, num_workers=1)
        await pool.start()
        slot = pool.slots[0]
        assert (await slot.ping.call_one()) == "/tmp/rollout_worker_procs_0_g0.txt"

        spawner.workers[0].dead = True
        with pytest.raises(SupervisionError):
            await slot.run_group.call(sample=None, group_id=1)
        assert slot.current() is None  # the failed call marked it dead

        pending = asyncio.create_task(slot.run_group.call(sample=None, group_id=2))
        await asyncio.sleep(0.05)
        assert not pending.done()
        gate.set()
        assert (await asyncio.wait_for(pending, 1)).get(0).group_id == 2
        assert spawner.workers[1].calls == 1
        await pool.close()

    asyncio.run(scenario())


class _CountingBuffer:
    """One lane's view of the shared buffer, counting its claims."""

    def __init__(self, buffer):
        self._buffer = buffer
        self.claims = 0

    async def claim_next(self):
        work = await self._buffer.claim_next()
        if work is not None:
            self.claims += 1
        return work

    async def finalize_work(self, group):
        await self._buffer.finalize_work(group)


def test_lane_waits_for_its_worker_instead_of_draining_the_buffer() -> None:
    async def scenario() -> None:
        gate = asyncio.Event()
        spawner = _Spawner(gates={"rollout_worker_procs_0_g1": gate})
        pool = _pool(spawner, num_workers=1)
        await pool.start()
        spawner.workers[0].dead = True

        controller = object.__new__(Controller)
        controller._trainer_policy_version = 0
        controller._generator_policy_version = 0
        controller.rollout_recorder = SimpleNamespace(record=lambda **kwargs: None)
        buffer = RolloutGroupWorkBuffer(
            RolloutGroupWorkBuffer.Config(), max_active_rollout_groups=6
        )
        for group_id in range(6):
            await buffer.add_work(RolloutGroupWork(group_id=group_id, sample=group_id))
        lane_buffer = _CountingBuffer(buffer)
        lane = asyncio.create_task(
            controller._rollout_loop(
                group_buffer=lane_buffer, generate_fn=None, worker=pool.slots[0]
            )
        )
        await _until(lambda: pool.current(0) is None and lane_buffer.claims)
        await asyncio.sleep(0.2)
        # One group lost with the worker, and nothing claimed while it is replaced.
        assert lane_buffer.claims == 1
        assert spawner.workers[0].calls == 1

        gate.set()
        finalized = [await buffer.take_finalized() for _ in range(6)]
        failed = [g.group_id for g in finalized if g.metrics]
        assert failed == [0]
        assert spawner.workers[1].calls == 5
        lane.cancel()
        await asyncio.gather(lane, return_exceptions=True)
        await pool.close()

    asyncio.run(scenario())


def test_watch_pings_current_workers_and_skips_one_being_replaced(caplog) -> None:
    async def scenario() -> None:
        gate = asyncio.Event()
        spawner = _Spawner(gates={"rollout_worker_procs_1_g1": gate})
        pool = _pool(spawner)
        await pool.start()
        controller = SimpleNamespace(
            config=SimpleNamespace(
                rollout_worker_ping_interval_sec=0.01,
                rollout_worker_ping_timeout_sec=0.05,
            ),
            _rollout_workers=list(pool.slots),
            _eval_rollout_workers=[],
        )
        controller._ping_rollout_worker = lambda w: Controller._ping_rollout_worker(
            controller, w
        )
        pool.mark_dead(1, 0, "dead")
        watch = asyncio.create_task(Controller._watch_rollout_workers(controller))
        await _until(lambda: spawner.workers[0].pings >= 3)
        assert spawner.workers[1].pings == spawner.workers[2].pings == 0
        gate.set()
        await _until(lambda: spawner.workers[2].pings > 0)  # worker 1's replacement
        watch.cancel()
        await asyncio.gather(watch, return_exceptions=True)
        await pool.close()

    with caplog.at_level(logging.WARNING):
        asyncio.run(scenario())
    assert not [r for r in caplog.records if "did not answer" in r.getMessage()]


# Reports as monarch 0.6.0 delivered them to the hook in
# rollout_worker_respawn_smoke.py (ids shortened).
_KILLED_ACTOR = (
    "The actor <root>.<backbone.torchtitan.rl.actors.rollout_worker.RolloutWorker "
    "rollout_worker_0{'rollout_workers': 0/1}> and all its descendants have failed:\n"
    "  the process this actor was running on failed: Killed(sig=9)"
)
_KILLED_LOGGER = (
    "The actor logger-AoctoFoTUxq{'rollout_workers': 0/1} and all its descendants "
    "have failed:\n  the process this actor was running on failed: Killed(sig=9)"
)


def _wedged(proc: str, queried: str) -> str:
    return (
        f"The actor {proc}-0<qwkrLSy>@{proc}-0<qwkrLSy>.ipc://@ECYovwn,proc_agent and "
        "all its descendants have failed:\n  timeout waiting for message from proc "
        f'mesh agent while querying for "{queried}". The process likely crashed'
    )


_UNDELIVERABLE = (
    "The actor <monarch._src.actor.actor_mesh.RootClientActor client> and all its "
    "descendants have failed:\n"
    "  undeliverable message for rollout_worker_0.ping() (call_one):\n"
    "  \tdescription: delivery of message from sender to dest failed\n"
    "  \tsender: comm.rollout_worker_procs_0_g0-0<Hkzok>@rollout_worker_procs_0_g0-"
    "0<Hkzok>.ipc://@Snl4\n"
    "  \tdest: rollout_worker_0<ziQ1n>.rollout_worker_procs_0_g0-0<Hkzok>:<Ap6V9>@"
    "rollout_worker_procs_0_g0-0<Hkzok>.ipc://@Snl4\n"
    "  \terror: delivery failure: invalid reference: actor failed"
)
_TRAINER_KILLED = (
    "The actor <root>.<backbone.torchtitan.rl.actors.trainer.PolicyTrainer "
    "trainer{'gpus': 0/8}> and all its descendants have failed:\n"
    "  the process this actor was running on failed: Killed(sig=9)"
)


def _hook_with_names():
    hook = WorkerFaultHook(_fatal, loop=None)
    train, evals = object(), object()
    hook.register("rollout_worker_procs_0_g0", train, 0, 0)
    hook.register("rollout_worker_0-sqMSpifqFTD", train, 0, 0)
    hook.register("rollout_worker_procs_1_g3", train, 1, 3)
    hook.register("eval_rollout_worker_procs_1_g0", evals, 1, 0)
    return hook, train, evals


@pytest.mark.parametrize(
    "mesh_name, report, expected",
    [
        ("rollout_worker_0-sqMSpifqFTD", _KILLED_ACTOR, ("train", 0, 0)),
        ("logger-AoctoFoTUxq", _KILLED_LOGGER, ("unnamed", -1, -1)),
        (
            "logger-5oQZD",
            _wedged("rollout_worker_procs_0_g0", "logger-5oQZD"),
            ("train", 0, 0),
        ),
        (
            "rollout_worker_1-Xy",
            _wedged("rollout_worker_procs_1_g3", "rollout_worker_1-Xy"),
            ("train", 1, 3),
        ),
        (
            "logger-e",
            _wedged("eval_rollout_worker_procs_1_g0", "logger-e"),
            ("eval", 1, 0),
        ),
        ("<none>", _UNDELIVERABLE, ("train", 0, 0)),
        # Not a rollout worker's: these must reach the original hook.
        ("trainer-AbC", _TRAINER_KILLED, None),
        ("logger-xyz", _wedged("anon", "logger-xyz"), None),
        ("logger-q", _wedged("rollout_worker_procs_7_g0", "logger-q"), None),
    ],
)
def test_hook_classifies_failures(mesh_name, report, expected) -> None:
    hook, train, evals = _hook_with_names()
    match = hook.classify(mesh_name, report)
    if expected is None:
        assert match is None
        return
    pools = {"train": train, "eval": evals, "unnamed": None}
    assert match == (pools[expected[0]], expected[1], expected[2])


class _RecordingPool:
    def __init__(self):
        self.marked: list[tuple[int, int, str, str]] = []

    def worker_name(self, worker_id):
        return f"rollout_worker_{worker_id}"

    def mark_dead(self, worker_id, generation, reason):
        self.marked.append(
            (worker_id, generation, reason, threading.current_thread().name)
        )


def test_hook_hands_worker_failures_to_the_pool_from_another_thread() -> None:
    original_calls = []

    async def scenario() -> list:
        hook = WorkerFaultHook(original_calls.append, asyncio.get_running_loop())
        pool = _RecordingPool()
        hook.register("rollout_worker_procs_0_g0", pool, 0, 0)
        failure = SimpleNamespace(
            mesh_name="logger-5oQZD",
            report=lambda: _wedged("rollout_worker_procs_0_g0", "logger-5oQZD"),
        )
        results = []
        thread = threading.Thread(
            target=lambda: results.append(hook(failure)), name="monarch-thread"
        )
        thread.start()
        thread.join()
        await asyncio.sleep(0.01)
        assert results == [None]
        return pool.marked

    marked = asyncio.run(scenario())
    assert len(marked) == 1
    worker_id, generation, reason, thread_name = marked[0]
    assert (worker_id, generation) == (0, 0)
    assert "proc_agent" in reason and thread_name == threading.main_thread().name
    assert original_calls == []


_CALLER = contextvars.ContextVar("caller", default=None)


def test_respawn_from_the_hook_thread_runs_in_a_fresh_context() -> None:
    """Monarch calls the hook with its root client actor's context set; a proc
    mesh spawned under that context fails, so the respawn must not inherit it."""

    async def scenario() -> list:
        seen = []
        spawner = _Spawner()

        def spawn(worker_id, proc_mesh_name):
            seen.append(_CALLER.get())
            return spawner(worker_id, proc_mesh_name)

        hook = WorkerFaultHook(_fatal, asyncio.get_running_loop())
        pool = _pool(spawn, hook=hook)
        await pool.start()
        failure = SimpleNamespace(
            mesh_name="rollout_worker_procs_0_g0-actor", report=lambda: _KILLED_ACTOR
        )

        def monarch_thread():
            _CALLER.set("root client actor")
            hook(failure)

        thread = threading.Thread(target=monarch_thread)
        thread.start()
        thread.join()
        await _until(lambda: pool.respawns(0) == 1)
        await pool.close()
        return seen

    assert asyncio.run(scenario()) == [None, None, None]


def test_hook_passes_other_failures_to_the_original() -> None:
    hook, _, _ = _hook_with_names()
    trainer = SimpleNamespace(mesh_name="trainer-AbC", report=lambda: _TRAINER_KILLED)
    with pytest.raises(SystemExit):
        hook(trainer)

    def broken_report():
        raise RuntimeError("no report")

    with pytest.raises(SystemExit):  # an unclassifiable failure stays fatal
        hook(SimpleNamespace(mesh_name="x", report=broken_report))

    # Label-only: swallowed, nothing to mark dead.
    logger_failure = SimpleNamespace(
        mesh_name="logger-AoctoFoTUxq", report=lambda: _KILLED_LOGGER
    )
    assert hook(logger_failure) is None


def test_install_fault_hook_wraps_the_original_once(monkeypatch) -> None:
    import monarch.actor

    def original(failure):
        raise SystemExit(1)

    monkeypatch.setattr(monarch.actor, "unhandled_fault_hook", original)

    async def scenario():
        first = worker_pool.install_fault_hook()
        second = worker_pool.install_fault_hook()
        return first, second, asyncio.get_running_loop()

    first, second, loop = asyncio.run(scenario())
    assert first is second and monarch.actor.unhandled_fault_hook is first
    assert first.original is original and first.loop is loop


def test_respawn_is_off_by_default() -> None:
    assert Controller.Config.__dataclass_fields__["rollout_worker_respawn"].default is False
    assert Controller._rollout_worker_pool is None
    assert Controller._eval_rollout_worker_pool is None


def test_validation_group_runs_through_an_eval_slot() -> None:
    async def scenario() -> None:
        spawner = _Spawner(failing_generations={1})
        pool = _pool(spawner, fallback=True, max_respawn_attempts=1)
        await pool.start()
        controller = object.__new__(Controller)
        sampling = SimpleNamespace(temperature=0.0, top_p=1.0, max_tokens=None)
        group = await controller._run_validation_group(
            sample=None, group_id=-1, group_size=1, sampling=sampling, worker=pool.slots[0]
        )
        assert group.group_id == -1 and spawner.workers[0].calls == 1
        # Worker 0 cannot be replaced: its validation groups go to worker 1.
        pool.mark_dead(0, 0, "dead")
        await _until(lambda: _paused(pool, 0))
        group = await controller._run_validation_group(
            sample=None, group_id=-2, group_size=1, sampling=sampling, worker=pool.slots[0]
        )
        assert group.group_id == -2 and spawner.workers[1].calls == 1
        await pool.close()

    asyncio.run(scenario())


def test_close_closes_both_worker_pools() -> None:
    class _Pool:
        def __init__(self, name):
            self.name = name
            self.closed = False

        async def close(self):
            self.closed = True

    async def scenario() -> tuple:
        controller = object.__new__(Controller)
        controller._validation_task = None
        controller.trainer = None
        controller.generator_router = None
        controller.eval_generator_router = None
        controller.metrics_processor = SimpleNamespace(close=lambda: None)
        controller._proc_meshes = []
        controller._rollout_worker_pool = _Pool("rollout_worker")
        controller._eval_rollout_worker_pool = _Pool("eval_rollout_worker")
        await controller.close()
        return controller._rollout_worker_pool, controller._eval_rollout_worker_pool

    pools = asyncio.run(scenario())
    assert all(pool.closed for pool in pools)
