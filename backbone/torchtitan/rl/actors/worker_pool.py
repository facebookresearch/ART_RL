# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Keep the run going when a RolloutWorker process dies or wedges.

Monarch reports a failed mesh to the client that spawned it, and its default
``monarch.actor.unhandled_fault_hook`` exits the client, so one dead CPU worker
ends the whole job. With ``Controller.Config.rollout_worker_respawn``:

* each worker runs on a proc mesh with a deterministic name
  (``rollout_worker_procs_3_g0``: worker 3, generation 0);
* :class:`WorkerFaultHook` replaces the unhandled-fault hook. A failure of a
  rollout-worker mesh is logged and handed to its pool; any other failure goes
  to the original hook, so trainer and generator failures stay fatal;
* :class:`RolloutWorkerPool` replaces a dead worker with a new process, and a
  :class:`WorkerSlot` stands where the worker's actor stood: calls go to
  whichever process fills the slot now, and lanes wait while it is replaced.
  A worker that cannot be respawned stays paused; once every worker of a pool
  is, its lanes raise, so the run ends instead of hanging.

What the hook receives (monarch 0.6.0, measured): for a killed worker proc, one
failure whose ``mesh_name`` is the worker's actor mesh and one for the proc's
``logger-<id>`` mesh, whose report names the proc only by its per-host label
(``{'rollout_workers': 0/1}``); for a wedged proc, the same two mesh names with
reports that name the proc ("The actor rollout_worker_procs_3_g0-0<id>@...,
proc_agent and all its descendants have failed: timeout waiting for message
from proc mesh agent ..."); for a call that races a death, ``mesh_name``
"<none>" and an "undeliverable message" report whose ``dest:`` line names the
proc. A dead mesh's failures are re-delivered every few seconds.
"""

from __future__ import annotations

import asyncio
import contextvars
import logging
import re
import threading
from collections.abc import Awaitable, Callable, Coroutine
from typing import Any

logger = logging.getLogger(__name__)

# per_host label of every RolloutWorker proc mesh.
WORKER_PROC_LABEL = "rollout_workers"

# Respawn defaults. A new worker loads its renderer and rollouter before setup.
SETUP_TIMEOUT_SEC = 600.0
MAX_RESPAWN_ATTEMPTS = 3
RESPAWN_BACKOFF_SEC = 30.0
STOP_TIMEOUT_SEC = 120.0

_LIVE, _RESPAWNING, _PAUSED = "live", "respawning", "paused"

_SUBJECT = re.compile(r"The actor (.+?) and all its descendants have failed")
_DEST = re.compile(r"^\s*dest: (\S+)", re.MULTILINE)
# A proc is named "<proc mesh name>-<rank><<uid>>".
_PROC = re.compile(r"(?<![A-Za-z0-9_])([A-Za-z0-9_]+)-\d+<")


class WorkerUnavailable(RuntimeError):
    """The worker could not be respawned; lanes pinned to it stay paused."""


def is_supervision_error(exc: BaseException) -> bool:
    """Monarch reporting the actor's mesh as failed, as opposed to an exception
    raised inside the endpoint (``ActorError``)."""
    return any(cls.__name__ == "SupervisionError" for cls in type(exc).__mro__)


def proc_mesh_name(pool_name: str, worker_id: int, generation: int) -> str:
    return f"{pool_name}_procs_{worker_id}_g{generation}"


def _first_lines(text: str, num_lines: int = 2, limit: int = 600) -> str:
    return " | ".join(text.strip().splitlines()[:num_lines])[:limit]


class WorkerFaultHook:
    """``monarch.actor.unhandled_fault_hook`` that survives rollout-worker failures.

    Monarch calls it on its own thread, so a failure reaches the pool through
    ``loop.call_soon_threadsafe``, in a fresh context: that thread's context
    carries the root client actor's Monarch context, and a proc mesh spawned
    under it fails. Names are never unregistered: a dead mesh's failure keeps
    arriving after its worker was replaced, and must still match.
    """

    def __init__(
        self, original: Callable[[Any], object], loop: asyncio.AbstractEventLoop
    ) -> None:
        self.original = original
        self.loop = loop
        self._lock = threading.Lock()
        self._names: dict[str, tuple[RolloutWorkerPool, int, int]] = {}
        self._logged: set[tuple[str, str]] = set()

    def register(
        self, name: str, pool: RolloutWorkerPool, worker_id: int, generation: int
    ) -> None:
        with self._lock:
            self._names[name] = (pool, worker_id, generation)

    def classify(
        self, mesh_name: str, report: str
    ) -> tuple[RolloutWorkerPool | None, int, int] | None:
        """``(pool, worker_id, generation)`` of the failed worker, ``(None, -1, -1)``
        for a rollout-worker failure that names no registered worker, or None
        for a failure that is not a rollout worker's."""
        found = _SUBJECT.search(report)
        subject = found.group(1) if found else ""
        names = [mesh_name, *_PROC.findall(subject)]
        for dest in _DEST.findall(report):
            names.extend(_PROC.findall(dest))
        with self._lock:
            for name in names:
                if name in self._names:
                    return self._names[name]
        if f"{{'{WORKER_PROC_LABEL}': " in subject:
            return None, -1, -1
        return None

    def __call__(self, failure: Any) -> object:
        try:
            report = failure.report()
            match = self.classify(failure.mesh_name, report)
        except Exception:
            logger.exception("[worker_pool] could not classify a Monarch failure")
            match = None
        if match is None:
            return self.original(failure)
        pool, worker_id, generation = match
        who = (
            f"{pool.worker_name(worker_id)} (generation {generation})"
            if pool is not None
            else "a rollout-worker proc the report does not name"
        )
        key = (failure.mesh_name, who)
        if key not in self._logged:
            self._logged.add(key)
            logger.warning(
                f"[worker_pool] Monarch failure of {who} handled, the run continues; "
                f"mesh_name={failure.mesh_name}:\n{report}"
            )
        else:
            logger.debug(f"[worker_pool] repeated failure of {who} ignored")
        if pool is not None:
            try:
                self.loop.call_soon_threadsafe(
                    pool.mark_dead,
                    worker_id,
                    generation,
                    _first_lines(report),
                    context=contextvars.Context(),
                )
            except RuntimeError:  # loop closed: the controller is exiting
                pass
        return None


def install_fault_hook() -> WorkerFaultHook:
    """Install the hook for this process, bound to the running event loop.

    It stays installed for the life of the process: a dead worker's failure
    keeps arriving, and Monarch's own hook would end the client on it."""
    import monarch.actor

    loop = asyncio.get_running_loop()
    current = monarch.actor.unhandled_fault_hook
    if isinstance(current, WorkerFaultHook):
        current.loop = loop
        return current
    hook = WorkerFaultHook(current, loop)
    monarch.actor.unhandled_fault_hook = hook
    return hook


class _Worker:
    def __init__(self) -> None:
        self.actor: Any = None
        self.proc_mesh: Any = None
        self.generation = -1
        self.next_generation = 0
        self.state = _RESPAWNING
        self.respawns = 0
        self.live = asyncio.Event()  # set while state is live
        self.settled = asyncio.Event()  # set while state is live or paused


class RolloutWorkerPool:
    """RolloutWorker actors whose dead processes are replaced.

    Args:
        name: Worker name prefix, ``rollout_worker`` or ``eval_rollout_worker``.
        num_workers: Pool size.
        spawn: ``(worker_id, proc_mesh_name) -> (proc_mesh, actor)``; starts one
            worker without waiting for it.
        setup: Awaits a spawned worker's ``setup`` endpoint.
        fault_hook: Hook the pool registers its mesh names with.
        fallback: Send a call whose worker could not be respawned to another
            worker (validation groups). Lanes park instead.
    """

    def __init__(
        self,
        *,
        name: str,
        num_workers: int,
        spawn: Callable[[int, str], tuple[Any, Any]],
        setup: Callable[[Any], Awaitable[object]],
        fault_hook: WorkerFaultHook,
        fallback: bool = False,
        setup_timeout_sec: float = SETUP_TIMEOUT_SEC,
        max_respawn_attempts: int = MAX_RESPAWN_ATTEMPTS,
        respawn_backoff_sec: float = RESPAWN_BACKOFF_SEC,
        stop_timeout_sec: float = STOP_TIMEOUT_SEC,
    ) -> None:
        if num_workers < 1:
            raise ValueError(f"num_workers must be positive, got {num_workers}")
        if max_respawn_attempts < 1:
            raise ValueError("max_respawn_attempts must be positive")
        self.name = name
        self._spawn_fn = spawn
        self._setup_fn = setup
        self._hook = fault_hook
        self.fallback = fallback
        self._setup_timeout_sec = setup_timeout_sec
        self._max_respawn_attempts = max_respawn_attempts
        self._respawn_backoff_sec = respawn_backoff_sec
        self._stop_timeout_sec = stop_timeout_sec
        self._workers = [_Worker() for _ in range(num_workers)]
        self.slots = [WorkerSlot(self, worker_id) for worker_id in range(num_workers)]
        # Every proc mesh not yet stopped, by id: close() stops what is left.
        self._unstopped: dict[int, tuple[Any, str]] = {}
        self._tasks: set[asyncio.Task] = set()
        self._exhausted = asyncio.Event()  # set once every worker is paused
        self._closed = False

    def worker_name(self, worker_id: int) -> str:
        return f"{self.name}_{worker_id}"

    def num_live(self) -> int:
        return sum(worker.state == _LIVE for worker in self._workers)

    def respawns(self, worker_id: int) -> int:
        return self._workers[worker_id].respawns

    async def start(self) -> None:
        """Spawn generation 0 of every worker and wait for their setup."""
        spawned = [self._spawn(worker_id) for worker_id in range(len(self._workers))]
        await asyncio.gather(
            *(
                self._setup(worker_id, generation, actor)
                for worker_id, (generation, _, actor) in enumerate(spawned)
            )
        )
        for worker_id, (generation, proc_mesh, actor) in enumerate(spawned):
            self._set_live(worker_id, generation, proc_mesh, actor)

    async def wait_ready(self, worker_id: int) -> None:
        """Return once ``worker_id`` is live; wait for as long as it is not.

        Raises WorkerUnavailable once no worker of the pool could be respawned:
        a run with no workers left has to end, not hang.
        """
        live = self._workers[worker_id].live
        while not live.is_set():
            if self._exhausted.is_set():
                raise WorkerUnavailable(f"no {self.name} could be respawned")
            waits = [
                asyncio.ensure_future(live.wait()),
                asyncio.ensure_future(self._exhausted.wait()),
            ]
            try:
                await asyncio.wait(waits, return_when=asyncio.FIRST_COMPLETED)
            finally:
                for wait in waits:
                    wait.cancel()

    async def get(self, worker_id: int) -> Any:
        """The live actor of ``worker_id``, waiting out a respawn in progress.

        Raises WorkerUnavailable if the worker could not be respawned and the
        pool has no ``fallback`` worker for it.
        """
        while True:
            worker = self._workers[worker_id]
            if worker.state == _LIVE:
                return worker.actor
            if worker.state == _PAUSED:
                worker_id = self._fallback_for(worker_id)
                continue
            await worker.settled.wait()

    def current(self, worker_id: int) -> Any | None:
        """The live actor of ``worker_id``, or None while it is not live."""
        worker = self._workers[worker_id]
        return worker.actor if worker.state == _LIVE else None

    def call_failed(self, actor: Any, exc: BaseException) -> None:
        """A call to ``actor`` raised ``exc``; replace its worker if Monarch says
        the worker's mesh failed. Stale actors are ignored."""
        if not is_supervision_error(exc):
            return
        for worker_id, worker in enumerate(self._workers):
            if worker.actor is actor and worker.state == _LIVE:
                self.mark_dead(
                    worker_id,
                    worker.generation,
                    f"{type(exc).__name__}: {_first_lines(str(exc))}",
                )
                return

    def mark_dead(self, worker_id: int, generation: int, reason: str) -> None:
        """Replace ``worker_id`` if ``generation`` is the one serving it.

        Idempotent: a stale generation, a worker already being replaced and a
        closed pool are ignored. Must run on the event loop.
        """
        worker = self._workers[worker_id]
        if self._closed or worker.state != _LIVE or worker.generation != generation:
            return
        logger.warning(
            f"[worker_pool] {self.worker_name(worker_id)} (generation {generation}) "
            f"is dead, respawning it: {reason}"
        )
        worker.state = _RESPAWNING
        worker.live.clear()
        worker.settled.clear()
        old_mesh, worker.proc_mesh, worker.actor = worker.proc_mesh, None, None
        self._background(self._stop(old_mesh))
        self._background(self._respawn(worker_id))

    async def close(self) -> None:
        """Stop respawning and stop every proc mesh the pool still holds."""
        self._closed = True
        for task in list(self._tasks):
            task.cancel()
        await asyncio.gather(*self._tasks, return_exceptions=True)
        await asyncio.gather(
            *(self._stop(proc_mesh) for proc_mesh, _ in list(self._unstopped.values()))
        )

    def _spawn(self, worker_id: int) -> tuple[int, Any, Any]:
        worker = self._workers[worker_id]
        generation = worker.next_generation
        worker.next_generation += 1
        mesh_name = proc_mesh_name(self.name, worker_id, generation)
        # Registered before the spawn: its failures can arrive at any moment.
        self._hook.register(mesh_name, self, worker_id, generation)
        proc_mesh, actor = self._spawn_fn(worker_id, mesh_name)
        self._unstopped[id(proc_mesh)] = (proc_mesh, mesh_name)
        return generation, proc_mesh, actor

    async def _setup(self, worker_id: int, generation: int, actor: Any) -> None:
        # The actor mesh name is what a killed actor's failure carries.
        actor_mesh_name = getattr(actor, "_name", None)
        if actor_mesh_name is not None:
            self._hook.register(await actor_mesh_name, self, worker_id, generation)
        await self._setup_fn(actor)

    def _set_live(
        self, worker_id: int, generation: int, proc_mesh: Any, actor: Any
    ) -> None:
        worker = self._workers[worker_id]
        worker.actor, worker.proc_mesh, worker.generation = actor, proc_mesh, generation
        worker.state = _LIVE
        worker.live.set()
        worker.settled.set()

    async def _respawn(self, worker_id: int) -> None:
        worker = self._workers[worker_id]
        name = self.worker_name(worker_id)
        for attempt in range(1, self._max_respawn_attempts + 1):
            if attempt > 1:
                await asyncio.sleep(self._respawn_backoff_sec * (attempt - 1))
            proc_mesh = None
            try:
                generation, proc_mesh, actor = self._spawn(worker_id)
                await asyncio.wait_for(
                    self._setup(worker_id, generation, actor), self._setup_timeout_sec
                )
            except Exception as e:  # includes the setup timeout
                logger.warning(
                    f"[worker_pool] respawning {name} failed (attempt {attempt}/"
                    f"{self._max_respawn_attempts}): {type(e).__name__}: "
                    f"{_first_lines(str(e))}"
                )
                if proc_mesh is not None:
                    self._background(self._stop(proc_mesh))
                continue
            self._set_live(worker_id, generation, proc_mesh, actor)
            worker.respawns += 1
            logger.warning(
                f"[worker_pool] {name} respawned as generation {generation} "
                f"({worker.respawns} respawn(s) so far)"
            )
            return
        worker.state = _PAUSED
        worker.settled.set()
        exhausted = all(w.state == _PAUSED for w in self._workers)
        logger.error(
            f"[worker_pool] {name} could not be respawned in "
            f"{self._max_respawn_attempts} attempts; "
            + (
                f"no {self.name} is left, so its lanes and calls now raise "
                "WorkerUnavailable"
                if exhausted
                else f"its lanes stay paused and the run continues on "
                f"{self.num_live()}/{len(self._workers)} {self.name}s"
            )
        )
        if exhausted:
            self._exhausted.set()

    async def _stop(self, proc_mesh: Any) -> None:
        """Best effort: a wedged proc may never confirm its stop."""
        _, mesh_name = self._unstopped.get(id(proc_mesh), (proc_mesh, "?"))
        try:
            await asyncio.wait_for(proc_mesh.stop(), self._stop_timeout_sec)
        except Exception as e:  # includes the timeout
            logger.warning(
                f"[worker_pool] stopping proc mesh {mesh_name} failed: "
                f"{type(e).__name__}: {_first_lines(str(e))}"
            )
        else:
            self._unstopped.pop(id(proc_mesh), None)

    def _fallback_for(self, worker_id: int) -> int:
        """Another worker to take the call of paused ``worker_id``."""
        if self.fallback:
            num_workers = len(self._workers)
            for offset in range(1, num_workers):
                candidate = (worker_id + offset) % num_workers
                if self._workers[candidate].state != _PAUSED:
                    return candidate
        raise WorkerUnavailable(
            f"{self.worker_name(worker_id)} could not be respawned"
            + (" and no other worker is left" if self.fallback else "")
        )

    def _background(self, coro: Coroutine[Any, Any, None]) -> None:
        # A fresh context, whoever marked the worker dead: Monarch resolves the
        # spawning actor from a context variable.
        task = asyncio.get_running_loop().create_task(
            coro, context=contextvars.Context()
        )
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)


class WorkerSlot:
    """Stands where a worker actor stood in the controller's worker lists.

    ``run_group`` and ``ping`` call whichever process fills the slot now,
    waiting while it is respawned, and report a dead worker to the pool.
    """

    def __init__(self, pool: RolloutWorkerPool, worker_id: int) -> None:
        self.pool = pool
        self.worker_id = worker_id
        self.run_group = _SlotEndpoint(self, "run_group")
        self.ping = _SlotEndpoint(self, "ping")

    async def wait_ready(self) -> None:
        await self.pool.wait_ready(self.worker_id)

    def current(self) -> Any | None:
        return self.pool.current(self.worker_id)


class _SlotEndpoint:
    def __init__(self, slot: WorkerSlot, endpoint: str) -> None:
        self._slot = slot
        self._endpoint = endpoint

    async def call(self, *args: Any, **kwargs: Any) -> Any:
        return await self._invoke("call", args, kwargs)

    async def call_one(self, *args: Any, **kwargs: Any) -> Any:
        return await self._invoke("call_one", args, kwargs)

    async def _invoke(self, method: str, args: tuple, kwargs: dict) -> Any:
        pool = self._slot.pool
        actor = await pool.get(self._slot.worker_id)
        try:
            return await getattr(getattr(actor, self._endpoint), method)(
                *args, **kwargs
            )
        except Exception as e:
            pool.call_failed(actor, e)
            raise
