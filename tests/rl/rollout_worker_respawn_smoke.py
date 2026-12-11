# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""rollout_worker_respawn on real Monarch procs: kill or wedge a worker and
check that the client survives. CPU only, local; about four minutes.

Run from the repository root:
    PYTHONPATH=$PWD:$PWD/backbone/torchtitan/core python tests/rl/rollout_worker_respawn_smoke.py

The controller's own pool builder and rollout lanes run against two dummy
workers (RolloutWorker's constructor and endpoints, no model), with Monarch
configured by train.py's ``_configure_monarch_runtime``. Each scenario is a
child process in its own session, since an unhandled Monarch fault interrupts
the client:

  kill      SIGKILL worker 0's process while its lanes have groups in flight.
  kill-idle SIGKILL it while every lane is idle, so only the fault hook can
            notice: the hook's own path has to bring the worker back.
  wedge     SIGSTOP it, with MONARCH_SUPERVISION_WATCHDOG_TIMEOUT=20s.
            All three check that the client survives, the worker is replaced,
            and the lanes pinned to it drop only what was in flight.
  foreign   SIGKILL a proc no pool registered: the client must die exactly as
            it does under Monarch's own hook (``foreign-baseline``).

Every child's record, including what ``unhandled_fault_hook`` received, is
written to --out-dir.
"""

import argparse
import asyncio
import json
import os
import signal
import subprocess
import sys
import threading
import time
from types import SimpleNamespace

os.environ["MONARCH_ACTOR_QUEUE_DISPATCH"] = "0"  # as train.py, before monarch

from monarch.actor import Actor, endpoint  # noqa: E402

from backbone.torchtitan.rl.observability import metrics as m  # noqa: E402
from backbone.torchtitan.rl.rollout import RolloutGroup  # noqa: E402

NUM_LANES = 8  # even lanes are pinned to worker 0
GROUP_SEC = 0.5
WORKER_PROC = "monarch._src.actor.bootstrap_main"


class DummyRolloutWorker(Actor):
    """RolloutWorker's constructor and endpoints, without a model."""

    def __init__(self, config, *, rollout_concurrency, artifact_attempt_id=""):
        self.group_sec = config["group_sec"]

    @endpoint
    async def pid(self) -> int:
        return os.getpid()

    @endpoint
    async def ping(self) -> str:
        return f"/tmp/torchtitan_worker_stalls/{os.getpid()}.txt"

    @endpoint
    async def setup(self, generators: list) -> None:
        self.generators = generators

    @endpoint
    async def run_group(self, *, sample, group_id: int, **kwargs) -> RolloutGroup:
        await asyncio.sleep(self.group_sec)
        return RolloutGroup(
            group_id=group_id,
            rollouts=[],
            metrics=[m.Metric("smoke/pid", m.NoReduce(os.getpid()))],
        )


def _ps(pid: int) -> str:
    return subprocess.run(
        ["ps", "-o", "pid=,ppid=,stat=,args=", "-p", str(pid)],
        capture_output=True,
        text=True,
    ).stdout.strip()


def _start_time(pid: int) -> str | None:
    """Kernel start time of ``pid``: tells our process from a reused pid."""
    try:
        with open(f"/proc/{pid}/stat") as f:
            return f.read().rsplit(")", 1)[1].split()[19]
    except (OSError, IndexError):
        return None


def _kill_if_ours(pid: int, expect: str, start_time: str | None = None) -> bool:
    """SIGKILL ``pid`` only if it is still the ``expect`` process we started."""
    line = _ps(pid)
    if not line or expect not in line:
        return False
    if start_time is not None and _start_time(pid) != start_time:
        return False
    try:
        os.kill(pid, signal.SIGCONT)
        os.kill(pid, signal.SIGKILL)
    except ProcessLookupError:
        return False
    return True


# ---------------------------------------------------------------- child side


def _child(scenario: str, out_path: str) -> None:
    import monarch.actor
    from monarch.actor import this_host
    from monarch.config import get_global_config

    from backbone.torchtitan.rl import controller as controller_module, train
    from backbone.torchtitan.rl.actors import worker_pool
    from backbone.torchtitan.rl.components.work_buffer import (
        RolloutGroupWork,
        RolloutGroupWorkBuffer,
    )
    from backbone.torchtitan.rl.controller import Controller

    if scenario == "wedge":
        os.environ["MONARCH_SUPERVISION_WATCHDOG_TIMEOUT"] = "20s"
    train._configure_monarch_runtime()

    t0 = time.monotonic()
    record: dict = {"scenario": scenario, "client_pid": os.getpid(), "hook": []}
    record["monarch_config"] = {
        key: value
        for key, value in get_global_config().items()
        if key
        in (
            "supervision_watchdog_timeout",
            "message_delivery_timeout",
            "get_actor_state_max_idle",
            "get_proc_state_max_idle",
        )
    }

    def now() -> float:
        return round(time.monotonic() - t0, 3)

    def save() -> None:
        with open(out_path, "w") as f:
            json.dump(record, f, indent=1, default=str)

    def remember(pid: int) -> None:
        record.setdefault("worker_pids", {})[str(pid)] = _start_time(pid)

    def recording(hook, original):
        """Record exactly what Monarch hands to the hook, then let it decide.
        Runs on Monarch's thread, so it only appends; the main thread saves."""

        def wrapper(failure):
            report = failure.report()
            match = hook.classify(failure.mesh_name, report) if hook else None
            record["hook"].append(
                {
                    "t": now(),
                    "thread": threading.current_thread().name,
                    "mesh_name": failure.mesh_name,
                    "report": report,
                    "classified": (
                        None
                        if match is None
                        else [getattr(match[0], "name", None), match[1], match[2]]
                    ),
                }
            )
            return (hook or original)(failure)

        return wrapper

    async def run() -> None:
        controller = object.__new__(Controller)
        controller.config = {"group_sec": GROUP_SEC}
        controller._rollout_attempt_id = ""
        controller._trainer_policy_version = 0
        controller._generator_policy_version = 0
        controller.rollout_recorder = SimpleNamespace(record=lambda **kwargs: None)

        pool = None
        if scenario != "foreign-baseline":
            controller_module.RolloutWorker = DummyRolloutWorker
            pool = Controller._respawning_worker_pool(
                controller, "rollout_worker", [1, 1], ["generator"]
            )
            pool._stop_timeout_sec = 60.0
        hook = monarch.actor.unhandled_fault_hook
        monarch.actor.unhandled_fault_hook = recording(
            hook if isinstance(hook, worker_pool.WorkerFaultHook) else None, hook
        )

        if scenario.startswith("foreign"):
            if pool is not None:
                await pool.start()
                remember(await pool.current(0).pid.call_one())
            procs = this_host().spawn_procs(per_host={"gpus": 1})
            trainer = procs.spawn(
                "trainer", DummyRolloutWorker, controller.config, rollout_concurrency=1
            )
            victim = await trainer.pid.call_one()
            remember(victim)
            record["victim_pid"] = victim
            save()
            assert WORKER_PROC in _ps(victim)
            record["fault_t"] = now()
            os.kill(victim, signal.SIGKILL)
            save()
            await asyncio.sleep(60)
            record["survived"] = True  # the hook should have ended the client
            return

        mark_dead_calls: list = []
        record["mark_dead"] = mark_dead_calls
        original_mark_dead = pool.mark_dead

        def mark_dead(worker_id, generation, reason):
            live = pool.current(worker_id) is not None
            mark_dead_calls.append(
                {
                    "t": now(),
                    "worker": worker_id,
                    "generation": generation,
                    "live_generation": pool._workers[worker_id].generation,
                    "effective": live
                    and pool._workers[worker_id].generation == generation,
                    "reason": reason[:300],
                }
            )
            return original_mark_dead(worker_id, generation, reason)

        set_live_calls: list = []
        record["set_live"] = set_live_calls
        original_set_live = pool._set_live

        def set_live(worker_id, generation, proc_mesh, actor):
            set_live_calls.append({"t": now(), "worker": worker_id, "gen": generation})
            return original_set_live(worker_id, generation, proc_mesh, actor)

        pool.mark_dead = mark_dead
        pool._set_live = set_live
        await pool.start()

        events: list = []
        record["events"] = events
        buffer = RolloutGroupWorkBuffer(
            RolloutGroupWorkBuffer.Config(), max_active_rollout_groups=NUM_LANES
        )

        busy: set = set()  # lanes holding a claimed group

        class LaneView:
            """One lane's view of the shared buffer: logs claims and outcomes."""

            def __init__(self, lane: int) -> None:
                self.lane = lane

            async def claim_next(self):
                work = await buffer.claim_next()
                if work is not None:
                    busy.add(self.lane)
                    events.append(["claim", now(), self.lane, work.group_id, None])
                return work

            async def finalize_work(self, group):
                pid = next(
                    (int(x.value.value) for x in group.metrics if x.key == "smoke/pid"),
                    None,
                )
                kind = "done" if pid is not None else "dropped"
                events.append([kind, now(), self.lane, group.group_id, pid])
                busy.discard(self.lane)
                await buffer.finalize_work(group)

        producing = asyncio.Event()
        producing.set()

        async def produce() -> None:
            group_id = 0
            while await buffer.wait_for_slot():
                await producing.wait()
                await buffer.add_work(RolloutGroupWork(group_id=group_id, sample=None))
                group_id += 1

        async def consume() -> None:
            while (await buffer.take_finalized()) is not None:
                await buffer.release_active_groups(1, reason="smoke")

        tasks = [asyncio.create_task(produce()), asyncio.create_task(consume())]
        tasks += [
            asyncio.create_task(
                controller._rollout_loop(
                    group_buffer=LaneView(lane),
                    generate_fn=None,
                    worker=pool.slots[lane % 2],
                )
            )
            for lane in range(NUM_LANES)
        ]
        await asyncio.sleep(3)
        pids = [await slot.current().pid.call_one() for slot in pool.slots]
        for pid in pids:
            remember(pid)
        victim = pids[0]
        record["victim_pid"] = victim
        line = _ps(victim)
        assert WORKER_PROC in line and line.split()[1] == str(os.getpid()), line
        if scenario == "kill-idle":
            producing.clear()
            while busy:
                await asyncio.sleep(0.05)
        record["fault_t"] = now()
        save()
        os.kill(victim, signal.SIGSTOP if scenario == "wedge" else signal.SIGKILL)

        deadline = time.monotonic() + 150
        while time.monotonic() < deadline and not pool.respawns(0):
            await asyncio.sleep(0.05)
        producing.set()
        # The outage, as the pool saw it: marked dead -> replacement live.
        down_t = next((c["t"] for c in mark_dead_calls if c["effective"]), None)
        up_t = next((c["t"] for c in set_live_calls if c["gen"] > 0), None)
        record["down_t"], record["up_t"] = down_t, up_t
        if up_t is not None:
            replacement = await pool.current(0).pid.call_one()
            record["replacement_pid"] = replacement
            remember(replacement)
        save()
        # Keep running: groups on the replacement, and later deliveries of the
        # dead mesh's failure (the wedge's proc_agent timeout comes ~35 s in).
        settle_until = record["fault_t"] + (75 if scenario == "wedge" else 25)
        await asyncio.sleep(max(5.0, settle_until - now()))
        record["victim_ps_before_cleanup"] = _ps(victim)
        record["respawns"] = [pool.respawns(i) for i in range(2)]
        record["live_at_end"] = pool.num_live()
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        await buffer.close()
        await pool.close()
        if _kill_if_ours(victim, WORKER_PROC, record["worker_pids"][str(victim)]):
            record["victim_killed_by_test"] = True
        record["survived"] = True

    try:
        asyncio.run(run())
    finally:
        save()


# --------------------------------------------------------------- parent side


def _run_child(scenario: str, out_dir: str, timeout: float) -> tuple[int, dict, str]:
    out = os.path.join(out_dir, f"{scenario}.json")
    log = os.path.join(out_dir, f"{scenario}.log")
    if os.path.exists(out):
        os.remove(out)
    with open(log, "w") as f:
        child = subprocess.Popen(
            [sys.executable, os.path.abspath(__file__), "--child", scenario, "--out", out],
            stdout=f,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            returncode = child.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            _kill_if_ours(child.pid, os.path.basename(__file__))
            returncode = child.wait()
    record: dict = {}
    if os.path.exists(out):
        with open(out) as f:
            record = json.load(f)
    # Nothing this scenario started may outlive it.
    time.sleep(2)
    leftovers = []
    for pid, start_time in record.get("worker_pids", {}).items():
        if _ps(int(pid)) and _start_time(int(pid)) == start_time:
            leftovers.append(_ps(int(pid)))
            _kill_if_ours(int(pid), WORKER_PROC, start_time)
    record["leftovers"] = leftovers
    with open(log) as f:
        return returncode, record, f.read()


def _check(name: str, ok: bool, detail: str, failures: list) -> None:
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}: {detail}", flush=True)
    if not ok:
        failures.append(name)


def _check_respawn(record: dict, returncode: int, failures: list) -> None:
    fault_t = record.get("fault_t", 0.0)
    idle = record.get("scenario") == "kill-idle"
    print(f"  monarch config: {record.get('monarch_config')}")
    _check(
        "client survived",
        returncode == 0 and record.get("survived") is True,
        f"returncode={returncode}",
        failures,
    )
    for i, entry in enumerate(record.get("hook", [])):
        report = "\n      ".join(entry["report"].splitlines()[:2])
        print(
            f"  hook[{i}] +{entry['t'] - fault_t:.1f}s thread={entry['thread']!r} "
            f"mesh_name={entry['mesh_name']!r} classified={entry['classified']}\n"
            f"      {report}"
        )
    _check(
        "every failure the hook received belongs to the pool",
        all(e["classified"] for e in record.get("hook", [])),
        f"{len(record.get('hook', []))} failure(s)",
        failures,
    )
    for call in record.get("mark_dead", []):
        print(
            f"  mark_dead +{call['t'] - fault_t:.1f}s worker={call['worker']} "
            f"gen={call['generation']} (live gen {call['live_generation']}, "
            f"{'effective' if call['effective'] else 'no-op'}) "
            f"reason={call['reason'][:150]!r}"
        )
    up_t, down_t = record.get("up_t"), record.get("down_t")
    if idle:
        first = next((c for c in record.get("mark_dead", []) if c["effective"]), None)
        _check(
            "the fault hook alone noticed the death",
            first is not None and first["reason"].startswith("The actor "),
            f"first effective mark_dead: {first and first['reason'][:80]!r}",
            failures,
        )
    _check(
        "worker 0 replaced once",
        up_t is not None
        and record.get("replacement_pid") not in (None, record.get("victim_pid"))
        and record.get("respawns") == [1, 0],
        f"down at +{(down_t or fault_t) - fault_t:.1f}s, up at "
        f"+{(up_t or fault_t) - fault_t:.1f}s, pid {record.get('victim_pid')} -> "
        f"{record.get('replacement_pid')}, respawns={record.get('respawns')}",
        failures,
    )
    events = record.get("events", [])
    replacement = record.get("replacement_pid")
    after = [e for e in events if e[0] == "done" and e[4] == replacement]
    _check(
        "groups complete on the replacement",
        len(after) >= 4,
        f"{len(after)} group(s) on pid {replacement}",
        failures,
    )
    lanes0 = {lane for lane in range(NUM_LANES) if lane % 2 == 0}
    dropped = [e for e in events if e[0] == "dropped"]
    _check(
        "only the in-flight groups were dropped",
        (not dropped)
        if idle
        else 0 < len(dropped) <= len(lanes0) and {e[2] for e in dropped} <= lanes0,
        f"{len(dropped)} dropped, lanes {sorted({e[2] for e in dropped})}",
        failures,
    )
    if down_t is not None and up_t is not None:
        claims = [
            e
            for e in events
            if e[0] == "claim" and e[2] in lanes0 and down_t < e[1] < up_t
        ]
        per_lane = {lane: sum(e[2] == lane for e in claims) for lane in lanes0}
        _check(
            "worker-0 lanes did not spin while it was replaced",
            max(per_lane.values()) <= 1,
            f"claims per lane during the {up_t - down_t:.1f}s outage: {per_lane}",
            failures,
        )
    served = [e for e in events if e[0] == "done" and e[2] not in lanes0]
    if not idle:  # kill-idle pauses the producer through the outage
        _check(
            "worker 1 kept serving through the outage",
            any(fault_t < e[1] < (up_t or 1e9) for e in served),
            f"{len(served)} group(s) on worker 1 in total",
            failures,
        )
    _check(
        "no process left behind",
        not record.get("leftovers"),
        f"leftovers={record.get('leftovers')}, victim_killed_by_test="
        f"{record.get('victim_killed_by_test', False)}",
        failures,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--child")
    parser.add_argument("--out")
    parser.add_argument(
        "--scenarios", default="kill,kill-idle,wedge,foreign-baseline,foreign"
    )
    parser.add_argument(
        "--out-dir", default=os.path.join("/tmp", f"respawn_smoke_{os.getpid()}")
    )
    args = parser.parse_args()
    if args.child:
        _child(args.child, args.out)
        return

    os.makedirs(args.out_dir, exist_ok=True)
    failures: list = []
    returncodes: dict = {}
    for scenario in args.scenarios.split(","):
        print(f"== {scenario}", flush=True)
        started = time.monotonic()
        returncode, record, log = _run_child(
            scenario, args.out_dir, timeout=300 if scenario == "wedge" else 180
        )
        returncodes[scenario] = returncode
        print(f"  ({time.monotonic() - started:.0f}s, returncode {returncode})")
        if scenario in ("kill", "kill-idle", "wedge"):
            _check_respawn(record, returncode, failures)
            continue
        for entry in record.get("hook", []):
            print(
                f"  hook mesh_name={entry['mesh_name']!r} classified="
                f"{entry['classified']}: {entry['report'].splitlines()[0]}"
            )
        if scenario == "foreign":
            _check(
                "unregistered failure passed to the original hook",
                bool(record.get("hook"))
                and all(e["classified"] is None for e in record["hook"]),
                f"{len(record.get('hook', []))} failure(s)",
                failures,
            )
            _check(
                "client dies as under Monarch's own hook",
                returncode != 0
                and returncode == returncodes.get("foreign-baseline")
                and "Unhandled monarch error on the root actor" in log
                and not record.get("survived"),
                f"returncode {returncode}, baseline "
                f"{returncodes.get('foreign-baseline')}",
                failures,
            )
        _check(
            "no process left behind",
            not record.get("leftovers"),
            f"leftovers={record.get('leftovers')}",
            failures,
        )
    print(f"records in {args.out_dir}")
    if failures:
        print(f"FAILED: {failures}")
        sys.exit(1)
    print("ALL PASSED")


if __name__ == "__main__":
    main()
