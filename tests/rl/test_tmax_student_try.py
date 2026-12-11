# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Student tries (student_try.py): run with training settings, never trained on,
queued with training priority, bounded, stoppable, answered in the interface format."""

from __future__ import annotations

import asyncio
import json
import os
from types import SimpleNamespace

import pytest

from harness import turn_spool
from tmax import layout
from backbone.torchtitan.tmax import student_try as st
from backbone.torchtitan.tmax import student_try_controller as stc
from harness.agents.spec import AgentRun
from tests.rl.test_terminus_strict_rules import (
    _rollouter_for_agent_task,
)

RESPONSE_KEYS = {"rid", "status", "results", "error"}
RESULT_KEYS = {
    "session",
    "reward",
    "finish_reason",
    "turns",
    "secs",
    "policy_version_min",
    "policy_version_max",
}


def _row(instance_id="t"):
    return {
        "prompt": "Fix the tool",
        "metadata": {
            "instance_id": instance_id,
            "rev": 0,
            "image": "fixture-image",
            "tmax": {"test_sh": "grade"},
        },
    }


def _request(rid, k=2, max_turns=None):
    return {
        "rid": rid,
        "task_row": _row(),
        "k": k,
        "label": "l",
        "author_arm": "arm",
        "created_utc": "2026-11-26T03:30:00Z",
        "max_turns": max_turns,
    }


def _submit(queue: st.StudentTryQueue, rid, **kw):
    layout.write_json_atomic(queue.requests / f"{rid}.json", _request(rid, **kw))


# ---------------------------------------------------------------- rollouter


def _training_vs_eval_rollouter():
    # The big run trains with SWE_STRICT_OPENING=1.
    r = _rollouter_for_agent_task(strict_opening=True, eval_opening=False)
    r._eval_agent_name = "miniswe"
    r._eval_max_turns = 300
    r._eval_max_context_tokens = 9999
    r._eval_agent_budget_cap_sec = 60
    r._eval_verifier_budget_cap_sec = 30
    r._eval_context_notice = False
    r._format_streak_limit = 5
    return r


def _run(monkeypatch, rollouter, *, group_id, **kwargs):
    """test_terminus_strict_rules._run_rollout, with extra keyword arguments."""
    import contextlib
    from unittest.mock import AsyncMock

    from backbone.torchtitan.tmax import rollouter as rollouter_mod
    from backbone.torchtitan.tmax.data import TMaxSample
    from harness.adapters.anthropic import CapturedTurn

    tasks, grades, agents = [], [], []

    @contextlib.asynccontextmanager
    async def fake_boot(*_args, **_kwargs):
        sandbox = AsyncMock()
        sandbox.sandbox_id = "sandbox-0"
        yield sandbox

    async def fake_agent(task):
        tasks.append(task)
        return AgentRun(turns=3, submitted=True, finish_reason="submit")

    async def fake_grade(*_args, **kw):
        grades.append(kw)
        return 1.0

    def get_agent(name):
        agents.append(name)
        return fake_agent

    monkeypatch.delenv("TRL_RUN_DIR", raising=False)
    monkeypatch.setattr(rollouter_mod, "boot_agent_sandbox", fake_boot)
    monkeypatch.setattr(rollouter_mod, "get_agent", get_agent)
    monkeypatch.setattr(rollouter_mod, "seed_workspace", AsyncMock())
    monkeypatch.setattr(rollouter_mod, "capture_baseline", AsyncMock(return_value=None))
    monkeypatch.setattr(rollouter_mod, "_net_probe", AsyncMock(return_value={}))
    monkeypatch.setattr(rollouter_mod, "grade_tmax", fake_grade)
    adapter = AsyncMock()
    adapter.open_session = lambda *a, **k: None
    adapter.finish_session = AsyncMock(
        return_value=[
            CapturedTurn(
                prompt_token_ids=[1, 2],
                completion_token_ids=[3],
                completion_logprobs=[-0.1],
                min_policy_version=4,
                max_policy_version=5,
                finish_reason="stop",
                extends_previous=False,
            )
        ]
    )
    rollout, *_ = asyncio.run(
        rollouter._run_agent_rollout(
            adapter=adapter,
            generate_fn=AsyncMock(),
            sample=TMaxSample(
                instance_id="task-1",
                image="example/image",
                workdir="/app",
                problem_statement="do the thing",
            ),
            group_id=group_id,
            rollout_idx=0,
            sampling=SimpleNamespace(seed=0),
            renderer=object(),
            **kwargs,
        )
    )
    return rollout, tasks[0], grades, agents


def _task_settings(task):
    return (
        task.strict_opening,
        task.max_turns,
        task.max_context_tokens,
        task.time_budget_sec,
        task.context_notice,
        task.format_streak_limit,
    )


def test_non_training_runs_with_training_settings_not_eval(monkeypatch):
    r = _training_vs_eval_rollouter()
    _, train, train_grades, train_agents = _run(monkeypatch, r, group_id=0)
    _, ev, ev_grades, ev_agents = _run(monkeypatch, r, group_id=-1)
    _, tri, tri_grades, tri_agents = _run(
        monkeypatch, r, group_id=-2, non_training=True
    )
    assert _task_settings(tri) == _task_settings(train)
    assert _task_settings(tri) != _task_settings(ev)
    assert (tri.strict_opening, tri.max_turns, tri.max_context_tokens) == (True, None, 4096)
    assert (ev.max_turns, ev.max_context_tokens, ev.time_budget_sec) == (300, 9999, 60)
    assert tri_agents == train_agents == ["terminus"] and ev_agents == ["miniswe"]
    assert tri_grades[0]["timeout_sec"] == train_grades[0]["timeout_sec"] == 600
    assert ev_grades[0]["timeout_sec"] == 30


def test_default_negative_group_keeps_eval_settings_byte_for_byte(monkeypatch):
    r = _training_vs_eval_rollouter()
    _, implicit, *_ = _run(monkeypatch, r, group_id=-1)
    _, explicit, *_ = _run(monkeypatch, r, group_id=-1, non_training=False)
    assert _task_settings(implicit) == _task_settings(explicit)
    assert implicit.max_turns == 300


def test_max_turns_override_and_secs(monkeypatch):
    r = _training_vs_eval_rollouter()
    rollout, task, *_ = _run(
        monkeypatch, r, group_id=-2, non_training=True, max_turns_override=7
    )
    assert task.max_turns == 7
    assert "secs" in rollout.diagnostics
    plain, *_ = _run(monkeypatch, r, group_id=0)
    assert "secs" not in plain.diagnostics


def test_non_training_has_training_priority(monkeypatch):
    """A student try queues as a training group arriving at the same moment would:
    after validation and the training groups already in the gate,
    ahead of training groups that arrive later -- neither behind every training
    group nor ahead of the ones already waiting."""
    from backbone.torchtitan.tmax.rollouter import _RolloutIssueGate

    r = _training_vs_eval_rollouter()
    seen = []
    gate = r._rollout_gate

    original = gate.acquire_sibling

    async def record(priority):
        seen.append(priority)
        await original(priority)

    monkeypatch.setattr(gate, "acquire_sibling", record)
    _run(monkeypatch, r, group_id=7)
    _run(monkeypatch, r, group_id=-2, non_training=True)
    _run(monkeypatch, r, group_id=8)
    _run(monkeypatch, r, group_id=-1)
    train7, tri, train8, val = seen
    assert val < train7 < tri < train8

    async def order():
        gate = _RolloutIssueGate(1)
        await gate.acquire_sibling(gate.sibling_priority(0, 0))  # hold the only slot
        granted = []

        async def want(name, priority):
            await gate.acquire_sibling(priority)
            granted.append(name)

        # Arrival order: training 5, try A, try B, training 6, a validation group.
        arrivals = [
            ("train5", gate.sibling_priority(5, 0)),
            ("tryA", gate.sibling_priority(-11, 0, non_training=True)),
            ("tryB", gate.sibling_priority(-12, 0, non_training=True)),
            ("train6", gate.sibling_priority(6, 0)),
            ("val", gate.sibling_priority(-3, 0)),
        ]
        waiters = [asyncio.create_task(want(n, p)) for n, p in arrivals]
        await asyncio.sleep(0)
        for _ in arrivals:
            gate.release()
            await asyncio.sleep(0)
        assert granted == ["val", "train5", "tryA", "tryB", "train6"]
        await asyncio.gather(*waiters)

    asyncio.run(order())


def test_non_training_needs_a_negative_id():
    r = _training_vs_eval_rollouter()
    for kwargs in ({"group_id": 3, "non_training": True}, {"group_id": -1, "max_turns": 4}):
        with pytest.raises(ValueError):
            asyncio.run(
                r.run_group_rollouts(
                    generate_fn=None,
                    sample=None,
                    group_size=1,
                    sampling=None,
                    renderer=None,
                    **kwargs,
                )
            )


def test_non_training_emits_no_signal_and_no_record_under_rollouts(monkeypatch, tmp_path):
    from backbone.torchtitan.tmax import rollouter as rollouter_mod
    from backbone.torchtitan.rl.rollout.types import Rollout, RolloutStatus

    monkeypatch.setenv("TRL_RUN_DIR", str(tmp_path))
    monkeypatch.setenv("SWE_EVOLUTION_SIGNALS", "1")
    worker = object.__new__(rollouter_mod.TMaxRollouter)
    worker._reward_mode = "sparse"
    worker._evolution_harder_ratio = 1.0
    worker._evolution_easier_ratio = 0.0
    worker._evolution_min_scored = 2
    rollouts = [
        Rollout(group_id=-4, rollout_id=i, status=RolloutStatus.COMPLETED, turns=[],
                reward=1.0, diagnostics={"finish_reason": "submit"})
        for i in range(2)
    ]
    worker._maybe_emit_evolution_signal(
        SimpleNamespace(instance_id="task", rev=0, image="image"), rollouts
    )
    assert not (tmp_path / "signals").exists()
    run = layout.Run(tmp_path)
    assert run.rollout_record("t", -4, 0, student_try=True).parts[-3] == "student_tries"
    assert run.rollout_record("t", -4, 0).parts[-3] == "validation_rollouts"


# ---------------------------------------------------------------- controller


def _controller(tmp_path, monkeypatch, run_group):
    owner = stc.StudentTryController.__new__(stc.StudentTryController)
    monkeypatch.setattr(
        owner, "config", SimpleNamespace(dump_folder=str(tmp_path / "dump")), raising=False
    )
    owner._next_validation_group_id = -1
    owner._generator_policy_version = 9
    sampling = SimpleNamespace(temperature=1.0, top_p=1.0, max_tokens=32, seed=None)
    monkeypatch.setattr(owner, "_sampling", sampling, raising=False)
    monkeypatch.setattr(owner, "renderer", object(), raising=False)

    async def generate(prompt, *, request_id, routing_session_id=None, sampling_config=None):
        return SimpleNamespace(min_policy_version=5, max_policy_version=6)

    monkeypatch.setattr(owner, "_make_generate_fn", lambda **kw: generate)
    from backbone.torchtitan.tmax.rollouter import TMaxRollouter

    rollouter = object.__new__(TMaxRollouter)
    rollouter._train_dataset = SimpleNamespace(_bake_tmux=False)
    rollouter.run_group_rollouts = run_group
    monkeypatch.setattr(owner, "_rollouter", rollouter, raising=False)

    forbidden = SimpleNamespace(
        record=lambda **kw: pytest.fail("student tries must not be recorded as training")
    )
    monkeypatch.setattr(owner, "rollout_recorder", forbidden, raising=False)
    monkeypatch.setattr(
        owner,
        "_record_training_event",
        lambda *a, **k: pytest.fail("student tries must not enter training lineage"),
        raising=False,
    )
    return owner


def _fake_group(kwargs, reward=1.0, infra=False):
    rollouts = [
        SimpleNamespace(
            rollout_id=i,
            reward=reward,
            diagnostics={
                "finish_reason": "submit",
                "agent_turns": 4,
                "secs": 12.5,
                "infra_failed": infra,
                "submitted": True,
                "verifier": {"output_tail": "1 passed"},
            },
            turns=[SimpleNamespace(min_policy_version=5, max_policy_version=6)],
        )
        for i in range(kwargs["group_size"])
    ]
    return SimpleNamespace(group_id=kwargs["group_id"], rollouts=rollouts, metrics=[])


def test_controller_runs_training_rollouter_non_training(tmp_path, monkeypatch):
    calls = []

    async def run_group(**kwargs):
        calls.append(kwargs)
        # A terminus session in this group spools through the bound target.
        sid = next(iter(stc.session_ids(kwargs["group_id"], kwargs["group_size"])))
        await kwargs["generate_fn"]([1], request_id="r", routing_session_id=sid)
        spool = turn_spool.open_session(sid)
        spool.write("start", session=sid)
        spool.write("commands", turn=1, reply="x", commands=[], task_complete=False)
        spool.write("end", finish_reason="submit", turns=1)
        return _fake_group(kwargs)

    owner = _controller(tmp_path, monkeypatch, run_group)
    results = asyncio.run(owner._evaluate_student_try(_request("rid1", k=2, max_turns=None), "rid1"))
    (call,) = calls
    assert call["non_training"] is True and call["max_turns"] is None
    assert call["group_id"] < 0 and call["group_size"] == 2
    assert call["sampling"] is owner._sampling
    assert [set(r) - {"row"} for r in results] == [RESULT_KEYS] * 2
    assert results[0]["policy_version_min"] == 5 and results[0]["policy_version_max"] == 6
    assert results[0]["row"]["verifier"]["output_tail"] == "1 passed"
    assert results[0]["row"]["state"] == "PASS"

    turn_spool.flush(timeout=5)
    base = tmp_path / "dump" / "student_tries" / "turns" / "rid1"
    assert sorted(p.name for p in base.iterdir()) == ["0", "1"]
    s0 = [json.loads(x) for x in (base / "0" / "events.jsonl").read_text().splitlines()]
    assert [e["seq"] for e in s0] == [0, 1, 2]
    assert s0[-1]["kind"] == "end" and all(e["session"] == 0 for e in s0)
    assert s0[1]["policy_version"] == 6 and s0[1]["policy_version_min"] == 5
    # Session 1 never spooled (no terminus): the controller closes it.
    s1 = [json.loads(x) for x in (base / "1" / "events.jsonl").read_text().splitlines()]
    assert [e["kind"] for e in s1] == ["start", "end"] and s1[-1]["session"] == 1


# ---------------------------------------------------------------- service


def _service(tmp_path, evaluate, max_concurrency=16):
    queue = st.StudentTryQueue(layout.Root(tmp_path))
    service = st.StudentTryService(
        queue,
        config=st.StudentTryConfig(enabled=True, max_concurrency=max_concurrency, poll_sec=0.01),
        evaluate=evaluate,
    )
    return queue, service


def _response(queue, rid):
    return json.loads((queue.responses / f"{rid}.json").read_text())


def test_response_format_and_claim(tmp_path):
    async def evaluate(request, rid):
        return [
            {"session": i, "reward": 1.0, "finish_reason": "submit", "turns": 3,
             "secs": 1.0, "policy_version_min": 2, "policy_version_max": 3}
            for i in range(request["k"])
        ]

    queue, service = _service(tmp_path, evaluate)
    _submit(queue, "a", k=3)

    async def go():
        await service._tick()
        await asyncio.gather(*service.active.values())

    asyncio.run(go())
    assert (queue.claimed / "a.json").exists() and not (queue.requests / "a.json").exists()
    resp = _response(queue, "a")
    assert set(resp) == RESPONSE_KEYS
    assert resp["status"] == "done" and resp["error"] is None and resp["rid"] == "a"
    assert [set(r) for r in resp["results"]] == [RESULT_KEYS] * 3


def test_invalid_request_and_infra_failure_answer(tmp_path):
    async def evaluate(request, rid):
        if rid == "boom":
            raise RuntimeError("sandbox unavailable")
        return [{"session": 0, "reward": 0.0, "finish_reason": "infra_failed", "turns": 0,
                 "secs": 0.0, "policy_version_min": 1, "policy_version_max": 1,
                 "row": {"failure": {"reason": "DaytonaQuota"}}}]

    queue, service = _service(tmp_path, evaluate)
    _submit(queue, "bad", k=0)
    _submit(queue, "boom")
    _submit(queue, "infra", k=1)

    async def go():
        await service._tick()
        await asyncio.gather(*service.active.values())

    asyncio.run(go())
    assert _response(queue, "bad")["status"] == "infra_failed"
    assert "k must be" in _response(queue, "bad")["error"]
    assert "sandbox unavailable" in _response(queue, "boom")["error"]
    assert _response(queue, "infra")["status"] == "infra_failed"
    assert "DaytonaQuota" in _response(queue, "infra")["error"]


def test_response_waits_for_spooled_events(tmp_path, monkeypatch):
    monkeypatch.setattr(turn_spool, "FLUSH_SEC", 3600.0)  # the flusher never runs
    token, target = turn_spool.bind_sessions(tmp_path / "turns" / "f", {"sid": "0"})
    try:
        spool = turn_spool.open_session("sid")
    finally:
        turn_spool.unbind(token)
    spool.write("start")
    turn_spool.ensure_end(target, "sid", finish_reason="stopped", turns=0)
    queue = st.StudentTryQueue(layout.Root(tmp_path))
    queue.respond("f", st.response("f", "stopped"))
    lines = (tmp_path / "turns" / "f" / "0" / "events.jsonl").read_text().splitlines()
    assert json.loads(lines[-1])["kind"] == "end"


def test_concurrency_cap_leaves_requests_unclaimed(tmp_path):
    release = asyncio.Event

    async def go():
        gate = release()
        started = []

        async def evaluate(request, rid):
            started.append(rid)
            await gate.wait()
            return []

        queue, service = _service(tmp_path, evaluate, max_concurrency=2)
        for i in range(4):
            _submit(queue, f"r{i}")
            os.utime(queue.requests / f"r{i}.json", ns=(i * 10**9, i * 10**9))
        await service._tick()
        await asyncio.sleep(0.01)
        assert sorted(started) == ["r0", "r1"]
        assert sorted(p.name for p in queue.requests.glob("*.json")) == ["r2.json", "r3.json"]
        assert service.waiting_count == 2
        await service._tick()
        assert service.active_count == 2
        gate.set()
        await asyncio.sleep(0.05)
        await service._tick()
        await asyncio.sleep(0.01)
        assert sorted(started) == ["r0", "r1", "r2", "r3"]
        gate.set()
        await asyncio.gather(*service.active.values())

    asyncio.run(go())


def _held_service(tmp_path, n, max_concurrency):
    """A service with ``n`` queued requests r0.. (oldest first) whose tries
    block until ``gate`` is set; ``started`` lists the rids that began."""
    gate = asyncio.Event()
    started = []

    async def evaluate(request, rid):
        started.append(rid)
        await gate.wait()
        return []

    queue, service = _service(tmp_path, evaluate, max_concurrency=max_concurrency)
    for i in range(n):
        _submit(queue, f"r{i}")
        os.utime(queue.requests / f"r{i}.json", ns=(i * 10**9, i * 10**9))
    return queue, service, gate, started


async def _drain(service, gate):
    gate.set()
    await asyncio.gather(*service.active.values())


def test_runtime_max_absent_uses_env_value(tmp_path):
    async def go():
        queue, service, gate, started = _held_service(tmp_path, 4, max_concurrency=2)
        await service._tick()
        await asyncio.sleep(0.01)
        assert not queue.max_file.exists()
        assert service.max_effective == 2 and sorted(started) == ["r0", "r1"]
        await _drain(service, gate)

    asyncio.run(go())


def test_runtime_max_file_overrides_env_and_applies_next_poll(tmp_path, caplog):
    async def go():
        queue, service, gate, started = _held_service(tmp_path, 6, max_concurrency=1)
        queue.path.mkdir(parents=True, exist_ok=True)
        queue.max_file.write_text("3\n")
        await service._tick()
        await asyncio.sleep(0.01)
        assert service.max_effective == 3 and sorted(started) == ["r0", "r1", "r2"]
        queue.max_file.write_text("5")  # raised while the run is up
        await service._tick()
        await asyncio.sleep(0.01)
        assert service.max_effective == 5 and len(started) == 5
        queue.max_file.unlink()  # back to SWE_STUDENT_TRY_MAX
        await service._tick()
        assert service.max_effective == 1 and len(started) == 5
        await _drain(service, gate)

    with caplog.at_level("INFO", logger=st.__name__):
        asyncio.run(go())
    assert "concurrency cap 1 -> 3" in caplog.text
    assert "concurrency cap 3 -> 5" in caplog.text
    assert "concurrency cap 5 -> 1" in caplog.text


@pytest.mark.parametrize("text", ["", "abc", "0", "-2", "2.5"])
def test_runtime_max_invalid_falls_back_with_one_warning(tmp_path, caplog, text):
    async def go():
        queue, service, gate, started = _held_service(tmp_path, 4, max_concurrency=2)
        queue.path.mkdir(parents=True, exist_ok=True)
        queue.max_file.write_text(text)
        await service._tick()
        await service._tick()
        await asyncio.sleep(0.01)
        assert service.max_effective == 2 and sorted(started) == ["r0", "r1"]
        await _drain(service, gate)

    with caplog.at_level("INFO", logger=st.__name__):
        asyncio.run(go())
    warnings = [r for r in caplog.records if r.levelname == "WARNING"]
    assert len(warnings) == 1 and "not a positive integer" in warnings[0].getMessage()
    assert "concurrency cap" not in caplog.text


def test_runtime_max_lowered_keeps_running_tries(tmp_path):
    async def go():
        cancelled = []
        gate = asyncio.Event()
        started = []

        async def evaluate(request, rid):
            started.append(rid)
            try:
                await gate.wait()
            except asyncio.CancelledError:
                cancelled.append(rid)
                raise
            return []

        queue, service = _service(tmp_path, evaluate, max_concurrency=4)
        for i in range(6):
            _submit(queue, f"r{i}")
            os.utime(queue.requests / f"r{i}.json", ns=(i * 10**9, i * 10**9))
        await service._tick()
        await asyncio.sleep(0.01)
        assert service.active_count == 4
        queue.max_file.write_text("1")
        await service._tick()
        await asyncio.sleep(0.01)
        # Over the cap: nothing cancelled, nothing new claimed.
        assert service.max_effective == 1 and service.active_count == 4
        assert cancelled == [] and len(started) == 4
        assert sorted(p.name for p in queue.requests.glob("*.json")) == ["r4.json", "r5.json"]
        gate.set()
        await asyncio.sleep(0.05)
        gate.clear()
        await service._tick()
        await asyncio.sleep(0.01)
        # Back under the cap: one new claim at a time.
        assert service.active_count == 1 and started[4:] == ["r4"] and cancelled == []
        assert _response(queue, "r0")["status"] == "done"
        await _drain(service, gate)

    asyncio.run(go())


def test_runtime_max_metric(tmp_path, monkeypatch):
    from backbone.torchtitan.rl.controller import Controller

    monkeypatch.setattr(Controller, "_evolution_metrics", lambda self, step=None: [])
    owner = stc.StudentTryController.__new__(stc.StudentTryController)
    _, service = _service(tmp_path, None, max_concurrency=2)
    service.max_effective = 7
    owner._student_try_service = service
    metrics = {x.key: x for x in owner._evolution_metrics(1)}
    name = "evolution/student_try/concurrency/max"
    assert name.endswith(("/mean", "_mean", "/frac", "/max", "/min"))
    assert metrics[name].value.value == 7.0


def test_stop_cancels_a_running_try(tmp_path):
    async def go():
        cancelled = []

        async def evaluate(request, rid):
            try:
                await asyncio.Event().wait()
            finally:
                cancelled.append(rid)

        queue, service = _service(tmp_path, evaluate)
        _submit(queue, "s")
        await service._tick()
        await asyncio.sleep(0.01)
        queue.stop.mkdir(parents=True, exist_ok=True)
        (queue.stop / "s").touch()
        await service._tick()
        await asyncio.gather(*service.active.values(), return_exceptions=True)
        assert cancelled == ["s"]
        resp = _response(queue, "s")
        assert resp == {"rid": "s", "status": "stopped", "results": [], "error": None}

    asyncio.run(go())


def test_stop_before_claim_and_withdrawn_requests(tmp_path):
    async def evaluate(request, rid):
        pytest.fail("a stopped request must not run")

    queue, service = _service(tmp_path, evaluate)
    _submit(queue, "early")
    queue.stop.mkdir(parents=True, exist_ok=True)
    (queue.stop / "early").touch()
    _submit(queue, "gone")
    (queue.requests / "gone.json").rename(queue.path / "withdrawn.json")
    asyncio.run(service._tick())
    assert _response(queue, "early")["status"] == "stopped"
    assert not (queue.responses / "gone.json").exists()


def test_orphaned_claims_answered_on_start(tmp_path):
    async def evaluate(request, rid):
        return []

    queue, service = _service(tmp_path, evaluate)
    queue.claimed.mkdir(parents=True)
    layout.write_json_atomic(queue.claimed / "old.json", _request("old"))

    async def go():
        task = asyncio.create_task(service.run())
        await asyncio.sleep(0.05)
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)

    asyncio.run(go())
    resp = _response(queue, "old")
    assert resp["status"] == "infra_failed" and "restarted" in resp["error"]


# ---------------------------------------------------------------- switch


def test_switch_off_by_default(monkeypatch):
    monkeypatch.delenv("SWE_STUDENT_TRY", raising=False)
    assert st.StudentTryConfig.from_env().enabled is False
    monkeypatch.setenv("SWE_STUDENT_TRY", "1")
    monkeypatch.setenv("SWE_STUDENT_TRY_MAX", "3")
    cfg = st.StudentTryConfig.from_env()
    assert cfg.enabled and cfg.max_concurrency == 3


def test_recipe_unchanged_when_off_and_wrapped_when_on(monkeypatch):
    import dataclasses

    from backbone.torchtitan.rl.controller import Controller
    from backbone.torchtitan.tmax import config_registry

    monkeypatch.setattr(config_registry, "_TB2_VAL_DATA", "/data/tb2.jsonl")
    monkeypatch.setenv("SWE_POLICY_CANARY_K", "0")
    monkeypatch.delenv("SWE_STUDENT_TRY", raising=False)
    off = config_registry.rl_grpo_qwen3_5_9b_tmax()
    assert off._owner is Controller and not hasattr(off, "student_try")
    monkeypatch.setenv("SWE_STUDENT_TRY", "0")
    assert repr(config_registry.rl_grpo_qwen3_5_9b_tmax()) == repr(off)

    monkeypatch.setenv("SWE_STUDENT_TRY", "1")
    monkeypatch.setenv("TRL_BASE", "/data/experiment")
    on = config_registry.rl_grpo_qwen3_5_9b_tmax()
    assert isinstance(on, stc.StudentTryController.Config)
    assert on.student_try_root == "/data/experiment"
    monkeypatch.setenv("SWE_STUDENT_TRY_ROOT", "/data/stream/stry_root")
    assert config_registry.rl_grpo_qwen3_5_9b_tmax().student_try_root == "/data/stream/stry_root"
    monkeypatch.delenv("SWE_STUDENT_TRY_ROOT")
    for f in dataclasses.fields(off):
        assert repr(getattr(on, f.name)) == repr(getattr(off, f.name)), f.name

    monkeypatch.setenv("SWE_POLICY_CANARY_K", "8")
    monkeypatch.setenv("TMAX_AGENT", "terminus")
    with pytest.raises(ValueError, match="SWE_STUDENT_TRY"):
        config_registry.rl_grpo_qwen3_5_9b_tmax()


def test_spool_default_binding_unchanged(tmp_path):
    token = turn_spool.bind(tmp_path, "b0", 3)
    try:
        spool = turn_spool.open_session("g-1_r0")
    finally:
        turn_spool.unbind(token)
    assert type(spool) in (turn_spool.SessionSpool, turn_spool.JsonlSessionSpool)
    assert spool.directory == tmp_path / "b0" / "00003" / "g-1_r0"
    assert turn_spool.open_session("x") is None
