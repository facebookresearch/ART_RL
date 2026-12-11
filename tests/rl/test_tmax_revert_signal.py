# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import json
from types import SimpleNamespace

import pytest

from backbone.torchtitan.tmax import rollouter
from backbone.torchtitan.rl.rollout.types import Rollout, RolloutStatus

_BUILD_ERROR = (
    "DaytonaError: Failed to create sandbox: Failure during waiting for sandbox "
    "to start: Sandbox 7b7f failed to start with state: SandboxState.BUILD_FAILED, "
    'error reason: process "/bin/sh -c curl -fsSL https://github.com/x/y" did '
    "not complete successfully: exit code: 22 (The requested URL returned error: "
    "503)"
)


@pytest.fixture
def worker(monkeypatch, tmp_path):
    monkeypatch.setenv("TRL_RUN_DIR", str(tmp_path))
    monkeypatch.setenv("SWE_EVOLUTION_SIGNALS", "1")
    monkeypatch.delenv("TRL_ROLLOUT_ATTEMPT_ID", raising=False)
    w = object.__new__(rollouter.TMaxRollouter)
    w._reward_mode = "sparse"
    w._evolution_harder_ratio = 1.0
    w._evolution_easier_ratio = 0.0
    w._evolution_min_scored = 2
    return w


def _build_failed(group, n=4, error=_BUILD_ERROR):
    return [
        Rollout(
            group_id=group,
            rollout_id=i,
            status=RolloutStatus.ERROR,
            reward=float("nan"),
            diagnostics={
                "finish_reason": "error",
                "infra_failed": True,
                "failure": {
                    "origin": "unknown",
                    "reason": "DaytonaError",
                    "stage": "setup",
                    "error": error,
                },
                "record": f"rollouts/task/g{group}-r{i}.jsonl",
            },
        )
        for i in range(n)
    ]


def _scored(group, rewards):
    return [
        Rollout(
            group_id=group,
            rollout_id=i,
            status=RolloutStatus.COMPLETED,
            reward=r,
            diagnostics={
                "finish_reason": "submitted",
                "infra_failed": False,
                "failure": {},
                "record": f"rollouts/task/g{group}-r{i}.jsonl",
            },
        )
        for i, r in enumerate(rewards)
    ]


def _signals(tmp_path):
    return {
        p.name: json.loads(p.read_text())
        for p in sorted(tmp_path.glob("signals/*.json"))
    }


def _sample(rev=2):
    return SimpleNamespace(instance_id="task", rev=rev, version="v7", image="")


def test_one_build_failed_group_raises_nothing(worker, tmp_path):
    worker._maybe_emit_evolution_signal(_sample(), _build_failed(10))
    assert _signals(tmp_path) == {}
    assert (tmp_path / "build_failures" / "task--r2.json").exists()


def test_two_in_a_row_raise_one_revert(worker, tmp_path):
    worker._maybe_emit_evolution_signal(_sample(), _build_failed(10))
    worker._maybe_emit_evolution_signal(_sample(), _build_failed(11))
    signals = _signals(tmp_path)
    assert list(signals) == ["task--g11.json"]
    s = signals["task--g11.json"]
    assert s["direction"] == "revert"
    assert s["reason"] == "build_failed"
    assert s["consecutive_build_failures"] == 2
    assert s["failed_groups"] == [10, 11]
    assert (s["task"], s["rev"], s["version"], s["group"]) == ("task", 2, "v7", 11)
    assert s["run"] == tmp_path.name
    assert (s["solved"], s["total"], s["attempts"]) == (0, 0, [])
    assert s["build_error_tail"] == _BUILD_ERROR
    assert len(s["records"]) == 4
    # The count restarts after the signal.
    assert not (tmp_path / "build_failures" / "task--r2.json").exists()


def test_error_tail_is_capped(worker, tmp_path):
    long_error = "x" * 5000 + _BUILD_ERROR
    for g in (1, 2):
        worker._maybe_emit_evolution_signal(_sample(), _build_failed(g, error=long_error))
    tail = _signals(tmp_path)["task--g2.json"]["build_error_tail"]
    assert len(tail) == rollouter._BUILD_ERROR_TAIL
    assert tail.endswith("error: 503)")


def test_scored_group_resets_the_count(worker, tmp_path):
    worker._maybe_emit_evolution_signal(_sample(), _build_failed(10))
    worker._maybe_emit_evolution_signal(_sample(), _scored(11, [0.0, 1.0, 0.0]))
    worker._maybe_emit_evolution_signal(_sample(), _build_failed(12))
    assert _signals(tmp_path) == {}


def test_rev0_never_reverts(worker, tmp_path):
    for g in (10, 11, 12):
        worker._maybe_emit_evolution_signal(_sample(rev=0), _build_failed(g))
    assert _signals(tmp_path) == {}
    assert not (tmp_path / "build_failures").exists()


def test_count_is_per_revision(worker, tmp_path):
    worker._maybe_emit_evolution_signal(_sample(rev=2), _build_failed(10))
    worker._maybe_emit_evolution_signal(_sample(rev=3), _build_failed(11))
    assert _signals(tmp_path) == {}


def test_partial_infra_failure_keeps_normal_rule(worker, tmp_path):
    rollouts = _build_failed(10, n=2) + _scored(10, [1.0, 1.0, 1.0])
    for i, r in enumerate(rollouts):
        r.rollout_id = i
    worker._maybe_emit_evolution_signal(_sample(), _build_failed(9))
    worker._maybe_emit_evolution_signal(_sample(), rollouts)
    signals = _signals(tmp_path)
    assert [s["direction"] for s in signals.values()] == ["harder"]
    assert signals["task--g10.json"]["total"] == 3
    # ...and the scored group reset the count.
    worker._maybe_emit_evolution_signal(_sample(), _build_failed(11))
    assert len(_signals(tmp_path)) == 1


@pytest.mark.parametrize(
    "failure",
    [
        {"origin": "unknown", "reason": "RuntimeError", "stage": "agent"},
        {"origin": "agent", "reason": "sandbox_failed", "stage": "agent"},
        {"origin": "unknown", "reason": "RuntimeError", "stage": "verifier"},
        {"origin": "unknown", "reason": "wall_clock_timeout", "stage": "setup"},
        {
            "origin": "unknown",
            "reason": "DaytonaError",
            "stage": "setup",
            "error": "DaytonaError: 429 Too Many Requests",
        },
    ],
)
def test_other_infra_losses_are_not_build_failures(worker, tmp_path, failure):
    for g in (10, 11):
        rollouts = _build_failed(g)
        for r in rollouts:
            r.diagnostics["failure"] = dict(failure)
        worker._maybe_emit_evolution_signal(_sample(), rollouts)
    assert _signals(tmp_path) == {}
    assert not list(tmp_path.glob("build_failures/*.json"))


def test_signals_off_writes_nothing(worker, tmp_path, monkeypatch):
    monkeypatch.setenv("SWE_EVOLUTION_SIGNALS", "0")
    for g in (10, 11):
        worker._maybe_emit_evolution_signal(_sample(), _build_failed(g))
    assert not any(tmp_path.iterdir())


def test_frozen_and_validation_are_skipped(worker, tmp_path):
    frozen = SimpleNamespace(instance_id="task", rev=2, evolve_frozen=True)
    for g in (10, 11):
        worker._maybe_emit_evolution_signal(frozen, _build_failed(g))
    for g in (-1, -2):
        worker._maybe_emit_evolution_signal(_sample(), _build_failed(g))
    assert not any(tmp_path.iterdir())


def test_count_survives_a_restart_attempt(worker, tmp_path, monkeypatch):
    """A controller restart writes into an attempt directory; the count lives
    in the base run, so the second failure after the restart still reverts."""
    run = tmp_path / "run"
    monkeypatch.setenv("TRL_RUN_DIR", str(run))
    worker._maybe_emit_evolution_signal(_sample(), _build_failed(10))
    monkeypatch.setenv("TRL_ROLLOUT_ATTEMPT_ID", "20261108T000000--abc")
    worker._maybe_emit_evolution_signal(_sample(), _build_failed(11))
    [signal] = list(tmp_path.glob("run*/signals/*.json"))
    assert json.loads(signal.read_text())["direction"] == "revert"
    assert signal.parent.parent != run
