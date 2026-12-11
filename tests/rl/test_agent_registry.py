# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""The swappable-harness contract.

The load-bearing guarantee is that a harness with no submit signal reports
``submitted=None`` rather than False
-- reading None as False would silently score every rollout 0.
"""

from __future__ import annotations

import asyncio
from unittest.mock import MagicMock

import pytest

from harness.agents.spec import (
    AgentRun,
    AgentTask,
    get_agent,
    register_agent,
)


def _task(**overrides) -> AgentTask:
    defaults = dict(
        sandbox=MagicMock(),
        instruction="do the thing",
        session_id="sess-1",
        adapter=MagicMock(url="http://127.0.0.1:1/"),
        time_budget_sec=60,
    )
    return AgentTask(**{**defaults, **overrides})


def test_registry_rejects_unknown_and_lists_alternatives():
    with pytest.raises(ValueError, match="unknown agent 'nope'; registered:"):
        get_agent("nope")


def test_registry_rejects_a_conflicting_re_registration():
    async def one(_task):
        return AgentRun(turns=1)

    async def two(_task):
        return AgentRun(turns=2)

    register_agent("dup-probe", one)
    register_agent("dup-probe", one)  # idempotent for the same callable
    with pytest.raises(ValueError, match="already registered"):
        register_agent("dup-probe", two)


def test_host_loop_reports_no_submit_signal_rather_than_false(monkeypatch):
    """tmax grades on ``submitted is not False``; a bare turn count must not be
    reported as "did not submit" or every rollout would score 0."""
    from harness.agents import host_loop

    async def fake(_sb, **_kwargs):
        return 5

    monkeypatch.setattr(host_loop, "run_host_loop", fake)
    run = asyncio.run(host_loop.host_loop_agent(_task(workdir="/testbed")))

    assert run.submitted is None
    assert run.submitted is not False
    assert run.turns == 5


def test_host_loop_maps_a_negative_turn_count_to_error(monkeypatch):
    from harness.agents import host_loop

    async def fake(_sb, **_kwargs):
        return -1

    monkeypatch.setattr(host_loop, "run_host_loop", fake)
    run = asyncio.run(host_loop.host_loop_agent(_task()))

    assert run.turns == 0 and run.finish_reason == "error"


def test_host_loop_passes_the_adapter_url_not_the_object(monkeypatch):
    """In-sandbox agents dial back over HTTP; they cannot take the adapter object."""
    from harness.agents import host_loop

    seen = {}

    async def fake(_sb, **kwargs):
        seen.update(kwargs)
        return 1

    monkeypatch.setattr(host_loop, "run_host_loop", fake)
    adapter = MagicMock(url="http://127.0.0.1:9999/")
    asyncio.run(host_loop.host_loop_agent(_task(adapter=adapter)))

    assert seen["adapter_url"] == "http://127.0.0.1:9999/"
    assert seen["problem_statement"] == "do the thing"


def _terminus_env(sandbox):
    from harness.agents.terminus import _SandboxEnvironment

    return _SandboxEnvironment(sandbox, agent_dir=__import__("pathlib").Path("/tmp"))


def test_terminus_env_reports_the_failing_command(caplog):
    """harbor turns a tmux failure into "Error: <stderr>", which is empty when the
    provider returns non-zero with no stderr -- so the shim has to log the command."""
    import logging

    from harness.agents import terminus

    sandbox = MagicMock()

    async def failing_exec(cmd, **_kwargs):
        return 1, "", ""

    sandbox.exec = failing_exec
    env = _terminus_env(sandbox)
    with caplog.at_level(logging.WARNING, logger=terminus.logger.name):
        result = asyncio.run(env.exec("tmux new-session -d -s x"))

    assert result.return_code == 1
    assert "tmux new-session" in caplog.text
    assert "exit=1" in caplog.text


def test_terminus_env_prefixes_cwd_and_defaults_user():
    seen = {}

    async def rec(cmd, **kwargs):
        seen["cmd"] = cmd
        seen.update(kwargs)
        return 0, "out", ""

    sandbox = MagicMock()
    sandbox.exec = rec
    env = _terminus_env(sandbox)
    asyncio.run(env.exec("ls", cwd="/app/sub dir"))

    # Our Sandbox.exec has no cwd parameter, so it has to be folded into the command.
    assert seen["cmd"] == "cd '/app/sub dir' && ls"
    assert seen["user"] == "root"
