# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Eval set x harness selection for tmax: the harness specs, a row's
``metadata.agent`` > SWE_EVAL_AGENT > TMAX_AGENT, per-harness validation
metrics, the adapter served for in-sandbox harnesses, and installs under a row's
own agent user. Nothing here boots a sandbox or calls a model."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from backbone.torchtitan.tmax.data import _parse_sample_row
from tmax.harbor_env import AgentUserSandbox
from tmax.harnesses import (
    HARNESSES,
    resolve_harness,
)
from backbone.torchtitan.tmax.rollouter import (
    _FINISH_REASONS,
    _harness_metrics,
    TMaxRollouter,
)
from harness.agents import (
    claude_code_terminal,
    installed,
    openhands,
)
from harness.agents.spec import AgentTask, get_agent


def _row(rid="task-a", **md):
    return {
        "label": rid,
        "metadata": {
            "instance_id": rid,
            "image": "docker.io/x/y:1",
            "tmax": {"test_sh": "exit 0"},
            "problem_statement": "Write hi to /app/out.txt.",
            **md,
        },
    }


# ---- harness specs -----------------------------------------------------------


def test_every_harness_resolves_to_its_registered_agent():
    for name in HARNESSES:
        spec = resolve_harness(name)
        assert spec.name == name
        assert get_agent(name)
    assert {"terminus", "miniswe", "claude_code_terminal", "openhands"} <= set(HARNESSES)


@pytest.mark.parametrize("name", ["no-such-harness", "claude_code", "host_loop"])
def test_only_listed_harnesses_run_a_tmax_rollout(name):
    # swe_r2e's claude_code (a patch runner) and host_loop are registered agents
    # but not tmax harnesses.
    with pytest.raises(ValueError, match="unknown tmax harness"):
        resolve_harness(name)


def test_what_the_rollouter_does_per_harness():
    tmux = {name for name, spec in HARNESSES.items() if spec.drives_tmux}
    http = {name for name, spec in HARNESSES.items() if spec.serves_http}
    strict = {name for name, spec in HARNESSES.items() if spec.strict_rules}
    assert tmux == {"terminus"}
    assert http == {"claude_code_terminal", "openhands"}
    assert strict == {"terminus"}


def test_openhands_alone_boots_with_a_memory_floor():
    floor = HARNESSES["openhands"]
    assert floor.boot_mem_gb(2) == 4
    assert floor.boot_mem_gb(None) == 4
    assert floor.boot_mem_gb(8) == 8
    for name, spec in HARNESSES.items():
        if name != "openhands":
            assert (spec.boot_mem_gb(2), spec.boot_mem_gb(None)) == (2, None)


# ---- rows and precedence -----------------------------------------------------


def test_row_agent_and_eval_set_parse():
    sample = _parse_sample_row(_row(agent="miniswe", eval_set="tb4"))
    assert (sample.agent, sample.eval_set) == ("miniswe", "tb4")
    plain = _parse_sample_row(_row())
    assert (plain.agent, plain.eval_set) == ("", "")


@pytest.mark.parametrize("bad", ["a/b", "x y", 3])
def test_row_agent_rejects_names_unfit_for_a_metric_key(bad):
    with pytest.raises(ValueError, match="invalid agent"):
        _parse_sample_row(_row(agent=bad))


def _rollouter(train="terminus", eval_="terminus") -> TMaxRollouter:
    """The rollouter state harness selection reads, without ``__init__``."""
    r = object.__new__(TMaxRollouter)
    r._agent_name = train
    r._eval_agent_name = eval_
    return r


def test_harness_precedence_row_then_eval_then_training():
    plain = _parse_sample_row(_row())
    tagged = _parse_sample_row(_row(agent="claude_code_terminal"))
    r = _rollouter("terminus", "miniswe")
    assert r._harness_for(plain, 3).name == "terminus"
    assert r._harness_for(plain, -1).name == "miniswe"
    assert r._harness_for(tagged, -1).name == "claude_code_terminal"
    assert r._harness_for(tagged, 3).name == "claude_code_terminal"


def test_a_row_naming_an_unknown_harness_fails_before_boot():
    TMaxRollouter._validate_row_agent(_parse_sample_row(_row(agent="openhands")))
    TMaxRollouter._validate_row_agent(_parse_sample_row(_row()))
    with pytest.raises(ValueError, match="unknown tmax harness"):
        TMaxRollouter._validate_row_agent(_parse_sample_row(_row(agent="nope")))


def test_eval_agent_and_bind_host_config_from_env(monkeypatch):
    from backbone.torchtitan.tmax.config_registry import (
        rl_grpo_qwen3_5_9b_tmax,
    )

    monkeypatch.setenv("TMAX_AGENT", "terminus")
    monkeypatch.setenv("SWE_VAL_SAMPLES", "0")
    monkeypatch.setenv("SWE_EVAL_AGENT", "openhands")
    monkeypatch.setenv("TMAX_ADAPTER_BIND_HOST", "0.0.0.0")
    cfg = rl_grpo_qwen3_5_9b_tmax().rollouter
    assert (cfg.eval_agent, cfg.adapter_bind_host) == ("openhands", "0.0.0.0")
    monkeypatch.delenv("SWE_EVAL_AGENT")
    monkeypatch.delenv("TMAX_ADAPTER_BIND_HOST")
    cfg = rl_grpo_qwen3_5_9b_tmax().rollouter
    assert (cfg.eval_agent, cfg.adapter_bind_host) == ("", "127.0.0.1")


# ---- per-harness validation metrics -------------------------------------------


def _rollout(reward, infra=False):
    return SimpleNamespace(reward=reward, diagnostics={"infra_failed": infra})


def test_harness_metrics_validation_only_and_keyed_by_set():
    sample = _parse_sample_row(_row(eval_set="tb4"))
    rollouts = [_rollout(1.0), _rollout(0.0), _rollout(1.0, infra=True), _rollout(None)]
    metrics = {x.key: x for x in _harness_metrics(-5, sample, "openhands", rollouts)}
    assert set(metrics) == {
        "rollout/harness/tb4/openhands/reward",
        "rollout/harness/tb4/openhands/pass_at_k",
    }
    # The infra-failed solve and the unscored trial count as 0, as in
    # validation_reward.
    assert metrics["rollout/harness/tb4/openhands/reward"].value.value == 0.25
    assert metrics["rollout/harness/tb4/openhands/pass_at_k"].value.value == 1.0
    assert _harness_metrics(4, sample, "openhands", rollouts) == []
    unnamed = _parse_sample_row(_row())
    keys = [x.key for x in _harness_metrics(-1, unnamed, "miniswe", [_rollout(0.0)])]
    assert keys == ["rollout/harness/miniswe/reward", "rollout/harness/miniswe/pass_at_k"]


# ---- the adapter, served for in-sandbox harnesses -----------------------------


def test_in_sandbox_harnesses_get_a_served_adapter_once():
    started = []

    class _Adapter:
        host, port = "127.0.0.1", 18001

        async def start(self):
            started.append((self.host, self.port))

    async def run():
        r = object.__new__(TMaxRollouter)
        r._adapter_lock = asyncio.Lock()
        r._adapter_bind_host = "127.0.0.1"
        r._adapter_served = False
        adapter = _Adapter()
        await asyncio.gather(*(r._serve_adapter(adapter) for _ in range(3)))
        return r, adapter

    r, adapter = asyncio.run(run())
    assert started == [("127.0.0.1", adapter.port)] and adapter.port != 0
    assert r._adapter_served


# ---- installs under a row's own agent user ------------------------------------


class _UserSandbox:
    """A fake sandbox that records which user each exec/write ran as."""

    def __init__(self, replies):
        self.replies = replies
        self.as_user: list[tuple[str, str]] = []

    async def exec(self, cmd, *, user="root", env=None, timeout=120, check=False):
        self.as_user.append((user, cmd))
        for fragment, (rc, out) in self.replies.items():
            if fragment in cmd:
                return rc, out, ""
        return 0, "", ""

    async def write_file(self, path, content, *, user="root"):
        self.as_user.append((user, f"write {path}"))


@pytest.fixture
def _fast_poll(monkeypatch):
    monkeypatch.setattr(installed, "_POLL_SEC", 0.0)


@pytest.mark.parametrize(
    "agent",
    [claude_code_terminal.claude_code_terminal_agent, openhands.openhands_agent],
)
def test_installed_harness_installs_as_root_and_runs_as_the_rows_user(
    agent, _fast_poll
):
    inner = _UserSandbox(
        {
            "--version": (0, "x\n"),
            "import openhands": (0, "openhands-ai 0.62.0\n"),
            "/done": (0, "0\n"),
        }
    )
    sb = AgentUserSandbox(inner, "agent", "/home/agent")
    assert installed.root_view(sb) is inner
    run = asyncio.run(
        agent(
            AgentTask(
                sandbox=sb,
                instruction="x",
                session_id="s",
                adapter=SimpleNamespace(url="http://adapter:9000"),
                time_budget_sec=60,
                workdir="/app",
            )
        )
    )
    assert run.finish_reason in _FINISH_REASONS
    users = {cmd: user for user, cmd in inner.as_user}
    install = next(c for c in users if "curl -fsSL" in c or "uv pip install" in c)
    assert users[install] == "root"
    assert any("chmod -R a+rwX" in c and u == "root" for u, c in inner.as_user)
    launch = next(c for c in users if c.startswith("chmod +x") and "setsid" in c)
    assert users[launch] == "agent"


# ---- rows whose agent sandbox has no network ------------------------------------


def test_installed_harnesses_bake_their_install_when_the_row_blocks_network():
    from harness.agents.installed import install_layer

    for name in ("claude_code_terminal", "openhands"):
        spec = resolve_harness(name)
        baked = spec.boot_dockerfile("FROM x\nRUN tmux -V\n", "x", network_blocked=True)
        assert baked == "FROM x\nRUN tmux -V\n" + install_layer(name)
        # No Dockerfile of its own: the row's image is the base.
        assert spec.boot_dockerfile(None, "img:1", network_blocked=True).startswith(
            "FROM img:1\n"
        )
        # A row with network installs at run time, as before.
        assert spec.boot_dockerfile("FROM x\n", "x", network_blocked=False) == "FROM x\n"
        assert spec.boot_dockerfile(None, "x", network_blocked=False) is None
    for name in ("terminus", "miniswe"):
        spec = resolve_harness(name)
        assert spec.boot_dockerfile(None, "x", network_blocked=True) is None
        assert spec.boot_dockerfile("FROM x\n", "x", network_blocked=True) == "FROM x\n"


def test_blocks_network_reads_the_rows_boot_options():
    from tmax import harbor_env

    md = {"network_block_all": True}
    assert harbor_env.blocks_network(harbor_env.boot_kwargs(md))
    assert not harbor_env.blocks_network(harbor_env.boot_kwargs({}))
    assert not harbor_env.blocks_network({})
