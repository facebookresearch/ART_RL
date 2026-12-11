# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Pluggable coding-agent harness for TorchTitan RL.

An external CLI agent (Claude Code first) runs unmodified inside a cloud sandbox
and is pointed at an on-box wire-format adapter that serves the trained policy and
captures every turn as on-policy training tokens. Three orthogonal axes, each its
own subpackage:

  - ``generation``: the generation contract (``GenerateFn``, ``Completion``,
    ``SamplingConfig``, ``SamplerTopK``) shared across harness and backbones.
  - ``sandbox``: WHERE code runs -- provider-agnostic ``Sandbox`` contract +
    the Daytona backend + the Daytona fs-relay ``bridge``.
  - ``adapters``: HOW the model is served to the agent -- a token-capturing HTTP
    endpoint per wire format (``anthropic`` for Claude Code; add ``openai`` for
    Codex/OpenCode).
  - ``agents``: WHICH CLI agent + how to launch it (``claude_code``).

Adding a new CLI agent = a new ``agents`` runner (+ reuse/extend an ``adapters``
wire module); a new sandbox provider = a new ``sandbox`` backend. R2E (SWE) task
data + grading live in ``backbone/torchtitan/rl/examples/swe_r2e``.

Top-level re-exports are loaded lazily via PEP 562 ``__getattr__`` so importing
lightweight submodules such as ``harness.generation`` does not pull in the
sandbox SDK, agent runners or adapters.
"""

from importlib import import_module
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from harness.adapters import AnthropicAdapter, CapturedTurn
    from harness.agents import (
        apply_pre_commands,
        boot_agent_sandbox,
        git_diff,
        run_claude_code,
        run_host_loop,
    )
    from harness.agents.spec import (
        AgentFn,
        AgentRun,
        AgentTask,
        get_agent,
        register_agent,
        registered_agents,
    )
    from harness.sandbox import (
        DaytonaSandbox,
        make_sandbox,
        Sandbox,
        SandboxIssue,
        SandboxIssueTracker,
        SandboxLogContext,
    )

_LAZY_IMPORTS: dict[str, str] = {
    # Terminal replay uses a supplied policy and needs no training adapter.
    "AnthropicAdapter": "harness.adapters",
    "CapturedTurn": "harness.adapters",
    "apply_pre_commands": "harness.agents",
    "boot_agent_sandbox": "harness.agents",
    "git_diff": "harness.agents",
    "run_claude_code": "harness.agents",
    "run_host_loop": "harness.agents",
    "AgentFn": "harness.agents.spec",
    "AgentRun": "harness.agents.spec",
    "AgentTask": "harness.agents.spec",
    "get_agent": "harness.agents.spec",
    "register_agent": "harness.agents.spec",
    "registered_agents": "harness.agents.spec",
    "DaytonaSandbox": "harness.sandbox",
    "Sandbox": "harness.sandbox",
    "SandboxIssue": "harness.sandbox",
    "SandboxIssueTracker": "harness.sandbox",
    "SandboxLogContext": "harness.sandbox",
    "make_sandbox": "harness.sandbox",
}


def __getattr__(name: str):
    module_name = _LAZY_IMPORTS.get(name)
    if module_name is not None:
        value = getattr(import_module(module_name), name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted({*globals(), *__all__})

__all__ = [
    "AgentFn",
    "AgentRun",
    "AgentTask",
    "AnthropicAdapter",
    "CapturedTurn",
    "DaytonaSandbox",
    "Sandbox",
    "SandboxIssue",
    "SandboxIssueTracker",
    "SandboxLogContext",
    "apply_pre_commands",
    "boot_agent_sandbox",
    "get_agent",
    "git_diff",
    "make_sandbox",
    "register_agent",
    "registered_agents",
    "run_claude_code",
    "run_host_loop",
]
