# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Claude Code on a terminal task, as Harbor runs it (``claude_code_terminal``).

Not to be confused with ``claude_code`` (``claude_code.run_claude_code``), the
SWE runner swe_r2e uses: an unprivileged ``agent`` user, a fixed "resolve
PROBLEM_STATEMENT.md, do not touch tests" prompt and a diff for grading. A
terminal task (TB2.1, TB4, a SWE-bench row graded by its own tests) is graded
in place and often needs root, so this runner follows Harbor's ``claude-code``
agent instead:

  - the task instruction itself is the prompt, fed on stdin to
    ``claude --verbose --output-format=stream-json --print``
    with ``--permission-mode=bypassPermissions``;
  - it runs as the sandbox's user (root unless the row names one), with
    ``IS_SANDBOX=1`` so bypass-permissions is allowed as root, and every model
    alias pointed at the adapter's model;
  - nothing is written into the working directory: the instruction, config and
    stream-json log live under ``RUN_DIR``.

What differs from Harbor: the binary comes from the CDN ``claude_code`` uses
(``claude_code.cdn_install_script``; the musl build on Alpine), the client
settings are ``claude_code.relay_client_env``, the endpoint is the policy
adapter (through the Daytona file relay when needed), and at the time budget
the agent's process group is killed before the rollouter grades.

``TT_CLAUDE_CODE_VERSION`` picks the CDN release (default ``stable``); the
installed version is logged with every rollout.
"""

from __future__ import annotations

import json
import os

from harness.agents.claude_code import (
    ADAPTER_MODEL_NAME,
    cdn_install_script,
    relay_client_env,
)
from harness.agents.installed import (
    BUDGET_EXCEEDED,
    InstalledAgent,
    Outcome,
    register_installed_agent,
    run_installed_agent,
)
from harness.agents.spec import AgentRun, AgentTask

NAME = "claude_code_terminal"
RUN_DIR = "/var/tmp/tt-agent-claude-code"
LOG_PATH = f"{RUN_DIR}/claude-code.txt"
CLAUDE_BIN = "/usr/local/bin/claude"
CLAUDE_VERSION = os.environ.get("TT_CLAUDE_CODE_VERSION", "stable")

# Bytes of the end of the log read for the final ``result`` line.
_RESULT_TAIL_BYTES = 65536

# How a Claude Code run ended (its final stream-json ``result`` line) -> the
# rollouter's finish reasons.
_RESULT_FINISH = {
    "success": "submit",
    "error_max_turns": "hit_max_turns",
}


def install_command(version: str = CLAUDE_VERSION) -> str:
    """The CDN binary for this machine's architecture and libc, unless the
    image already has one."""
    return (
        f"if [ -x {CLAUDE_BIN} ]; then {CLAUDE_BIN} --version; exit 0; fi\n"
        "case $(uname -m) in aarch64|arm64) arch=arm64 ;; *) arch=x64 ;; esac\n"
        "libc=''; if ls /lib/ld-musl-* >/dev/null 2>&1; then libc=-musl; fi\n"
        + cdn_install_script(version, platform="linux-$arch$libc")
    )


def agent_env(base_url: str, session_id: str) -> dict[str, str]:
    """The environment Claude Code runs under (Harbor's, pointed at the adapter)."""
    return {
        "ANTHROPIC_BASE_URL": base_url,
        "ANTHROPIC_AUTH_TOKEN": session_id,
        "ANTHROPIC_MODEL": ADAPTER_MODEL_NAME,
        "ANTHROPIC_DEFAULT_SONNET_MODEL": ADAPTER_MODEL_NAME,
        "ANTHROPIC_DEFAULT_OPUS_MODEL": ADAPTER_MODEL_NAME,
        "ANTHROPIC_DEFAULT_HAIKU_MODEL": ADAPTER_MODEL_NAME,
        "CLAUDE_CODE_SUBAGENT_MODEL": ADAPTER_MODEL_NAME,
        "FORCE_AUTO_BACKGROUND_TASKS": "1",
        "ENABLE_BACKGROUND_TASKS": "1",
        "IS_SANDBOX": "1",
        "CLAUDE_CONFIG_DIR": f"{RUN_DIR}/config",
        **relay_client_env(),
        # Its Bash tool runs $SHELL; an agent user's login shell may be nologin.
        "SHELL": "/bin/bash",
    }


def run_command(max_turns: int | None) -> str:
    turns = f"--max-turns={max_turns} " if max_turns and max_turns > 0 else ""
    return (
        f"{CLAUDE_BIN} --verbose --output-format=stream-json "
        f"--permission-mode=bypassPermissions {turns}"
        f"{os.environ.get('SWE_CLAUDE_EXTRA_ARGS', '').strip()} "
        f"--print < {RUN_DIR}/instruction.md > {LOG_PATH} 2>&1"
    )


def config_files() -> dict[str, str]:
    """Skip onboarding and the bypass-permissions prompt."""
    return {
        f"{RUN_DIR}/config/.claude.json": json.dumps(
            {"hasCompletedOnboarding": True, "bypassPermissionsModeAccepted": True}
        )
    }


def parse_result(log_tail: str) -> dict | None:
    """The last stream-json ``{"type": "result"}`` object in ``log_tail``."""
    for line in reversed(log_tail.splitlines()):
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if isinstance(event, dict) and event.get("type") == "result":
            return event
    return None


def finish_of(exit_code: int, result: dict | None) -> str:
    if exit_code == BUDGET_EXCEEDED:
        return "hit_time_budget"
    if result is not None and result.get("subtype") in _RESULT_FINISH:
        return _RESULT_FINISH[result["subtype"]]
    return "error"


# The number of assistant messages in the whole log, then the log's tail.
# stream-json writes one compact JSON object per line.
_OUTCOME_PROBE = (
    f"grep -c '\"type\":\"assistant\"' {LOG_PATH} 2>/dev/null; echo ---; "
    f"tail -c {_RESULT_TAIL_BYTES} {LOG_PATH} 2>/dev/null"
)


def outcome_of(exit_code: int, probe_out: str) -> Outcome:
    """Model calls: the final ``result`` line's ``num_turns``, else (a run that
    died without one, at any point) the assistant messages in the whole log."""
    count, _, tail = (probe_out or "").partition("---\n")
    result = parse_result(tail)
    if result is not None and result.get("num_turns") is not None:
        calls = int(result["num_turns"])
    else:
        calls = int(count.strip()) if count.strip().isdigit() else 0
    return Outcome(llm_calls=calls, finish_reason=finish_of(exit_code, result))


async def read_outcome(sb, exit_code: int) -> Outcome:
    _, out, _ = await sb.exec(_OUTCOME_PROBE, timeout=30, check=False)
    return outcome_of(exit_code, out or "")


AGENT = InstalledAgent(
    name=NAME,
    run_dir=RUN_DIR,
    log_path=LOG_PATH,
    packages=("curl", "ca-certificates"),
    install_command=install_command,
    install_timeout_sec=300,
    env=agent_env,
    command=run_command,
    read_outcome=read_outcome,
    files=config_files,
)


async def claude_code_terminal_agent(task: AgentTask) -> AgentRun:
    """Install Claude Code in the task's sandbox and run it on the instruction."""
    return await run_installed_agent(task, AGENT)


register_installed_agent(AGENT, claude_code_terminal_agent)
