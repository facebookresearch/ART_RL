# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""OpenHands on a terminal task, as Harbor runs it (``openhands``).

Follows Harbor's ``openhands`` installed agent:

  - install: uv, a uv-managed Python (``TT_OPENHANDS_PYTHON``, 3.13), a venv at
    ``/opt/openhands-venv`` and ``openhands-ai`` (``TT_OPENHANDS_VERSION``,
    default 0.62.0; empty installs the latest; the installed version is logged).
    0.62.0 is the last release with the headless ``openhands.core.main`` this
    runs: 1.x ships only the app server, so an unpinned install (as Harbor's
    own agent does) breaks every rollout;
  - run: ``python -m openhands.core.main --task=<instruction>`` headless, with
    the local runtime in the task's own sandbox (``RUNTIME=local``,
    ``RUN_AS_OPENHANDS=false``, ``SU_TO_USER=false``), browsing and prompt
    extensions off, auto-lint on, the trajectory and completion logs saved.

The model is the policy adapter: ``LLM_MODEL=anthropic/<adapter model>`` makes
OpenHands' litellm speak Anthropic Messages to ``LLM_BASE_URL`` (through the
Daytona file relay when needed) with the rollout's session id as the key, which
the adapter reads from ``x-api-key``. ``AgentTask.max_turns`` becomes
``--max-iterations``; at the time budget the process group is killed before
the rollouter grades.

Its own runtime needs 2-3 GB of memory; the tmax rollouter raises a row's
sandbox to its floor for it (``harnesses.py``).
"""

from __future__ import annotations

import os
import shlex

from harness.agents.claude_code import ADAPTER_MODEL_NAME
from harness.agents.installed import (
    BUDGET_EXCEEDED,
    InstalledAgent,
    Outcome,
    register_installed_agent,
    run_installed_agent,
)
from harness.agents.spec import AgentRun, AgentTask

NAME = "openhands"
RUN_DIR = "/var/tmp/tt-agent-openhands"
LOG_PATH = f"{RUN_DIR}/openhands.txt"
TRAJECTORY_PATH = f"{RUN_DIR}/openhands.trajectory.json"
COMPLETIONS_DIR = f"{RUN_DIR}/completions"
VENV = "/opt/openhands-venv"
UV_DIR = "/opt/tt-uv"
OPENHANDS_VERSION = os.environ.get("TT_OPENHANDS_VERSION", "0.62.0")
OPENHANDS_PYTHON = os.environ.get("TT_OPENHANDS_PYTHON", "3.13")
INSTALL_TIMEOUT_SEC = int(os.environ.get("TT_OPENHANDS_INSTALL_TIMEOUT_SEC", "1500"))
# The Daytona file relay answers in one shot after the whole generation.
LLM_TIMEOUT_SEC = os.environ.get("TT_OPENHANDS_LLM_TIMEOUT", "900")
# OpenHands uses native tool calls only for model names it recognises; the
# adapter's name is not one, so without this it falls back to describing the
# tools in the prompt and parsing calls out of the reply text (Harbor's
# ``disable_tool_calls``). The adapter serves native tool calls, as it does for
# Claude Code. "false" restores the prompt-based form.
NATIVE_TOOL_CALLING = os.environ.get("TT_OPENHANDS_NATIVE_TOOL_CALLING", "true")
# openhands-ai pins few of its dependencies, so a fresh resolution follows PyPI.
# Resolved after 2026-11-14 it pairs fastmcp 2.14.1 (``mcp>=1.24``, no upper
# bound) with mcp 2.2.0, which no longer depends on pydantic-settings, which
# fastmcp still imports: ``openhands.core.main`` then dies on import with
# "No module named 'pydantic_settings'" and every rollout fails before its first
# model call. Resolving as PyPI stood at this date (uv ``--exclude-newer``) gives
# fastmcp 2.14.7 + mcp 1.30.0 + pydantic-settings, the set the 2026-11-15 smoke
# ran on, and keeps later uploads out. Empty resolves against today's PyPI.
EXCLUDE_NEWER = os.environ.get("TT_OPENHANDS_EXCLUDE_NEWER", "2026-11-14T00:00:00Z")

# Before its action server listens, OpenHands' local runtime (0.62.0,
# runtime_init.init_user_and_working_directory) runs ``chown -R <user>:<group>
# <workdir>`` -- for root too -- and the runtime gives the server a fixed 120 s
# to answer /alive. On an overlay root, chown copies every lower-layer file up
# even when its owner does not change: TB4.1 takens-embedding-lean's /task (117k
# files, 6.9 GB of Mathlib build) grew the writable layer by 8.5 GB, the server
# was still busy at 120 s, and OpenHands died with "Connection refused" before
# its first model call (3 runs of 3). The runtime puts its venv's bin first on
# the server's PATH, so this ``chown`` there changes only the entries that
# differ for that exact call; every other use goes to the real chown.
CHOWN_SHIM = r"""#!/bin/sh
# tt openhands: chown -R U:G DIR changes only the entries whose owner or group differ.
real=/usr/bin/chown; [ -x "$real" ] || real=/bin/chown
if [ "$#" -eq 3 ] && [ "$1" = "-R" ] && [ -d "$3" ]; then
  case "$2" in
    ?*:?*) exec find "$3" \( ! -user "${2%%:*}" -o ! -group "${2#*:}" \) \
             -exec "$real" -h "$2" {} + ;;
  esac
fi
exec "$real" "$@"
"""


def install_command(
    version: str = OPENHANDS_VERSION,
    python: str = OPENHANDS_PYTHON,
    exclude_newer: str = EXCLUDE_NEWER,
) -> str:
    package = f"openhands-ai=={version}" if version else "openhands-ai"
    pin = f" --exclude-newer {shlex.quote(exclude_newer)}" if exclude_newer else ""
    return (
        "set -e\n"
        f"export UV_INSTALL_DIR={UV_DIR}/bin UV_PYTHON_INSTALL_DIR={UV_DIR}/python "
        f"UV_CACHE_DIR={UV_DIR}/cache UV_NO_MODIFY_PATH=1\n"
        # Reuse an install only if what the run starts imports: a venv whose
        # resolution is broken still passes a bare ``import openhands``.
        f"if [ ! -x {VENV}/bin/python ] || ! {VENV}/bin/python -c "
        "'import openhands.core.main' >/dev/null 2>&1; then\n"
        f"  [ -x {UV_DIR}/bin/uv ] || curl -LsSf https://astral.sh/uv/install.sh | sh\n"
        f"  {UV_DIR}/bin/uv python install {shlex.quote(python)}\n"
        f"  {UV_DIR}/bin/uv venv --clear {VENV} --python {shlex.quote(python)}\n"
        f"  SKIP_VSCODE_BUILD=true VIRTUAL_ENV={VENV} "
        f"{UV_DIR}/bin/uv pip install -q{pin} {shlex.quote(package)}\n"
        "fi\n"
        f"printf '%s' {shlex.quote(CHOWN_SHIM)} > {VENV}/bin/chown\n"
        f"chmod 755 {VENV}/bin/chown\n"
        f"{VENV}/bin/python -c \"import importlib.metadata as m; "
        "print('openhands-ai', m.version('openhands-ai'))\"\n"
    )


def agent_env(base_url: str, session_id: str) -> dict[str, str]:
    """Harbor's OpenHands environment, with the adapter as the model."""
    return {
        "LLM_MODEL": f"anthropic/{ADAPTER_MODEL_NAME}",
        "LLM_BASE_URL": base_url,
        "LLM_API_KEY": session_id,
        "LLM_TIMEOUT": LLM_TIMEOUT_SEC,
        "LLM_NATIVE_TOOL_CALLING": NATIVE_TOOL_CALLING,
        "AGENT_ENABLE_PROMPT_EXTENSIONS": "false",
        "AGENT_ENABLE_BROWSING": "false",
        "ENABLE_BROWSER": "false",
        "SANDBOX_ENABLE_AUTO_LINT": "true",
        "SKIP_DEPENDENCY_CHECK": "1",
        "RUN_AS_OPENHANDS": "false",
        "RUNTIME": "local",
        "SU_TO_USER": "false",
        "SAVE_TRAJECTORY_PATH": TRAJECTORY_PATH,
        "FILE_STORE": "local",
        "FILE_STORE_PATH": RUN_DIR,
        "LLM_LOG_COMPLETIONS": "true",
        "LLM_LOG_COMPLETIONS_FOLDER": COMPLETIONS_DIR,
        # tmux (OpenHands' bash session) starts $SHELL, else the user's login
        # shell -- /usr/sbin/nologin for a row whose agent user is ``nobody``,
        # where the session dies at once and the runtime server with it.
        "SHELL": "/bin/bash",
    }


def run_command(max_turns: int | None) -> str:
    iterations = (
        f" --max-iterations={max_turns}" if max_turns and max_turns > 0 else ""
    )
    # The local runtime writes ~/.bashrc and its Jupyter kernel's runtime files
    # under $HOME; an agent user such as ``nobody`` has an unwritable one
    # (/nonexistent), so it gets a home under RUN_DIR, outside the graded dir.
    return (
        f'[ -w "${{HOME:-/nonexistent}}" ] || {{ export HOME={RUN_DIR}/home; '
        'mkdir -p "$HOME"; }; '
        "SANDBOX_VOLUMES=${PWD}:/workspace:rw USER=$(id -un) "
        f"{VENV}/bin/python -m openhands.core.main "
        f'--task="$(cat {RUN_DIR}/instruction.md)"{iterations} '
        f"< /dev/null > {LOG_PATH} 2>&1"
    )


# How the run ended, read after it exits; heuristics tied to openhands-ai 0.62.0,
# so re-check them on a version change:
#   - the saved trajectory holds a ``"action": "finish"`` event when the agent
#     declared itself done -> submit;
#   - else the log names the iteration cap ("maximum iteration", ...) when the
#     agent ran out of iterations -> hit_max_turns;
#   - one completion file per model call in COMPLETIONS_DIR
#     (LLM_LOG_COMPLETIONS) -> llm_calls.
_OUTCOME_PROBE = (
    f"if grep -q '\"action\": *\"finish\"' {TRAJECTORY_PATH} 2>/dev/null; "
    "then echo submit; "
    f"elif grep -qiE 'maximum iteration|max_iterations|MaxIterations' {LOG_PATH} "
    "2>/dev/null; then echo hit_max_turns; else echo other; fi; "
    f"ls {COMPLETIONS_DIR} 2>/dev/null | wc -l"
)


def finish_of(exit_code: int, probe: str) -> str:
    if exit_code == BUDGET_EXCEEDED:
        return "hit_time_budget"
    if probe in ("submit", "hit_max_turns"):
        return probe
    return "error" if exit_code != 0 else "stopped_early"


def outcome_of(exit_code: int, probe_out: str) -> Outcome:
    words = (probe_out or "").split()
    probe = words[0] if words else "other"
    llm_calls = int(words[1]) if len(words) > 1 and words[1].isdigit() else 0
    return Outcome(llm_calls=llm_calls, finish_reason=finish_of(exit_code, probe))


async def read_outcome(sb, exit_code: int) -> Outcome:
    _, out, _ = await sb.exec(_OUTCOME_PROBE, timeout=30, check=False)
    return outcome_of(exit_code, out or "")


AGENT = InstalledAgent(
    name=NAME,
    run_dir=RUN_DIR,
    log_path=LOG_PATH,
    packages=("curl", "ca-certificates", "git", "tmux", "procps"),
    install_command=install_command,
    install_timeout_sec=INSTALL_TIMEOUT_SEC,
    env=agent_env,
    command=run_command,
    read_outcome=read_outcome,
    dirs=(COMPLETIONS_DIR,),
)


async def openhands_agent(task: AgentTask) -> AgentRun:
    """Install OpenHands in the task's sandbox and run it on the instruction."""
    return await run_installed_agent(task, AGENT)


register_installed_agent(AGENT, openhands_agent)
