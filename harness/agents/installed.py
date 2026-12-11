# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Agents that are installed into the task's sandbox and run there as a CLI
(``claude_code_terminal``, ``openhands``), the way Harbor's installed
agents run.

Each such agent is described by an ``InstalledAgent`` and run by
``run_installed_agent``, which does what every one of them needs:

  1. install the system tools it asks for, then the agent itself, as root
     (``root_view``: a row that declares its own agent user hands the harness a
     view in which ``user="root"`` means that user);
  2. write the instruction and the agent's own files under its run directory,
     outside the graded working directory, writable by the user it runs as;
  3. give it the adapter URL (``adapter_endpoint``: a Daytona sandbox cannot
     reach the inbound-firewalled adapter, so it gets the file-relay bridge,
     ``harness/sandbox/bridge.py``, run in the sandbox the agent is in -- for a
     docker-compose row, the main service (``relay_sandbox``); any other backend
     dials the adapter);
  4. run it detached (``run_detached``): poll a done marker with short execs
     and, at the time budget, kill its whole process group so it stops changing
     the sandbox before the rollouter grades it in place;
  5. read how it ended. A non-zero exit before any model call is a harness
     failure (``AgentStartError``), which the rollouter records as infra rather
     than as a policy score of 0.

A sandbox with no network cannot run step 1 at run time, so for such a row the
same install is baked into a derived image instead (``install_layer``): Daytona
builds images with network even for a sandbox that has none. Step 1 then finds
everything in place and fetches nothing.

``claude_code.run_claude_code`` (the SWE runner swe_r2e uses) keeps its own
spawn code; nothing here changes it.
"""

from __future__ import annotations

import asyncio
import base64
import logging
import shlex
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass, field

import aiohttp

from harness.agents.spec import (
    AgentFn,
    AgentRun,
    AgentTask,
    register_agent,
)
from harness.sandbox import DaytonaSandbox
from harness.sandbox.compose import DaytonaComposeSandbox
from harness.sandbox.daytona import (
    _is_sandbox_gone_error,
    _is_transient_rpc_error,
)

logger = logging.getLogger(__name__)

# Exit code ``run_detached`` reports when it killed the agent at the budget.
BUDGET_EXCEEDED = -2

# Poll period for the done marker; every poll is also a keepalive for the
# sandbox's idle timer.
_POLL_SEC = 5.0
# A poll that fails in transit (the provider's status read stalls, the client's
# connection pool is full under a wide rollout fanout, a reset, a 5xx) says
# nothing about the agent, which keeps running in the sandbox. Such failures
# are retried, backing off up to this long between polls...
_POLL_BACKOFF_MAX_SEC = 30.0
# ...until the attempt's own deadline, or until this long has passed without a
# single answered poll: the sandbox is then unreachable, and the attempt is
# infra (``AgentPollError``), not a timeout.
_POLL_GIVE_UP_SEC = 600.0

# Deepest wrapper stack ``sandbox_layers`` walks (as tmax's grading._backend):
# a mock that answers every attribute must not loop forever.
_MAX_LAYERS = 6

# package -> command that proves it is present, per tool a harness can ask for.
_PROBES = {
    "curl": "command -v curl",
    "git": "command -v git",
    "tmux": "command -v tmux",
    "procps": "command -v ps",
    "ca-certificates": "test -d /etc/ssl/certs",
    "python3": "command -v python3",
    "tar": "command -v tar",
}


@dataclass(frozen=True)
class Outcome:
    """How an installed agent's run ended, read after it exits."""

    llm_calls: int
    """Model calls it made (0 = it never reached the policy)."""

    finish_reason: str
    """One of the rollouter's finish reasons."""


@dataclass(frozen=True)
class InstalledAgent:
    """One CLI agent run by ``run_installed_agent``."""

    name: str
    run_dir: str
    """Instruction, config, logs: outside the graded working directory."""

    log_path: str
    """The agent's own output; its tail is logged when it fails."""

    packages: tuple[str, ...]
    """System tools the agent needs before its own install."""

    install_command: Callable[[], str]
    """Installs the agent as root; the last line it prints is its version."""

    install_timeout_sec: int
    env: Callable[[str, str], dict[str, str]]
    """(adapter base URL, session id) -> the agent's environment."""

    command: Callable[[int | None], str]
    """max_turns -> the shell command that runs it, from ``run_dir``'s files."""

    read_outcome: Callable[[object, int], Awaitable[Outcome]]
    """(sandbox, exit code) -> how it ended."""

    files: Callable[[], dict[str, str]] = field(default=lambda: {})
    """Extra files to write (path -> content) before it runs."""

    dirs: tuple[str, ...] = ()
    """Extra directories it writes into, created before it runs."""


def sandbox_layers(sb) -> list:
    """``sb`` and every sandbox it wraps (``_inner`` / ``inner``), outermost first.

    The tmax rollouter hands harnesses a ``_RootSandbox`` around the real one
    (and an API evaluation may add a recording wrapper), so a type check on the
    outer object alone misses a Daytona sandbox."""
    layers = []
    for _ in range(_MAX_LAYERS):
        if sb is None or any(sb is s for s in layers):
            break
        layers.append(sb)
        sb = getattr(sb, "_inner", None) or getattr(sb, "inner", None)
    return layers


def root_view(sb):
    """The sandbox to install with as root: ``sb`` itself on most rows.

    This relies on tmax's ``harbor_env.AgentUserSandbox``: for a row that
    declares its own agent user, ``user="root"`` there means that user, and the
    sandbox beneath it is exposed as its ``root_view`` property. Harbor installs
    an agent as root and runs it as the user; so does ``run_installed_agent``."""
    for layer in sandbox_layers(sb):
        # Looked up on the type, so a wrapper's __getattr__ delegation is no match.
        if isinstance(getattr(type(layer), "root_view", None), property):
            return layer.root_view
    return sb


def relay_sandbox(sb) -> DaytonaSandbox | DaytonaComposeSandbox | None:
    """The sandbox the Daytona file relay runs in for an agent inside ``sb``, or
    None for other backends. For a docker-compose row that is the compose
    sandbox itself, whose ``exec`` and files reach the main service the agent
    runs in (its own Daytona sandbox is the DinD host); otherwise the Daytona
    sandbox under ``sb``'s wrappers."""
    for layer in sandbox_layers(sb):
        if isinstance(layer, (DaytonaComposeSandbox, DaytonaSandbox)):
            return layer
    return None


def relay_packages(sb) -> list[str]:
    """What the Daytona file relay needs in the sandbox: its in-sandbox proxy is
    a python3 script, which a task image need not have. Nothing elsewhere."""
    return ["python3"] if relay_sandbox(sb) is not None else []


@asynccontextmanager
async def adapter_endpoint(sb, adapter_url: str) -> AsyncIterator[str]:
    """The base URL an agent inside ``sb`` should dial to reach ``adapter_url``."""
    relay = relay_sandbox(sb)
    if relay is None:
        yield adapter_url
        return
    from harness.sandbox import start_bridge

    bridge = await start_bridge(relay, adapter_url)
    try:
        yield bridge.local_url
    finally:
        await bridge.stop()


def install_packages_command(packages: list[str]) -> str:
    """One shell command installing ``packages`` with the image's package manager."""
    return _install_with_package_manager(" ".join(shlex.quote(p) for p in packages))


def _install_with_package_manager(names: str) -> str:
    """``install_packages_command`` for ``names``, already shell words."""
    return (
        "export DEBIAN_FRONTEND=noninteractive; "
        "if command -v apt-get >/dev/null 2>&1; then "
        f"apt-get update -qq && apt-get install -y -qq {names}; "
        f"elif command -v apk >/dev/null 2>&1; then apk add --no-cache {names}; "
        f"elif command -v dnf >/dev/null 2>&1; then dnf install -y {names}; "
        f"elif command -v yum >/dev/null 2>&1; then yum install -y {names}; "
        "else echo 'no supported package manager' >&2; exit 1; fi"
    )


async def ensure_commands(sb, packages: list[str], *, timeout: int = 600) -> list[str]:
    """Install the ``packages`` whose probe fails; returns the ones installed.

    A failed install raises: the agent cannot start without them, and that is a
    harness failure, not the policy's."""
    missing = []
    for package in packages:
        probe = _PROBES.get(package, f"command -v {shlex.quote(package)}")
        rc, _, _ = await sb.exec(f"{probe} >/dev/null 2>&1", timeout=30, check=False)
        if rc != 0:
            missing.append(package)
    if missing:
        rc, out, err = await sb.exec(
            install_packages_command(missing), timeout=timeout, check=False
        )
        if rc != 0:
            raise RuntimeError(
                f"could not install {missing}: rc={rc} {(err or out or '')[-400:]}"
            )
    return missing


def launcher_script(
    *, run_dir: str, workdir: str, command: str, env: dict[str, str]
) -> str:
    """The detached launcher: records its pid (= its process group, since it is
    started under ``setsid``), runs ``command`` in ``workdir`` with ``env``
    exported, and writes the exit code to ``{run_dir}/done``."""
    exports = "".join(f"export {k}={shlex.quote(v)}\n" for k, v in env.items())
    return (
        "#!/bin/bash\n"
        f"echo $$ > {run_dir}/pid\n"
        f"cd {shlex.quote(workdir)} || cd /\n"
        f"{exports}"
        f"{command}\n"
        f"echo $? > {run_dir}/done\n"
    )


async def run_detached(
    sb,
    *,
    run_dir: str,
    workdir: str,
    command: str,
    env: dict[str, str],
    time_budget_sec: int,
) -> int:
    """Run ``command`` detached in ``sb`` and wait for it.

    Returns its exit code, or ``BUDGET_EXCEEDED`` once ``time_budget_sec`` ran
    out (0 = no deadline), in which case the whole process group is killed
    first. A gateway may reset a long foreground exec, hence the marker file.

    A poll that fails in transit is retried with backoff (see
    ``_POLL_BACKOFF_MAX_SEC``); ``AgentPollError`` ends the attempt as infra
    only when the sandbox is gone, the error is not a transient one, or no poll
    was answered for ``_POLL_GIVE_UP_SEC``."""
    launcher = f"{run_dir}/run.sh"
    await sb.exec(f"mkdir -p {run_dir} && rm -f {run_dir}/done {run_dir}/pid", timeout=30)
    await sb.write_file(
        launcher,
        launcher_script(run_dir=run_dir, workdir=workdir, command=command, env=env),
    )
    await sb.exec(
        f"chmod +x {launcher} && "
        f"(setsid {launcher} < /dev/null > {run_dir}/launcher.log 2>&1 &)",
        timeout=30,
        check=True,
    )
    deadline = time.monotonic() + time_budget_sec if time_budget_sec else None
    last_answer = time.monotonic()
    failures = 0
    while deadline is None or time.monotonic() < deadline:
        delay = min(_POLL_SEC * 2 ** min(failures, 6), _POLL_BACKOFF_MAX_SEC)
        if not failures:
            delay = _POLL_SEC
        if deadline is not None:
            delay = max(0.0, min(delay, deadline - time.monotonic()))
        await asyncio.sleep(delay)
        try:
            rc, out, _ = await sb.exec(
                f"cat {run_dir}/done 2>/dev/null", timeout=15, check=False
            )
        except Exception as e:  # noqa: BLE001 -- classified below
            failures = _poll_failed(
                e, run_dir, failures, time.monotonic() - last_answer
            )
            continue
        if failures:
            logger.warning(
                "[installed] %s: status poll answered again after %d failed "
                "polls (%.0fs)",
                run_dir,
                failures,
                time.monotonic() - last_answer,
            )
        last_answer = time.monotonic()
        failures = 0
        text = (out or "").strip()
        if rc == 0 and text:
            try:
                return int(text)
            except ValueError:
                return -1
    await kill_group(sb, run_dir)
    return BUDGET_EXCEEDED


class AgentPollError(RuntimeError):
    """The harness lost track of a running installed agent: its sandbox is gone,
    a status poll failed in a way a retry cannot fix, or no poll was answered
    for ``_POLL_GIVE_UP_SEC``. Infra, recorded under ``failure_reason`` --
    not a timeout and not a policy score."""

    def __init__(self, message: str, failure_reason: str) -> None:
        super().__init__(message)
        self.failure_reason = failure_reason


def _poll_failed(
    error: Exception, run_dir: str, failures: int, silent_sec: float
) -> int:
    """Classify a status poll that raised: returns the new count of consecutive
    failures when the error is transient and the give-up window still has
    time left, and raises ``AgentPollError`` otherwise."""
    detail = f"{type(error).__name__}: {error}"
    chain, cause = [], error
    while cause is not None and len(chain) < _MAX_LAYERS:
        chain.append(cause)
        cause = cause.__cause__
    if any(_is_sandbox_gone_error(e) for e in chain):
        raise AgentPollError(
            f"sandbox gone while the agent ran ({detail})", "agent_poll_sandbox_lost"
        ) from error
    if not (
        _is_transient_rpc_error(error)
        or isinstance(error, aiohttp.ClientConnectionError)
    ):
        raise AgentPollError(
            f"status poll failed ({detail})", "agent_poll_error"
        ) from error
    if silent_sec >= _POLL_GIVE_UP_SEC:
        raise AgentPollError(
            f"no status poll answered for {silent_sec:.0f}s "
            f"({failures + 1} failed; last: {detail})",
            "agent_poll_stalled",
        ) from error
    if failures == 0:
        logger.warning(
            "[installed] %s: status poll failed, retrying until the deadline: %s",
            run_dir,
            detail[:400],
        )
    return failures + 1


async def kill_group(sb, run_dir: str) -> None:
    """TERM then KILL the launcher's process group. Best-effort."""
    try:
        await sb.exec(
            f"p=$(cat {run_dir}/pid 2>/dev/null); "
            '[ -n "$p" ] && { kill -TERM -- -"$p" 2>/dev/null; sleep 3; '
            'kill -KILL -- -"$p" 2>/dev/null; }; true',
            timeout=30,
            check=False,
        )
    except Exception as e:  # noqa: BLE001 -- grading must still run
        logger.warning("[installed] could not kill agent group in %s: %s", run_dir, e)


class AgentStartError(RuntimeError):
    """The installed agent exited with an error before it ever reached the
    policy: a harness failure, which the rollouter records as infra, not a
    policy score of 0."""


async def log_tail(sb, path: str, nbytes: int = 3000) -> str:
    """The log's error lines (the first 40 matching ``Error``/``Exception``),
    then its last ``nbytes`` ("" when unreadable): a crash's cause is often
    far above the traceback that ends the log."""
    try:
        _, out, _ = await sb.exec(
            f"grep -E 'Error|Exception|error:' {path} 2>/dev/null | head -40; "
            f"echo ---; tail -c {int(nbytes)} {path} 2>/dev/null",
            timeout=30,
            check=False,
        )
    except Exception:  # noqa: BLE001 -- diagnostics only
        return ""
    return out or ""


# Installed agents by name, for the image layer of a row with no network.
_INSTALLED: dict[str, InstalledAgent] = {}


def register_installed_agent(agent: InstalledAgent, fn: AgentFn) -> None:
    """Register ``fn`` (which runs ``agent``) as the agent named ``agent.name``."""
    _INSTALLED[agent.name] = agent
    register_agent(agent.name, fn)


def ensure_packages_script(packages: list[str]) -> str:
    """Shell script that installs the ``packages`` whose probe fails, in one
    package-manager call: ``ensure_commands`` for an image build."""
    checks = "".join(
        f"{_PROBES.get(p, f'command -v {shlex.quote(p)}')} >/dev/null 2>&1 "
        f'|| missing="$missing {shlex.quote(p)}"\n'
        for p in packages
    )
    return (
        'missing=""\n'
        + checks
        + 'if [ -n "$missing" ]; then '
        + _install_with_package_manager("$missing")
        + "; fi\n"
    )


def install_layer(name: str) -> str:
    """Dockerfile lines that install the agent named ``name`` at image build
    time: its system tools, python3 for the Daytona file relay, then the agent
    itself, as root. "" when ``name`` is not an installed agent.

    The script travels base64-encoded so a multi-line install survives any
    Dockerfile parser; the image keeps root, as the rows' other layers do."""
    agent = _INSTALLED.get(name)
    if agent is None:
        return ""
    script = (
        ensure_packages_script([*agent.packages, "python3"])
        + "\n"
        + agent.install_command()
    )
    encoded = base64.b64encode(script.encode()).decode()
    path = f"/tmp/tt-install-{agent.name}.sh"
    return (
        f"# {agent.name}, installed at build time: the sandbox runs without network.\n"
        "USER root\n"
        f"RUN echo {encoded} | base64 -d > {path} && bash {path} && rm -f {path}\n"
    )


async def run_installed_agent(task: AgentTask, agent: InstalledAgent) -> AgentRun:
    """Install ``agent`` in the task's sandbox and run it on the instruction."""
    sb = task.sandbox
    root = root_view(sb)
    await ensure_commands(root, [*agent.packages, *relay_packages(sb)])
    rc, out, err = await root.exec(
        agent.install_command(), timeout=agent.install_timeout_sec, check=False
    )
    if rc != 0:
        raise RuntimeError(f"{agent.name} install failed: {(err or out or '')[-400:]}")
    version = ((out or "").strip().splitlines() or ["?"])[-1]

    files = {f"{agent.run_dir}/instruction.md": task.instruction, **agent.files()}
    dirs = sorted({path.rsplit("/", 1)[0] for path in files} | set(agent.dirs))
    await root.exec(f"mkdir -p {' '.join(dirs)}", timeout=30, check=True)
    for path, content in files.items():
        await root.write_file(path, content)
    if root is not sb:
        # Written as root, run as the row's user.
        await root.exec(f"chmod -R a+rwX {agent.run_dir}", timeout=30, check=True)

    async with adapter_endpoint(sb, task.adapter.url) as base_url:
        exit_code = await run_detached(
            sb,
            run_dir=agent.run_dir,
            workdir=task.workdir,
            command=agent.command(task.max_turns),
            env=agent.env(base_url, task.session_id),
            time_budget_sec=task.time_budget_sec,
        )
    outcome = await agent.read_outcome(sb, exit_code)
    logger.info(
        "[%s] %s: %s exit=%d llm_calls=%d finish=%s",
        agent.name,
        task.session_id,
        version,
        exit_code,
        outcome.llm_calls,
        outcome.finish_reason,
    )
    if exit_code not in (0, BUDGET_EXCEEDED):
        tail = await log_tail(sb, agent.log_path)
        logger.warning(
            "[%s] %s: exit=%d, log tail:\n%s", agent.name, task.session_id, exit_code, tail
        )
        if outcome.llm_calls == 0:
            raise AgentStartError(
                f"{agent.name} exited {exit_code} before any model call: {tail[-600:]}"
            )
    # Harbor grades every trial; these CLIs have no submit marker (see
    # AgentRun.submitted on why that is None rather than False). turns counts
    # the agent's model calls.
    return AgentRun(
        turns=outcome.llm_calls,
        submitted=None,
        finish_reason=outcome.finish_reason,
        pane_path=agent.log_path,
    )
