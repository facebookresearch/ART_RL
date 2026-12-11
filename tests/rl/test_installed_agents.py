# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""The installed CLI agents (``claude_code_terminal``, ``openhands``) and the
plumbing they share (``installed.py``), against a fake sandbox. Nothing here
boots a sandbox or calls a model."""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
from types import SimpleNamespace

import aiohttp
import pytest

from harness.agents import (
    claude_code,
    claude_code_terminal,
    installed,
    openhands,
)
from harness.agents.spec import AgentTask, get_agent
from harness.sandbox import DaytonaSandbox


class _Sandbox:
    """Answers by substring: ``replies`` maps a command fragment to
    ``(rc, stdout)`` (the first match wins); anything else succeeds silently."""

    def __init__(self, replies):
        self.replies = replies
        self.cmds: list[str] = []
        self.files: dict[str, str] = {}

    async def exec(self, cmd, *, user="root", env=None, timeout=120, check=False):
        self.cmds.append(cmd)
        for fragment, (rc, out) in self.replies.items():
            if fragment in cmd:
                return rc, out, ""
        return 0, "", ""

    async def write_file(self, path, content, *, user="root"):
        self.files[path] = content

    async def read_file(self, path, *, user="root"):
        return self.files.get(path, "")


@pytest.fixture(autouse=True)
def _fast_poll(monkeypatch):
    monkeypatch.setattr(installed, "_POLL_SEC", 0.0)


def _task(sb, **kw):
    return AgentTask(
        sandbox=sb,
        instruction="Write hi to /app/out.txt.",
        session_id="sess-1",
        adapter=SimpleNamespace(url="http://adapter:9000"),
        time_budget_sec=kw.pop("time_budget_sec", 600),
        workdir="/app",
        **kw,
    )


def _claude_probe(assistant_messages: int, tail: str) -> tuple[int, str]:
    """What ``claude_code_terminal``'s outcome probe prints."""
    return 0, f"{assistant_messages}\n---\n{tail}"


_RESULT = json.dumps({"type": "result", "subtype": "success", "num_turns": 7})


# ---- claude_code_terminal ------------------------------------------------------


def test_registered_under_their_own_names():
    assert get_agent("claude_code_terminal") is (
        claude_code_terminal.claude_code_terminal_agent
    )
    assert get_agent("openhands") is openhands.openhands_agent
    # swe_r2e's runner keeps its own name.
    assert get_agent("claude_code") is claude_code.claude_code_agent


def test_claude_code_runs_the_instruction_and_reads_the_result():
    sb = _Sandbox(
        {
            "--version": (0, "2.1.300 (Claude Code)\n"),
            "/done": (0, "0\n"),
            "grep -c": _claude_probe(7, '{"type":"assistant"}\n' + _RESULT + "\n"),
        }
    )
    run = asyncio.run(
        claude_code_terminal.claude_code_terminal_agent(_task(sb, max_turns=30))
    )
    assert (run.turns, run.finish_reason, run.submitted) == (7, "submit", None)
    assert run.pane_path == claude_code_terminal.LOG_PATH
    run_dir = claude_code_terminal.RUN_DIR
    # The instruction is the prompt, outside the graded working directory.
    assert sb.files[f"{run_dir}/instruction.md"] == "Write hi to /app/out.txt."
    assert f"{run_dir}/config/.claude.json" in sb.files
    assert not any(p.startswith("/app/") for p in sb.files)
    launcher = sb.files[f"{run_dir}/run.sh"]
    assert "cd /app" in launcher
    assert "export IS_SANDBOX=1" in launcher
    assert "export ANTHROPIC_BASE_URL=http://adapter:9000" in launcher
    assert "export ANTHROPIC_AUTH_TOKEN=sess-1" in launcher
    assert "export SHELL=/bin/bash" in launcher
    for key, value in claude_code.relay_client_env().items():
        assert f"export {key}={value}" in launcher
    assert "--permission-mode=bypassPermissions" in launcher
    assert "--max-turns=30" in launcher
    assert f"--print < {run_dir}/instruction.md" in launcher
    # No runuser / agent user: it runs as the sandbox's own user.
    assert not any("runuser" in c or "useradd" in c for c in sb.cmds)


def test_claude_code_budget_kills_the_group():
    sb = _Sandbox({"--version": (0, "x\n"), "/done": (1, "")})
    run = asyncio.run(
        claude_code_terminal.claude_code_terminal_agent(_task(sb, time_budget_sec=1))
    )
    assert run.finish_reason == "hit_time_budget"
    assert any("kill -TERM" in c for c in sb.cmds)


@pytest.mark.parametrize(
    "exit_code,result,finish",
    [
        (0, {"subtype": "success"}, "submit"),
        (1, {"subtype": "error_max_turns"}, "hit_max_turns"),
        (1, {"subtype": "error_during_execution"}, "error"),
        (1, None, "error"),
        (installed.BUDGET_EXCEEDED, {"subtype": "success"}, "hit_time_budget"),
    ],
)
def test_claude_code_finish_reasons(exit_code, result, finish):
    assert claude_code_terminal.finish_of(exit_code, result) == finish


def test_claude_code_crash_before_any_reply_is_a_harness_failure():
    sb = _Sandbox(
        {
            "--version": (0, "x\n"),
            "/done": (0, "1\n"),
            "grep -c": _claude_probe(0, "Error: cannot start\n"),
            "tail -c 3000": (0, "Error: cannot start\n"),
        }
    )
    with pytest.raises(installed.AgentStartError, match="cannot start"):
        asyncio.run(claude_code_terminal.claude_code_terminal_agent(_task(sb)))


def test_claude_code_late_crash_after_model_calls_is_the_policys_outcome():
    # A long run that died without a result line: its assistant messages are far
    # above the last 3000 bytes the failure log shows. It reached the policy, so
    # it is graded as the policy's attempt, not dropped as infra.
    tail_without_replies = "x" * 5000 + "\nSegmentation fault\n"
    sb = _Sandbox(
        {
            "--version": (0, "x\n"),
            "/done": (0, "139\n"),
            "grep -c": _claude_probe(40, tail_without_replies),
            "tail -c 3000": (0, tail_without_replies[-3000:]),
        }
    )
    run = asyncio.run(claude_code_terminal.claude_code_terminal_agent(_task(sb)))
    assert (run.turns, run.finish_reason) == (40, "error")


def test_claude_code_install_picks_architecture_and_libc():
    cmd = claude_code_terminal.install_command("2.1.300")
    assert "ver=2.1.300" in cmd and "ld-musl" in cmd and "linux-$arch$libc" in cmd
    assert "/stable)" in claude_code_terminal.install_command("stable")
    # The download itself is claude_code's script.
    assert cmd.endswith(claude_code.cdn_install_script("2.1.300", "linux-$arch$libc"))


def test_claude_code_shared_settings_are_unchanged_for_the_swe_runner():
    # claude_code is the source of truth for both runners; its own install
    # script and client settings are what they were before they were shared.
    assert claude_code.cdn_install_script() == (
        "set -e\n"
        f"ver=$(curl -fsSL {claude_code.CLAUDE_CDN}/stable)\n"
        f'curl -fsSL -o /usr/local/bin/claude "{claude_code.CLAUDE_CDN}/$ver/linux-x64/claude"\n'
        "chmod 0755 /usr/local/bin/claude\n"
        "claude --version\n"
    )
    assert claude_code.relay_client_env() == {
        "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
        "CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS": "1",
        "CLAUDE_CODE_ATTRIBUTION_HEADER": "0",
        "API_TIMEOUT_MS": "900000",
        "API_FORCE_IDLE_TIMEOUT": "0",
        "CLAUDE_CODE_DISABLE_NONSTREAMING_FALLBACK": "1",
    }


# ---- openhands ------------------------------------------------------------------


def test_openhands_runs_headless_against_the_adapter():
    sb = _Sandbox(
        {
            "import importlib.metadata": (0, "openhands-ai 0.62.0\n"),
            "/done": (0, "0\n"),
            "action": (0, "submit\n12\n"),
        }
    )
    run = asyncio.run(openhands.openhands_agent(_task(sb, max_turns=50)))
    assert (run.turns, run.finish_reason, run.submitted) == (12, "submit", None)
    launcher = sb.files[f"{openhands.RUN_DIR}/run.sh"]
    assert "export LLM_MODEL=anthropic/titan-actor" in launcher
    assert "export LLM_BASE_URL=http://adapter:9000" in launcher
    assert "export LLM_API_KEY=sess-1" in launcher
    # Native tool calls: OpenHands does not recognise the adapter's model name.
    assert "export LLM_NATIVE_TOOL_CALLING=true" in launcher
    assert "export RUNTIME=local" in launcher
    # Not the agent user's login shell, which may be nologin.
    assert "export SHELL=/bin/bash" in launcher
    assert f"export HOME={openhands.RUN_DIR}/home" in launcher  # only if unwritable
    assert "openhands.core.main" in launcher and "--max-iterations=50" in launcher
    assert sb.files[f"{openhands.RUN_DIR}/instruction.md"] == "Write hi to /app/out.txt."
    assert any(openhands.COMPLETIONS_DIR in c and "mkdir -p" in c for c in sb.cmds)


@pytest.mark.parametrize(
    "exit_code,probe,finish",
    [
        (0, "submit", "submit"),
        (0, "hit_max_turns", "hit_max_turns"),
        (0, "other", "stopped_early"),
        (1, "other", "error"),
        (installed.BUDGET_EXCEEDED, "submit", "hit_time_budget"),
    ],
)
def test_openhands_finish_reasons(exit_code, probe, finish):
    assert openhands.finish_of(exit_code, probe) == finish


def test_openhands_install_pins_version_when_given():
    assert "openhands-ai==0.59.0" in openhands.install_command("0.59.0", "3.13")
    assert " openhands-ai\n" in openhands.install_command("", "3.13")
    # By default the last release that still has openhands.core.main.
    assert "openhands-ai==0.62.0" in openhands.install_command()


def test_openhands_install_resolves_as_pypi_stood_on_a_fixed_date():
    """A fresh resolution of openhands-ai 0.62.0 after 2026-11-14 pairs fastmcp
    2.14.1 with mcp 2.x (no pydantic-settings) and dies on import; the install
    resolves as PyPI stood on a fixed date unless told otherwise."""
    cmd = openhands.install_command()
    assert "uv pip install -q --exclude-newer 2026-11-14T00:00:00Z openhands-ai==0.62.0" in cmd
    assert "--exclude-newer" not in openhands.install_command("0.62.0", "3.13", "")
    # An existing venv is reused only if the module the run starts imports.
    assert "-c 'import openhands.core.main'" in cmd
    assert "uv venv --clear" in cmd


def _chown_shim(tmp_path):
    """The shim, with the real chown replaced by a recorder of its arguments."""
    log = tmp_path / "calls.log"
    recorder = tmp_path / "real_chown"
    recorder.write_text(f'#!/bin/sh\necho "$@" >> {log}\n')
    recorder.chmod(0o755)
    shim = tmp_path / "chown"
    shim.write_text(
        openhands.CHOWN_SHIM.replace("real=/usr/bin/chown", f"real={recorder}").replace(
            '[ -x "$real" ] || real=/bin/chown', ":"
        )
    )
    shim.chmod(0o755)
    return shim, log


def test_openhands_chown_shim_touches_only_entries_that_differ(tmp_path):
    """OpenHands' ``chown -R user:group <workdir>`` copies every file of an
    overlay layer up even when nothing changes; the shim skips entries that
    already match and passes any other use through."""
    import grp
    import pwd

    shim, log = _chown_shim(tmp_path)
    tree = tmp_path / "work"
    (tree / "sub").mkdir(parents=True)
    (tree / "sub" / "f.txt").write_text("x")
    me = f"{pwd.getpwuid(os.getuid()).pw_name}:{grp.getgrgid(os.getgid()).gr_name}"
    subprocess.run([str(shim), "-R", me, str(tree)], check=True)
    assert not log.exists()  # everything already matches: no chown at all
    subprocess.run([str(shim), "-R", "65534:65534", str(tree)], check=False)
    calls = log.read_text()
    assert calls.startswith("-h 65534:65534 ") and str(tree / "sub" / "f.txt") in calls
    log.unlink()
    subprocess.run([str(shim), "root", str(tree / "sub" / "f.txt")], check=True)
    assert log.read_text() == f"root {tree / 'sub' / 'f.txt'}\n"
    # The install writes the shim into the venv's bin, which OpenHands puts first
    # on its action server's PATH.
    assert f"> {openhands.VENV}/bin/chown" in openhands.install_command()


def test_openhands_crash_before_any_model_call_is_a_harness_failure():
    sb = _Sandbox(
        {
            "import importlib.metadata": (0, "openhands-ai 0.62.0\n"),
            "/done": (0, "1\n"),
            "action": (0, "other\n0\n"),
            "tail -c 3000": (0, "Traceback ...\nModuleNotFoundError: x\n"),
        }
    )
    with pytest.raises(installed.AgentStartError, match="ModuleNotFoundError"):
        asyncio.run(openhands.openhands_agent(_task(sb)))


# ---- status polls under a stalled or saturated sandbox API ---------------------


class _FlakyPollSandbox(_Sandbox):
    """``_Sandbox`` whose done-marker polls raise ``errors`` in turn (one per
    poll) before answering as ``replies`` says; ``errors`` may end in a
    callable that keeps raising forever."""

    def __init__(self, replies, errors):
        super().__init__(replies)
        self.errors = list(errors)
        self.polls = 0

    async def exec(self, cmd, *, user="root", env=None, timeout=120, check=False):
        if cmd.startswith("cat ") and "/done" in cmd:
            self.polls += 1
            if self.errors:
                error = self.errors[0]
                if callable(error):
                    raise error()
                self.errors.pop(0)
                raise error
        return await super().exec(cmd, user=user, env=env, timeout=timeout, check=check)


def _status_unavailable():
    # What DaytonaSandbox._detached_exec raises when no status read is
    # answered within the command's deadline (15 s + 10 s + 120 s).
    return TimeoutError(
        "daytona exec status unavailable after 145s without replaying the "
        "command body (claim=present relaunches=0 launch exit=0 result=''); "
        "cmd=cat /tmp/run/done"
    )


def _sandbox_lost():
    gone = RuntimeError("Sandbox with ID abc not found")
    gone.status_code = 404
    lost = RuntimeError("daytona sandbox abc is no longer available")
    lost.__cause__ = gone
    return lost


@pytest.mark.parametrize(
    "error",
    [
        _status_unavailable(),
        aiohttp.ConnectionTimeoutError("pool: no connection within 60s"),
        aiohttp.ServerDisconnectedError(),
        ConnectionResetError("Connection reset by peer"),
        RuntimeError("Failed to read file: 503 Service Unavailable"),
    ],
    ids=["status_unavailable", "pool_timeout", "disconnected", "reset", "5xx"],
)
def test_transient_poll_failures_do_not_end_the_attempt(error):
    sb = _FlakyPollSandbox(
        {
            "--version": (0, "2.1.300 (Claude Code)\n"),
            "/done": (0, "0\n"),
            "grep -c": _claude_probe(7, '{"type":"assistant"}\n' + _RESULT + "\n"),
        },
        [error] * 4,
    )
    run = asyncio.run(claude_code_terminal.claude_code_terminal_agent(_task(sb)))
    # The agent ran to its own end and is read as usual; nothing was killed.
    assert (run.turns, run.finish_reason) == (7, "submit")
    assert sb.polls == 5
    assert not any("kill -TERM" in c for c in sb.cmds)


def test_run_detached_returns_the_exit_code_after_transient_failures():
    sb = _FlakyPollSandbox({"/done": (0, "3\n")}, [_status_unavailable()] * 3)
    rc = asyncio.run(
        installed.run_detached(
            sb,
            run_dir="/tmp/run",
            workdir="/app",
            command="x",
            env={},
            time_budget_sec=600,
        )
    )
    assert (rc, sb.polls) == (3, 4)


def test_transient_poll_failures_stop_at_the_attempts_own_budget(monkeypatch):
    monkeypatch.setattr(installed, "_POLL_SEC", 0.01)
    sb = _FlakyPollSandbox({"/done": (1, "")}, [_status_unavailable])
    rc = asyncio.run(
        installed.run_detached(
            sb,
            run_dir="/tmp/run",
            workdir="/app",
            command="x",
            env={},
            time_budget_sec=1,
        )
    )
    # The budget, not the stalled polls, ended it: as before, a budget kill.
    assert rc == installed.BUDGET_EXCEEDED
    assert any("kill -TERM" in c for c in sb.cmds)


def test_no_answered_poll_for_the_give_up_window_is_infra(monkeypatch):
    monkeypatch.setattr(installed, "_POLL_GIVE_UP_SEC", 0.2)
    sb = _FlakyPollSandbox({"/done": (0, "0\n")}, [_status_unavailable])
    with pytest.raises(installed.AgentPollError) as raised:
        asyncio.run(
            installed.run_detached(
                sb,
                run_dir="/tmp/run",
                workdir="/app",
                command="x",
                env={},
                time_budget_sec=600,
            )
        )
    assert raised.value.failure_reason == "agent_poll_stalled"
    # Infra under its own reason: the rollouter's timeout branch must not take it.
    assert not isinstance(raised.value, TimeoutError)
    assert sb.polls > 1


@pytest.mark.parametrize(
    "error,reason",
    [
        (_sandbox_lost(), "agent_poll_sandbox_lost"),
        (RuntimeError("daytona command wrote invalid status 'x'"), "agent_poll_error"),
    ],
)
def test_a_poll_error_a_retry_cannot_fix_ends_the_attempt_at_once(error, reason):
    sb = _FlakyPollSandbox({"/done": (0, "0\n")}, [error])
    with pytest.raises(installed.AgentPollError) as raised:
        asyncio.run(
            installed.run_detached(
                sb,
                run_dir="/tmp/run",
                workdir="/app",
                command="x",
                env={},
                time_budget_sec=600,
            )
        )
    assert raised.value.failure_reason == reason
    assert raised.value.__cause__ is error
    assert sb.polls == 1


# ---- plumbing ------------------------------------------------------------------


def test_relay_runs_in_the_daytona_sandbox_under_the_wrappers():
    day = object.__new__(DaytonaSandbox)
    root = SimpleNamespace(_inner=SimpleNamespace(inner=day))
    assert installed.relay_sandbox(root) is day
    assert installed.relay_sandbox(SimpleNamespace()) is None


def test_relay_runs_in_a_compose_rows_main_service():
    from harness.sandbox.compose import DaytonaComposeSandbox

    compose = object.__new__(DaytonaComposeSandbox)
    # The compose sandbox, whose exec and files reach main -- not its DinD host.
    assert installed.relay_sandbox(SimpleNamespace(_inner=compose)) is compose
    assert installed.relay_packages(SimpleNamespace(_inner=compose)) == ["python3"]


def test_adapter_endpoint_starts_the_relay_on_the_compose_sandbox(monkeypatch):
    from harness import sandbox as sandbox_pkg
    from harness.sandbox.compose import DaytonaComposeSandbox

    compose = object.__new__(DaytonaComposeSandbox)
    started = []

    class _Bridge:
        local_url = "http://127.0.0.1:18001"

        async def stop(self):
            started.append("stopped")

    async def start_bridge(sb, url):
        started.append((sb, url))
        return _Bridge()

    monkeypatch.setattr(sandbox_pkg, "start_bridge", start_bridge)

    async def go():
        async with installed.adapter_endpoint(SimpleNamespace(_inner=compose), "http://a:1") as url:
            return url

    assert asyncio.run(go()) == "http://127.0.0.1:18001"
    assert started == [(compose, "http://a:1"), "stopped"]


def test_sandbox_layers_walk_is_bounded():
    class _Mock:
        """Answers every attribute with a fresh mock, as a test double may."""

        def __getattr__(self, name):
            return _Mock()

    assert len(installed.sandbox_layers(_Mock())) == installed._MAX_LAYERS


def test_relay_needs_python3_only_on_daytona():
    day = object.__new__(DaytonaSandbox)
    assert installed.relay_packages(SimpleNamespace(_inner=day)) == ["python3"]
    assert installed.relay_packages(SimpleNamespace()) == []


def test_non_daytona_dials_the_adapter_directly():
    async def go():
        async with installed.adapter_endpoint(SimpleNamespace(), "http://h:1") as url:
            return url

    assert asyncio.run(go()) == "http://h:1"


def test_ensure_commands_installs_only_missing():
    sb = _Sandbox({"command -v git": (1, "")})
    assert asyncio.run(installed.ensure_commands(sb, ["curl", "git"])) == ["git"]
    assert "apt-get install -y -qq git" in sb.cmds[-1]


def test_root_view_is_the_sandbox_itself_without_an_agent_user():
    sb = _Sandbox({})
    assert installed.root_view(sb) is sb


# ---- install baked into the image, for a sandbox without network ----------------


@pytest.mark.parametrize("module", [claude_code_terminal, openhands])
def test_install_layer_bakes_the_agents_own_install(module):
    import base64
    import re

    layer = installed.install_layer(module.NAME)
    assert layer.splitlines()[1] == "USER root"
    encoded = re.search(r"RUN echo (\S+) \| base64 -d", layer).group(1)
    script = base64.b64decode(encoded).decode()
    # Its system tools and python3 (the Daytona file relay), then its own install.
    for package in (*module.AGENT.packages, "python3"):
        assert f'missing="$missing {package}"' in script
    assert script.endswith(module.AGENT.install_command())


def test_only_installed_agents_have_an_install_layer():
    assert installed.install_layer("terminus") == ""
    assert installed.install_layer("no-such-agent") == ""


def test_ensure_packages_script_installs_only_what_is_missing_in_one_call(tmp_path):
    import os
    import subprocess

    log = tmp_path / "apt.log"
    fake = tmp_path / "apt-get"
    fake.write_text(f'#!/bin/bash\necho "$@" >> {log}\n')
    fake.chmod(0o755)
    (tmp_path / "git").write_text("#!/bin/bash\n")  # already present
    (tmp_path / "git").chmod(0o755)
    script = installed.ensure_packages_script(["curl", "git", "python3"])
    subprocess.run(
        ["/bin/bash", "-c", script], env={"PATH": str(tmp_path)}, check=True
    )
    calls = log.read_text().splitlines()
    assert calls[0] == "update -qq"
    assert calls[1].split() == ["install", "-y", "-qq", "curl", "python3"]
    assert len(calls) == 2
    assert os.access(fake, os.X_OK)


def test_openhands_keeps_its_own_security_risk_handling():
    # As Harbor runs OpenHands: native tool calls on, and no security analyzer or
    # confirmation mode configured. In native mode OpenHands 0.62 does not reject a
    # call that leaves security_risk out (only its prompt-based parser does), so
    # nothing here edits its tool schema or fills a value the model did not choose.
    env = openhands.agent_env("http://adapter:9000", "sess-1")
    assert env["LLM_NATIVE_TOOL_CALLING"] == "true"
    assert not any("SECURITY" in k or "CONFIRMATION" in k for k in env)


def test_adapter_hands_the_policy_the_tool_schema_unchanged():
    from harness.adapters.anthropic import (
        _anthropic_tools_to_tool_specs,
    )

    schema = {
        "type": "object",
        "properties": {
            "command": {"type": "string"},
            "security_risk": {"type": "string", "enum": ["LOW", "MEDIUM", "HIGH"]},
        },
        "required": ["command", "security_risk"],
    }
    (spec,) = _anthropic_tools_to_tool_specs(
        [{"name": "execute_bash", "description": "d", "input_schema": schema}]
    )
    assert spec["parameters"] is schema
