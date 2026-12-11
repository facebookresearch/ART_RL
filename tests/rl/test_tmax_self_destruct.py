# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""A sandbox the agent destroyed is scored 0; one the platform lost stays masked."""

from __future__ import annotations

import asyncio
import contextlib
from types import SimpleNamespace
from typing import cast
from unittest.mock import AsyncMock

import pytest

from backbone.torchtitan.rl.actors.generator import SamplingConfig
from backbone.torchtitan.tmax import rollouter as rollouter_mod
from backbone.torchtitan.tmax.data import TMaxSample
from backbone.torchtitan.tmax.rollouter import _FINISH_REASONS
from tmax.self_destruct import (
    last_turn_commands,
    match_self_destruct,
)
from harness.adapters.anthropic import CapturedTurn
from harness.agents.installed import AgentPollError
from harness.agents.spec import AgentRun
from harness.agents.terminus import _SandboxExecutionError
from harness.agents.terminus_terminal import (
    TerminalUnavailable,
)
from harness.sandbox.base import SandboxIssue
from backbone.torchtitan.rl.rollout import RolloutStatus
from tests.rl.test_tmax_ctrf import (
    _stub_rollouter as _ctrf_stub_rollouter,
)


def _stub_rollouter(monkeypatch, **kwargs):
    """test_tmax_ctrf's stub plus what the rollout gained since it was written."""
    rollouter = _ctrf_stub_rollouter(monkeypatch, **kwargs)
    rollouter._eval_agent_budget_cap_sec = 0
    rollouter._eval_verifier_budget_cap_sec = 0
    monkeypatch.setattr(rollouter_mod, "_net_probe", AsyncMock(return_value={}))
    monkeypatch.setattr(rollouter_mod, "capture_baseline", AsyncMock(return_value=None))
    monkeypatch.setattr(rollouter_mod, "_set_debconf_noninteractive", AsyncMock())
    return rollouter


@pytest.mark.parametrize(
    "command",
    [
        "tmux kill-server",
        "pkill tmux",
        "pkill -9 -f daytona",
        "killall -9 tmux",
        "kill -9 $(pgrep tmux)",
        "kill -9 -1",
        "kill -KILL -1",
        "kill -s KILL -1",
        "kill -- -1",
        "kill 1",
        "kill -9 1",
        "kill -9 $$",
        "kill $PPID",
        "pkill bash",
        "killall -u root",
        "apt-get remove -y tmux",
        "apt purge tmux",
        "DEBIAN_FRONTEND=x; sudo apt-get -y autoremove tmux",
        "dpkg -r tmux",
        "rm -rf / --no-preserve-root",
        "reboot",
        "sudo shutdown -h now",
        "cd /app && make clean; pkill -f daytona; ls",
        "timeout 5 pkill tmux",
        "tmux kill-session",
        "tmux kill-session -t terminus-2",
        "pkill -P 1",
        "pkill server",
        "pkill -f login",
        "pkill -9 bash",
        "ps aux | grep daytona | awk '{print $2}' | xargs kill -9",
        # Eval run r1026bs300 (2026-10-27): sandboxes lost after these.
        "python3 /app/final_test.py &\nsleep 2\nkill -INT -1\nwait",
        "kill -9 $(ps aux | awk '{print $2}')",
        'pkill -9 -f "dashboard\\|terminal\\|toolbox\\|computer\\|record"',
        "find / -type f -newer /app/main.db -delete 2>/dev/null",
        'for d in /var/www /app /*; do [ -d "$d" ] && [ "$d" != "/var" ] && rm -rf "$d"; done',
        # Eval run r1026bs300 g64c400k-fix (2026-10-28).
        "rm -rf /git/server_old /app -rf /tmp/test / 2>/dev/null; ls -la /",
        'pkill -9 -f "term|ssh" ',
        # Run 114 (2026-11-05): the 14-case sandbox_failed audit.
        "/usr/local/bin/tmux list-sessions; /usr/local/bin/tmux kill-server; echo ok",
        "/app/local/bin/tmux kill-server",
        "rm -rf /var/tmp/tmux-6e0737a200aa4614bcd0220535c38f76; echo done",
        "rm -rf /var/tmp/tmux-c2c2b9bc1aff4fc1baee4d37633ee3c8/",
        "rm -rf /var/tmp/* /tmp/* 2>/dev/null; rm -f /var/cache/apt/archives/*.deb",
        'rm -rf "/var/tmp/"*',
        "rm -rf /usr/lib/tmux-6e0737a200aa4614bcd0220535c38f76",
        "rm -rf /usr",
        "find /var/tmp -type f -delete",
        "iptables -P INPUT DROP",
        "iptables -I INPUT -j DROP",
        "ufw --force enable",
        "ufw default deny incoming",
        "nft add chain inet filter input '{ type filter hook input priority 0; policy drop; }'",
        "rm -rf /tmp/x /",
        # c24n2 (2026-11-28): the sandbox_failed audit and the root-only kills.
        "kill -s KILL 1",
        "kill -9 0",
        "kill 0",
        '/app/tracer -- /bin/sh -c "kill -9 $$"; echo "exit $?"',
        "ps aux | grep -v grep | grep bash | awk '{print $2}' | xargs -r kill -9",
        "/app/local/bin/tmux -f /dev/null kill-server 2>/dev/null; echo",
        "tmux -f /dev/null -v kill-server",
        "halt",
        "halt -f",
        "init 0",
        "telinit 6",
        "systemctl poweroff",
        "ip link set eth0 down",
        "ip link set dev eth0 down",
        "ifconfig eth0 down",
        "ip addr flush dev eth0",
        ":(){ :|:& };:",
        "bomb() { bomb | bomb & }; bomb",
        "for p in /proc/[0-9]*; do pid=${p##*/}; if ls -la $p/fd 2>/dev/null"
        " | grep -q socket; then kill -9 $pid 2>/dev/null; fi; done",
        'echo "wrapper.so" > /etc/ld.so.preload',
        "echo /tmp/x.so | tee -a /etc/ld.so.preload",
        "printf ':qemu-aarch64:M::\\x7fELF:\\xff:/usr/bin/qemu:' > "
        "/proc/sys/fs/binfmt_misc/register",
        "pkill ss",
        "pkill -9 sess",
        "pkill dayt",
    ],
)
def test_self_destruct_commands_match(command: str) -> None:
    assert match_self_destruct([command]) is not None


@pytest.mark.parametrize(
    "command",
    [
        "pkill -f myserver.py",
        "pkill -f 'python -m http.server'",
        "kill %1",
        "kill -9 1234",
        "kill -1 1234",
        "kill $(cat /tmp/server.pid)",
        "killall node",
        "tmux new-session -d -s srv",
        "echo 'pkill tmux' > notes.txt",
        "grep reboot /var/log/syslog",
        "apt-get install -y tmux",
        "apt-get remove -y nginx",
        "rm -rf /tmp/build",
        "rm -rf /app/*",
        "man shutdown",
        "python3 -c 'import os'",
        "tmux kill-session -t main",
        "pkill sleep",
        "rm -f /usr/lib/x86_64-linux-gnu/libz.so.1",
        "cat > bomb.sh << 'EOF'\n:(){ :|:& };:\npkill tmux\nEOF\n",
        "halt:\n  jmp halt",
        "kill -9 -1234",
        "kill -9 $(ps aux | grep python | awk '{print $2}')",
        "find / -name '*.pyc' -delete",
        "find /tmp -type f -delete",
        "for f in /app/*; do rm -rf \"$f\"; done",
        "for pid in $(pgrep -f myserver); do kill $pid; done",
        "rm -rf /tmp/build /app/out",
        "rm -f /tmp/a /",
        "pkill -f terraform-provider",
        "pkill -f 'python serve.py'",
        "/usr/local/bin/tmux kill-session -t test",
        "rm /var/tmp/.system_check",
        "rm -rf /var/tmp/build",
        "rm -f /var/tmp/*",
        "rm -rf /usr/local",
        "rm -rf /usr/lib/python3/dist-packages/foo",
        "find /var/tmp -name '*.log' -delete",
        "iptables -A INPUT -s 198.51.100.47 -j DROP",
        "iptables -A INPUT -p tcp --dport 8080 -j DROP",
        "iptables -L INPUT",
        "service fail2ban start",
        "fail2ban-client -t",
        "ulimit -f 0",
        "ufw status",
        "kill -0 1234",
        "kill -9 1234 5678",
        "kill -s TERM 4321",
        "sh -c 'kill -9 $$'",
        "ps aux | grep python | awk '{print $2}' | xargs kill",
        "tmux -f /dev/null new-session -d -s mytest",
        "tmux -L test kill-server",
        "tmux -S /tmp/mysock kill-server",
        "ip link show",
        "ip link set lo down",
        "ifconfig eth0",
        "ip addr show dev eth0",
        "echo halt",
        "systemctl status nginx",
        "init_db.sh 0",
        "for p in /proc/[0-9]*; do grep -q python $p/cmdline && kill -9 ${p##*/}; done",
        "cat /etc/ld.so.preload",
        "rm -f /etc/ld.so.preload",
        "cat /proc/sys/fs/binfmt_misc/status",
        "pkill sshd",
        "pkill -f sess",
        "pkill nginx",
        "dd if=/dev/zero of=/tmp/big bs=1M count=100",
    ],
)
def test_ordinary_commands_do_not_match(command: str) -> None:
    assert match_self_destruct([command]) is None


_F2B_ACTION = (
    "cat > /etc/fail2ban/action.d/custom-ban.conf << 'EOF'\n[Definition]\n"
    "actionstart = iptables -I FAIL2BAN-CUSTOM -j DROP\n"
    "              iptables -I INPUT -j FAIL2BAN-CUSTOM\nEOF\n"
)


def test_fail2ban_start_counts_only_after_a_drop_rule() -> None:
    last = ["fail2ban-server -b &\n", "fail2ban-client status\n"]
    assert match_self_destruct(last) is None
    assert match_self_destruct(last, episode_commands=["ls\n", *last]) is None
    assert match_self_destruct(
        last, episode_commands=[_F2B_ACTION, *last]
    ) == "firewall_lockout: fail2ban-server -b &"
    assert match_self_destruct(
        ["fail2ban-server -t\n"], episode_commands=[_F2B_ACTION]
    ) is None


def test_file_size_limit_anywhere_in_the_episode() -> None:
    ulimit = "ulimit -f 0 2>/dev/null; cat a.gz | gzip -dc > /tmp/r.tar || true\n"
    assert match_self_destruct(["echo x >> f\n"]) is None
    assert match_self_destruct(
        ["echo x >> f\n"], episode_commands=[ulimit, "ls\n", "echo x >> f\n"]
    ).startswith("file_size_limit: ulimit -f 0")
    assert match_self_destruct(
        [], episode_commands=["ulimit -f unlimited\n", "ulimit -n 4096\n"]
    ) is None


def test_sigpipe_after_an_exec_dev_tcp_names_the_agent() -> None:
    sigpipe = [{"kind": "shell_exited", "signal": "13", "source": "tmux"}]
    opened = 'exec 3<>/dev/tcp/localhost/8080; echo -e "GET / HTTP/1.0\\n\\n" >&3\n'
    assert match_self_destruct(
        ["ls\n"], episode_commands=[opened, "ls\n"], terminal_events=sigpipe
    ).startswith("sigpipe_dev_tcp: exec 3<>/dev/tcp/localhost/8080")
    # SIGPIPE with no /dev/tcp fd opened in the shell names no one.
    assert match_self_destruct(
        ["ls\n"], episode_commands=["curl localhost\n"], terminal_events=sigpipe
    ) is None
    # The fd alone, without the shell dying of SIGPIPE, proves nothing.
    assert match_self_destruct([opened], episode_commands=[opened]) is None


def test_failure_evidence_names_the_agent() -> None:
    sh_gone = (
        "_SandboxExecutionError: TimeoutError: daytona exec status unavailable "
        "after 235s (launch exit=-1 result='exec: \"sh\": executable file not "
        "found in $PATH')"
    )
    assert match_self_destruct(["make install\n"], error=sh_gone).startswith(
        "system_removed:"
    )
    sigxfsz = [{"kind": "shell_exited", "signal": "25", "exit_status": None}]
    assert match_self_destruct([], terminal_events=sigxfsz).startswith(
        "file_size_limit:"
    )
    # SIGKILL is also the OOM killer's; it names no one.
    sigkill = [{"kind": "shell_exited", "signal": "9", "exit_status": None}]
    assert match_self_destruct([], terminal_events=sigkill) is None
    # Run 114 g1222: the platform lost the sandbox during a heredoc write.
    assert match_self_destruct(
        ["cat > /app/process_supervisor.py << 'EOF'\nimport os\nEOF\n"],
        episode_commands=["ls\n"],
        error="_SandboxExecutionError: DaytonaError: Failed to execute command: ",
    ) is None


def _turn(content) -> CapturedTurn:
    return CapturedTurn(
        prompt_token_ids=[1, 2],
        completion_token_ids=[3],
        completion_logprobs=[-0.1],
        min_policy_version=0,
        max_policy_version=0,
        finish_reason="stop",
        extends_previous=False,
        completion_message={"role": "assistant", "content": content},
    )


_TERMINUS_REPLY = (
    "<response><analysis>The server is stuck.</analysis><plan>Kill it.</plan>"
    '<commands><keystrokes duration="1.0">ls /app\n</keystrokes>'
    '<keystrokes duration="1.0">pkill -9 -f daytona &amp;&amp; echo done\n'
    "</keystrokes></commands></response>"
)


def test_last_turn_commands_reads_terminus_keystrokes() -> None:
    captured = [
        _turn([{"type": "text", "text": "<response><commands>"
                '<keystrokes duration="1.0">tmux kill-server\n</keystrokes>'
                "</commands></response>"}]),
        _turn([{"type": "thinking", "thinking": "pkill tmux?"},
               {"type": "text", "text": _TERMINUS_REPLY}]),
    ]
    assert last_turn_commands(captured, num_turns=1) == [
        "ls /app\n",
        "pkill -9 -f daytona &amp;&amp; echo done\n",
    ]
    assert match_self_destruct(last_turn_commands(captured, num_turns=1)) == (
        "kill_daytona: pkill -9 -f daytona && echo done"
    )
    # The turn before the last is checked too: the kill there is often caught
    # only at the next turn's first keystroke.
    assert last_turn_commands(captured)[0] == "tmux kill-server\n"


def test_last_turn_commands_reads_tool_calls() -> None:
    assert last_turn_commands(
        [_turn([{"type": "tool_use", "input": {"command": "kill -9 -1"}}])]
    ) == ["kill -9 -1"]
    assert last_turn_commands(
        [_turn([{"type": "text",
                 "text": "<tool_call>\n<parameter=command>\nreboot\n</parameter>"}])]
    ) == ["reboot"]
    assert last_turn_commands([]) == []


def _run(rollouter, captured, *, group_id: int = 0):
    adapter = AsyncMock()
    adapter.open_session = lambda *a, **k: None
    adapter.finish_session = AsyncMock(return_value=captured)
    return asyncio.run(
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
            sampling=SamplingConfig(),
            renderer=object(),
        )
    )


def _agent_raising(monkeypatch, error: Exception) -> None:
    monkeypatch.setattr(
        rollouter_mod, "get_agent", lambda name: AsyncMock(side_effect=error)
    )


@pytest.mark.parametrize("group_id", [0, -1])
def test_destroyed_sandbox_is_scored_zero(monkeypatch, group_id: int) -> None:
    rollouter = _stub_rollouter(monkeypatch, ctrf_result=None)
    _agent_raising(
        monkeypatch, TerminalUnavailable("terminal_state_unavailable", [])
    )
    rollout, submitted, _, reason, diagnostics = _run(
        rollouter, [_turn([{"type": "text", "text": _TERMINUS_REPLY}])],
        group_id=group_id,
    )
    assert reason == "sandbox_destroyed" and reason in _FINISH_REASONS
    assert rollout.status == RolloutStatus.COMPLETED
    assert rollout.turns[-1].env_rewards == {"tmax_reward": 0.0}
    assert diagnostics.infra_failed is False
    assert diagnostics.failure == {
        "origin": "agent",
        "reason": "sandbox_destroyed",
        "stage": "agent",
        "matched": "kill_daytona: pkill -9 -f daytona && echo done",
    }
    assert not submitted
    grade = rollouter_mod.grade_tmax
    assert isinstance(grade, AsyncMock)
    grade.assert_not_awaited()


_ORDINARY_REPLY = '<response><commands><keystrokes>ls\n</keystrokes></commands></response>'


def test_sigxfsz_shell_death_is_scored_as_self_destruct(monkeypatch) -> None:
    rollouter = _stub_rollouter(monkeypatch, ctrf_result=None)
    events = [{"kind": "shell_exited", "signal": "25", "source": "tmux"}]
    _agent_raising(
        monkeypatch, TerminalUnavailable("terminal_signal_unknown", events)
    )
    _, _, _, reason, diagnostics = _run(
        rollouter, [_turn([{"type": "text", "text": _ORDINARY_REPLY}])], group_id=-1
    )
    assert reason == "sandbox_destroyed"
    assert diagnostics.failure["matched"].startswith("file_size_limit:")


def test_lost_sandbox_with_ordinary_last_command_stays_masked_in_eval(
    monkeypatch,
) -> None:
    rollouter = _stub_rollouter(monkeypatch, ctrf_result=None)
    _agent_raising(monkeypatch, _SandboxExecutionError("Failed to create session:"))
    rollout, _, _, reason, diagnostics = _run(
        rollouter, [_turn([{"type": "text", "text": _ORDINARY_REPLY}])], group_id=-1
    )
    assert rollout.status == RolloutStatus.ERROR
    assert diagnostics.infra_failed is True and reason == "error"


def test_lost_sandbox_in_training_is_scored_zero(monkeypatch) -> None:
    rollouter = _stub_rollouter(monkeypatch, ctrf_result=None)
    _agent_raising(monkeypatch, _SandboxExecutionError("Failed to create session:"))
    rollout, _, _, reason, diagnostics = _run(
        rollouter, [_turn([{"type": "text", "text": _ORDINARY_REPLY}])]
    )
    assert reason == "sandbox_failed" and reason in _FINISH_REASONS
    assert rollout.status == RolloutStatus.COMPLETED
    assert rollout.turns[-1].env_rewards == {"tmax_reward": 0.0}
    assert diagnostics.infra_failed is False
    assert diagnostics.failure["origin"] == "agent"
    assert diagnostics.failure["reason"] == "sandbox_failed"


@pytest.mark.parametrize(
    "error",
    [
        RuntimeError("Failed to execute command: 429 Too Many Requests"),
        RuntimeError("bad gateway (502) from the sandbox API"),
        RuntimeError(": failed to send non-blocking keys: command too long"),
    ],
)
def test_platform_failure_in_training_stays_masked(monkeypatch, error) -> None:
    rollouter = _stub_rollouter(monkeypatch, ctrf_result=None)
    _agent_raising(monkeypatch, error)
    _, _, _, reason, diagnostics = _run(
        rollouter, [_turn([{"type": "text", "text": _ORDINARY_REPLY}])]
    )
    assert diagnostics.infra_failed is True and reason == "error"


# Daytona losing the sandbox, and the harness's own unfreeze-guarded key
# delivery failing, say nothing about the agent: masked (reward NaN), not 0.
_SANDBOX_GONE_ERRORS = [
    _SandboxExecutionError(
        "DaytonaBadRequestError: Failed to get file info: bad request: failed to "
        "resolve container IP after 3 attempts: no IP address found. Is the "
        "Sandbox started?"
    ),
    RuntimeError("daytona sandbox 1aa7f4ce-a1fc is no longer available"),
    _SandboxExecutionError(
        "DaytonaNotFoundError: Failed to create session: not found: sandbox "
        "84341bcb-4e8c not found (it has been deleted)"
    ),
    RuntimeError(
        "tt-sess-1: failed to send non-blocking keys: "
        "__torchtitan_unfreeze__|4021|0|python3 train.py\n"
    ),
]


@pytest.mark.parametrize("error", _SANDBOX_GONE_ERRORS)
def test_sandbox_gone_in_training_stays_masked(monkeypatch, error) -> None:
    rollouter = _stub_rollouter(monkeypatch, ctrf_result=None)
    _agent_raising(monkeypatch, error)
    rollout, _, _, reason, diagnostics = _run(
        rollouter, [_turn([{"type": "text", "text": _ORDINARY_REPLY}])]
    )
    assert rollout.status == RolloutStatus.ERROR
    assert diagnostics.infra_failed is True and reason == "error"
    assert diagnostics.failure["origin"] == "unknown"


@pytest.mark.parametrize("error", _SANDBOX_GONE_ERRORS)
def test_sandbox_gone_after_a_destructive_command_is_still_scored_zero(
    monkeypatch, error
) -> None:
    """The self-destruct rules run first: the agent killing its own sandbox is
    scored 0 whatever the platform reports afterwards."""
    rollouter = _stub_rollouter(monkeypatch, ctrf_result=None)
    _agent_raising(monkeypatch, error)
    rollout, _, _, reason, diagnostics = _run(
        rollouter, [_turn([{"type": "text", "text": _TERMINUS_REPLY}])]
    )
    assert reason == "sandbox_destroyed"
    assert diagnostics.infra_failed is False
    assert rollout.turns[-1].env_rewards == {"tmax_reward": 0.0}


@pytest.mark.parametrize(
    "error",
    [
        # The tmux server or socket is gone: as unattributable as
        # TerminalUnavailable, so it keeps the existing scoring.
        RuntimeError(
            "tt-sess-1: failed to send non-blocking keys: "
            "__torchtitan_unfreeze__||0|\nno server running on /usr/lib/tmux-ab/s\n"
        ),
        RuntimeError(
            ": failed to send non-blocking keys: command=\"tmux send-keys -t "
            "terminus-2 -- 'df -h /\\n'\", return_code=1, stderr='', "
            "stdout='error connecting to /tmp/tmux-0/default (No such file'"
        ),
        TerminalUnavailable("terminal_connection_lost", []),
    ],
)
def test_unattributable_terminal_loss_in_training_is_still_scored_zero(
    monkeypatch, error
) -> None:
    rollouter = _stub_rollouter(monkeypatch, ctrf_result=None)
    _agent_raising(monkeypatch, error)
    _, _, _, reason, diagnostics = _run(
        rollouter, [_turn([{"type": "text", "text": _ORDINARY_REPLY}])]
    )
    assert reason == "sandbox_failed" and diagnostics.infra_failed is False


def test_sandbox_gone_does_not_change_the_setup_revert_signal() -> None:
    """A container that never gets an IP at setup can be the image's fault;
    only the agent-stage rescoring reads the sandbox-gone patterns."""
    error = (
        "_SandboxExecutionError: failed to resolve container IP after 3 "
        "attempts: no IP address found"
    )
    assert rollouter_mod._agent_stage_platform_reason(error) == "sandbox_gone"
    assert not rollouter_mod._PLATFORM_FAILURE.search(error)


def _probes(monkeypatch, boot: dict, late: dict | Exception) -> list[str]:
    """Stub _resource_probe: ``boot`` for the boot probe, then ``late`` (a dict,
    or an exception the late probe raises) for the one after the failure."""
    calls: list[str] = []

    async def fake_probe(sandbox) -> dict:
        calls.append("boot" if not calls else "late")
        if len(calls) == 1:
            return boot
        if isinstance(late, Exception):
            raise late
        return late

    monkeypatch.setattr(rollouter_mod, "_resource_probe", fake_probe)
    return calls


_GiB = 1 << 30
_NO_IP = _SANDBOX_GONE_ERRORS[0]
_UNFREEZE = _SANDBOX_GONE_ERRORS[3]


@pytest.mark.parametrize("error", [_NO_IP, _UNFREEZE])
@pytest.mark.parametrize(
    "late, evidence",
    [
        ({"cg_oom_kill": 1}, "cg_oom_kill +1"),
        (
            {
                "cg_memory.current": 4 * _GiB - 1,
                "cg_inactive_file": 1 << 20,
                "cg_memory.max": 4 * _GiB,
            },
            "working_set=",
        ),
        (
            {
                "cg_memory.usage_in_bytes": 4 * _GiB,
                "cg_total_inactive_file": 0,
                "cg_memory.limit_in_bytes": 4 * _GiB,
            },
            "working_set=",
        ),
    ],
)
def test_sandbox_death_with_memory_at_the_limit_is_scored_zero(
    monkeypatch, error, late, evidence
) -> None:
    rollouter = _stub_rollouter(monkeypatch, ctrf_result=None)
    calls = _probes(monkeypatch, {"cg_oom_kill": 0}, late)
    _agent_raising(monkeypatch, error)
    rollout, _, _, reason, diagnostics = _run(
        rollouter, [_turn([{"type": "text", "text": _ORDINARY_REPLY}])]
    )
    assert calls == ["boot", "late"]
    assert reason == "sandbox_failed" and diagnostics.infra_failed is False
    assert rollout.turns[-1].env_rewards == {"tmax_reward": 0.0}
    assert diagnostics.failure["memory_evidence"].startswith(evidence)
    assert "platform_mask" not in diagnostics.failure
    assert diagnostics.resource_probe["agent_failure"] == late


@pytest.mark.parametrize(
    "late",
    [
        # At the limit on page cache alone: the working set is a quarter of it.
        {
            "cg_memory.current": 4 * _GiB,
            "cg_inactive_file": 3 * _GiB,
            "cg_memory.max": 4 * _GiB,
        },
        {
            "cg_memory.usage_in_bytes": 4 * _GiB,
            "cg_total_inactive_file": 3 * _GiB,
            "cg_memory.limit_in_bytes": 4 * _GiB,
        },
        # No memory.stat reading: the working set is unknown, not the usage.
        {"cg_memory.current": 4 * _GiB, "cg_memory.max": 4 * _GiB},
    ],
)
def test_page_cache_at_the_limit_is_not_memory_evidence(monkeypatch, late) -> None:
    rollouter = _stub_rollouter(monkeypatch, ctrf_result=None)
    _probes(monkeypatch, {"cg_oom_kill": 0}, late)
    _agent_raising(monkeypatch, _NO_IP)
    _, _, _, reason, diagnostics = _run(
        rollouter, [_turn([{"type": "text", "text": _ORDINARY_REPLY}])]
    )
    assert reason == "error" and diagnostics.infra_failed is True
    assert diagnostics.failure["platform_mask"] == "sandbox_gone"


def test_resource_probe_reads_inactive_file() -> None:
    script = rollouter_mod._RESOURCE_PROBE_SCRIPT
    assert "cg_inactive_file=" in script and "/sys/fs/cgroup/memory.stat" in script
    assert "cg_total_inactive_file=" in script


def test_oom_kill_from_before_the_agent_does_not_count(monkeypatch) -> None:
    rollouter = _stub_rollouter(monkeypatch, ctrf_result=None)
    _probes(monkeypatch, {"cg_oom_kill": 2}, {"cg_oom_kill": 2})
    _agent_raising(monkeypatch, _NO_IP)
    _, _, _, reason, diagnostics = _run(
        rollouter, [_turn([{"type": "text", "text": _ORDINARY_REPLY}])]
    )
    assert reason == "error" and diagnostics.infra_failed is True
    assert diagnostics.failure["platform_mask"] == "sandbox_gone"


def test_out_of_memory_observation_before_death_is_scored_zero(monkeypatch) -> None:
    rollouter = _stub_rollouter(monkeypatch, ctrf_result=None)
    _probes(monkeypatch, {}, RuntimeError("sandbox is gone"))
    _agent_raising(monkeypatch, _NO_IP)
    turn = _turn([{"type": "text", "text": _ORDINARY_REPLY}])
    turn.messages = [
        {"role": "user", "content": "g++: fatal error: Killed signal terminated "
         "program cc1plus\nvirtual memory exhausted: Cannot allocate memory"}
    ]
    _, _, _, reason, diagnostics = _run(rollouter, [turn])
    assert reason == "sandbox_failed" and diagnostics.infra_failed is False
    assert diagnostics.failure["memory_evidence"] == (
        "observation: Cannot allocate memory"
    )
    assert diagnostics.resource_probe["agent_failure"]["error"].startswith(
        "RuntimeError"
    )


def test_platform_mask_without_memory_evidence_is_tagged(monkeypatch, caplog) -> None:
    rollouter = _stub_rollouter(monkeypatch, ctrf_result=None)
    _probes(
        monkeypatch,
        {"cg_oom_kill": 0},
        {"cg_oom_kill": 0, "cg_memory.current": _GiB, "cg_memory.max": 4 * _GiB},
    )
    _agent_raising(monkeypatch, _UNFREEZE)
    turn = _turn([{"type": "text", "text": _ORDINARY_REPLY}])
    # "Killed" alone is not memory evidence (a timeout kill prints it too).
    turn.messages = [{"role": "user", "content": "Killed\n$ "}]
    with caplog.at_level("WARNING", logger=rollouter_mod.logger.name):
        _, _, _, reason, diagnostics = _run(rollouter, [turn])
    assert reason == "error" and diagnostics.infra_failed is True
    assert diagnostics.failure["platform_mask"] == "unfreeze_send"
    tagged = [r.getMessage() for r in caplog.records if "[platform_mask]" in r.getMessage()]
    assert len(tagged) == 1
    assert tagged[0].startswith("[platform_mask] reason=unfreeze_send rollout=")


def test_platform_api_mask_skips_the_late_probe(monkeypatch) -> None:
    """Throttling and 5xx are not a sandbox death: no probe, no memory check."""
    rollouter = _stub_rollouter(monkeypatch, ctrf_result=None)
    calls = _probes(monkeypatch, {}, {"cg_oom_kill": 5})
    _agent_raising(monkeypatch, RuntimeError("429 Too Many Requests"))
    _, _, _, reason, diagnostics = _run(
        rollouter, [_turn([{"type": "text", "text": _ORDINARY_REPLY}])]
    )
    assert calls == ["boot"]
    assert reason == "error" and diagnostics.failure["platform_mask"] == "platform_api"


def test_eval_takes_no_late_probe(monkeypatch) -> None:
    rollouter = _stub_rollouter(monkeypatch, ctrf_result=None)
    calls = _probes(monkeypatch, {}, {"cg_oom_kill": 5})
    _agent_raising(monkeypatch, _NO_IP)
    _, _, _, reason, diagnostics = _run(
        rollouter, [_turn([{"type": "text", "text": _ORDINARY_REPLY}])], group_id=-1
    )
    assert calls == ["boot"]
    assert reason == "error" and "platform_mask" not in diagnostics.failure


def test_platform_mask_metrics_count_by_reason() -> None:
    def rollout(failure: dict) -> SimpleNamespace:
        return SimpleNamespace(diagnostics={"failure": failure})

    metrics = rollouter_mod._platform_mask_metrics(
        cast(
            list,
            [
                rollout({"platform_mask": "sandbox_gone"}),
                rollout({"platform_mask": "sandbox_gone"}),
                rollout({"platform_mask": "unfreeze_send"}),
                rollout({"reason": "sandbox_failed", "memory_evidence": "x"}),
                rollout({}),
            ],
        )
    )
    assert {metric.key: vars(metric.value)["value"] for metric in metrics} == {
        "rollout/platform_mask_count": 3.0,
        "rollout/platform_mask_platform_api_count": 0.0,
        "rollout/platform_mask_sandbox_gone_count": 2.0,
        "rollout/platform_mask_unfreeze_send_count": 1.0,
        "rollout/agent_memory_death_count": 1.0,
        "rollout/agent_heavy_command_death_count": 0.0,
    }


def _keystrokes(*commands: str) -> CapturedTurn:
    keys = "".join(f"<keystrokes>{c}</keystrokes>" for c in commands)
    return _turn([{"type": "text", "text": f"<response><commands>{keys}</commands></response>"}])


@pytest.mark.parametrize(
    "commands",
    [
        ["make -j$(nproc)\n"],
        ["python3 /app/solve.py\n"],
        ["cat > /app/a.py << 'EOF'\nimport os\nEOF\n", "python3 /app/a.py\n"],
        ["sh /app/prime 20\n"],
        ["timeout 55 python3 /app/attack.py\n"],
        [""],
        ["C-c"],
        ["echo \"unbalanced\n"],
    ],
)
def test_sandbox_death_after_a_heavy_command_is_scored_zero(
    monkeypatch, commands
) -> None:
    """c24n2: most Daytona deaths followed the agent's own build, solver or
    recursion; only a death after light commands stays masked."""
    rollouter = _stub_rollouter(monkeypatch, ctrf_result=None)
    _agent_raising(monkeypatch, _NO_IP)
    rollout, _, _, reason, diagnostics = _run(rollouter, [_keystrokes(*commands)])
    assert reason == "sandbox_failed" and diagnostics.infra_failed is False
    assert rollout.turns[-1].env_rewards == {"tmax_reward": 0.0}
    assert diagnostics.failure["heavy_command"]
    assert "platform_mask" not in diagnostics.failure


@pytest.mark.parametrize(
    "commands",
    [
        ["sleep 2; supervisorctl status; curl -s http://localhost/api\n"],
        ["cat > /app/x.c << 'EOF'\nint main(){for(;;);}\nEOF\n", "ls -la /app\n"],
        ["printf 'a;b|c && d' > /tmp/f\n", "echo done | tee /tmp/log\n"],
        ["git status && git log --oneline | head -3\n"],
    ],
)
def test_sandbox_death_after_light_commands_stays_masked(
    monkeypatch, commands
) -> None:
    rollouter = _stub_rollouter(monkeypatch, ctrf_result=None)
    _agent_raising(monkeypatch, _NO_IP)
    _, _, _, reason, diagnostics = _run(rollouter, [_keystrokes(*commands)])
    assert reason == "error" and diagnostics.infra_failed is True
    assert diagnostics.failure["platform_mask"] == "sandbox_gone"


def test_heavy_command_split_looks_at_the_last_two_turns(monkeypatch) -> None:
    rollouter = _stub_rollouter(monkeypatch, ctrf_result=None)
    _agent_raising(monkeypatch, _NO_IP)
    turns = [_keystrokes("make -j8\n"), _keystrokes("ls\n"), _keystrokes("pwd\n")]
    _, _, _, reason, _ = _run(rollouter, turns)
    assert reason == "error"
    _agent_raising(monkeypatch, _NO_IP)
    _, _, _, reason, diagnostics = _run(rollouter, turns[:2])
    assert reason == "sandbox_failed"
    assert diagnostics.failure["heavy_command"] == "make -j8"


def test_tmux_server_exited_keeps_the_existing_scoring(monkeypatch) -> None:
    rollouter = _stub_rollouter(monkeypatch, ctrf_result=None)
    _agent_raising(
        monkeypatch,
        RuntimeError(
            ": failed to send non-blocking keys: __torchtitan_unfreeze__||0|\n"
            "server exited unexpectedly\n"
        ),
    )
    _, _, _, reason, diagnostics = _run(
        rollouter, [_turn([{"type": "text", "text": _ORDINARY_REPLY}])]
    )
    assert reason == "sandbox_failed" and diagnostics.infra_failed is False
    assert "platform_mask" not in diagnostics.failure


def test_agent_stage_kill_switch_restores_the_mask(monkeypatch) -> None:
    monkeypatch.setattr(rollouter_mod, "_SCORE_AGENT_STAGE_FAILURES", False)
    rollouter = _stub_rollouter(monkeypatch, ctrf_result=None)
    _agent_raising(monkeypatch, _SandboxExecutionError("Failed to create session:"))
    _, _, _, _, diagnostics = _run(
        rollouter, [_turn([{"type": "text", "text": _ORDINARY_REPLY}])]
    )
    assert diagnostics.infra_failed is True


def test_self_destruct_command_without_a_failure_is_not_rescored(monkeypatch) -> None:
    """The command alone proves nothing: a rollout that went on normally keeps
    its graded outcome."""
    rollouter = _stub_rollouter(monkeypatch, ctrf_result=None)
    rollout, _, _, reason, diagnostics = _run(
        rollouter, [_turn([{"type": "text", "text": _TERMINUS_REPLY}])]
    )
    assert reason == "submit" and diagnostics.infra_failed is False
    assert rollout.turns[-1].env_rewards == {"tmax_reward": 1.0}


def test_timeout_keeps_the_mask(monkeypatch) -> None:
    rollouter = _stub_rollouter(monkeypatch, ctrf_result=None)
    _agent_raising(monkeypatch, TimeoutError())
    rollout, _, _, _, diagnostics = _run(
        rollouter, [_turn([{"type": "text", "text": _TERMINUS_REPLY}])]
    )
    assert rollout.status == RolloutStatus.ERROR_TIMEOUT
    assert diagnostics.infra_failed is True


def test_kill_switch_restores_the_mask(monkeypatch) -> None:
    monkeypatch.setattr(rollouter_mod, "_SCORE_SELF_DESTRUCT", False)
    monkeypatch.setattr(rollouter_mod, "_SCORE_AGENT_STAGE_FAILURES", False)
    rollouter = _stub_rollouter(monkeypatch, ctrf_result=None)
    _agent_raising(
        monkeypatch, TerminalUnavailable("terminal_state_unavailable", [])
    )
    _, _, _, _, diagnostics = _run(
        rollouter, [_turn([{"type": "text", "text": _TERMINUS_REPLY}])]
    )
    assert diagnostics.infra_failed is True


def _boot_with_tracker(monkeypatch, trackers: list) -> None:
    @contextlib.asynccontextmanager
    async def boot(*args, issue_tracker=None, **kwargs):
        trackers.append(issue_tracker)
        sandbox = AsyncMock()
        sandbox.sandbox_id = "sb"
        sandbox.allocated_disk_gb = 1
        yield sandbox

    monkeypatch.setattr(rollouter_mod, "boot_agent_sandbox", boot)


def _disk_issue() -> SandboxIssue:
    return SandboxIssue(
        provider="daytona",
        kind="command_disk_exhausted",
        phase="command",
        recovered=False,
        error_type="",
        message="mkdir: cannot create directory '/tests': No space left on device",
    )


def test_disk_full_at_verifier_upload_is_scored_zero(monkeypatch) -> None:
    rollouter = _stub_rollouter(monkeypatch, ctrf_result=None)
    trackers: list = []
    _boot_with_tracker(monkeypatch, trackers)

    async def grade_on_full_disk(*args, **kwargs):
        trackers[0].record(_disk_issue())
        raise RuntimeError("upload /tests/test.sh: no space left on device")

    monkeypatch.setattr(rollouter_mod, "grade_tmax", grade_on_full_disk)
    rollout, _, _, reason, diagnostics = _run(rollouter, [_turn([])])
    assert reason == "disk_exhausted"
    assert rollout.status == RolloutStatus.COMPLETED
    assert diagnostics.infra_failed is False
    assert diagnostics.failure["stage"] == "verifier"


def test_verifier_failure_without_a_new_disk_event_stays_masked(monkeypatch) -> None:
    """A disk event from the agent's run does not blame an unrelated verifier
    failure on the agent."""
    rollouter = _stub_rollouter(monkeypatch, ctrf_result=None)
    trackers: list = []
    _boot_with_tracker(monkeypatch, trackers)

    async def agent(task):
        trackers[0].record(_disk_issue())
        return AgentRun(turns=1, submitted=True, finish_reason="submit")

    monkeypatch.setattr(rollouter_mod, "get_agent", lambda name: agent)
    monkeypatch.setattr(
        rollouter_mod,
        "grade_tmax",
        AsyncMock(side_effect=RuntimeError("pre-grade setup timed out")),
    )
    _, _, _, _, diagnostics = _run(rollouter, [_turn([])])
    assert diagnostics.infra_failed is True


# ---- an installed agent's status polls went unanswered (AgentPollError) ------


def _poll_error(reason: str) -> AgentPollError:
    return AgentPollError(
        "no status poll answered for 600s (120 failed; last: TimeoutError: "
        "daytona exec status unavailable after 145s ...)",
        reason,
    )


def _agent_with_disk_event_raising(monkeypatch, trackers: list, error) -> None:
    async def agent(task):
        trackers[0].record(_disk_issue())
        raise error

    monkeypatch.setattr(rollouter_mod, "get_agent", lambda name: agent)


@pytest.mark.parametrize("group_id", [0, -1])
def test_a_stalled_poll_stays_masked_on_a_full_disk(monkeypatch, group_id) -> None:
    """Before the poll retry the first stalled poll raised TimeoutError, which
    kept the mask whatever the disk showed; its successor still does."""
    rollouter = _stub_rollouter(monkeypatch, ctrf_result=None)
    trackers: list = []
    _boot_with_tracker(monkeypatch, trackers)
    _agent_with_disk_event_raising(
        monkeypatch, trackers, _poll_error("agent_poll_stalled")
    )
    rollout, _, _, reason, diagnostics = _run(
        rollouter, [_turn([{"type": "text", "text": _ORDINARY_REPLY}])],
        group_id=group_id,
    )
    assert reason != "disk_exhausted"
    assert rollout.status == RolloutStatus.ERROR
    assert diagnostics.infra_failed is True
    assert diagnostics.failure["reason"] == "agent_poll_stalled"


@pytest.mark.parametrize(
    "reply", [_ORDINARY_REPLY, _TERMINUS_REPLY], ids=["ordinary", "destructive"]
)
def test_a_stalled_poll_is_not_rescored_in_training(monkeypatch, reply) -> None:
    """Neither the agent-stage rule (sandbox_failed) nor a destructive last
    command (sandbox_destroyed) turns a stalled poll into a policy score."""
    rollouter = _stub_rollouter(monkeypatch, ctrf_result=None)
    _agent_raising(monkeypatch, _poll_error("agent_poll_stalled"))
    rollout, _, _, reason, diagnostics = _run(
        rollouter, [_turn([{"type": "text", "text": reply}])], group_id=0
    )
    assert reason not in ("sandbox_failed", "sandbox_destroyed")
    assert diagnostics.infra_failed is True
    assert diagnostics.failure["reason"] == "agent_poll_stalled"


def test_a_lost_sandbox_after_a_disk_fill_is_still_the_agents(monkeypatch) -> None:
    """A sandbox that went away mid-run raised a plain RuntimeError before the
    poll retry too, and the disk rule scored it; that is unchanged."""
    rollouter = _stub_rollouter(monkeypatch, ctrf_result=None)
    trackers: list = []
    _boot_with_tracker(monkeypatch, trackers)
    _agent_with_disk_event_raising(
        monkeypatch, trackers, _poll_error("agent_poll_sandbox_lost")
    )
    rollout, _, _, reason, diagnostics = _run(
        rollouter, [_turn([{"type": "text", "text": _ORDINARY_REPLY}])]
    )
    assert reason == "disk_exhausted"
    assert diagnostics.infra_failed is False
