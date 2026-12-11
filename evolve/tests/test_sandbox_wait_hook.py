# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""EVOLVE_SANDBOX_LONG_WAIT (slowness fix 3; default off): a long ./sandbox command
gets the flag's timeout, every other Bash call keeps the CLI's 600 s, and off changes nothing."""

from __future__ import annotations

import json
import subprocess
import sys
import uuid
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import evolve_codex as ec  # noqa: E402
import sandbox_wait_hook as swh  # noqa: E402
from test_evolve_claude_arm import claude  # noqa: E402,F401

CEIL = 3_600_000


@pytest.mark.parametrize(
    "command",
    [
        "./sandbox check",
        "./sandbox check --fresh 2>&1 | tail -40",
        "cd /a/b/package && ./sandbox oracle",
        "/a/b/package/sandbox reset --max",
        "./sandbox grade; echo rc=$?",
        "(./sandbox up)",
        "timeout 3000 ./sandbox check",
    ],
)
def test_long_sandbox_ops_get_the_ceiling(command):
    assert swh.decide({"command": command, "timeout": 600000}, CEIL) == {"command": command, "timeout": CEIL}
    assert swh.decide({"command": command}, CEIL) == {"command": command, "timeout": CEIL}


@pytest.mark.parametrize(
    "command",
    [
        "./sandbox exec 'ls /app'",
        "./sandbox exec --timeout 300 'python run.py'",
        "./sandbox status",
        "./sandbox size",
        "./sandbox probes",
        'pgrep -f "sandbox oracle"',
        'until grep -q reward log; do sleep 10; done',
        "cat sandbox check.txt",
    ],
)
def test_other_commands_are_left_alone(command):
    assert swh.decide({"command": command, "timeout": 600000}, CEIL) is None
    assert swh.decide({"command": command}, CEIL) is None


def test_other_commands_keep_the_600s_cap():
    assert swh.decide({"command": "sleep 900", "timeout": 900000}, CEIL) == {"command": "sleep 900", "timeout": 600000}
    assert swh.decide({"command": "./sandbox exec 'x'", "timeout": 2_000_000}, CEIL)["timeout"] == 600000


def test_long_exec_gets_its_own_deadline_plus_slack():
    out = swh.decide({"command": "./sandbox exec --timeout 1200 'make test'", "timeout": 600000}, CEIL)
    assert out["timeout"] == (1200 + 120) * 1000
    out = swh.decide({"command": "./sandbox exec --timeout=9000 'x'"}, CEIL)
    assert out["timeout"] == CEIL


def test_background_calls_are_not_touched():
    assert swh.decide({"command": "./sandbox check", "run_in_background": True}, CEIL) is None


def test_off_or_low_ceiling_is_a_no_op():
    assert swh.decide({"command": "./sandbox check", "timeout": 900000}, 0) is None
    assert swh.decide({"command": "./sandbox check", "timeout": 900000}, 600000) is None


def test_hook_protocol(monkeypatch):
    event = {"tool_name": "Bash", "tool_input": {"command": "./sandbox check", "timeout": 600000, "description": "d"}}
    env = {"EVOLVE_SANDBOX_LONG_WAIT": "3600", "PATH": "/usr/bin:/bin"}
    out = subprocess.run(
        [sys.executable, swh.__file__], input=json.dumps(event), capture_output=True, text=True, env=env, check=True
    ).stdout
    spec = json.loads(out)["hookSpecificOutput"]
    assert spec["hookEventName"] == "PreToolUse" and spec["permissionDecision"] == "allow"
    assert spec["updatedInput"] == {"command": "./sandbox check", "timeout": CEIL, "description": "d"}
    for ev_, e in ((event, {"PATH": "/usr/bin:/bin"}), ({"tool_name": "Read", "tool_input": {}}, env)):
        out = subprocess.run(
            [sys.executable, swh.__file__], input=json.dumps(ev_), capture_output=True, text=True, env=e, check=True
        ).stdout
        assert out == ""


def test_off_session_is_unchanged(monkeypatch, claude, tmp_path):  # noqa: F811
    monkeypatch.delenv(swh.ENV, raising=False)
    cmd = ec._claude_cmd(Path("/pkg"), str(uuid.uuid4()), resume=False, model="opus")
    assert "--settings" not in cmd
    assert "BASH_MAX_TIMEOUT_MS" not in ec._claude_env(tmp_path / "home")


def test_on_session_carries_the_hook_and_the_ceiling(monkeypatch, claude, tmp_path):  # noqa: F811
    monkeypatch.setenv(swh.ENV, "3600")
    cmd = ec._claude_cmd(Path("/pkg"), str(uuid.uuid4()), resume=False, model="opus")
    settings = json.loads(cmd[cmd.index("--settings") + 1])
    (entry,) = settings["hooks"]["PreToolUse"]
    assert entry["matcher"] == "Bash" and "sandbox_wait_hook.py" in entry["hooks"][0]["command"]
    assert cmd[cmd.index("--setting-sources") + 1] == ""
    assert ec._claude_env(tmp_path / "home")["BASH_MAX_TIMEOUT_MS"] == str(CEIL)
