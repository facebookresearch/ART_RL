# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""The terminal stays readable after the task moves or deletes its WORKDIR.

The Daytona Toolbox starts every command in the image's WORKDIR. A student who
runs ``mv /app /tmp/x`` leaves every later harness command with an unreachable
cwd; bash then prints a shell-init warning into the merged output, and the
observation's header line was that warning (S6DKG2P1:
terminal_state_unavailable). Here the launch string runs locally under a real
tmux server, from a cwd that has been removed, as the Toolbox would run it.
"""

from __future__ import annotations

import asyncio
import os
import shutil
import uuid
from pathlib import Path

import pytest

from harness.sandbox import daytona as daytona_mod
from harness.sandbox.daytona import DaytonaSandbox

pytestmark = pytest.mark.skipif(
    not all(shutil.which(t) for t in ("tmux", "stdbuf", "timeout", "bash")),
    reason="needs tmux, stdbuf, timeout and bash",
)


class _Response:
    __slots__ = ("result", "exit_code")

    def __init__(self, result: str, exit_code: int) -> None:
        self.result = result
        self.exit_code = exit_code


class _LocalToolbox:
    """``process.exec`` and ``fs`` of a Daytona sandbox, run on this host.

    Commands start in ``workdir`` while it exists; once ``gone`` is set they
    start from a directory that was removed under them, which is what a
    command started in a moved or deleted WORKDIR sees.
    """

    def __init__(self, workdir: Path) -> None:
        self.workdir = workdir
        self.gone = False
        self.process = self
        self.fs = self

    async def exec(self, launch: str, timeout: int | None = None) -> _Response:
        if self.gone:
            argv = [
                "sh",
                "-c",
                'd=$(mktemp -d) && cd "$d" && rmdir "$d" && exec sh -c "$1"',
                "sh",
                launch,
            ]
            cwd = "/"
        else:
            argv, cwd = ["sh", "-c", launch], str(self.workdir)
        proc = await asyncio.create_subprocess_exec(
            *argv,
            cwd=cwd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
        )
        out, _ = await proc.communicate()
        return _Response(out.decode(errors="replace"), proc.returncode or 0)

    async def get_file_info(self, path: str) -> object:
        return os.stat(path)

    async def download_file(self, path: str, timeout: int | None = None) -> bytes:
        return Path(path).read_bytes()

    async def upload_file(self, data: bytes, path: str, timeout=None) -> None:
        Path(path).write_bytes(data)


@pytest.fixture
def toolbox(tmp_path, monkeypatch):
    shm = tmp_path / "shm"
    shm.mkdir()
    monkeypatch.setattr(daytona_mod, "_EXEC_CLAIM_DIR", str(shm / "claims"))
    monkeypatch.setattr(daytona_mod, "_EXEC_OUTPUT_DIR", str(shm / "out"))
    monkeypatch.setattr(daytona_mod, "_EXEC_RESULT_DIR", str(shm / "exec"))
    monkeypatch.setattr(daytona_mod, "_EXEC_STAGING_DIR", str(shm))
    monkeypatch.setenv("TT_PIN_TMUX", "0")
    monkeypatch.delenv("TMUX", raising=False)
    app = tmp_path / "app"
    app.mkdir()
    return _LocalToolbox(app)


def _sandbox(toolbox: _LocalToolbox) -> DaytonaSandbox:
    sandbox = DaytonaSandbox(image="local")
    sandbox._sb = toolbox
    return sandbox


def test_command_from_a_removed_workdir_runs_from_root(toolbox):
    sandbox = _sandbox(toolbox)
    toolbox.gone = True
    rc, out, _ = asyncio.run(sandbox.exec("pwd; echo alive", timeout=30))
    assert (rc, out) == (0, "/\nalive\n")


def test_command_in_a_present_workdir_keeps_it(toolbox):
    sandbox = _sandbox(toolbox)
    rc, out, _ = asyncio.run(sandbox.exec("pwd -P", timeout=30))
    assert (rc, out.strip()) == (0, str(toolbox.workdir.resolve()))


def test_inline_reply_after_a_shell_init_warning_is_still_read(toolbox):
    class _Bash(_LocalToolbox):
        async def exec(self, launch, timeout=None):
            reply = await super().exec(launch, timeout)
            reply.result = (
                "shell-init: error retrieving current directory\n" + reply.result
            )
            return reply

    sandbox = _sandbox(_Bash(toolbox.workdir))
    rc, out, _ = asyncio.run(sandbox.exec("echo hi", timeout=30))
    assert (rc, out) == (0, "hi\n")
    assert sandbox.last_exec_stats["inline"] is True


async def _observe_after_workdir_removed(sandbox, toolbox, directory: Path) -> str:
    from harness.agents.terminus import (
        _SandboxEnvironment,
    )

    env = _SandboxEnvironment(sandbox, agent_dir=directory / "logs")
    env.terminal.candidates = [str(directory / "t")]
    env.terminal._set_directory(env.terminal.candidates[0])
    session = f"tt{uuid.uuid4().hex[:8]}"
    await env.terminal.prepare()
    try:
        started = await env._exec_raw(
            f"tmux new-session -d -s {session} -x 80 -y 24", timeout_sec=30
        )
        assert started.return_code == 0, started.stdout
        await env.terminal.bind(session)
        await env.exec(f"tmux send-keys -t {session} 'echo still-here' Enter")
        await asyncio.sleep(0.5)
        # The keys were `mv /app /tmp/x`: the observation that follows them is
        # the first harness command to start in the missing WORKDIR.
        toolbox.gone = True
        first = await env.observe_turn(None)
        # And the next turn's key delivery and observation still work.
        await env.exec(f"tmux send-keys -t {session} 'echo next-turn' Enter")
        await asyncio.sleep(0.5)
        return first + await env.observe_turn(None)
    finally:
        toolbox.gone = False
        await env._exec_raw("tmux kill-server", timeout_sec=30)


def test_terminal_is_observed_after_the_workdir_is_moved(toolbox, tmp_path):
    pytest.importorskip("harbor")
    observation = asyncio.run(
        _observe_after_workdir_removed(_sandbox(toolbox), toolbox, tmp_path)
    )
    assert "still-here" in observation
    assert "next-turn" in observation
    assert "shell-init" not in observation


def test_without_the_guard_the_observation_is_lost(toolbox, tmp_path, monkeypatch):
    """The same steps reproduce the failure the guard removes."""
    pytest.importorskip("harbor")
    from harness.agents.terminus_terminal import (
        TerminalUnavailable,
    )

    monkeypatch.setattr(daytona_mod, "_CWD_GUARD", "")
    with pytest.raises(TerminalUnavailable, match="terminal_state_unavailable"):
        asyncio.run(
            _observe_after_workdir_removed(_sandbox(toolbox), toolbox, tmp_path)
        )
