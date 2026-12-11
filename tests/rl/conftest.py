# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Tests that start a real tmux never reach the host's own servers.

A bare ``tmux`` started from a test talks to ``$TMUX`` or the default socket
(``/tmp/tmux-$UID/default``), where the issue hub and other sessions run, and a
``kill-server`` there takes all of them down. The whole run therefore gets its
own ``TMUX_TMPDIR`` with ``TMUX`` unset, and a test that starts a server takes
``private_tmux``, which binds every call (``kill-server`` included) to a socket
of its own with ``-S``.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import pytest

_INHERITED = ("TMUX", "TMUX_PANE")


def tmux_socket(tmux_tmpdir: str | Path) -> Path:
    """The socket a bare ``tmux`` uses under ``TMUX_TMPDIR=tmux_tmpdir``."""
    return Path(tmux_tmpdir) / f"tmux-{os.getuid()}" / "default"


def kill_tmux_server(socket: str | Path) -> None:
    """Stop the server on ``socket``, and only that one."""
    if shutil.which("tmux") and Path(socket).is_socket():
        subprocess.run(
            ["tmux", "-S", str(socket), "kill-server"],
            env=private_env(Path(socket).parent.parent),
            capture_output=True,
            timeout=30,
        )


def private_env(tmux_tmpdir: str | Path, base: dict | None = None) -> dict:
    """``base`` (default ``os.environ``) with tmux pointed at ``tmux_tmpdir``."""
    env = {k: v for k, v in (os.environ if base is None else base).items()}
    for key in _INHERITED:
        env.pop(key, None)
    env["TMUX_TMPDIR"] = str(tmux_tmpdir)
    return env


class PrivateTmux:
    """A tmux server on a socket of this test's own."""

    def __init__(self, directory: Path) -> None:
        self.directory = directory
        self.socket = tmux_socket(directory)
        # `tmux -S` does not create the directory that a bare `tmux` would.
        self.socket.parent.mkdir(mode=0o700, exist_ok=True)
        self.env = private_env(directory)
        self.command = f"tmux -S {self.socket}"

    def __call__(self, *args: str, check: bool = False):
        return subprocess.run(
            ["tmux", "-S", str(self.socket), *args],
            env=self.env,
            capture_output=True,
            text=True,
            timeout=30,
            check=check,
        )

    def assert_serves(self, session: str) -> None:
        """``session`` lives on this socket (so not on the host's)."""
        assert self("has-session", "-t", f"={session}").returncode == 0
        path = self("display-message", "-p", "-t", f"={session}", "#{socket_path}")
        assert path.stdout.strip() == str(self.socket)

    def kill_server(self) -> None:
        kill_tmux_server(self.socket)


@pytest.fixture(scope="session", autouse=True)
def _tmux_off_the_default_socket():
    directory = Path(tempfile.mkdtemp(prefix="tt-tmux-", dir="/tmp"))
    with pytest.MonkeyPatch.context() as mp:
        for key in _INHERITED:
            mp.delenv(key, raising=False)
        mp.setenv("TMUX_TMPDIR", str(directory))
        try:
            yield directory
        finally:
            kill_tmux_server(tmux_socket(directory))
            shutil.rmtree(directory, ignore_errors=True)


@pytest.fixture
def private_tmux(monkeypatch):
    # Short and under /tmp: a unix socket path is capped at 107 bytes.
    directory = Path(tempfile.mkdtemp(prefix="tt-tmux-", dir="/tmp"))
    # Code under test that runs a bare `tmux` lands here as well.
    monkeypatch.setenv("TMUX_TMPDIR", str(directory))
    for key in _INHERITED:
        monkeypatch.delenv(key, raising=False)
    server = PrivateTmux(directory)
    try:
        yield server
    finally:
        server.kill_server()
        shutil.rmtree(directory, ignore_errors=True)
