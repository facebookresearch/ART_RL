# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Kill commands that stay inside the agent session (EVOLVE_SESSION_KILL_SHIM).

Off (the default) the harness environment is unchanged. On, pkill, pgrep,
killall and kill act on processes this session started, never on another
process that matches, and never on the caller. Every process here carries a
fresh random marker, so even a shim that wrongly passed a command through to
the real tool could reach nothing but this test's own children."""

from __future__ import annotations

import os
import shutil
import signal
import subprocess
import sys
import time
import uuid
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import evolve_codex as ec
import session_kill_shim as sks

pytestmark = pytest.mark.skipif(
    not sys.platform.startswith("linux") or shutil.which("pgrep") is None,
    reason="needs /proc and the real pgrep",
)


@pytest.fixture
def base_env():
    env = dict(os.environ)
    for key in (sks.TOKEN_VAR, sks.REAL_PATH_VAR):
        env.pop(key, None)
    return env


@pytest.fixture
def session(tmp_path, base_env):
    return sks.install(base_env, tmp_path / "shims")


@pytest.fixture
def procs():
    started: list[subprocess.Popen] = []
    yield started
    for p in started:
        if p.poll() is None:
            p.kill()
            p.wait()


def _marker() -> str:
    return f"kshim-{uuid.uuid4().hex}"


def _wait_for(pred, timeout=10.0):
    end = time.time() + timeout
    while time.time() < end:
        if pred():
            return True
        time.sleep(0.02)
    return False


def _sleeper(procs, env, marker):
    p = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(120)", marker],
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    procs.append(p)

    def started():
        try:
            return marker.encode() in Path(f"/proc/{p.pid}/cmdline").read_bytes()
        except OSError:
            return False

    assert _wait_for(started)
    return p


def _run(env, *argv):
    return subprocess.run(
        list(argv), env=env, capture_output=True, text=True, timeout=60
    )


def _alive(p) -> bool:
    time.sleep(0.3)
    return p.poll() is None


def test_off_by_default_leaves_the_harness_env_alone(tmp_path, monkeypatch):
    monkeypatch.delenv(sks.SWITCH, raising=False)
    monkeypatch.delenv(sks.TOKEN_VAR, raising=False)
    monkeypatch.setenv("EVOLVE_TOOL_BIN", str(tmp_path / "bin"))
    monkeypatch.setenv("EVOLVE_SESSION_SHIM_DIR", str(tmp_path / "shims"))
    env = ec._harness_env()
    assert sks.TOKEN_VAR not in env and sks.REAL_PATH_VAR not in env
    assert env["PATH"] == str(tmp_path / "bin") + os.pathsep + os.environ.get(
        "PATH", ""
    )
    assert not (tmp_path / "shims").exists()


def test_on_puts_the_shims_first_with_a_fresh_token_per_launch(tmp_path, monkeypatch):
    monkeypatch.setenv(sks.SWITCH, "1")
    monkeypatch.delenv(sks.TOKEN_VAR, raising=False)
    monkeypatch.setenv("EVOLVE_TOOL_BIN", str(tmp_path / "bin"))
    monkeypatch.setenv("EVOLVE_SESSION_SHIM_DIR", str(tmp_path / "shims"))
    a, b = ec._harness_env(), ec._harness_env()
    first = a["PATH"].split(os.pathsep)[0]
    assert first == b["PATH"].split(os.pathsep)[0]
    assert Path(first).parent == tmp_path / "shims"
    assert a["PATH"].split(os.pathsep)[1] == str(tmp_path / "bin")
    assert a[sks.TOKEN_VAR] and a[sks.TOKEN_VAR] != b[sks.TOKEN_VAR]
    for name in sks.NAMES:
        assert shutil.which(name, path=a["PATH"]) == str(Path(first) / name)


def test_a_launch_from_inside_a_session_stays_in_it(tmp_path, session):
    again = sks.install(session, tmp_path / "other")
    assert again == session


def test_pkill_stops_a_background_script_the_session_started(session, procs):
    m = _marker()
    own = _sleeper(procs, session, m)
    r = _run(session, "pkill", "-f", m)
    assert r.returncode == 0, r.stderr
    assert own.wait(timeout=10) == -signal.SIGTERM


def test_pkill_refuses_a_matching_process_of_someone_else(session, base_env, procs):
    m = _marker()
    other = _sleeper(procs, base_env, m)
    r = _run(session, "pkill", "-f", m)
    assert r.returncode == 1
    assert "refused to signal 1 matching process(es) outside this session" in r.stderr
    assert "./sandbox exec" in r.stderr
    assert _alive(other)


def test_pkill_spares_the_caller_and_the_other_process(session, base_env, procs):
    m = _marker()
    own, other = _sleeper(procs, session, m), _sleeper(procs, base_env, m)
    r = _run(session, "bash", "-c", f"pkill -f {m}; echo survived")
    assert "survived" in r.stdout, r.stderr
    assert own.wait(timeout=10) == -signal.SIGTERM
    assert _alive(other)


def test_pkill_signal_option(session, procs):
    m = _marker()
    own = _sleeper(procs, session, m)
    r = _run(session, "pkill", "-9", "-f", m)
    assert r.returncode == 0, r.stderr
    assert own.wait(timeout=10) == -signal.SIGKILL


def test_pkill_inverse_match_is_refused(session, procs):
    m = _marker()
    own = _sleeper(procs, session, m)
    r = _run(session, "pkill", "-v", "-f", m)
    assert r.returncode == 2
    assert _alive(own)


def test_pgrep_lists_only_the_sessions_processes(session, base_env, procs):
    m = _marker()
    own, _ = _sleeper(procs, session, m), _sleeper(procs, base_env, m)
    r = _run(session, "pgrep", "-f", m)
    assert r.returncode == 0
    assert r.stdout.split() == [str(own.pid)]
    assert "1 matching process(es) outside this session not listed" in r.stderr
    assert _run(session, "pgrep", "-c", "-f", m).stdout.strip() == "1"
    full = _run(session, "pgrep", "-af", m).stdout
    assert full.startswith(f"{own.pid} ") and m in full


def test_killall_by_name(session, base_env, procs, tmp_path):
    name = "ks" + uuid.uuid4().hex[:10]
    exe = tmp_path / name
    # Use a small executable script rather than copying `sleep`: on distros
    # where `sleep` is a multi-call uutils-coreutils binary, renaming it fails
    # with "unknown program '<name>'".
    exe.write_text(
        f"#!{sys.executable}\nimport sys, time\ntime.sleep(float(sys.argv[1]))\n"
    )
    exe.chmod(0o755)
    own = subprocess.Popen([str(exe), "120"], env=session)
    other = subprocess.Popen([str(exe), "120"], env=base_env)
    procs += [own, other]
    for p in (own, other):
        assert _wait_for(
            lambda p=p: Path(f"/proc/{p.pid}/comm").read_text().strip() == name
        )
    r = _run(session, "killall", name)
    assert r.returncode == 0, r.stderr
    assert own.wait(timeout=10) == -signal.SIGTERM
    assert "refused to signal 1" in r.stderr
    assert _alive(other)


def test_kill_by_pid_and_through_xargs(session, base_env, procs):
    m = _marker()
    own, other = _sleeper(procs, session, m), _sleeper(procs, base_env, m)
    assert _run(session, "bash", "-c", f"echo {other.pid} | xargs kill").returncode != 0
    assert _alive(other)
    kill = shutil.which("kill", path=session["PATH"])
    r = _run(session, kill, str(other.pid))
    assert r.returncode == 1 and "not a process of this session" in r.stderr
    assert _alive(other)
    assert _run(session, kill, str(own.pid)).returncode == 0
    assert own.wait(timeout=10) == -signal.SIGTERM
