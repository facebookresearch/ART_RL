# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""EVOLVE_SANDBOX_SPECULATE_RECORDED and EVOLVE_SANDBOX_SPARE (slowness fix 1; default off):
the recorded-timing run starts with the fast replay and is read by _with_recorded_rerun's rule; reset/check adopt a
pre-booted spare when the environment is unchanged. Off: the existing tests (test_agent_sandbox, reuse) hold."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import agent_sandbox as asb  # noqa: E402
from test_agent_sandbox import _FakeServer  # noqa: E402

FAST_FAIL = {"ok": True, "reward": 0.0, "solve_exit": 0, "replay": {"fast_used": True}}
FAST_PASS = {"ok": True, "reward": 1.0, "solve_exit": 0, "replay": {"fast_used": True}}
REC_PASS = {"ok": True, "reward": 1.0, "solve_exit": 0, "replay": {"fast_used": False}, "tail": "recorded"}


@pytest.fixture(autouse=True)
def _inline_reap(monkeypatch):
    monkeypatch.setattr(asb, "_DETACH_REAP", False)


def _pkg(tmp_path, recorded=True):
    pkg = tmp_path / "task" / "package"
    for d in ("run", "solution", "tests", "environment"):
        (pkg / d).mkdir(parents=True, exist_ok=True)
    (pkg / "environment" / "Dockerfile").write_text("FROM ubuntu\n")
    (pkg / "task.toml").write_text("[verifier]\ntimeout_sec = 60\n")
    (pkg / "run" / "resources.json").write_text('{"cpu": 1}\n')
    (pkg / ("solution/gpt6_actions.json" if recorded else "solution/solve.sh")).write_text("[]\n")
    return pkg


class _Servers:
    """One fake server per container; _start is replaced so each shadow gets its own."""

    def __init__(self, monkeypatch, oracle_by_role):
        self.servers, self.calls = [], []
        self.oracle_by_role = oracle_by_role
        monkeypatch.setattr(asb, "_start", self.start)

    def handler(self, role):
        def h(req):
            self.calls.append((role, req["op"], req.get("fast")))
            if req["op"] == "oracle":
                return dict(self.oracle_by_role[role])
            if req["op"] == "grade":
                return {"ok": True, "reward": 0.0}
            return {"ok": True}
        return h

    def serve(self, pkg, role):
        srv = _FakeServer(self.handler(role))
        self.servers.append(srv)
        asb._write_state(pkg, {"status": "ready", "sock": srv.path, "sandbox_id": f"sb-{role}-{len(self.servers)}",
                               "workdir": "/app", "resources": {"cpu": 1}})
        return srv

    def start(self, pkg, at_max):
        role = "spec" if ".shadow-spec-" in str(pkg) else "spare" if ".shadow-spare-" in str(pkg) else "main"
        self.serve(pkg, role)
        return SimpleNamespace(pid=None, poll=lambda: None)

    def close(self):
        for s in self.servers:
            try:
                s.close()
            except OSError:
                pass


def test_modes(tmp_path, monkeypatch):
    pkg = _pkg(tmp_path)
    monkeypatch.delenv(asb.SPECULATE_ENV, raising=False)
    assert not asb._speculate(pkg)
    monkeypatch.setenv(asb.SPECULATE_ENV, "1")
    assert asb._speculate(pkg) and not asb._speculate(_pkg(tmp_path / "sh", recorded=False))
    monkeypatch.setenv(asb.SPECULATE_ENV, "after_fallback")
    assert not asb._speculate(pkg)
    (pkg / "run" / asb.FALLBACK_MARK).write_text("x\n")
    assert asb._speculate(pkg)
    monkeypatch.setenv(asb.SPECULATE_ENV, "yes")
    with pytest.raises(ValueError):
        asb._speculate(pkg)


def test_fast_pass_keeps_the_fast_verdict_and_drops_the_shadow(tmp_path, monkeypatch):
    pkg = _pkg(tmp_path)
    sv = _Servers(monkeypatch, {"main": FAST_PASS, "spec": REC_PASS})
    try:
        state = sv.serve(pkg, "main") and asb._read_state(pkg)
        r = asb._speculative_oracle(pkg, state, 30, False, null_probe=True)
    finally:
        sv.close()
    assert r["reward"] == 1.0 and r["fast_replay_used"] and not r["fast_replay_fallback"]
    assert not list(pkg.parent.glob(".shadow-*")) and "shadow_state" not in asb._read_state(pkg)


def test_fast_fail_takes_the_recorded_run_and_its_container(tmp_path, monkeypatch, capsys):
    pkg = _pkg(tmp_path)
    sv = _Servers(monkeypatch, {"main": FAST_FAIL, "spec": REC_PASS})
    try:
        state = sv.serve(pkg, "main") and asb._read_state(pkg)
        r = asb._speculative_oracle(pkg, state, 30, False, null_probe=True)
        st = asb._read_state(pkg)
    finally:
        sv.close()
    assert r["reward"] == 1.0 and r["fast_replay_fallback"] and r["fast_replay_first"] == {"reward": 0.0, "solve_exit": 0}
    assert r["rerun_null_reward"] == 0.0 and r["tail"] == "recorded"
    assert st["sandbox_id"].startswith("sb-spec") and st["shadow_state"].endswith("run/sandbox.json")
    assert ("spec", "grade", None) in sv.calls and ("spec", "oracle", False) in sv.calls
    assert (pkg / "run" / asb.FALLBACK_MARK).exists()
    assert "rerunning it on a fresh container at the recorded timing" in capsys.readouterr().out


@pytest.mark.parametrize("fast", [FAST_PASS, FAST_FAIL, {"ok": False, "error": "boom"},
                                  {"ok": True, "reward": 0.0, "solve_exit": 0, "replay": {"fast_used": False}}])
def test_same_verdict_as_the_sequential_rerun(tmp_path, monkeypatch, fast):
    keys = ("ok", "reward", "solve_exit", "fast_replay_used", "fast_replay_fallback", "rerun_null_reward", "error")
    pkg = _pkg(tmp_path / "seq")
    sv = _Servers(monkeypatch, {"main": fast, "spec": REC_PASS})
    try:
        st = sv.serve(pkg, "main") and asb._read_state(pkg)
        r0 = asb._request(st, "oracle", wait=30, solve_timeout=30)
        # the sequential rerun: down, then up on a container that answers as the recorded run does
        sv.oracle_by_role["main"] = REC_PASS
        monkeypatch.setattr(asb, "cmd_down", lambda p: 0)
        monkeypatch.setattr(asb, "cmd_up", lambda p, at_max=False: sv.serve(p, "main") and 0)
        seq = asb._with_recorded_rerun(pkg, r0, 30, False, null_probe=True)
        sv.oracle_by_role["main"] = fast
        pkg2 = _pkg(tmp_path / "spec")
        st2 = sv.serve(pkg2, "main") and asb._read_state(pkg2)
        spec = asb._speculative_oracle(pkg2, st2, 30, False, null_probe=True)
    finally:
        sv.close()
    assert {k: seq.get(k) for k in keys} == {k: spec.get(k) for k in keys}


def test_spare_adopted_when_unchanged_rebuilt_when_environment_changed(tmp_path, monkeypatch):
    pkg = _pkg(tmp_path)
    monkeypatch.setenv(asb.SPARE_ENV, "1")
    sv = _Servers(monkeypatch, {"main": FAST_PASS, "spare": FAST_PASS})
    ups = []
    monkeypatch.setattr(asb, "cmd_up", lambda p, at_max=False: ups.append(p) or (sv.serve(p, "main") and 0))
    try:
        assert asb._rebuild(pkg, False) == 0          # first rebuild: no spare yet; one is booted after it
        assert len(ups) == 1 and asb._spare_file(pkg).exists()
        assert asb._rebuild(pkg, False) == 0          # adopts the spare, boots the next
        assert len(ups) == 1 and asb._read_state(pkg)["sandbox_id"].startswith("sb-spare")
        assert asb._spare_file(pkg).exists()
        (pkg / "environment" / "Dockerfile").write_text("FROM debian\n")
        assert asb._rebuild(pkg, False) == 0          # stale spare: dropped, fresh container as before
        assert len(ups) == 2 and asb._read_state(pkg)["sandbox_id"].startswith("sb-main")
        spares = list(pkg.parent.glob(".shadow-spare-*"))
        assert len(spares) == 1                         # only the newest spare remains
        asb.cmd_down(pkg)                               # down deletes the spare too
        assert not asb._spare_file(pkg).exists() and not list(pkg.parent.glob(".shadow-spare-*"))
    finally:
        sv.close()


def test_spare_off_never_boots_one(tmp_path, monkeypatch):
    pkg = _pkg(tmp_path)
    monkeypatch.delenv(asb.SPARE_ENV, raising=False)
    sv = _Servers(monkeypatch, {"main": FAST_PASS})
    monkeypatch.setattr(asb, "cmd_up", lambda p, at_max=False: sv.serve(p, "main") and 0)
    try:
        assert asb._rebuild(pkg, False) == 0 and not asb._spare_file(pkg).exists()
        assert not list(pkg.parent.glob(".shadow-*"))
    finally:
        sv.close()


def test_adopted_server_state_reaches_the_package(tmp_path):
    pkg = _pkg(tmp_path)
    sh = asb._make_shadow(pkg, "spare")
    assert sh.name == pkg.name and (sh / "solution").is_symlink() and (sh / "run" / "resources.json").exists()
    assert not (sh / "run" / "sandbox.json").exists() and not (sh / "traces").exists()
    asb._write_state(sh, {"status": "ready", "pid": 7, "sock": "/tmp/x"})
    asb._adopt(pkg, sh)
    assert asb._read_state(pkg)["status"] == "ready"
    asb._write_state(sh, {"status": "failed", "pid": 7})
    assert asb._read_state(pkg)["status"] == "failed"


def test_reaper_waits_for_a_booting_shadow(tmp_path, monkeypatch):
    """A shadow still booting is deleted only once its server is up (a killed boot leaves its container behind)."""
    pkg = _pkg(tmp_path)
    sh = asb._make_shadow(pkg, "spec")
    asb._write_state(sh, {"status": "booting", "pid": 4242})
    seen, downs = [], []
    real_read = asb._read_state

    def read(p):
        seen.append(1)
        if len(seen) == 3:
            asb._write_state(sh, {**real_read(sh), "status": "ready", "sock": "/tmp/none"})
        return real_read(p)

    monkeypatch.setattr(asb, "_read_state", read)
    monkeypatch.setattr(asb, "_pid_alive", lambda pid: True)
    monkeypatch.setattr(asb, "_down_main", lambda p: downs.append(real_read(p)["status"]) or 0)
    asb._reap_shadow(sh, poll=0)
    assert downs == ["ready"] and not sh.parent.exists()


def test_drop_is_detached_by_default(tmp_path, monkeypatch):
    monkeypatch.setattr(asb, "_DETACH_REAP", True)
    spawned = []
    monkeypatch.setattr(asb.subprocess, "Popen", lambda argv, **kw: spawned.append((argv, kw)))
    asb._drop_shadow(tmp_path / ".shadow-x" / "package")
    (argv, kw), = spawned
    assert argv[-1] == "reap-shadow" and kw["start_new_session"] and kw["env"][asb._REAPER_ENV] == "1"
