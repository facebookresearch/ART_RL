# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Slowness fix 4 (both default off): EVOLVE_SANDBOX_READY_WAIT waits, bounded, for the
declared healthcheck and supervisord's programs before ./sandbox grades; EVOLVE_VERIFIER_SERVICE_RETRY tells the
blind verifier to retry service probes and holds its tests to it with grader_checks C5."""

from __future__ import annotations

import asyncio
import sys
import textwrap
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import agent_sandbox as asb  # noqa: E402
import grader_checks as gc  # noqa: E402
import rewriter_v2new as rv  # noqa: E402


class _Sb:
    def __init__(self, outs, hc_rcs=()):
        self.outs, self.hc_rcs, self.calls = list(outs), list(hc_rcs), []

    async def exec(self, cmd, check=False, timeout=None):
        self.calls.append(cmd)
        if cmd == asb._SUPERVISOR_PROBE:
            return 0, self.outs.pop(0) if len(self.outs) > 1 else self.outs[0], ""
        return (self.hc_rcs.pop(0) if len(self.hc_rcs) > 1 else self.hc_rcs[0]), "", ""


async def _nosleep(_s):
    return None


def _wait(sb, md, budget=60):
    return asyncio.run(asb._await_ready(sb, md, budget, sleep=_nosleep))


def test_no_supervisor_no_healthcheck_returns_at_once():
    sb = _Sb(["__NO_SUPERVISOR__\n"])
    rec = _wait(sb, {})
    assert rec["supervisor"] is None and "healthcheck" not in rec and len(sb.calls) == 1


def test_waits_while_a_program_is_starting():
    starting = "appdb RUNNING pid 1\nappserver STARTING\n"
    sb = _Sb([starting, starting, "appdb RUNNING pid 1\nappserver RUNNING pid 2\n"])
    rec = _wait(sb, {})
    assert rec["supervisor"] == "settled" and len(sb.calls) == 3


def test_supervisord_not_answering_yet_is_waited_for():
    sb = _Sb(["unix:///var/run/supervisor.sock no such file\n", "app RUNNING pid 3\n"])
    assert _wait(sb, {})["supervisor"] == "settled"


def test_bound_is_kept_and_nothing_raises():
    sb = _Sb(["app BACKOFF Exited too quickly\n"])
    rec = _wait(sb, {}, budget=0)
    assert rec["supervisor"].startswith("app BACKOFF") and len(sb.calls) == 1


def test_healthcheck_polled_until_it_passes():
    sb = _Sb(["__NO_SUPERVISORD__\n"], hc_rcs=[1, 1, 0])
    rec = _wait(sb, {"healthcheck": {"command": "curl -sf localhost:8080"}})
    assert rec["healthcheck"] == "passed" and sb.calls.count("curl -sf localhost:8080") == 3


def test_ready_budget_off_by_default(monkeypatch):
    monkeypatch.delenv(asb.READY_ENV, raising=False)
    assert asb._ready_budget() == 0.0
    monkeypatch.setenv(asb.READY_ENV, "90")
    assert asb._ready_budget() == 90.0


def _pkg(root: Path, test_py: str) -> Path:
    (root / "tests").mkdir(parents=True)
    (root / "tests" / "test_outputs.py").write_text(textwrap.dedent(test_py))
    return root


ONCE = """
import subprocess, time, requests
def run(cmd):
    return subprocess.run(cmd, shell=True, capture_output=True, text=True)
def test_health_once():
    r = run('curl -s http://localhost/health')
    assert 'ok' in r.stdout
def test_requests_once():
    assert requests.get('http://localhost:8080/').status_code == 200
def test_file():
    assert open('/app/out.txt').read()
"""
RETRY = """
import subprocess, time, socket
def wait_port(port, bound=60):
    end = time.time() + bound
    while time.time() < end:
        try:
            socket.create_connection(('localhost', port), 1).close()
            return True
        except OSError:
            time.sleep(1)
    return False
def test_port():
    assert wait_port(8080)
    s = socket.create_connection(('localhost', 8080))
def test_curl_retry():
    r = subprocess.run('curl -s --retry 10 --retry-connrefused http://localhost/', shell=True)
def test_loop():
    for _ in range(30):
        r = subprocess.run(['supervisorctl', 'status', 'app'], capture_output=True, text=True)
        if 'RUNNING' in r.stdout:
            break
        time.sleep(2)
"""


def test_c5_flags_single_probes_only(tmp_path):
    found = {name for _f, _l, name, _s in gc.service_tests(_pkg(tmp_path / "a", ONCE))}
    assert found == {"test_health_once", "test_requests_once"}
    assert gc.service_tests(_pkg(tmp_path / "b", RETRY)) == []


def test_c5_ignores_what_the_parent_already_had(tmp_path):
    pkg, parent = _pkg(tmp_path / "pkg", ONCE), _pkg(tmp_path / "parent", ONCE)
    assert gc.c5_hits(pkg, parent) == []
    assert len(gc.c5_hits(pkg, None)) == 2 and gc.c5_hits(pkg, None)[0].startswith("C5: tests/test_outputs.py:")


def test_c5_not_in_default_hits(tmp_path):
    pkg = _pkg(tmp_path / "pkg", ONCE)
    assert not any(h.startswith("C5") for h in gc.hits(pkg, None))
    assert any(h.startswith("C5") for h in gc.hits(pkg, None, checks=("C5",)))


def test_service_retry_flag(monkeypatch):
    monkeypatch.delenv(gc.SERVICE_RETRY_ENV, raising=False)
    assert not gc.service_retry_enabled()
    monkeypatch.setenv(gc.SERVICE_RETRY_ENV, "1")
    assert gc.service_retry_enabled()
    monkeypatch.setenv(gc.SERVICE_RETRY_ENV, "yes")
    with pytest.raises(ValueError):
        gc.service_retry_enabled()


def test_verifier_checks_follow_both_flags(monkeypatch):
    for c1, service, want in ((False, "0", ()), (True, "0", ("C1",)), (False, "1", ("C5",)), (True, "1", ("C1", "C5"))):
        monkeypatch.setenv(gc.SERVICE_RETRY_ENV, service)
        assert rv._verifier_checks(c1) == want


def test_verifier_prompt_gets_the_rule_only_when_on(monkeypatch, tmp_path):
    seed = tmp_path / "seed"
    pkg = tmp_path / "pkg"
    vpkg = tmp_path / "vpkg"
    for d in (seed, pkg, vpkg):
        (d / "tests").mkdir(parents=True)
        (d / "instruction.md").write_text("Do it.\n")
    task = {"solve_sh": "echo hi\n", "test_state_py": "def test_a():\n    assert 1\n"}
    fmap = {"test_state_py": "tests/test_outputs.py", "solve_sh": "solution/solve.sh"}
    monkeypatch.setattr(rv.ec, "_checked_behaviours", lambda *a: False)
    monkeypatch.delenv(gc.SERVICE_RETRY_ENV, raising=False)
    off = rv._verifier_prompt(task, fmap, seed, pkg, vpkg)
    monkeypatch.setenv(gc.SERVICE_RETRY_ENV, "1")
    on = rv._verifier_prompt(task, fmap, seed, pkg, vpkg)
    assert rv._VERIFIER_SERVICE_RETRY not in off and on == off + rv._VERIFIER_SERVICE_RETRY


def test_service_final_raises_on_a_single_probe(tmp_path, monkeypatch):
    class _Rw:
        path = tmp_path / "rw"
        package = tmp_path / "rw" / "package"
    _pkg(_Rw.package, ONCE)
    seed = _pkg(tmp_path / "seed", "def test_a():\n    pass\n")
    gate = {}
    with pytest.raises(RuntimeError, match="as collected"):
        rv._service_final(_Rw, {}, seed, gate)
    assert len(gate["final_c5"]) == 2
    rv._service_final(_Rw, {}, _pkg(tmp_path / "same", ONCE), {})  # the parent already had them: no hit
