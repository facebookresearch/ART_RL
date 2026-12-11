# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""EVOLVE_RATE_ROBUST: the shared rate controller, and a smoke run of concurrent
rewriter sessions against a fake codex that enforces a per-window request limit the way the
provider gateway does ("rate limit exceeded ... N/L in W")."""

from __future__ import annotations

import json
import os
import stat
import sys
import textwrap
import threading
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import evolve_codex as ec  # noqa: E402
import rate_gate  # noqa: E402
from tmax import layout  # noqa: E402


class _Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t

    def sleep(self, s):
        self.t += s


def test_starts_beyond_the_per_minute_budget_are_staggered(tmp_path):
    c = _Clock()
    g = rate_gate.RateGate(tmp_path / "gate.json", starts_per_min=2, sleep=c.sleep, clock=c)
    assert g.wait_turn() == 0 and g.wait_turn() == 0
    waited = g.wait_turn()
    assert waited >= 60 - 1e-6  # third start waits for the oldest to leave the window


def test_a_rate_refusal_cools_every_session_down(tmp_path):
    c = _Clock()
    g = rate_gate.RateGate(tmp_path / "gate.json", starts_per_min=100, sleep=c.sleep, clock=c)
    other = rate_gate.RateGate(tmp_path / "gate.json", starts_per_min=100, sleep=c.sleep, clock=c)
    g.cool_down(45)
    assert other.wait_turn() >= 45  # a different worker honours the same cooldown


def test_zero_starts_per_min_turns_pacing_off_but_keeps_the_cooldown(tmp_path):
    c = _Clock()
    g = rate_gate.RateGate(tmp_path / "gate.json", starts_per_min=0, sleep=c.sleep, clock=c)
    assert all(g.wait_turn() == 0 for _ in range(100))
    g.cool_down(30)
    assert g.wait_turn() >= 30


def test_a_long_wait_never_bypasses_the_cooldown(tmp_path):
    """2026-11-20: waiters past max_wait_sec used to start all at once, cooldown or not."""
    c = _Clock()
    g = rate_gate.RateGate(tmp_path / "gate.json", starts_per_min=2, max_wait_sec=10, sleep=c.sleep, clock=c)
    g.cool_down(100)
    waited = g.wait_turn()
    assert waited >= 100 - 1e-6  # max_wait_sec=10 does not release it early


def test_a_long_queue_drains_at_the_start_rate_not_all_at_once(tmp_path):
    c = _Clock()
    g = rate_gate.RateGate(tmp_path / "gate.json", starts_per_min=2, max_wait_sec=1, sleep=c.sleep, clock=c)
    times = []
    for _ in range(6):
        g.wait_turn()
        times.append(c.t)
    for i in range(2, 6):  # any 3 consecutive starts span at least one window
        assert times[i] - times[i - 2] >= 60 - 1e-6


def test_a_starts_cap_in_the_state_file_lowers_every_sessions_pacing(tmp_path):
    c = _Clock()
    g = rate_gate.RateGate(tmp_path / "gate.json", starts_per_min=30, sleep=c.sleep, clock=c)
    guard = rate_gate.RateGate(tmp_path / "gate.json", starts_per_min=0, sleep=c.sleep, clock=c)
    guard.set_starts_cap(1)
    assert g.wait_turn() == 0
    assert g.wait_turn() >= 60 - 1e-6  # capped at 1/min though the session's own pacing is 30
    guard.set_starts_cap(None)
    assert all(g.wait_turn() == 0 for _ in range(20))
    assert rate_gate.effective_rate(0, {"starts_cap": 3}) == 3
    assert rate_gate.effective_rate(6, {"starts_cap": "bad"}) == 6


def test_each_provider_model_has_its_own_gate(tmp_path, monkeypatch):
    monkeypatch.setattr(ec, "RATE_ROBUST", True)
    monkeypatch.setattr(ec, "RATE_GATE_FILE", None)
    monkeypatch.setattr(ec, "RATE_GATE_DIR", str(tmp_path))
    monkeypatch.setattr(ec, "_rate_gates", {})
    monkeypatch.setattr(ec, "EVOLVE_AGENT", "claude")
    opus, sonnet = ec._rate_gate("opus"), ec._rate_gate("sonnet")
    assert opus is ec._rate_gate("opus") and opus.path != sonnet.path
    monkeypatch.setattr(ec, "EVOLVE_AGENT", "codex")
    codex = ec._rate_gate("gpt-5.6-sol")
    assert len({opus.path, sonnet.path, codex.path}) == 3
    assert opus.starts_per_min == ec.RATE_STARTS_PER_MIN
    # a rate refusal on one model cools down only that model's gate
    ec._provider_wait("provider_rate_limit", 0, opus)
    c = _Clock()
    c.t = __import__("time").time()
    other = rate_gate.RateGate(sonnet.path, starts_per_min=0, sleep=c.sleep, clock=c)
    assert other.wait_turn() == 0
    same = rate_gate.RateGate(opus.path, starts_per_min=0, sleep=c.sleep, clock=c)
    assert same.wait_turn() > 0


def test_one_explicit_gate_file_is_shared_by_every_model(tmp_path, monkeypatch):
    monkeypatch.setattr(ec, "RATE_ROBUST", True)
    monkeypatch.setattr(ec, "RATE_GATE_FILE", str(tmp_path / "one.json"))
    monkeypatch.setattr(ec, "_rate_gates", {})
    assert ec._rate_gate("opus") is ec._rate_gate("sonnet")


def test_no_gate_when_rate_robust_is_off(monkeypatch):
    monkeypatch.setattr(ec, "RATE_ROBUST", False)
    assert ec._rate_gate("opus") is None


def test_backoff_grows_and_is_capped_with_jitter():
    for n in range(8):
        w = rate_gate.backoff(n, 30, 900)
        assert 0.5 * min(30 * 2**n, 900) <= w <= 1.5 * min(30 * 2**n, 900)


def test_off_by_default_keeps_the_old_deterministic_wait(monkeypatch):
    monkeypatch.setattr(ec, "RATE_ROBUST", False)
    monkeypatch.setattr(ec, "PROVIDER_RESUME_SEC", 120)
    assert ec._provider_wait("provider_rate_limit", 1) == 240


FAKE_CODEX = textwrap.dedent(
    """\
    #!/usr/bin/env python3
    # Fake codex: each session needs REQS model requests; the host allows LIMIT requests per WIN seconds.
    import fcntl, json, os, sys, time
    home = os.environ["CODEX_HOME"]; lim = os.environ["FAKE_LIMIT_FILE"]
    LIMIT, WIN, REQS = int(os.environ["FAKE_LIMIT"]), float(os.environ["FAKE_WIN"]), int(os.environ["FAKE_REQS"])
    sys.stdin.read()
    prog = os.path.join(home, "progress"); done = int(open(prog).read()) if os.path.exists(prog) else 0
    while done < REQS:
        with open(lim, "a+") as f:
            fcntl.flock(f, fcntl.LOCK_EX); f.seek(0)
            now = time.time(); ts = [float(x) for x in f.read().split() if now - float(x) < WIN]
            ok = len(ts) < LIMIT
            if ok:
                ts.append(now)
            f.seek(0); f.truncate(); f.write(" ".join(map(str, ts)))
        if not ok:
            print(f"ERROR: rate limit exceeded: rate limit exceeded for u-0: {len(ts)+1}/{LIMIT} in {WIN}s", file=sys.stderr)
            sys.exit(1)
        done += 1; open(prog, "w").write(str(done))
        if done == 1:
            d = os.path.join(home, "sessions/2026/11/11"); os.makedirs(d, exist_ok=True)
            open(os.path.join(d, "rollout-a.jsonl"), "w").write(json.dumps({"type": "session_meta", "payload": {"id": "sid-" + os.path.basename(home)}}) + "\\n")
        time.sleep(0.05)
    print("done")
    """
)


def _smoke(tmp_path, monkeypatch, *, robust: bool, workers: int):
    fake = tmp_path / "codex"
    fake.write_text(FAKE_CODEX)
    fake.chmod(fake.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setenv("FAKE_LIMIT_FILE", str(tmp_path / "limit.txt"))
    monkeypatch.setenv("FAKE_LIMIT", "6")
    monkeypatch.setenv("FAKE_WIN", "2")
    monkeypatch.setenv("FAKE_REQS", "4")
    root = layout.Root(tmp_path / "root")
    monkeypatch.setenv("TRL_BASE", str(root.path))
    monkeypatch.setattr(ec, "_codex_bin", lambda: fake)
    monkeypatch.setattr(ec, "_codex_env", lambda sd: {**os.environ, "CODEX_HOME": str(sd.codex_home)})
    monkeypatch.setattr(ec, "RATE_ROBUST", robust)
    monkeypatch.setattr(ec, "PROVIDER_RESUMES", 8 if robust else 0)
    monkeypatch.setattr(ec, "PROVIDER_RESUME_SEC", 0.5)
    monkeypatch.setattr(rate_gate, "WINDOW_SEC", 2.0)
    monkeypatch.setattr(ec, "RATE_GATE_FILE", None)
    monkeypatch.setattr(ec, "RATE_GATE_DIR", str(tmp_path))
    monkeypatch.setattr(ec, "RATE_STARTS_PER_MIN", 3)
    monkeypatch.setattr(ec, "_rate_gates", {})
    results = {}

    def one(i):
        rw = root.evolution.task(f"task-{i}").rewrite("easier")
        rw.package.mkdir(parents=True, exist_ok=True)
        try:
            with ec.session(rw, "agent", timeout=120) as run:
                ec._run_codex(run, rw.package, "simplify it")
            results[i] = "ok"
        except ec.AgentSessionError as e:
            results[i] = e.failure_type

    threads = [threading.Thread(target=one, args=(i,)) for i in range(workers)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(300)
    return results


@pytest.mark.parametrize("robust", [False, True])
def test_smoke_a_burst_of_sessions_under_a_request_limit(tmp_path, monkeypatch, robust):
    workers = int(os.environ.get("RATE_SMOKE_WORKERS", "8"))
    res = _smoke(tmp_path, monkeypatch, robust=robust, workers=workers)
    ok = sum(v == "ok" for v in res.values())
    print(f"robust={robust} workers={workers} ok={ok} failed={workers - ok}")
    if robust:
        assert ok == workers
    else:
        assert ok < workers  # the burst does exceed the limit without the controller


CLAUDE_429 = json.dumps({
    "type": "result", "subtype": "success", "is_error": True, "num_turns": 11, "api_error_status": 429,
    "result": "API Error: Request rejected (429) - request limit was reached. rate limit exceeded: 1809/1800 in 600s",
})


def test_a_claude_rate_refusal_in_the_stdout_result_is_clear():
    noise = "Installing plugins...\nMarketplace already migrated\n"
    assert ec._clear_rate_limit(noise, CLAUDE_429)
    assert ec._clear_rate_limit(noise, '{"type":"system"}\n' + CLAUDE_429 + "\n")  # stream-json
    by_text = json.loads(CLAUDE_429)
    by_text.pop("api_error_status")
    assert ec._clear_rate_limit(noise, json.dumps(by_text))


def test_a_claude_session_that_merely_discusses_rate_limits_is_not_retried():
    ok = json.dumps({"type": "result", "is_error": False, "result": "I added a rate limit (429) to the server"})
    assert not ec._clear_rate_limit("", ok)
    other = json.dumps({"type": "result", "is_error": True, "api_error_status": 500, "result": "overloaded"})
    assert not ec._clear_rate_limit("", other)
    assert not ec._clear_rate_limit("", "not json at all, rate limit 429")
