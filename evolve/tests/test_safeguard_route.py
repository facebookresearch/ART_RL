# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""EVOLVE_SAFEGUARD_ROUTE: safeguard_blocked rows and local-CLI blocks go to the
remote API, once, unchanged."""

import json
import sys
import types
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import evolve_codex as ec
import evolve_ondella as eo
import feedback_loop as fb
from tmax import layout


@pytest.fixture
def routed(tmp_path, monkeypatch):
    local = tmp_path / "local-codex"
    local.write_text("#!/bin/sh\n")
    root = layout.Root(tmp_path / "root")
    monkeypatch.setenv("TRL_BASE", str(root.path))
    monkeypatch.setattr(ec, "LOCAL_HARNESS", True)
    monkeypatch.setattr(ec, "SAFEGUARD_ROUTE", True)
    monkeypatch.setattr(ec, "EVOLVE_AGENT", "codex")
    monkeypatch.setattr(ec, "ACCOUNT_HOME", None)
    monkeypatch.setattr(ec, "WEB_SEARCH", "")
    monkeypatch.setattr(ec, "CODEX_MODEL", "local-model")
    monkeypatch.setattr(ec, "REMOTE_MODEL", "remote-model")
    monkeypatch.setattr(ec, "API_BASE", "http://127.0.0.1:1/v1")
    monkeypatch.setenv("EVOLVE_CODEX_LOCAL_BIN", str(local))
    monkeypatch.setenv("EVOLVE_CODEX_EXTRA_CONFIG", "")
    monkeypatch.setenv("EVOLVE_CODEX_REMOTE_EXTRA_CONFIG", "model_provider=responses")
    rw = root.evolution.task("task-a").rewrite("easier")
    yield rw, local
    ec.release_route(rw)


def test_sessions_run_local_until_routed_and_resume_keeps_harness(routed):
    rw, local = routed
    with ec.session(rw, "agent", timeout=10) as first:
        assert first.meta["harness"] == "local"
        assert first.meta["model"] == "local-model"
    assert ec.remote_fallback_available(rw)
    ec.route_remote(rw)
    assert not ec.remote_fallback_available(rw)
    with ec.session(rw, "agent", timeout=10) as second:
        assert second.meta["harness"] == "remote"
        assert second.meta["model"] == "remote-model"
    with ec.session(rw, "repair", timeout=10, resumes=first.dir) as resumed:
        # A resume continues its thread where it started.
        assert resumed.meta["harness"] == "local"
    ec.release_route(rw)
    assert not ec.routed_remote(rw)


def test_remote_command_uses_the_pinned_cli_and_remote_provider(routed, tmp_path):
    _rw, local = routed
    local_cmd = ec._codex_cmd(tmp_path, "local-model", local=True)
    assert local_cmd[0] == str(local)
    assert not any("model_provider" in c for c in local_cmd)
    remote_cmd = ec._codex_cmd(tmp_path, "remote-model", local=False)
    assert remote_cmd[0] != str(local) and remote_cmd[0].endswith("/codex")
    assert "model_providers.oai.base_url=http://127.0.0.1:1/v1" in remote_cmd
    # The remote provider's extra config, which the local harness clears.
    assert "model_provider=responses" in remote_cmd
    assert remote_cmd[-3:] == ["-m", "remote-model", "-"]


def test_off_by_default_means_no_route(routed, monkeypatch):
    rw, _local = routed
    monkeypatch.setattr(ec, "SAFEGUARD_ROUTE", False)
    assert not ec.remote_fallback_available(rw)


class _Filtered(RuntimeError):
    pass


def _fake_ec(available=True):
    routed: list = []
    return types.SimpleNamespace(
        Filtered=_Filtered,
        CYBER_RETRIES=2,
        remote_fallback_available=lambda rw: available and not routed,
        route_remote=lambda rw: routed.append(rw),
        routed=routed,
    )


def test_local_block_goes_once_to_remote_and_succeeds():
    ec_ = _fake_ec()
    calls = []

    def run():
        calls.append(list(ec_.routed))
        if len(calls) == 1:
            raise _Filtered("local block")
        return {"ok": True}

    rec: dict = {}
    assert fb._remote_fallback(ec_, rec, "t", "rw", run) == {"ok": True}
    assert calls == [[], ["rw"]]  # second call ran after routing
    assert rec["harness"] == "remote" and rec["harness_reason"] == "local_filtered"
    assert rec["cyber_filtered"] == 1


def test_remote_block_fails_without_further_retries():
    ec_ = _fake_ec()
    calls = []

    def run():
        calls.append(1)
        raise _Filtered("blocked")

    rec: dict = {}
    with pytest.raises(_Filtered):
        fb._remote_fallback(ec_, rec, "t", "rw", run)
    assert len(calls) == 2
    assert rec["cyber_filtered"] == 2


def test_no_fallback_when_off_keeps_the_block():
    ec_ = _fake_ec(available=False)
    calls = []

    def run():
        calls.append(1)
        raise _Filtered("blocked")

    with pytest.raises(_Filtered):
        fb._remote_fallback(ec_, {}, "t", "rw", run)
    assert len(calls) == 1


def test_harder_with_route_skips_same_provider_retries():
    ec_ = _fake_ec()
    calls = []

    def evolve_agentic(rewrite, task, job, *, deadline, **kw):
        calls.append(list(ec_.routed))
        raise _Filtered("blocked")

    ec_.evolve_agentic = evolve_agentic
    rec: dict = {}
    with pytest.raises(_Filtered):
        fb._evolve_retrying_the_filter(ec_, rec, "t", "rw", {}, None)
    # One local attempt, one remote attempt; no CYBER_RETRIES on the local CLI.
    assert calls == [[], ["rw"]]


def test_harder_without_route_keeps_existing_retries():
    ec_ = _fake_ec(available=False)
    calls = []

    def evolve_agentic(rewrite, task, job, *, deadline, **kw):
        calls.append(1)
        raise _Filtered("blocked")

    ec_.evolve_agentic = evolve_agentic
    with pytest.raises(_Filtered):
        fb._evolve_retrying_the_filter(ec_, {}, "t", "rw", {}, None)
    assert len(calls) == ec_.CYBER_RETRIES + 1


def test_read_declared_collects_blocked_rows(tmp_path):
    mix = tmp_path / "mix.jsonl"
    rows = [
        {"metadata": {"instance_id": "a", "safeguard_blocked": True}},
        {"metadata": {"instance_id": "b", "safeguard_blocked": False}},
        {"metadata": {"instance_id": "c"}},
    ]
    mix.write_text("".join(json.dumps(r) + "\n" for r in rows))
    blocked: set = set()
    eo.read_declared(mix, blocked_out=blocked)
    assert blocked == {"a"}


def test_tagged_harder_already_remote_fails_after_one_remote_block():
    ec_ = _fake_ec()
    ec_.route_remote("rw")  # a safeguard_blocked row, routed at the start
    ec_.routed_remote = lambda rw: rw in ec_.routed
    calls = []

    def evolve_agentic(rewrite, task, job, *, deadline, **kw):
        calls.append(1)
        raise _Filtered("blocked on the remote API")

    ec_.evolve_agentic = evolve_agentic
    rec: dict = {}
    with pytest.raises(_Filtered):
        fb._evolve_retrying_the_filter(ec_, rec, "t", "rw", {}, None)
    # Exactly one remote session; no CODEX_CYBER_RETRIES on the side that blocked.
    assert len(calls) == 1
    assert rec["cyber_filtered"] == 1


def test_tagged_harder_already_remote_success_passes_through():
    ec_ = _fake_ec()
    ec_.route_remote("rw")
    ec_.routed_remote = lambda rw: rw in ec_.routed
    ec_.evolve_agentic = lambda rewrite, task, job, *, deadline, **kw: {"ok": 1}
    assert fb._evolve_retrying_the_filter(ec_, {}, "t", "rw", {}, None) == {"ok": 1}


class _RouteEC:
    def __init__(self, claude: bool, available: bool = True):
        self.claude, self.available, self.routed = claude, available, []

    def _claude_routing(self):
        return self.claude

    def remote_fallback_available(self, _rw):
        return self.available

    def route_remote(self, rw, reason=None):
        self.routed.append(rw)


def test_tagged_row_starts_remote_under_the_codex_route():
    ec_, rec = _RouteEC(claude=False), {}
    fb._route_safeguard_row(ec_, rec, {"safeguard_blocked": True}, "rw")
    assert ec_.routed == ["rw"]
    assert rec == {
        "safeguard_blocked": True,
        "harness": "remote",
        "harness_reason": "safeguard_blocked",
    }


def test_tagged_row_starts_on_claude_under_the_refusal_route():
    ec_, rec = _RouteEC(claude=True), {}
    fb._route_safeguard_row(ec_, rec, {"safeguard_blocked": True}, "rw")
    assert ec_.routed == [] and rec == {"safeguard_blocked": True}


def test_untagged_row_is_untouched():
    for claude in (False, True):
        ec_, rec = _RouteEC(claude=claude), {}
        fb._route_safeguard_row(ec_, rec, {}, "rw")
        assert ec_.routed == [] and rec == {}
