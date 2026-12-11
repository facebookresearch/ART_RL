# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""EVOLVE_CLAUDE_REFUSAL_ROUTE: a Claude (Opus 5.5) policy refusal goes once,
unchanged, to the remote-API codex; inert for other agents and models."""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import evolve_codex as ec
import feedback_loop as fb
from tmax import layout

REFUSAL_TEXT = (
    "API Error: Claude Code is unable to respond to this request, which appears "
    "to violate our Usage Policy (https://www.anthropic.com/legal/aup)."
)


def _result(**kw) -> str:
    return json.dumps({"type": "result", "subtype": "success", "is_error": False, **kw})


@pytest.fixture
def root(monkeypatch, tmp_path):
    root = layout.Root(tmp_path / "root")
    root.bin.mkdir(parents=True)
    account = tmp_path / "account"
    account.mkdir()
    (account / ".credentials.json").write_text('{"token": "test"}')
    monkeypatch.setenv("TRL_BASE", str(root.path))
    monkeypatch.setenv("EVOLVE_CLAUDE_ACCOUNT_HOME", str(account))
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("EVOLVE_CODEX_EXTRA_CONFIG", "")
    monkeypatch.setattr(ec, "EVOLVE_AGENT", "claude")
    monkeypatch.setattr(ec, "CLAUDE_MODEL", "claude-opus-5-5")
    monkeypatch.setattr(ec, "CLAUDE_REFUSAL_ROUTE", True)
    monkeypatch.setattr(ec, "LOCAL_HARNESS", False)
    monkeypatch.setattr(ec, "SAFEGUARD_ROUTE", False)
    monkeypatch.setattr(ec, "ACCOUNT_HOME", None)
    monkeypatch.setattr(ec, "CODEX_DRIVER", "exec")
    monkeypatch.setattr(ec, "MODEL_BY_KIND", {})
    monkeypatch.setattr(ec, "WEB_SEARCH", "")
    monkeypatch.setattr(ec, "REMOTE_MODEL", "remote-model")
    monkeypatch.setattr(ec, "API_BASE", "http://127.0.0.1:1/v1")
    return root


def _fake_cli(path: Path, stdout: str, log: Path) -> None:
    path.write_text(
        f"#!{sys.executable}\n"
        "import json, sys\n"
        f"open({str(log)!r}, 'a').write(json.dumps({{'argv': sys.argv, 'stdin': sys.stdin.read()}}) + '\\n')\n"
        f"sys.stdout.write({stdout!r})\n"
    )
    path.chmod(0o755)


def _package(root: layout.Root, name: str):
    rw = root.evolution.task(name).rewrite("harder")
    rw.package.mkdir(parents=True, exist_ok=True)
    (rw.package / "AGENTS.md").write_text("# Role\nHarden the task.\n")
    return rw, rw.package


# --- detection ------------------------------------------------------------


def test_refusal_signals_are_detected():
    assert ec._is_claude_refusal(_result(stop_reason="refusal", result=""))
    assert ec._is_claude_refusal(_result(is_error=True, result=REFUSAL_TEXT))
    # stream-json: the closing result line.
    stream = json.dumps({"type": "assistant"}) + "\n" + _result(stop_reason="refusal")
    assert ec._is_claude_refusal(stream)


def test_a_safety_stop_counts_as_a_refusal():
    # A classifier withheld part of a turn; the session still ended with end_turn.
    assert ec._is_claude_refusal(_result(stop_reason="end_turn", safety_stops=1, result="I'll stop here."))
    assert not ec._is_claude_refusal(_result(stop_reason="end_turn", safety_stops=0, result="done"))
    rate = _result(is_error=True, api_error_status=429, safety_stops=1, result="API Error: Rate limit reached")
    assert not ec._is_claude_refusal(rate)


def test_discussing_safety_is_not_a_refusal():
    talk = "I checked the task against our Usage Policy and the API Error docs; done."
    assert not ec._is_claude_refusal(_result(result=talk, stop_reason="end_turn"))
    # The transcript is never read, only the closing result object.
    stream = json.dumps({"type": "assistant", "text": REFUSAL_TEXT}) + "\n" + _result(result="ok")
    assert not ec._is_claude_refusal(stream)
    assert not ec._is_claude_refusal("")


def test_rate_limit_is_not_a_refusal_and_refusal_is_not_a_rate_limit():
    rate = _result(is_error=True, api_error_status=429, result="API Error: Rate limit reached")
    assert not ec._is_claude_refusal(rate)
    assert ec._clear_rate_limit("", rate)
    assert not ec._clear_rate_limit("", _result(is_error=True, result=REFUSAL_TEXT))


# --- inert unless claude + Opus 5.5 + switch ------------------------------


def _meta(root, name, monkeypatch, **attrs):
    for key, value in attrs.items():
        monkeypatch.setattr(ec, key, value)
    rw, _pkg = _package(root, name)
    with ec.session(rw, "agent", timeout=10) as run:
        run.dir.stdout.write_text(_result(stop_reason="refusal"))
    meta = json.loads(run.dir.meta.read_text())
    available = ec.remote_fallback_available(rw)
    refused = ec.claude_refused(run.dir)
    ec.raise_if_refused(run.dir)  # a refusal-looking session is not stopped
    for key in ("started", "finished", "claude_session_id"):
        meta.pop(key, None)
    return meta, available, refused


@pytest.mark.parametrize(
    "attrs",
    [
        {"CLAUDE_REFUSAL_ROUTE": False},
        {"CLAUDE_MODEL": "claude-sonnet-5"},
        {"EVOLVE_AGENT": "codex"},
    ],
)
def test_inert_configurations_change_nothing(root, monkeypatch, attrs):
    meta, available, refused = _meta(root, "inert", monkeypatch, **attrs)
    assert not available and not refused
    assert "refused" not in meta and "harness" not in meta and "harness_reason" not in meta


def test_switch_off_meta_matches_the_inert_baseline(root, monkeypatch):
    """Off == today: the same record as a non-Opus run, which never routes."""
    off, *_ = _meta(root, "off", monkeypatch, CLAUDE_REFUSAL_ROUTE=False)
    sonnet, *_ = _meta(root, "sonnet", monkeypatch, CLAUDE_REFUSAL_ROUTE=True, CLAUDE_MODEL="claude-sonnet-5")
    off.pop("model"), sonnet.pop("model")
    assert off == sonnet


def test_opus_alias_is_matched(root, monkeypatch):
    monkeypatch.setattr(ec, "CLAUDE_MODEL", "opus")
    assert ec._claude_routing()


# --- routing ----------------------------------------------------------------


def test_refusal_is_routed_once_to_remote_codex_with_the_same_prompt(root, tmp_path):
    log = tmp_path / "calls.jsonl"
    _fake_cli(root.bin / "claude", _result(is_error=True, result=REFUSAL_TEXT), log)
    _fake_cli(root.bin / "codex", "{}\n", log)
    rw, pkg = _package(root, "route")

    with ec.session(rw, "agent", timeout=30) as first:
        ec._run_codex(first, pkg, "JOB TEXT")
    with pytest.raises(ec.ClaudeRefused):
        ec.raise_if_refused(first.dir)
    first_meta = json.loads(first.dir.meta.read_text())
    assert first_meta["refused"] is True and first_meta["agent"] == "claude"

    assert ec.remote_fallback_available(rw)
    ec.route_remote(rw, "claude_refusal")
    assert not ec.remote_fallback_available(rw)  # once
    try:
        with ec.session(rw, "agent", timeout=30) as second:
            ec._run_codex(second, pkg, "JOB TEXT")
    finally:
        ec.release_route(rw)
    meta = json.loads(second.dir.meta.read_text())
    assert meta["agent"] == "codex" and meta["model"] == "remote-model"
    assert meta["harness"] == "remote" and meta["harness_reason"] == "claude_refusal"
    assert "refused" not in meta and "claude_session_id" not in meta

    calls = [json.loads(line) for line in log.read_text().splitlines()]
    assert [Path(c["argv"][0]).name for c in calls] == ["claude", "codex"]
    # Unchanged prompt, byte for byte.
    assert calls[1]["stdin"] == calls[0]["stdin"]
    assert second.dir.prompt.read_bytes() == first.dir.prompt.read_bytes()
    argv = calls[1]["argv"]
    assert argv[0] == str(ec._codex_bin(local=False))
    assert "model_providers.oai.base_url=http://127.0.0.1:1/v1" in argv
    assert argv[-3:] == ["-m", "remote-model", "-"]
    # The role is already in the prompt; codex must not discover it again.
    assert "project_doc_max_bytes=0" in argv


def test_resume_of_a_routed_session_stays_on_remote_codex(root):
    rw, _pkg = _package(root, "resume")
    ec.route_remote(rw, "claude_refusal")
    try:
        with ec.session(rw, "agent", timeout=10) as first:
            pass
    finally:
        ec.release_route(rw)
    with ec.session(rw, "repair", timeout=10, resumes=first.dir) as resumed:
        assert resumed.meta["agent"] == "codex"
        assert resumed.meta["harness"] == "remote"
        assert resumed.meta["harness_reason"] == "claude_refusal"
        assert resumed.meta["model"] == "remote-model"


def test_feedback_loop_routes_a_refusal_once_and_a_remote_block_fails(root):
    rw, _pkg = _package(root, "fb")
    calls = []

    def run():
        calls.append(ec.routed_remote(rw))
        if len(calls) == 1:
            raise ec.ClaudeRefused("refused")
        raise ec.Filtered("blocked on the remote API")

    rec: dict = {}
    try:
        with pytest.raises(ec.Filtered):
            fb._remote_fallback(ec, rec, "t", rw, run)
    finally:
        ec.release_route(rw)
    assert calls == [False, True]  # one Claude session, one remote; no third
    assert rec["claude_refused"] == 1
    assert rec["harness"] == "remote" and rec["harness_reason"] == "claude_refusal"
    assert rec["cyber_filtered"] == 1  # the remote block


def test_feedback_loop_refusal_then_remote_success(root):
    rw, _pkg = _package(root, "fb-ok")
    calls = []

    def run():
        calls.append(1)
        if len(calls) == 1:
            raise ec.ClaudeRefused("refused")
        return {"ok": True}

    rec: dict = {}
    try:
        assert fb._remote_fallback(ec, rec, "t", rw, run) == {"ok": True}
    finally:
        ec.release_route(rw)
    assert len(calls) == 2 and "cyber_filtered" not in rec


def test_harder_refusal_skips_claude_retries(root):
    rw, _pkg = _package(root, "harder")
    calls = []

    def evolve_agentic(rewrite, task, job, *, deadline, **kw):
        calls.append(ec.routed_remote(rewrite))
        raise ec.ClaudeRefused("refused")

    import types

    fake = types.SimpleNamespace(**{k: getattr(ec, k) for k in dir(ec) if not k.startswith("__")})
    fake.evolve_agentic = evolve_agentic
    try:
        with pytest.raises(ec.Filtered):
            fb._evolve_retrying_the_filter(fake, {}, "t", rw, {}, None)
    finally:
        ec.release_route(rw)
    assert calls == [False, True]


# --- startup ----------------------------------------------------------------


def test_startup_fails_without_the_remote_codex(root):
    (root.bin / "claude").write_text("#!/bin/sh\n")
    with pytest.raises(RuntimeError, match="EVOLVE_CLAUDE_REFUSAL_ROUTE needs the remote-API codex"):
        ec._require_codex()
    (root.bin / "codex").write_text("#!/bin/sh\n")
    ec._require_codex()


def test_startup_fails_without_a_remote_key(root, monkeypatch):
    (root.bin / "claude").write_text("#!/bin/sh\n")
    (root.bin / "codex").write_text("#!/bin/sh\n")
    monkeypatch.delenv("OPENAI_API_KEY")
    monkeypatch.setattr(ec.llm, "ENV_FILE", root.path / "missing.env")
    with pytest.raises(RuntimeError, match="remote-API key"):
        ec._require_codex()


def test_startup_does_not_check_when_inert(root, monkeypatch):
    (root.bin / "claude").write_text("#!/bin/sh\n")
    monkeypatch.setattr(ec, "CLAUDE_MODEL", "claude-sonnet-5")
    ec._require_codex()
