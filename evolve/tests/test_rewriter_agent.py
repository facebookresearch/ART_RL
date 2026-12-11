# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""The rewriter-agent seam: the two CLI agents satisfy ``RewriterAgent``, the loop looks them up by
``EVOLVE_AGENT``, and an agent registered under a new name is the one a session runs."""

import inspect
import json
import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import evolve_codex as ec  # noqa: E402
from rewriter_agent import RewriterAgent  # noqa: E402
from tmax import layout  # noqa: E402

METHODS = sorted(
    name for name, value in vars(RewriterAgent).items() if callable(value) and not name.startswith("_")
)


def test_the_protocol_names_what_the_loop_asks_of_an_agent():
    assert METHODS == sorted(
        [
            "binary",
            "driver",
            "default_model",
            "authentication",
            "reads_role_file",
            "home_caches",
            "start_record",
            "continue_thread",
            "finish_record",
            "command",
            "cleanup",
            "session_id",
        ]
    )
    assert "name" in RewriterAgent.__annotations__


def test_codex_and_claude_are_registered_and_satisfy_it():
    assert list(ec.REWRITER_AGENTS) == ["codex", "claude"]
    for name, agent in ec.REWRITER_AGENTS.items():
        assert agent.name == name
        assert isinstance(agent, RewriterAgent)
        for method in METHODS:
            ours = inspect.signature(getattr(type(agent), method))
            theirs = inspect.signature(getattr(RewriterAgent, method))
            assert [(p.name, p.kind) for p in ours.parameters.values()] == [
                (p.name, p.kind) for p in theirs.parameters.values()
            ], (name, method)


def test_lookup_follows_evolve_agent_and_falls_back_to_codex(monkeypatch):
    monkeypatch.setattr(ec, "EVOLVE_AGENT", "claude")
    assert ec._agent() is ec.REWRITER_AGENTS["claude"]
    assert ec._agent("codex") is ec.REWRITER_AGENTS["codex"]
    # Every branch the registry replaced ran codex for any name but claude.
    assert ec._agent("unregistered") is ec.REWRITER_AGENTS["codex"]
    monkeypatch.setattr(ec, "EVOLVE_AGENT", "unregistered")
    assert ec._agent() is ec.REWRITER_AGENTS["codex"]
    with pytest.raises(ValueError, match=r"^EVOLVE_AGENT must be codex or claude, got 'unregistered'$"):
        ec._require_codex()


def test_the_interrupted_session_pruner_keeps_the_same_claude_caches():
    """``rewrite_workspace`` prunes the homes a stopped loop left behind, outside the seam, with
    its own copy of the caches (see ``evolve/rewriter_agent.py``). The two must agree."""
    import rewrite_workspace

    assert rewrite_workspace.CLAUDE_HOME_CACHES == ec.CLAUDE_HOME_CACHES


def test_a_name_cannot_be_taken_twice(monkeypatch):
    monkeypatch.setattr(ec, "REWRITER_AGENTS", dict(ec.REWRITER_AGENTS))
    codex = ec.REWRITER_AGENTS["codex"]
    ec.register_rewriter_agent(codex)  # the same object again is fine
    with pytest.raises(ValueError, match="already registered"):
        ec.register_rewriter_agent(ec.CodexAgent())


class FakeAgent:
    """A CLI that reads its prompt and exits, recording what the loop asked of it."""

    name = "fake"

    def __init__(self, bin_path: Path):
        self.bin_path = bin_path
        self.calls = []
        self.threads = 0

    def binary(self):
        return self.bin_path

    def driver(self):
        return "fake-driver"

    def default_model(self):
        return "fake-model"

    def authentication(self):
        return "fake-auth"

    def reads_role_file(self):
        return False

    def home_caches(self):
        return frozenset({"scratch"})

    def start_record(self, meta):
        # A fresh id per session: a resumed record carrying the first one can then only come
        # from continue_thread.
        self.threads += 1
        meta["fake_thread"] = f"t-{self.threads}"
        self.calls.append(("start_record", meta["fake_thread"]))

    def continue_thread(self, meta, sd, resumes):
        meta["fake_thread"] = json.loads(resumes.meta.read_text())["fake_thread"]

    def finish_record(self, meta, sd):
        meta["fake_finished"] = True

    def command(self, run, cwd, *, resume, routed):
        self.calls.append(("command", resume, routed))
        script = "import sys; sys.stdin.read(); print('{}')"
        return [sys.executable, "-c", script], dict(os.environ), None

    def cleanup(self, sd):
        self.calls.append(("cleanup", sd.path.name))

    def session_id(self, sd):
        return json.loads(sd.meta.read_text())["fake_thread"]


def test_a_registered_agent_runs_the_session(monkeypatch, tmp_path):
    root = layout.Root(tmp_path / "root")
    root.bin.mkdir(parents=True)
    fake = FakeAgent(root.bin / "fake")
    fake.bin_path.write_text("#!/bin/sh\n")
    monkeypatch.setenv("TRL_BASE", str(root.path))
    monkeypatch.setattr(ec, "REWRITER_AGENTS", dict(ec.REWRITER_AGENTS))
    monkeypatch.setattr(ec, "EVOLVE_AGENT", "fake")
    monkeypatch.setattr(ec, "MODEL_BY_KIND", {})
    monkeypatch.setattr(ec, "CLAUDE_REFUSAL_ROUTE", False)
    monkeypatch.setattr(ec, "SAFEGUARD_ROUTE", False)
    monkeypatch.setattr(ec, "LOCAL_HARNESS", False)
    ec.register_rewriter_agent(fake)
    assert isinstance(fake, RewriterAgent)

    ec._require_codex()
    assert ec._agent_bin() == fake.bin_path
    assert ec._authentication() == "fake-auth"

    rw = root.evolution.task("task-f").rewrite("harder")
    rw.package.mkdir(parents=True)
    (rw.package / "AGENTS.md").write_text("# Role\n")
    with ec.session(rw, "agent", timeout=30) as first:
        (first.dir.codex_home / "scratch").mkdir()
        (first.dir.codex_home / "kept").mkdir()
        assert ec._run_codex(first, rw.package, "JOB").returncode == 0
    meta = json.loads(first.dir.meta.read_text())
    assert (meta["agent"], meta["driver"], meta["model"], meta["authentication"]) == (
        "fake",
        "fake-driver",
        "fake-model",
        "fake-auth",
    )
    assert meta["fake_thread"] == "t-1" and meta["fake_finished"] is True
    assert first.dir.prompt.read_text().startswith("# Role")  # it does not read AGENTS.md itself
    assert not (first.dir.codex_home / "scratch").exists()
    assert (first.dir.codex_home / "kept").exists()
    assert ec._session_id(first.dir) == "t-1"

    with ec.session(rw, "repair", timeout=30, resumes=first.dir) as second:
        ec._run_codex(second, rw.package, "AGAIN", resume=ec._session_id(first.dir))
    assert json.loads(second.dir.meta.read_text())["fake_thread"] == "t-1"
    assert fake.threads == 2  # the second session was stamped, then given the first's thread
    assert fake.calls == [
        ("start_record", "t-1"),
        ("command", None, False),
        ("cleanup", first.dir.path.name),
        ("start_record", "t-2"),
        ("command", "t-1", False),
        ("cleanup", second.dir.path.name),
    ]
    ec.drain_cache_cleanup(root.path)
