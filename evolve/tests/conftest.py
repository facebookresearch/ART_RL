# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Keep this suite independent of the RL training stack and the Daytona SDK.

The modules under test are stdlib (plus pyarrow) and import the ``tmax`` and
``harness`` packages, never the backbone. harness/__init__.py imports the model
adapters and the agent modules, so the ``harness`` package levels are replaced
by empty packages whose __path__ points at the real directories, so
``from harness.agents.spec import AgentTask`` still loads the real spec.py; the
Daytona agent module, which needs the SDK, is replaced by one whose boot raises
-- the tests that reach it replace boot_agent_sandbox with a fake.
"""
from __future__ import annotations

import sys
import types
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]  # <checkout>

# Task packages the tests read as data (their tests/test_outputs.py is not a test of this suite).
collect_ignore_glob = ["fixtures/*"]


def _stub(name: str, path: Path | None, **attrs) -> types.ModuleType:
    if name in sys.modules:
        return sys.modules[name]
    mod = types.ModuleType(name)
    if path is not None:
        mod.__path__ = [str(path)]
    for key, value in attrs.items():
        setattr(mod, key, value)
    sys.modules[name] = mod
    parent, _, leaf = name.rpartition(".")
    if parent:
        setattr(sys.modules[parent], leaf, mod)
    return mod


def _no_daytona(*_a, **_k):
    raise RuntimeError(
        "no Daytona SDK on this host; a test that boots must replace boot_agent_sandbox"
    )


def _torchless() -> None:
    root = str(_ROOT)
    if root not in sys.path:
        sys.path.insert(0, root)
    _stub("harness", _ROOT / "harness")
    _stub("harness.agents", _ROOT / "harness/agents")
    _stub(
        "harness.agents.claude_code",
        None,
        boot_agent_sandbox=_no_daytona,
    )


_torchless()


import pytest  # noqa: E402


@pytest.fixture(autouse=True)
def _no_container_from_a_session(monkeypatch):
    """A session starts its package's container (evolve_codex._sandbox_boot).
    Tests that drive _run_codex never get a real one; the test of the boot
    itself restores the function it needs."""
    ec = sys.modules.get("evolve_codex")
    if ec is not None and hasattr(ec, "_sandbox_boot"):
        monkeypatch.setattr(ec, "_sandbox_boot", lambda pkg: None)



@pytest.fixture(autouse=True)
def _pinned_session_deadline(monkeypatch):
    """Prompts name the wall-clock minute a session ends. Two prompts a test
    compares can be built either side of a minute boundary, so the deadline
    is computed from a fixed clock."""
    for name in ("rewriter_v2new", "evolve_codex"):
        mod = sys.modules.get(name)
        if mod is None or not hasattr(mod, "_budget"):
            continue

        def pinned(timeout, real=mod._budget, clock=mod.time):
            with pytest.MonkeyPatch.context() as mp:
                mp.setattr(clock, "time", lambda: 1_800_000_000.0)
                return real(timeout)

        monkeypatch.setattr(mod, "_budget", pinned)


@pytest.fixture(autouse=True)
def _fixed_rewrite_budget(monkeypatch):
    """A day per rewrite unless a test sets its own. Derived, the budget comes
    from whatever mix and runs the root holds and is cached per process for
    ten minutes: a test with a few-row mix left ~112s behind, and every later
    test that reached a deadline check failed it."""
    monkeypatch.setenv("EVOLVE_REWRITE_BUDGET_SEC", "86400")


@pytest.fixture(scope="session", autouse=True)
def _tmux_off_the_default_socket():
    """A bare `tmux` from any test reaches a socket of this run's own, never
    $TMUX or /tmp/tmux-$UID/default, where the hub and other sessions run.
    A test that starts a server still binds it with -S (test_fast_replay)."""
    import os
    import shutil
    import subprocess
    import tempfile

    directory = Path(tempfile.mkdtemp(prefix="tt-tmux-", dir="/tmp"))
    socket = directory / f"tmux-{os.getuid()}" / "default"
    with pytest.MonkeyPatch.context() as mp:
        for key in ("TMUX", "TMUX_PANE"):
            mp.delenv(key, raising=False)
        mp.setenv("TMUX_TMPDIR", str(directory))
        try:
            yield directory
        finally:
            if shutil.which("tmux") and socket.is_socket():
                subprocess.run(
                    ["tmux", "-S", str(socket), "kill-server"], capture_output=True
                )
            shutil.rmtree(directory, ignore_errors=True)
