#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""What the evolve loop asks of the CLI agent that runs a rewrite session.

``EVOLVE_AGENT`` names the agent: ``codex``, the default, or ``claude``. ``evolve_codex.py``
implements both (``CodexAgent``, ``ClaudeCodeAgent``) and keeps them in its registry
(``evolve_codex.REWRITER_AGENTS``, ``register_rewriter_agent``).

A run has one agent, and a session may run another: a Claude run's sessions routed to the
remote API run codex. So the loop asks

- the *run's* agent (``_agent()``) for ``binary``, ``default_model``, ``authentication``,
  ``reads_role_file`` and ``session_id``. These therefore have to cover sessions another agent
  ran for this run: ``ClaudeCodeAgent.session_id`` reads a routed codex session's transcript,
  and the run agent's ``reads_role_file`` decides whether the role goes into a routed session's
  prompt;
- the *session's* agent (``_agent(session's agent)``) for ``driver``, ``home_caches``,
  ``start_record``, ``continue_thread``, ``finish_record``, ``command`` and ``cleanup``.

This is what the branches it replaced did, so a routed session's record is unchanged.

Branches that still compare the name, deliberately:
- the routing policy around the agents, in ``evolve_codex.py``: ``_claude_routing``,
  ``_session_harness``, the ``claude_routed`` session in ``session``, the codex safeguard
  route, Claude's provider lanes, and ``claude_refused``;
- the session's name itself, as used by the failure type and the rate gate;
- pruning the private homes of sessions a stopped loop left behind, in
  ``evolve/rewrite_workspace.py`` (``_prune_interrupted_codex_homes``), which keeps its own
  copy of ``CLAUDE_HOME_CACHES``. Routing it through the registry would make
  ``rewrite_workspace`` import ``evolve_codex``, so it waits for a change of its own;
  ``evolve/tests/test_rewriter_agent.py`` holds the two copies together.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Protocol, runtime_checkable

if TYPE_CHECKING:
    from evolve_codex import SessionRun
    from tmax import layout

__all__ = ["RewriterAgent"]


@runtime_checkable
class RewriterAgent(Protocol):
    """One CLI the loop can run a rewrite session with, registered under ``name``."""

    name: str

    def binary(self) -> Path:
        """The CLI, under ``$TRL_BASE/bin``."""
        ...

    def driver(self) -> str:
        """How the CLI is driven, for the session record."""
        ...

    def default_model(self) -> str:
        """The model a session runs when nothing more specific names one."""
        ...

    def authentication(self) -> str:
        """Where the run's sessions take their credentials from, for the session record."""
        ...

    def reads_role_file(self) -> bool:
        """Whether the CLI finds the package's ``AGENTS.md`` by itself. When it does not, the
        role goes into the prompt."""
        ...

    def home_caches(self) -> frozenset[str] | None:
        """The entries of a session's private home pruned after the session, or None when
        everything outside ``sessions/`` is pruned."""
        ...

    def start_record(self, meta: dict) -> None:
        """Add this agent's fields to a new session's record."""
        ...

    def continue_thread(
        self, meta: dict, sd: layout.SessionDir, resumes: layout.SessionDir
    ) -> None:
        """Set session ``sd`` up to continue the thread that session ``resumes`` recorded."""
        ...

    def finish_record(self, meta: dict, sd: layout.SessionDir) -> None:
        """Add what the finished session reported to its record."""
        ...

    def command(
        self, run: SessionRun, cwd: Path, *, resume: str | None, routed: bool
    ) -> tuple[list[str], dict, str | None]:
        """The argv and environment that start the session over ``cwd``, or continue thread
        ``resume``, and the provider lane it runs on (None without lanes). ``routed`` is a
        session this agent runs for a run of another agent."""
        ...

    def cleanup(self, sd: layout.SessionDir) -> None:
        """Remove what the session's process must not leave behind, once it has exited."""
        ...

    def session_id(self, sd: layout.SessionDir) -> str:
        """The id of the thread session ``sd`` recorded, for a later session to continue."""
        ...
