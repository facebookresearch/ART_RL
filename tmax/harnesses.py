# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""The agent harnesses a tmax rollout can run under, and what each one needs.

A run picks one with ``TMAX_AGENT`` (training and validation) and may give
validation its own with ``SWE_EVAL_AGENT``; a row's ``metadata.agent`` overrides
both for that row, so one eval file can pair each task with several harnesses.
A harness's name is also the name its agent is registered under and the name in
row ids and metric keys.

Everything the rollouter does differently per harness is a field of its
``HarnessSpec`` here, so the rollouter itself names no harness. Kept free of the
rollouter's imports so data tools can validate names without loading the
training stack.
"""

from __future__ import annotations

import functools
import importlib
import os
import re
from dataclasses import dataclass

__all__ = [
    "DEFAULT_HARNESS",
    "HARNESSES",
    "HarnessSpec",
    "NAME_RE",
    "OPENHANDS_MIN_MEM_GB",
    "resolve_harness",
]


# Names that rows, sets and harnesses may use: they become parts of row ids and
# metric keys.
NAME_RE = re.compile(r"[A-Za-z0-9_.-]+")


@dataclass(frozen=True)
class HarnessSpec:
    name: str
    """Harness name = registered agent name (``harness/agents/spec.py``)."""

    module: str
    """Module whose import registers the agent."""

    drives_tmux: bool = True
    """It runs the task through tmux, so an image without tmux is a finding."""

    serves_http: bool = False
    """It runs inside the sandbox and dials ``adapter.url``, so the adapter must
    serve HTTP; the others call ``adapter.complete`` in-process."""

    min_mem_gb: int = 0
    """Memory floor (GiB) its own runtime needs; a row's sandbox boots with
    ``max(declared, min_mem_gb)``. 0 = the row's own value."""

    strict_rules: bool = False
    """It implements the strict format/opening/truncation rules
    (``TMaxRollouter.Config.strict_*``)."""

    def boot_mem_gb(self, declared: int | None) -> int | None:
        """The memory a row declaring ``declared`` GiB boots with under this
        harness."""
        if self.min_mem_gb <= 0:
            return declared
        return max(declared or 0, self.min_mem_gb)

    def boot_dockerfile(
        self, dockerfile: str | None, image: str, *, network_blocked: bool
    ) -> str | None:
        """The Dockerfile a row's agent sandbox boots from under this harness.

        A harness installed into the sandbox (``harness/agents/installed.py``)
        cannot install at run time when the row gives the agent no network, so
        its install is baked into the row's image (its Dockerfile, else
        ``FROM image``): Daytona builds with network, and the agent still runs
        without it. Any other row or harness boots from ``dockerfile`` as is."""
        if not network_blocked:
            return dockerfile
        from harness.agents.installed import install_layer

        layer = install_layer(self.name)
        if not layer:
            return dockerfile
        return (dockerfile or f"FROM {image}\n").rstrip("\n") + "\n" + layer


_AGENTS = "harness.agents"

# OpenHands' own runtime (app, action server, Jupyter kernel gateway) needs
# 2-3 GB before the task does anything. Measured in the 2026-11-15 smoke
# (TB2.1 log-summary-date-ranges, TB4 risk-scorer-replay):
#   - 2.00 GB, pinned at a 2 GB row's limit; the sandbox was lost mid-run;
#   - 2.66 GB on a 4 GB row, in a run that crashed at startup (before the
#     HOME fix), i.e. the runtime alone;
#   - 3.09 GB on a 4 GB row over a full 30-iteration graded run.
# This gives OpenHands more memory than the other harnesses get on the same row.
OPENHANDS_MIN_MEM_GB = int(os.environ.get("TMAX_OPENHANDS_MIN_MEM_GB", "4"))

HARNESSES: dict[str, HarnessSpec] = {
    spec.name: spec
    for spec in (
        HarnessSpec(
            "terminus", f"{_AGENTS}.terminus", drives_tmux=True, strict_rules=True
        ),
        HarnessSpec("miniswe", f"{_AGENTS}.miniswe", drives_tmux=False),
        HarnessSpec(
            "claude_code_terminal",
            f"{_AGENTS}.claude_code_terminal",
            drives_tmux=False,
            serves_http=True,
        ),
        HarnessSpec(
            "openhands",
            f"{_AGENTS}.openhands",
            drives_tmux=False,
            serves_http=True,
            min_mem_gb=OPENHANDS_MIN_MEM_GB,
        ),
    )
}

DEFAULT_HARNESS = "terminus"


@functools.cache
def resolve_harness(name: str) -> HarnessSpec:
    """The spec of harness ``name``, its agent registered (importing the module
    that registers it). Only the harnesses listed above run a tmax rollout: an
    agent registered for another example (swe_r2e's ``claude_code``,
    ``host_loop``) is not one, and naming it raises ValueError."""
    from harness.agents.spec import get_agent

    spec = HARNESSES.get(name)
    if spec is None:
        raise ValueError(
            f"unknown tmax harness {name!r}; expected one of {sorted(HARNESSES)}"
        )
    importlib.import_module(spec.module)
    get_agent(spec.name)
    return spec
