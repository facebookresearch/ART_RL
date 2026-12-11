# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Pre-grade check of a baked verifier tree (``verifier_bake``).

With ``TMAX_VERIFIER_TREE_CHECK=1`` (off by default) a baked row's
/opt/tmax-verifier is hashed twice, the bake's own way (sha256 of the
``TREE_MANIFEST_PY`` manifest, what build.sh stores in /opt/tmax-verifier.sha256):

- at the start of the episode, after setup and before the agent's first command
  (``capture``), kept harness-side;
- right before the verifier runs (``judge``), compared with that value. Without a
  start value (a fresh verifier sandbox, a reference-solution run) the stored
  .sha256 is the reference instead, and a missing one counts as a changed tree.

Whether a row is baked comes from the row (its test.sh grades with the baked
interpreter), never from the sandbox, so deleting the stored hash does not turn
the check off. For a baked row a check that fails (no output, bad output,
nonzero exit) scores 0; an unbaked row is not checked.

The hash is computed by one Python program run with the baked interpreter (-I -B)
and nothing else in the sandbox (no sha256sum, tr or cut). Limit: an agent that
replaces that interpreter with one printing the start hash is not caught here;
closing that needs a hasher the agent cannot replace (a harness-uploaded static
binary), left for later.
"""

from __future__ import annotations

import logging
import os
import shlex
from collections.abc import Awaitable, Callable
from dataclasses import dataclass

from tmax.verifier_bake import TREE_MANIFEST_PY, VENV

logger = logging.getLogger(__name__)

ENV_FLAG = "TMAX_VERIFIER_TREE_CHECK"
TIMEOUT_SEC = 120
MISSING = "MISSING"

# The manifest function from the bake, then: sha256 of the manifest bytes and the
# stored hash (MISSING when absent), on one line.
_HASH_PY = (
    TREE_MANIFEST_PY.split('if __name__ == "__main__":')[0]
    + r'''
import hashlib, os, sys
root = sys.argv[1]
stored_path = root + ".sha256"
if os.path.exists(stored_path):
    with open(stored_path) as f:
        stored = "".join(f.read().split()) or "EMPTY"
else:
    stored = "MISSING"
if not os.path.isdir(root):
    print("TREE " + stored + " NOTREE")
else:
    print("TREE " + stored + " " + hashlib.sha256(manifest(root)).hexdigest())
'''
)


def enabled() -> bool:
    return os.environ.get(ENV_FLAG, "0") == "1"


def is_baked(tmax: dict) -> bool:
    """A row whose test.sh grades with the baked interpreter (verifier_bake writes
    its marker line into the Dockerfile only, so test.sh's call is the signal)."""
    return f"{VENV}/bin/python" in (tmax.get("test_sh") or "")


def check_command(venv: str = VENV) -> str:
    """``TREE <stored|MISSING> <computed|NOTREE>``, from the baked interpreter only."""
    return f"{shlex.quote(venv + '/bin/python')} -I -B -c {shlex.quote(_HASH_PY)} {shlex.quote(venv)}"


@dataclass(frozen=True)
class Reading:
    stored: str
    computed: str


class TreeCheckError(RuntimeError):
    """The check produced no usable reading."""


def parse(rc: int, stdout: str) -> Reading:
    lines = [ln.strip() for ln in (stdout or "").splitlines() if ln.strip()]
    if rc != 0 or not lines:
        raise TreeCheckError(f"verifier tree check rc={rc} output={stdout!r:.200}")
    parts = lines[-1].split()
    if len(parts) != 3 or parts[0] != "TREE":
        raise TreeCheckError(f"verifier tree check: malformed line {lines[-1]!r:.200}")
    return Reading(stored=parts[1], computed=parts[2])


Exec = Callable[[str], Awaitable[tuple[int, str]]]


def root_exec(sb) -> Exec:
    """(rc, stdout) of a root exec on a harness Sandbox."""

    async def run(cmd: str) -> tuple[int, str]:
        rc, out, _ = await sb.exec(cmd, user="root", check=False, timeout=TIMEOUT_SEC)
        return rc, out

    return run


async def capture(exec_: Exec, tmax: dict) -> str | None:
    """The start-of-episode hash of a baked row's tree, or None (flag off, unbaked
    row, or a failed reading -- logged; grading then falls back to the stored hash)."""
    if not (enabled() and is_baked(tmax)):
        return None
    rc, out = await exec_(check_command())
    return _start_value(rc, out, tmax)


def _start_value(rc: int, out: str, tmax: dict) -> str | None:
    try:
        reading = parse(rc, out)
    except TreeCheckError as e:
        logger.warning(f"[tmax] {tmax.get('task_id', '?')}: no start hash ({e})")
        return None
    if reading.computed == "NOTREE":
        logger.warning(f"[tmax] {tmax.get('task_id', '?')}: baked row without {VENV} at start")
        return None
    return reading.computed


def judge(rc: int, out: str, tmax: dict, start: str | None) -> str | None:
    """None when grading may go on, else the reason the episode scores 0.
    Only called for a baked row with the flag on."""
    try:
        reading = parse(rc, out)
    except TreeCheckError as e:
        return f"check_failed: {e}"
    if reading.computed == "NOTREE":
        return "tree_missing"
    if start is not None:
        if reading.computed != start:
            return f"changed since start ({start[:12]} -> {reading.computed[:12]})"
        return None
    if reading.stored == MISSING:
        return "stored hash missing"
    if reading.stored != reading.computed:
        return f"differs from stored ({reading.stored[:12]} -> {reading.computed[:12]})"
    return None
