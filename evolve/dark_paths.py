# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Instruction <-> verifier drift, as flags not verdicts.

``audit`` lists the paths a verifier checks that neither the instruction nor
the Dockerfile reveals (dark paths), and whether the instruction names the
verifier itself. feedback_loop compares a rewrite's dark paths with its
input's. verifier_literals catches the same defect for literals.
"""
from __future__ import annotations

import re
from pathlib import Path

# Paths an agent does not have to discover, because every environment has them.
UNIVERSAL_PATHS = {
    "/tmp", "/var/tmp", "/dev/null", "/dev/stdout", "/dev/stderr", "/etc/passwd",
    "/etc/group", "/etc/hosts", "/etc/hostname", "/etc/resolv.conf", "/root",
    "/home", "/usr/bin", "/usr/local/bin", "/var/log", "/proc", "/etc/os-release",
}

PATH_RE = re.compile(
    r'["\'](/(?:app|home|tmp|etc|var|opt|usr|data|srv|root|workspace)[^"\'\s]*)["\']')
VERIFIER_PATH_RE = re.compile(
    r"(^|[\s`'\"(/])tests/(test\.sh|test_[\w-]+\.py)|/oracle/|\btest_state\.py\b")


def audit(task: dict) -> dict:
    """Both directions of instruction<->verifier drift, as flags not verdicts."""
    instruction, tests = task["instruction"], task["test_state_py"]
    env = task["dockerfile"]
    dark = []
    for p in {p.rstrip("/") for p in PATH_RE.findall(tests)}:
        if p in instruction or p in env:
            continue
        # A path every Unix has is not a hidden requirement. Flagging /tmp as
        # undiscoverable rejected otherwise sound tasks, two of every three the
        # audit turned down.
        if p in UNIVERSAL_PATHS:
            continue
        anc = Path(p)
        visible = False
        while not visible and anc.parent != anc:
            anc = anc.parent
            if str(anc) == "/":
                break
            if str(anc) in instruction or str(anc) in env:
                rest = Path(p).relative_to(anc).parts
                visible = all(x in instruction or x in env for x in rest)
        if not visible:
            dark.append(p)
    leaks = []
    if VERIFIER_PATH_RE.search(instruction):
        leaks.append("instruction names the verifier path")
    return {"dark_paths": sorted(dark), "leaks": leaks}
