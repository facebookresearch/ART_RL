#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Claude Code PreToolUse hook: a long ./sandbox command waits for itself.

EVOLVE_SANDBOX_LONG_WAIT=<seconds> (off when unset). A Bash call times out at
600 s, so a check, oracle or reset that runs longer was moved to the
background and the session then slept and polled for it (365 author
waits ended at that cap). With the flag, evolve_codex raises the CLI's ceiling
(BASH_MAX_TIMEOUT_MS) and installs this hook, which gives a ./sandbox
check/oracle/grade/reset/up, or an exec whose own --timeout is longer than
600 s, a timeout of the flag's value, and holds every other Bash call to the
600 s it had. stdlib only; reads the tool call on stdin and prints the
replacement input, or nothing when the call is left as it is.
"""

from __future__ import annotations

import json
import os
import re
import sys

ENV = "EVOLVE_SANDBOX_LONG_WAIT"
CLI_CAP_MS = 600_000
# A ./sandbox call by path (./sandbox, /abs/.../sandbox) at a command
# position; `pgrep -f "sandbox oracle"` and similar mentions do not match.
_LONG = re.compile(r"(?:^|[\s;&|(])(?:\./|/\S*/)sandbox\s+(check|oracle|grade|reset|up)\b")
_EXEC = re.compile(r"(?:^|[\s;&|(])(?:\./|/\S*/)sandbox\s+exec\b")
_EXEC_TIMEOUT = re.compile(r"--timeout[ =](\d+)")


def wait_ms() -> int:
    try:
        return max(0, int(float(os.environ.get(ENV, "0")) * 1000))
    except ValueError:
        return 0


def long_timeout_ms(command: str, ceiling_ms: int) -> int | None:
    """The timeout a long ./sandbox command gets, or None for any other."""
    if _LONG.search(command):
        return ceiling_ms
    if _EXEC.search(command):
        secs = [int(s) for s in _EXEC_TIMEOUT.findall(command)]
        if secs and max(secs) * 1000 > CLI_CAP_MS - 60_000:
            # exec's own deadline plus room for the round trip, within the ceiling.
            return min(ceiling_ms, (max(secs) + 120) * 1000)
    return None


def decide(tool_input: dict, ceiling_ms: int) -> dict | None:
    """The replacement tool input, or None to leave the call as it is."""
    if ceiling_ms <= CLI_CAP_MS:
        return None
    command = str(tool_input.get("command") or "")
    asked = tool_input.get("timeout")
    want = None if tool_input.get("run_in_background") else long_timeout_ms(command, ceiling_ms)
    if want is not None:
        new = want
    elif isinstance(asked, (int, float)) and asked > CLI_CAP_MS:
        new = CLI_CAP_MS
    else:
        return None
    if asked == new:
        return None
    return {**tool_input, "timeout": int(new)}


def main() -> int:
    try:
        event = json.load(sys.stdin)
    except (ValueError, OSError):
        return 0
    if event.get("tool_name") != "Bash":
        return 0
    updated = decide(event.get("tool_input") or {}, wait_ms())
    if updated is not None:
        json.dump(
            {
                "hookSpecificOutput": {
                    "hookEventName": "PreToolUse",
                    "permissionDecision": "allow",
                    "updatedInput": updated,
                }
            },
            sys.stdout,
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
