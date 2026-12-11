# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""EVOLVE_HARDER_BOLD_GUARD (S6DBL; default off, needs EVOLVE_HARDER_BOLD): two gates on a
bold harder rewrite, each one revision turn, then accepted with the result recorded (rewriter_v2new, Gate BG).

Diagnosis of the 16 bold-arm starts that measured 0/12: in 11 one new test blocked every attempt while the reference
was far inside its limits and the students had passed every local check they could run before submitting; 4 were
budget walls, almost all the context limit. So:

V  failure visible: the passing attempts' final solutions (the ones the caller's replay uses) are replayed and then
   graded by ONLY what the student can see and run: the author's `Visible check:` lines in run/class.md (a visible
   check script, a measurement command the instruction states with its threshold, the deliverable on visible inputs
   at scale), run in place of tests/. At least one final must fail them and the reference must pass them.
X  context budget: the reference solution's whole worked attempt (the instruction, then each turn's commands and the
   terminal output the student would see, from the reference probe's transcript) must fit in CONTEXT_FRAC of the
   student's context. Tokens are estimated as the measurement records count them: fitted on 1283 graded passing
   attempts of 109 original c122s60 tasks (accumulated prompt tokens against the records' text; a turn's prompt holds
   the system prompt, the instruction and every earlier turn): S0 = 1698 tokens of system prompt, commands, outputs
   and instruction at 2.465 characters per token (the student's own text at 3.726; median error 11%).
"""

from __future__ import annotations

import json
import os
import re
import shlex
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable

ENV = "EVOLVE_HARDER_BOLD_GUARD"
CONTEXT_FRAC = float(os.environ.get("EVOLVE_HARDER_BOLD_GUARD_CONTEXT_FRAC", "0.6"))
# The fit above (evbtake_live/s6dbl_20261125-1030Z/v2/calib.json, split model).
SYSTEM_TOKENS = 1698
CHARS_PER_TOKEN = 2.465
VISIBLE_TIMEOUT_SEC = 600
MAX_FINALS = 8
_INFRA = frozenset({"daytona_error", "daytona_unavailable", "cancelled", "package_error", "no_solution"})
_VISIBLE_LINE = re.compile(r"^[ \t]*(?:[-*][ \t]*)?`?Visible check:[ \t]*([^\n]*?)`?[ \t]*$", re.M | re.I)
_HIDDEN = re.compile(r"(?:^|[\s'\"=/(])(?:/?tests/|/solution/|solution/|/logs/verifier)")


def enabled() -> bool:
    return os.environ.get(ENV, "0") == "1"


def visible_commands(pkg: Path) -> list[str]:
    """The `Visible check:` commands of run/class.md, in order (empty ones dropped)."""
    try:
        text = (pkg / "run" / "class.md").read_text(errors="replace")
    except OSError:
        return []
    return [c.strip().strip("`").strip() for c in _VISIBLE_LINE.findall(text) if c.strip().strip("`").strip()]


def hidden_refs(commands: list[str]) -> list[str]:
    """Commands that read what the student cannot see (tests/, solution/, the verifier's logs)."""
    return [c for c in commands if _HIDDEN.search(c)]


def visible_test_sh(commands: list[str], timeout: int = VISIBLE_TIMEOUT_SEC, logs: str = "/logs/verifier") -> str:
    """A test.sh that runs each visible command in the task's working directory with the student's environment
    (no grader venv on PATH) and grades 1 only when every one exits 0."""
    lines = ["#!/bin/bash", "# bold guard V: only what the student can run (run/class.md `Visible check:` lines)",
             f"mkdir -p {logs}", "fail=0"]
    for i, cmd in enumerate(commands, start=1):
        lines.append(f"timeout {int(timeout)} bash -c {shlex.quote(cmd)} > {logs}/visible-{i}.log 2>&1 "
                     f"|| {{ echo \"visible check {i} failed: exit $?\"; tail -n 20 {logs}/visible-{i}.log; fail=1; }}")
    lines += [f'if [ "$fail" = 0 ]; then echo 1 > {logs}/reward.txt; else echo 0 > {logs}/reward.txt; fi', ""]
    return "\n".join(lines)


def stage_visible(pkg: Path, dest: Path, commands: list[str]) -> Path:
    """``pkg`` with tests/ replaced by the visible-check test.sh; run/ and traces/ left out. The solution stays (the
    reference); grader_replay.stage_package swaps it for a final's actions."""
    skip = {"run", "traces", "tests"}
    shutil.copytree(pkg, dest, symlinks=True, ignore=lambda d, names: [n for n in names if Path(d) == pkg and n in skip])
    (dest / "tests").mkdir()
    (dest / "tests" / "test.sh").write_text(visible_test_sh(commands))
    return dest


def _keystrokes(response: str) -> str:
    try:
        data = json.loads(response)
    except (TypeError, ValueError):
        return response or ""
    cmds = data.get("commands") if isinstance(data, dict) else None
    if not isinstance(cmds, list):
        return ""
    return "".join(str(c.get("keystrokes") or "") for c in cmds if isinstance(c, dict))


def worked_chars(instruction: str, transcript: list[dict] | None) -> int:
    """Characters of the reference's worked attempt as the student would hold them: the instruction, each turn's
    terminal output (the next prompt) and the commands typed."""
    total = len(instruction)
    for turn in transcript or []:
        total += len(str(turn.get("prompt") or "")) + len(_keystrokes(str(turn.get("response") or "")))
    return total


def worked_tokens(instruction: str, transcript: list[dict] | None) -> int:
    return int(SYSTEM_TOKENS + worked_chars(instruction, transcript) / CHARS_PER_TOKEN)


def largest_outputs(transcript: list[dict] | None, n: int = 3) -> list[tuple[int, int]]:
    """(turn, estimated tokens) of the n turns whose output costs most."""
    sizes = [(i + 1, int(len(str(t.get("prompt") or "")) / CHARS_PER_TOKEN)) for i, t in enumerate(transcript or [])]
    return sorted(sizes, key=lambda x: -x[1])[:n]


def _grading_text(verdict: dict | None) -> str:
    """What the visible-check test.sh printed when the probe reports it (its grading diagnostics); empty otherwise
    (the probe does not return test.sh's output, only the reward)."""
    g = (verdict or {}).get("grading") or {}
    if isinstance(g, dict):
        for k in ("stdout", "output", "test_stdout", "output_tail"):
            if g.get(k):
                return str(g[k])
    return ""


def infra(verdict: dict | None) -> bool:
    return verdict is None or verdict.get("stage") in _INFRA


def run(pkg: Path, *, finals: list[Path], probe: Callable[..., dict | None], scratch: Path, context: int,
        resources: dict | None = None, pretest_file: Path | None = None, commands: list[str] | None = None) -> dict:
    """Both gates on ``pkg``: hits (V0 no visible check, V1 a visible check reads tests/ or solution/, V2 the
    reference fails the visible checks, V3 no replayed final fails them, X1 the reference's worked attempt exceeds
    the budget) plus what was measured. ``probe`` is feedback_loop.daytona_probe. One probe for the reference (it
    gives the transcript for X too) and one per final, all at once."""
    import grader_replay  # noqa: PLC0415 -- needs the tmax package on the path
    commands = visible_commands(pkg) if commands is None else commands
    budget = int(CONTEXT_FRAC * context)
    out: dict = {"visible_commands": commands, "budget_tokens": budget, "context": context, "hits": []}
    hidden = hidden_refs(commands)
    if not commands:
        out["hits"].append("V0: run/class.md has no `Visible check:` line")
    elif hidden:
        out["hits"].append("V1: these visible checks read what the student cannot see (tests/, solution/): "
                           + "; ".join(hidden)[:300])
    usable = [c for c in commands if c not in hidden]
    scratch.mkdir(parents=True, exist_ok=True)
    base = stage_visible(pkg, scratch / "visible", usable or ["true"])
    chosen = finals[-MAX_FINALS:] if usable else []
    items: list[tuple[str, list | None]] = [("reference", None)]
    for path in chosen:
        try:
            items.append((path.name, grader_replay.actions_from_record(path)))
        except (OSError, ValueError, KeyError):
            continue

    def one(i: int) -> dict | None:
        name, actions = items[i]
        work = scratch / f"{i:02d}"
        try:
            if actions is None:
                shutil.copytree(base, work, symlinks=True)
            else:
                grader_replay.stage_package(base, work, actions=actions)
            return probe(work, resources=resources, pretest_file=pretest_file)
        except OSError as e:
            return {"ok": False, "stage": "package_error", "why": f"{type(e).__name__}: {e}"}
        finally:
            shutil.rmtree(work, ignore_errors=True)

    try:
        with ThreadPoolExecutor(max_workers=len(items)) as pool:
            verdicts = list(pool.map(one, range(len(items))))
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
    ref = verdicts[0] or {}
    try:
        instruction = (pkg / "instruction.md").read_text(errors="replace")
    except OSError:
        instruction = ""
    rows = []
    for (name, _), v in zip(items[1:], verdicts[1:]):
        v = v or {}
        rows.append({"name": name, "verdict": "error" if infra(v) else "pass" if v.get("ok") else "fails_visible",
                     "reward": v.get("reward"), "visible_output": _grading_text(v)[-300:]})
    out["finals"] = rows
    out["reference"] = {k: ref.get(k) for k in ("ok", "stage", "reward", "solve_exit")}
    out["reference"]["visible_output"] = _grading_text(ref)[-300:]
    if usable and not infra(ref) and not ref.get("ok"):
        out["hits"].append("V2: the reference solution fails the visible checks itself (reward "
                           f"{ref.get('reward')} with run/class.md's `Visible check:` commands in place of tests/; each "
                           "must exit 0 for the reference) " + (_grading_text(ref) or str(ref.get("why") or ""))[-300:])
    judged = [r for r in rows if r["verdict"] != "error"]
    out["finals_failing_visible"] = sum(r["verdict"] == "fails_visible" for r in rows)
    if usable and judged and not out["finals_failing_visible"]:
        out["hits"].append(f"V3: all {len(judged)} replayed passing final(s) pass every visible check")
    transcript = ref.get("transcript")
    if transcript and not infra(ref):
        tokens = worked_tokens(instruction, transcript)
        out["worked_tokens"] = tokens
        out["largest_outputs"] = largest_outputs(transcript)
        if tokens > budget:
            top = ", ".join(f"turn {t} ~{k} tokens" for t, k in out["largest_outputs"])
            out["hits"].append(f"X1: the reference's worked attempt is ~{tokens} tokens (instruction, commands and "
                               f"the output the student sees), over the {budget}-token budget "
                               f"({int(CONTEXT_FRAC * 100)}% of {context}); largest outputs: {top}")
    return out
