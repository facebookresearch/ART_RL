# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""v2new: a task rewriter written from scratch.

Selected with EVOLVE_REWRITER=v2new; unset, evolve_codex runs A0 unchanged.
Same black box as A0: one task and its student signal group in, one task out,
no student attempts inside. It reuses evolve_codex's session layer (codex or
Claude Code), ./sandbox and the caller's revalidation; the prompts, the role
files and the pipeline are its own:

1. Author session (agents/v2new_author.md): diagnose -> change.json -> change
   -> self-test (relay replay for easier, success replay for harder) -> check.
2. Gates, each with one resume to fix: a GIVE UP is challenged once; a harder
   rewrite that changed neither instruction nor environment (grader-only) is
   sent back; a tests leak into the image is sent back.
3. requirements_changed=false: the previous verifier ships byte-for-byte, no
   verifier session. true: a blind verifier session (agents/v2new_verifier.md)
   writes a delta verifier and controls; no independent probe session -- the
   hidden reference is the independent correct control.
4. Reconcile hidden reference vs blind verifier: the verifier side answers
   first (loosen what the instruction does not state, or name the stated
   sentence), then the author fixes the solution; at most RECONCILE_ROUNDS.
"""

from __future__ import annotations

import difflib
import json
import math
import logging
import os
import re
import shutil
import time
from pathlib import Path

import evolve_codex as ec
import help_check as hc
import simplify_operators as so
import student_tool
import task_size as ts
from check_tests_leak import tests_leak
from rewrite_deadline import RewriteDeadline
from tmax import layout

log = logging.getLogger("evolve")

NAME = "v2new"
# v2new1: v2new with a lower easier aim (easier rewrites tended to overshoot to
# 12 of 12). Everything else is v2new.
# opus_short: an essentials-only author role for Opus (agents/opus_short_author.md),
# aimed at A0-opus's failure modes: easier help too weak (whole task kept as the
# skill), harder changes silent, stacked or grader-only, passing replays explained
# away, early give-ups. v2new's pipeline.
VARIANTS = ("v2new", "v2new1", "opus_short")
HERE = Path(__file__).resolve().parent
AUTHOR_SPEC = HERE / "agents" / "v2new_author.md"
VERIFIER_SPEC = HERE / "agents" / "v2new_verifier.md"
OPUS_SHORT_SPEC = HERE / "agents" / "opus_short_author.md"
CHANGE_FILE = "run/change.json"
# EVOLVE_REQUIRE_REPLAY=1 (default off): the author must run the replay
# self-test and record each graded replay in run/selftest.md; a rewrite without
# them is not submitted (authors otherwise tend to skip the replay).
REPLAY_LINE = re.compile(r"attempt-\d+\S*.*?reward\s*=\s*([0-9]*\.?[0-9]+)", re.I)


def require_replay() -> bool:
    return os.environ.get("EVOLVE_REQUIRE_REPLAY", "0") == "1"


RECONCILE_ROUNDS = int(os.environ.get("EVOLVE_V2NEW_RECONCILE_ROUNDS", "2"))


def enabled() -> bool:
    """Read per call, so a test or a caller can set it per process."""
    return os.environ.get("EVOLVE_REWRITER", "") in VARIANTS


def variant() -> str:
    return os.environ.get("EVOLVE_REWRITER", "") or NAME


# --------------------------------------------------------------------------
# Prompts
# --------------------------------------------------------------------------

_JOB = """THIS TASK
The student solved {solved} of {attempts} attempts on this version. Direction:
**{direction}**. {aim}

The student has {turns} turns, a {context:,}-token context and {seconds} seconds
of wall clock per attempt.
{size_rule}
Follow AGENTS.md: diagnose (run/diagnosis.md), decide (run/change.json), change
the task and rewrite the instruction as a whole, self-test (run/selftest.md),
then `./sandbox check` until it prints VERDICT: pass.
"""

_JOB_SHORT = """The student solved {solved} of {attempts} attempts on this version.
Direction: **{direction}**. {aim}
The student has {turns} turns, a {context:,}-token context and {seconds} s per attempt.
{size_rule}Follow AGENTS.md and finish with `./sandbox check` passing.
"""
_EASIER_AIM_SHORT = "Aim for 3 to 8 of 12 on the next group."
_HARDER_AIM_SHORT = "Aim for 4 to 8 of 12 on the next group."
# EVOLVE_EASIER_AIM_CALIBRATED / EVOLVE_HARDER_AIM_CALIBRATED (opus_short loop; default off):
# move the aim toward the side this author misses on: its easier rewrites more often stay at 0 of 12
# than reach 12 of 12, and its harder rewrites more often stay at 10-12 of 12 than drop to 0-2 of 12.
_EASIER_AIM_CAL = (
    "Aim for 5 to 9 of 12 on the next group. Measured on this author's earlier rewrites: easier "
    "rewrites that stayed at 0 of 12 outnumbered those that reached 12 of 12 five to one. When "
    "you are choosing between two cuts, take the bigger one."
)
# EVOLVE_EASIER_AIM_CALIBRATED=2: the dose test -- the same direction, pushed further.
_EASIER_AIM_CAL2 = (
    "Aim for 6 to 10 of 12 on the next group. Measured on this author's earlier rewrites: easier "
    "rewrites that stayed at 0 of 12 outnumbered those that reached 12 of 12 five to one. Cut until "
    "the work left after the furthest failed attempt's stopping point fits in a quarter of the "
    "student's budget; when choosing between two cuts, take the bigger one."
)
_HARDER_AIM_CAL = (
    "Aim for 3 to 7 of 12 on the next group. Measured on this author's earlier rewrites: harder "
    "rewrites that stayed at 10 to 12 of 12 outnumbered those that fell to 0 to 2 of 12 more than "
    "two to one. The new decision has to bind on every path the passing attempts took."
)
# EVOLVE_HARDER_TARGET_MID (MRHT; default off). A group the student solves 9-11 of 12 times
# carries a third to a half of the learning signal of one it solves about half the time, so the
# harder rewrite is told to land in the middle rather than barely move off 12 of 12. One sentence
# after the aim of a harder prompt; every other prompt is unchanged.
_HARDER_TARGET_MID = (
    "Target the middle: the current student should solve the new version about half the time "
    "(around 6 of 12), not rarely and not almost always."
)


def _harder_target_mid() -> bool:
    return os.environ.get("EVOLVE_HARDER_TARGET_MID", "0") == "1"


# EVOLVE_HARDER_REPLAY_N (default 3): how many passing attempts the harder hard gate replays.
_HARDER_REPLAY_N = """
Hard gate for this task: replay the commands of {n} passing attempts (not three), each from a
fresh `./sandbox reset`, and grade each one. If any of them still grades 1.0, the change failed.
"""


# EVOLVE_EASIER_WEAK_GUARD (opus_short loop; default off). The calibrated easier aim makes WEAK
# rewrites (handing over the answer or the decisive step instead of removing an obstacle) more
# common. The author is given that definition and records a self-check against it before the
# final check. Prompt only, no gate.
_WEAK_GUARD = """
KEEP THE DECISIVE STEP WITH THE STUDENT. A blind audit reads every easier rewrite and labels it
WEAK when the change hands over the answer or the decisive step instead of removing an obstacle:
the instruction or a README dictates the step in so many words, a supplied file performs it, or the
expected values appear anywhere the student can read. Cut work around the decisive step (setup,
parsing, boilerplate, scale), never the step itself. Before your final `./sandbox check`, write
`run/weak-check.md`: the decisive step in one sentence; every file and instruction sentence you
added; for each, why it does not perform or dictate that step. If one does, change it.
"""
# EVOLVE_EASIER_STICKING_POINT (opus_short loop; default off). The most common WEAK case is an easier
# rewrite whose parent was itself an easier rewrite that left the task at 0/12: the author reads it
# as "not enough help" and hands over the decisive step. Only in that case the author is told the
# previous help missed the sticking point and to aim minimal help at it, or leave the task as it is
# when that step is the task's core. Prompt only, no gate.
_STICKING_POINT = """
THE PREVIOUS EASIER REWRITE MISSED THE STICKING POINT. This revision is itself an easier rewrite, and
the student still solved 0 of {attempts}: the help it added was not where the student gets stuck. More
of the same help, or handing over the answer, is not the fix. Read the attempts in traces/ and find the
one specific step every failing attempt gets stuck on. Give minimal help aimed only at that step: make
the statement clearer, state an interface or format convention, or fix the environment. Never supply
the implementation of that step or its full solution. If that step is the core of the task (what the
task exists to test), do not make it easier: leave the task as it is and write
`BLOCKED: CORE <the step> -- <why it is the core>` to run/verdict.txt.
"""
# EVOLVE_EASIER_TIME_PATH (default off). An easier signal whose attempts mostly ran out
# the agent time budget is rewritten instead of dropped (evolve_ondella.easier_time_path), and its prompt
# says the problem is the length of the path, not missing help.
_TIME_PATH = """
THE STUDENT RUNS OUT OF TIME. Most attempts on this revision hit the agent time budget ({detail}).
The fix is a shorter path to a passing solution, not more help: cut the work and the number of steps a
solution needs (fewer files or stages to produce, smaller inputs, faster builds and commands, less
waiting), while keeping what the task tests. Do not hand over code, starter files or the answer.
"""
# EVOLVE_EASIER_OUTCOME_FACT (MREZ, with EVOLVE_NO_HISTORY; default off). Only for an easier rewrite whose
# revision descends from earlier accepted easier rewrites (evolve_ondella.easier_outcome_facts): one fact
# line per such rewrite with what it measured on its own, and the rule not to stack help. Prompt only.
_EASIER_NO_STACKING = """
EARLIER EASIER REWRITES. The easier rewrites in this revision's lineage, with what training measured on each one's result:
{facts}
Rule: do not add help on top of the previous easier version: start from the pre-easier revision's sticking point and add the single smallest help that targets it; never pre-solve or hand over a key step.
"""
# EVOLVE_HARDER_RETRACT_SCAFFOLD (opus_short loop; default off). Most later harder WEAK rewrites
# inherit the giveaway: an earlier easier rewrite's scaffold, filled-in stubs or spelled-out steps
# stay in the task while the harder rewrite stacks a requirement on top. Only when a k/k harder
# signal lands on a revision that descends from accepted easier rewrites, the author is told to
# retract that help first (traces/pre-easier/ is the revision before them) and only then decide
# whether a new difficulty is still needed. The size bound counts from the larger of the two
# revisions, so restoring the pre-easier task is never over the bound.
# MRHR v2 (EVOLVE_HARDER_RETRACT_SCAFFOLD=start_pre_easier): told to retract, authors mostly retract
# only part of the help; v2 resets the working copy to the pre-easier revision, so keeping help means
# copying it back, and the current revision is only a reference.
_START_PRE_EASIER = """
START FROM THE PRE-EASIER TASK. This revision descends from easier rewrites (revisions {easier_revs}), and the student
now passes {attempts} of {attempts}. The package you are editing has been reset to revision {pre}, the task as it was
before those easier rewrites. The revision the student just passed is in traces/current/ for reference only, and the
attempts in traces/ were made on it: do not copy its scaffold, pre-written code, filled-in stubs or spelled-out steps
back. Decide whether the pre-easier task needs any new difficulty for this student. If it is hard enough as it is,
change only what it needs to build and pass `./sandbox check`, and write `AT_SEED` on the first line of
run/retract.md. Otherwise add the smallest new difficulty on top of the pre-easier task and list it in run/retract.md.
"""
_RETRACT = """
RETRACT THE EARLIER HELP FIRST. This revision descends from easier rewrites (revisions {easier_revs}), and
the student now passes {attempts} of {attempts}: part of why it passes is help those rewrites added.
traces/pre-easier/ is revision {pre} as it was before them. Compare it with the current package and
first retract that help: scaffold or pre-written code, stubs they filled in, steps they spelled out in
instruction.md or the environment. If needed, restore the statement (and those files) from
traces/pre-easier/. Only then decide whether a new difficulty is still needed; the retracted task may be
hard enough as it is. Never keep that help while stacking new requirements on top of it. In
run/retract.md list each piece of help you retracted, with `REVERTED` on the first line if the task is
now traces/pre-easier/ unchanged.
"""
# EVOLVE_HARDER_HELP_DIFF (MRHD, with EVOLVE_NO_HISTORY; default off). Only for a harder rewrite whose revision
# descends from accepted easier rewrites (evolve_ondella.harder_help_case): traces/help-added/ holds the diff each
# of them made, and the author removes that help before deciding on any new difficulty.
_HELP_ADDED = """
HELP ADDED BY EARLIER EASIER REWRITES. traces/help-added/ holds the exact diffs that earlier easier rewrites of this task added (revisions {revs}) to make it passable. The student now passes {attempts} of {attempts}, and part of the reason is that help. First remove every piece of that help that is not needed to keep the task well-posed (stated deliverables, formats and paths the grader checks may stay); list in run/retract.md each piece you kept and why. Only then decide whether the task needs any new difficulty for this student.
"""
# EVOLVE_HARDER_DECISIVE_HELP (with EVOLVE_NO_HISTORY; default off). Only for a harder rewrite whose revision
# descends from accepted easier rewrites (evolve_ondella.harder_decisive_case): traces/decisive/ holds each one's
# diff and the attempts before it and on the current revision; the author retracts the piece(s) that made the
# failing attempts pass, keeps the rest, and only then decides on new difficulty.
_DECISIVE_HELP = """
DECISIVE HELP. Earlier easier rewrites of this task (revisions {revs}) added help to it; traces/decisive/ has, for each one, its diff and the student's attempts before it, and the attempts on the current revision (index.md lists the files). The student now passes {attempts} of {attempts}. Before changing anything, compare the attempts before and after and identify which piece(s) of that help turned the failing attempts into passing ones. Base this on evidence: which attempts, and what changed in their behaviour. Write run/decisive.md listing each decisive piece with its evidence. Then retract exactly those pieces, restoring the pre-easier state of those parts; you may keep the rest of the earlier help. Only then decide whether the task needs more difficulty, and make that change. Make sure `./sandbox check` passes.
"""
# EVOLVE_HARDER_TRAP (TRP; default off). Every harder rewrite: ground the change in the passing
# trajectories (the shortcut they share), and make that approach finish with a plausible-looking wrong value
# the tests reject -- a wrong approach that yields a believable wrong value is what traps the student,
# while crashes and searchable errors get fixed. Pair with EVOLVE_HARDER_REPLAY_N for the graded replay gate.
_TRAP = """
TRAP FROM THE PASSING ATTEMPTS. Read 3 or 4 of the passing attempts in traces/attempt-*.jsonl as evidence (not as a style guide). In run/trap.md name the decision point or shortcut those passing attempts share, citing the attempts and the commands. Then change the environment or the data so that this common approach still runs to completion but produces a plausible-looking wrong value that the tests reject -- not a crash, not a refusal, and not an error message whose fix can be searched for. The task statement must stay true and must not point at the trap. Before you finish, replay the key commands of those passing attempts in the new environment, each from a fresh `./sandbox reset`, and record in run/trap.md, per attempt, the value it now produces and that the tests reject it; a replay that errors out instead of producing a wrong value does not count. Make sure `./sandbox check` passes.
"""
# EVOLVE_HARDER_TRAP_GATE (TRP2; default off; with EVOLVE_HARDER_TRAP=1). Without a gate the trap
# procedure is mostly skipped. The gate fixes the record's format and checks it before acceptance: a
# named shortcut, cited passing attempts with commands, and one replay line per cited attempt with the
# value it now produces (not an error). Incomplete: one fix turn, then not accepted. The replay is the
# author's own record, not a caller replay.
_TRAP_FORMAT = """
TRAP RECORD (checked by the caller before acceptance). run/trap.md must have these three sections:
## Shortcut -- the decision point or shortcut the passing attempts share, in at least one full sentence.
## Attempts -- the passing attempts you read, by file name (e.g. `attempt-03.jsonl`), at least {need}, each with the command(s) where it takes the shortcut, in backticks.
## Replay -- one line per attempt listed above, in the form
- attempt-03.jsonl: `<key command>` -> <the value it now produces>; rejected by <the test that rejects it>
Each replay starts from a fresh `./sandbox reset`. A replay that errors out does not count. If run/trap.md is missing or incomplete the rewrite comes back to you once; if it is still incomplete it is not accepted.
"""
_TRAP_INCOMPLETE = """`run/trap.md` is incomplete, so this rewrite cannot be accepted yet:
{problems}
Do the trap procedure for real -- read the passing attempts, name their shared shortcut, change the environment or data so that shortcut yields a plausible wrong value, replay each cited attempt's key command from a fresh `./sandbox reset` -- and write run/trap.md in the required format (## Shortcut, ## Attempts, ## Replay). Keep `./sandbox check` passing.
"""
_TRAP_ERROR = re.compile(r"traceback|\berror\b|exception|no such file|command not found|permission denied|"
                         r"segmentation fault|exit(?:ed)? (?:code|status) [1-9]|non-zero exit|timed out|killed", re.I)


def _trap_gate() -> bool:
    return (os.environ.get("EVOLVE_HARDER_TRAP", "0") == "1"
            and os.environ.get("EVOLVE_HARDER_TRAP_GATE", "0") == "1")


def _trap_need(traces: Path) -> int:
    return min(3, len(_passing_attempts(traces)))


def _trap_problems(pkg: Path, traces: Path) -> list[str]:
    """What run/trap.md lacks against the TRAP RECORD format; [] = complete."""
    path = pkg / "run" / "trap.md"
    if not path.is_file():
        return ["run/trap.md does not exist"]
    text = path.read_text(errors="replace")
    parts: dict[str, str] = {}
    for m in re.finditer(r"^#{1,4}\s*(shortcut|attempts|replay)\b[^\n]*\n(.*?)(?=^#{1,4}\s|\Z)", text, re.I | re.M | re.S):
        parts.setdefault(m.group(1).lower(), m.group(2))
    out = [f"no '## {n.title()}' section" for n in ("shortcut", "attempts", "replay") if n not in parts]
    if out:
        return out
    if len(re.sub(r"\s+", " ", parts["shortcut"]).strip()) < 40:
        out.append("the Shortcut section does not name the shared shortcut in a full sentence")
    passing = {p.stem for p in _passing_attempts(traces)}
    cited = {m.group(1) for m in re.finditer(r"(attempt-[A-Za-z0-9_]+)", parts["attempts"])}
    valid = sorted(cited & passing)
    need = _trap_need(traces)
    if len(valid) < need:
        bad = sorted(cited - passing)
        out.append(f"the Attempts section cites {len(valid)} passing attempt file(s) from traces/, need {need}"
                   + (f" (not passing attempts in traces/: {', '.join(bad)})" if bad else ""))
    if "`" not in parts["attempts"]:
        out.append("the Attempts section quotes no command in backticks")
    lines = [ln for ln in parts["replay"].splitlines() if ln.strip()]
    for a in valid:
        row = next((ln for ln in lines if re.search(rf"\b{re.escape(a)}\b", ln)), None)
        if row is None:
            out.append(f"no Replay line for {a}")
            continue
        value = row.split("->", 1)[1] if "->" in row else ""
        value = re.split(r";\s*rejected\b", value, maxsplit=1, flags=re.I)[0].strip()
        if "`" not in row or not value:
            out.append(f"the Replay line for {a} lacks `command` -> value")
        elif _TRAP_ERROR.search(value):
            out.append(f"the Replay line for {a} records an error, not a wrong value: {value[:120]}")
    return out


def _keep_run(rewrite: layout.RewriteDir) -> None:
    """EVOLVE_KEEP_RUN=1: copy the package's run/ beside rewrite.json (run-kept/), since the package is removed
    once a rewrite is published. Files over 1 MB and symlinks are skipped."""
    if os.environ.get("EVOLVE_KEEP_RUN", "0") != "1":
        return
    src = rewrite.package / "run"
    if not src.is_dir():
        return
    dst = rewrite.path / "run-kept"
    try:
        for f in src.rglob("*"):
            if f.is_file() and not f.is_symlink() and f.stat().st_size <= 1 << 20:
                (dst / f.relative_to(src)).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(f, dst / f.relative_to(src))
    except OSError as error:  # a copy that fails must not cost the rewrite
        log.warning(f"v2new: keeping run/ failed: {error}")


# EVOLVE_HARDER_ESCALATE (W1; default off). A harder rewrite of a revision an earlier harder rewrite
# produced often stays at 10-12 of 12, more so the deeper the chain: the student routes around one
# more decision of the same kind. Only for those rewrites (evolve_ondella.harder_escalate_case);
# traces/escalate/ holds the earlier rewrite's diff and intent.
_ESCALATE = """
ESCALATE. An earlier harder rewrite (r{prev} -> r{rev}) already added difficulty to this task; traces/escalate/ has its diff and what it said it would do. The student still passes {attempts} of {attempts}: that change was routed around or was cosmetic. Do not restate, rename, tighten or move the same decision. First, from the passing attempts (traces/attempt-*.jsonl), work out how the student got past the earlier change and write it in run/escalate.md with evidence (which attempts, which commands). Then make a structural change in the core workflow: a new decision the student must actually work out, such that
- taking the wrong approach produces plausible-looking wrong values, not an error;
- the task statement does not say outright which decision to make;
- a wrong choice does not surface as an error message whose fix can be searched for.
Keep the task well-posed and gradable. Make sure `./sandbox check` passes.
"""
# EVOLVE_HARDER_CALIBRATE (ESC-CAL; default off). ESC's structural change is too large a step in both
# directions: tasks at 10-12 of 12 drop to 0-1 of 12, and others move the other way. Keep ESC's three
# rules, and size the change: remove the one shortcut the passing attempts share instead of stacking
# new obstacles, so approaches that avoid the shortcut still succeed.
_CALIBRATE = """
CALIBRATE THE STEP. From the passing attempts (traces/attempt-*.jsonl), find the one shortcut or decision they share and make a structural change that removes exactly that shortcut:
- taking the shortcut produces plausible-looking wrong values, not an error;
- the task statement does not say outright which decision to make;
- a wrong choice does not surface as an error message whose fix can be searched for.
Do not stack several new obstacles or tighten unrelated checks: an approach that does not rely on the shortcut should still succeed, so a careful student solves the new version about half the time rather than almost never. Write the shortcut and the one change in run/calibrate.md. Make sure `./sandbox check` passes.
"""


# EVOLVE_HARDER_CROSSCHECK (XCK; default off). From trace reading: harder misses stay 12/12 when the
# wrong result shows in the student's own checks, is written into the instruction, or is a searchable
# error; silent traps no check reveals fall to 0/12; wins come from stale/masked state and two-step
# chains; workload 0/12 come from the context limit. Replaces opus_short's harder rules 2 and 5.
_ROLE_RULE2 = """2. Its failure must show something searchable: an error, a wrong value, a
   code. No silent absences, and no second trap."""
_ROLE_RULE2_XCK = """2. The wrong approach runs to completion and yields a wrong value that passes
   the checks the passing attempts themselves ran, but that one independent
   cross-check exposes. That cross-check must follow from a requirement the
   instruction already states (a count, totals that must agree, a round trip,
   recomputing with a second tool). No crash, no error message, no searchable
   code, and no silent absence that no check can reveal. A two-step chain is one
   decision: fixing the first visible problem leaves the routine checks passing,
   and only the cross-check shows the second step. No independent second trap."""
_ROLE_RULE5 = """5. If an error message names its own fix, the change is too easy. If you found
   the key fact only by reading upstream source, it is too obscure."""
_ROLE_RULE5_XCK = """5. If a failure prints an error, the change is too easy. If you found the key
   fact only by reading upstream source, it is too obscure."""
_CROSSCHECK = """
CROSS-CHECK, NOT A VISIBLE FAILURE. The student solves this task when the wrong result shows in the checks it
already runs, when the instruction hints at the change, or when an error can be searched; it never solves a
trap that no check can reveal. So:
- Ground the change in the passing attempts (traces/attempt-*.jsonl): which checks did they run to convince
  themselves (a total, a status, a test, a printed sample)? The wrong approach must still pass those.
- Pick one independent cross-check that follows from a requirement the instruction already states; on the new
  task it exposes the wrong value. Do not add that check, or anything about the change, to the instruction:
  no warning, no "note that", no new requirement aimed at it. Prefer `requirements_changed: false`.
- Prefer (a) stale or masked system state: an old cache, index, lock or derived file, a shadowed config or
  executable, a leftover service or process; or (b) a two-step chain where fixing the first visible problem
  leaves the routine checks passing and only the cross-check shows the second step.
- Do not add to what the student must read or do: no large files, long logs or extra files, and the reference
  solution needs about as many steps and as much output as before. The student works in a context of about
  {context} tokens; running out of it, not time, is what makes long tasks fail.
Before your final `./sandbox check`, write run/crosscheck.md with these sections:
## Routine check -- the passing attempts' own check(s), cited by attempt file, and its value on the new task
## Cross-check -- the independent check, the instruction sentence it follows from (quoted), and its value on the new task
## Change type -- (a) stale/masked state, (b) two-step chain, or other, in one sentence
## Context -- how the change affects how much the student must read and do
"""
# EVOLVE_HARDER_NO_STALE_STATE and EVOLVE_HARDER_STATE_REQS (S6NS; default off, both need
# EVOLVE_HARDER_CROSSCHECK). Rewrites judged UNFAIR mostly left a requirement out of the instruction on
# purpose, following the cross-check rule "do not add ... anything about the change, to the instruction"
# and the script gate's "keep the failure out of the instruction"; the test then requires a step or data
# rule the instruction never states. NO_STALE_STATE drops suggestion (a) (stale or masked state); the
# two-step chain stays. STATE_REQS keeps the cross-check and the trap's location out of the instruction
# but has every behaviour the tests require stated there, in the cross-check block and in the script
# gate's revision text; G1 (instruction additions name what the change touched) is skipped since
# stating them is now asked for.
_XCK_PREFER_A = re.compile(r"- Prefer \(a\) stale or masked system state:.*?only the cross-check shows the second step\.\n", re.S)
_XCK_PREFER_B = """- Prefer a two-step chain where fixing the first visible problem leaves the routine checks passing and only
  the cross-check shows the second step.
"""
_XCK_TYPE_A = "## Change type -- (a) stale/masked state, (b) two-step chain, or other, in one sentence"
_XCK_TYPE_B = "## Change type -- two-step chain, or other, in one sentence"
_XCK_SILENT = """- Pick one independent cross-check that follows from a requirement the instruction already states; on the new
  task it exposes the wrong value. Do not add that check, or anything about the change, to the instruction:
  no warning, no "note that", no new requirement aimed at it. Prefer `requirements_changed: false`.
"""
_XCK_STATED = """- Pick one independent cross-check that follows from a requirement the instruction states; on the new task it
  exposes the wrong value. Do not add that check, or a hint about where the change is, to the instruction. But
  every behaviour the tests require must follow from the instruction: if the change adds a requirement, a data
  rule or a second step the solution must handle, state it in the instruction as a plain requirement, without
  saying why or where it applies.
"""
_GATE_SILENT = """(keep the failure out of the
instruction and out of the student's routine checks, reachable by the cross-check)"""
_GATE_STATED = """(keep the failure out of the
student's routine checks, reachable by the cross-check; every requirement the tests check stays stated in the
instruction)"""


def _harder_no_stale_state() -> bool:
    return os.environ.get("EVOLVE_HARDER_NO_STALE_STATE", "0") == "1"


def _harder_state_reqs() -> bool:
    return os.environ.get("EVOLVE_HARDER_STATE_REQS", "0") == "1"


def _xck_text(text: str) -> str:
    """The cross-check block with S6NS's two switches applied (unchanged when both are off)."""
    if _harder_no_stale_state():
        text, n = _XCK_PREFER_A.subn(_XCK_PREFER_B, text)
        if n != 1 or text.count(_XCK_TYPE_A) != 1:
            raise RuntimeError("EVOLVE_HARDER_NO_STALE_STATE: the (a) suggestion was not found")
        text = text.replace(_XCK_TYPE_A, _XCK_TYPE_B)
    if _harder_state_reqs():
        if text.count(_XCK_SILENT) != 1:
            raise RuntimeError("EVOLVE_HARDER_STATE_REQS: the instruction rule was not found")
        text = text.replace(_XCK_SILENT, _XCK_STATED)
    return text


def _gate_hit_text() -> str:
    if not _harder_state_reqs():
        return _SCRIPT_GATE_HIT
    if _SCRIPT_GATE_HIT.count(_GATE_SILENT) != 1:
        raise RuntimeError("EVOLVE_HARDER_STATE_REQS: the script gate's instruction rule was not found")
    return _SCRIPT_GATE_HIT.replace(_GATE_SILENT, _GATE_STATED)


# EVOLVE_EASIER_MISSING_FACT (XCK; default off). From the same trace reading: easier rewrites that worked
# named the one fact the failing attempts lacked and stated it, or removed only the layer that blocked them.
_ROLE_EASIER_POINTER = """   A linter, a clearer error message, an example file, a helper script or a
   pointer sentence is not enough on its own."""
_ROLE_EASIER_POINTER_XCK = """   A linter, a clearer error message, an example file or a helper script is
   not enough on its own. When the attempts failed for want of one specific
   fact, stating that fact exactly is enough (MISSING FACT in your prompt)."""
_MISSING_FACT = """
MISSING FACT. Read the failing attempts in traces/ and find where they got stuck. If they lacked one specific
fact (a convention, an interface, a version's behaviour, a path, a format), state exactly that fact in the
instruction, or fix the environment so the fact holds. If instead the work itself blocked them, remove only the
layer that blocked them. Add no starter code, helper or extra explanation beyond that. Before your final
`./sandbox check`, write run/missing-fact.md with these sections:
## Stuck -- where the failing attempts got stuck, cited by attempt file and step
## Missing -- the one missing fact, or the one blocking layer
## Change -- what you changed, and nothing else
"""
# EVOLVE_SCRIPT_GATE (XCK; default off). Script checks after the author's last passing check, no student
# and no model call: G1 harder instruction additions name what the environment change touched (or add more
# than 2 lines when requirements did not change), G2 the author describes the failure as visible/searchable/
# an error, G3 the XCK record is missing a section. A hit gets one revision turn; a hit after it is accepted
# and recorded (script-gate.json), a risk signal, not a rejection.
_SCRIPT_GATE_HIT = """Before this rewrite is accepted, a script check flagged it:
{hits}
These are risk signs, not proof: a harder change the instruction points at, or whose failure is visible or
searchable, mostly stays at 12 of 12. Revise the change if they are right (keep the failure out of the
instruction and out of the student's routine checks, reachable by the cross-check), or complete the missing
record. If you are sure the flag is wrong, say why in your run/ record and leave the task. Keep `./sandbox check`
passing.
"""
_G2_WORDS = re.compile(r"\b(visible|searchable|search(?:es|ed)? for|noticeable|obvious(?:ly)?|error messages?|"
                       r"traceback|raises an?|throws an?|warnings?|fails? loudly|crash(?:es)?)\b", re.I)
_TOKEN = re.compile(r"[A-Za-z_][A-Za-z0-9_.\-/]{3,}")


def _tokens(text: str) -> set[str]:
    return {t for t in (m.rstrip(".-/") for m in _TOKEN.findall(text)) if len(t) >= 4}


def _harder_crosscheck() -> bool:
    return os.environ.get("EVOLVE_HARDER_CROSSCHECK", "0") == "1"


def _easier_missing_fact() -> bool:
    return os.environ.get("EVOLVE_EASIER_MISSING_FACT", "0") == "1"


def _script_gate() -> bool:
    return os.environ.get("EVOLVE_SCRIPT_GATE", "0") == "1"


def _added_lines(old: str, new: str) -> list[str]:
    return [ln[2:] for ln in difflib.ndiff(old.splitlines(), new.splitlines())
            if ln.startswith("+ ") and ln[2:].strip()]


def _env_texts(root: Path) -> dict[str, str]:
    out = {}
    env = root / "environment"
    if env.is_dir():
        for f in sorted(env.rglob("*")):
            if f.is_file() and not f.is_symlink() and f.stat().st_size <= 1 << 20:
                try:
                    out[str(f.relative_to(env))] = f.read_text()
                except (OSError, UnicodeDecodeError):
                    out[str(f.relative_to(env))] = ""
    return out


def _g1_hits(seed: Path | None, pkg: Path, requirements_changed: bool) -> list[str]:
    """G1: the harder instruction additions name a new token the environment change introduced or a changed
    file, or (requirements unchanged) add more than 2 lines."""
    if seed is None:
        return []
    added = _added_lines(_text(seed / "instruction.md"), _text(pkg / "instruction.md"))
    if not added:
        return []
    old_env, new_env = _env_texts(seed), _env_texts(pkg)
    known = _tokens(_text(seed / "instruction.md"))
    for t in old_env.values():
        known |= _tokens(t)
    new_tokens = set()
    for rel, text in new_env.items():
        if old_env.get(rel) == text:
            continue
        name = Path(rel).name
        if len(name) >= 4 and name not in known:
            new_tokens.add(name)
        for line in _added_lines(old_env.get(rel, ""), text):
            new_tokens |= _tokens(line) - known
    added_text = "\n".join(added)
    named = sorted(t for t in new_tokens if re.search(rf"(?<![\w.\-/]){re.escape(t)}(?![\w\-/])", added_text))
    hits = []
    if named:
        hits.append("G1: lines added to instruction.md name what the environment change introduced: "
                    + ", ".join(named[:10]))
    if not requirements_changed and len(added) > 2:
        hits.append(f"G1: {len(added)} lines were added to instruction.md although requirements did not change")
    return hits


def _session_result(session) -> str:
    try:
        result = ec._claude_result(session.stdout.read_text(errors="replace"))
    except (OSError, AttributeError):
        return ""
    return str((result or {}).get("result") or "")


def _g2_hits(session, pkg: Path) -> list[str]:
    """G2: the author's closing message or change.json describes the failure as visible/searchable/an error."""
    text = _session_result(session) + "\n" + _text(pkg / CHANGE_FILE)
    words = sorted({m.group(0).lower() for m in _G2_WORDS.finditer(text)})
    return [f"G2: your summary or run/change.json describes the failure as: {', '.join(words)}"] if words else []


def _record_sections(path: Path, names: tuple[str, ...]) -> list[str]:
    text = _text(path)
    if not text:
        return [f"G3: run/{path.name} does not exist"]
    have = {m.group(1).strip().lower() for m in re.finditer(r"^#{1,4}\s*([A-Za-z][A-Za-z \-]*?)\s*(?:--|$)", text, re.M)}
    missing = [n for n in names if n.lower() not in have]
    return [f"G3: run/{path.name} lacks section(s): " + ", ".join(f"## {n}" for n in missing)] if missing else []


def _g3_hits(job: str, pkg: Path) -> list[str]:
    if job == "harder" and _harder_crosscheck():
        return _record_sections(pkg / "run" / "crosscheck.md", ("Routine check", "Cross-check", "Change type", "Context"))
    if job == "easier" and _easier_missing_fact():
        return _record_sections(pkg / "run" / "missing-fact.md", ("Stuck", "Missing", "Change"))
    return []


# EVOLVE_EASIER_FIT9 (FIT9; default off). All-fail starts fail in three main ways: the needed fact is
# never reached by any attempt, context runs out in edit/test loops, or the help goes around the step
# the furthest attempts die on; a pass/fail checker alone turns fast wrong submits into context loops.
# The author classifies the failure from the traces and acts per class; run/fit.md; the FIT9 script gate (one
# revision turn, then accepted and recorded) checks the record and a checker-only change on a missing fact.
_ROLE_EASIER_POINTER_FIT9 = """   A linter, a clearer error message, an example file, a helper script or a
   pointer sentence is not enough on its own; FIT9 in your prompt says what is."""
_FIT9 = """
FIT9: FIT THE CHANGE TO WHY THE ATTEMPTS FAILED. From the failed attempts in traces/, decide which of these is the
main reason, citing attempt files and turns:
- NEVER REACHED THE FACT: no attempt ran the command or option, or named the spec rule, the task needs. Make that
  fact findable inside the sandbox without stating the answer: put the relevant manual or documentation excerpt in
  the image where the student will look, make the error point at the right area, or name the governing tool or
  spec section in the instruction. The student still does the step.
- DIED AT THE DECISIVE STEP: the furthest attempts reached the step and failed there. Make that step itself
  smaller (a smaller instance, one sub-case, a simpler convention); rebuilding the code around it does not help.
- RAN OUT OF CONTEXT: attempts burned their context in edit/test loops (long tracebacks, build logs, whole-file
  rewrites). Cut what the student must read: commands the student runs print one-line errors or capped logs,
  the code to change sits in one small file, a check script prints PASS/FAIL and a few lines.
When the attempts lacked a fact, a pass/fail checker or comparison tool alone does not help: it turns fast wrong
submits into loops that run out of context. Before your final `./sandbox check`, write run/fit.md with:
## Class -- the reason above, with the attempt files and turns that show it
## Change -- what you changed
## Output -- roughly how much the commands the student runs now print
"""
_WEAK_FIT9 = """A documentation excerpt that explains how a tool or format works is not the decisive step, as long as it
does not perform or dictate that step.
"""
_FIT9_CHECKER = re.compile(r"(check|compare|verify|validate|diff|test)", re.I)


def _easier_fit9() -> bool:
    return os.environ.get("EVOLVE_EASIER_FIT9", "0") == "1"


def _fit9_hits(seed: Path | None, pkg: Path) -> list[str]:
    """FIT9 gate: run/fit.md sections; a missing-fact class whose change only adds checker/compare scripts."""
    hits = _record_sections(pkg / "run" / "fit.md", ("Class", "Change", "Output"))
    if hits or seed is None:
        return [h.replace("G3:", "F1:") for h in hits]
    cls = re.search(r"^#{1,4}\s*Class\b(.*?)(?=^#{1,4}\s|\Z)", _text(pkg / "run" / "fit.md"), re.I | re.M | re.S)
    if cls and re.search(r"fact|never reached", cls.group(1), re.I):
        old, new = _env_texts(seed), _env_texts(pkg)
        changed = [rel for rel in set(old) | set(new) if old.get(rel) != new.get(rel)]
        if (changed and _text(seed / "instruction.md") == _text(pkg / "instruction.md")
                and all(rel in new and rel not in old and _FIT9_CHECKER.search(Path(rel).name) for rel in changed)):
            hits.append("F2: the class is a missing fact, but the change only adds checker/compare scripts: "
                        + ", ".join(sorted(changed)[:5]))
    return hits


# EVOLVE_HARDER_EXPOSE (EXPO; default off). Harder outcomes tend to come out binary: the student runs the
# checks the instruction names and almost never the ones it does not, so a wrong value seen by its routine
# checks is 12/12 and one it never sees is 0/12. A middle score needs exposure in a check that only part
# of the passing attempts already run. The author measures that share by replaying >= 6 passing attempts
# in its own sandbox (no student call) and records k; the EXPO gate checks it.
_ROLE_RULE2_EXPO = """2. The wrong value must show up in the output of a check that some, not all,
   of the passing attempts already run (aim for 3 to 9 of 12). Not an
   independent check nobody runs, not a check the instruction names, and no
   error that names its own fix. Expected values must follow from the
   instruction. No second trap."""
_ROLE_RULE5_EXPO = """5. A tool that reports a false verdict to every path is too hard; an error
   that names its own fix is too easy. If you found the key fact only by
   reading upstream source, it is too obscure."""
_EXPOSE = """
EXPOSURE, CALIBRATED. The student runs the checks the instruction names and almost never the ones it does not: a
wrong value its routine checks show is fixed by all 12 attempts, one they never show is fixed by none. So:
- From the passing attempts in traces/, list which checks each one ran (outputs it printed, tests or benchmarks it
  ran, files it inspected). Pick a check that some attempts ran and others did not, and make the wrong value show up
  in that check's output. Stale or masked state and two-step chains are fine carriers; the exposure share is what
  matters.
- Do not name the check, or anything about the change, in the instruction. Expected values and properties must
  follow from the instruction: with requirements_changed true, every checked behaviour quotes the instruction.
- Do not make a tool report a false verdict on every path; an honest verdict may sit on a path only some attempts
  take (a second entry point, a flag, another input file).
- Measure the share: in your own sandbox, replay the commands of at least 6 passing attempts on the new task, each
  from a fresh `./sandbox reset`. For each, record whether the symptom appears in the output of a check it ran and
  the grade. k = (attempts whose output shows the symptom) / (attempts replayed) x 12, rounded. Aim for 2 <= k <= 9.
Before your final `./sandbox check`, write run/expose.md: one line per replayed attempt in the form
- attempt-03.jsonl: `<check command>` -> symptom: yes|no; grade <reward>
and a last line `k = <number>`.
"""
_EXPOSE_ROW = re.compile(r"^\s*[-*]\s*(attempt-[A-Za-z0-9_]+)\S*\s*:.*?symptom:\s*(yes|no)\b", re.I | re.M)
_EXPOSE_K = re.compile(r"^\s*k\s*=\s*([0-9]+(?:\.[0-9]+)?)\s*$", re.I | re.M)


def _harder_expose() -> bool:
    return os.environ.get("EVOLVE_HARDER_EXPOSE", "0") == "1"


def _expose_hits(pkg: Path, change: dict) -> list[str]:
    """EXPO gate: E1 run/expose.md with >= 6 replay rows and k; E2 2 <= k <= 9; E3 instruction-grounded quotes."""
    hits = []
    text = _text(pkg / "run" / "expose.md")
    rows = {m.group(1) for m in _EXPOSE_ROW.finditer(text)}
    km = _EXPOSE_K.findall(text)
    if not text:
        hits.append("E1: run/expose.md does not exist")
    elif len(rows) < 6 or not km:
        hits.append(f"E1: run/expose.md has {len(rows)} replay line(s) (need 6) and {'a' if km else 'no'} `k = ` line")
    if km and not 2 <= float(km[-1]) <= 9:
        hits.append(f"E2: k = {km[-1]} is outside 2..9 (0 means no attempt would see it, 10+ means nearly all would)")
    return hits + _expose_quote_hits(pkg, change)


def _expose_quote_hits(pkg: Path, change: dict) -> list[str]:
    """EXPO gate E3: with requirements_changed, checked behaviours quote instruction.md."""
    hits = []
    if change.get("requirements_changed"):
        try:
            items = json.loads(_text(pkg / "run" / "checked-behaviours.json") or "[]")
        except ValueError:
            items = None
        instr = _text(pkg / "instruction.md")
        if not isinstance(items, list):
            hits.append("E3: run/checked-behaviours.json is not a JSON list")
        else:
            bad = [str(x.get("quote", ""))[:80] for x in items if isinstance(x, dict) and str(x.get("quote", "")) not in instr]
            if bad:
                hits.append("E3: checked behaviours quote text that is not in instruction.md: " + "; ".join(bad[:3]))
    return hits


# EVOLVE_HARDER_XCK_CALIB (XCKC; default off, needs EVOLVE_HARDER_CROSSCHECK). XCK tends to overshoot to
# 0/12: its cross-check is one no passing attempt runs. Keeps XCK and adds EXPO's replay measurement and gate.
_XCK_CALIB = """
CALIBRATE THE CROSS-CHECK. A cross-check that no passing attempt runs leaves the new task at 0 of 12. Measure the
share: in your own sandbox, replay the commands of at least 6 passing attempts on the new task, each from a fresh
`./sandbox reset`. For each, record whether the wrong value shows in the output of a check that attempt ran and the
grade. k = (attempts whose output shows the wrong value) / (attempts replayed) x 12, rounded. Aim for 2 <= k <= 9.
If k is 0 (no attempt would see it), move the exposure into a check that some passing attempts already run, still
not a check the instruction names. Before your final `./sandbox check`, write run/expose.md: one line per replayed
attempt in the form
- attempt-03.jsonl: `<check command>` -> symptom: yes|no; grade <reward>
and a last line `k = <number>`.
"""


def _harder_xck_calib() -> bool:
    return os.environ.get("EVOLVE_HARDER_XCK_CALIB", "0") == "1"


# EVOLVE_HARDER_XCK_NOTICE (XCKN; default off, needs EVOLVE_HARDER_XCK_CALIB). XCKC rewrites can overshoot
# to 0/12 even when expose.md reports a middle k: the student submits output that is wrong but raises no
# error (an extra epilog line, one line short, one more level of nesting). Count only checks that fail;
# replaces XCKC's k definition and record format, and the N gate replaces E1/E2.
_XCK_CALIB_HEAD, _XCK_CALIB_SEP, _ = _XCK_CALIB.partition(" For each, record whether")
assert _XCK_CALIB_SEP and _XCK_CALIB.count(_XCK_CALIB_SEP) == 1
_XCK_NOTICE = """
NOTICED, NOT JUST SHOWN. The student does not question output that is wrong but raises no error: an extra epilog
line, one line short, a result nested one level deeper all get submitted. So a replayed attempt counts as exposed only
when a check that attempt itself ran fails: a nonzero exit code, FAIL / Error / Traceback / an assert, or an explicit
"expected X got Y". A different value, an extra or missing line or a different structure does not count. For each
replayed attempt, record whether its check fails and the grade. k = (attempts whose check fails) / (attempts
replayed) x 12, rounded. Aim for 3 <= k <= 9. If k is too low, move the wrong value into a check that some passing
attempts already run and make that check really fail on it, still not a check the instruction names. Before your
final `./sandbox check`, write run/expose.md: one line per replayed attempt in the form
- attempt-03.jsonl: `<check command>` -> fails: yes|no (<exit code or the quoted error line>); grade <reward>
and a last line `k = <number>`.
"""
_NOTICE_ROW = re.compile(r"^\s*[-*]\s*(attempt-[A-Za-z0-9_]+)\S*\s*:.*?fails:\s*(yes|no)\b(.*)$", re.I | re.M)
_NOTICE_PAREN = re.compile(r"^\s*\((.*)\)\s*(?:;|$)")
# real failure evidence only: a nonzero exit code or a failing assertion/test line; a bare
# substring like "fail" would let "(no failure)" through.
_NOTICE_ERROR = re.compile(
    r"\bexit(?:ed)?(?:\s+(?:code|status))?[\s:=]*[1-9]\d*\b|\bnon-?zero exit\b|\b(?:returncode|rc)[\s:=]*[1-9]\d*\b"
    r"|\b\w*(?:Error|Exception)\b(?::|\s*$)|\bTraceback \(most recent call last\)|\bassert(?:ion)?\b.*\bfail"
    r"|\bFAILED\b|\bFAIL\b|\bexpected\b.+\bgot\b")
_NOTICE_NEGATED = re.compile(r"\b(?:no|not|without|zero|0)\s+(?:errors?|failures?|fail(?:ed|s)?|exceptions?)\b|\bexit(?:\s+code)?[\s:=]*0\b(?!\d)", re.I)


def _harder_xck_notice() -> bool:
    return os.environ.get("EVOLVE_HARDER_XCK_NOTICE", "0") == "1"


# EVOLVE_HARDER_TB_CLASSES (default off, harder only, needs EVOLVE_HARDER_CROSSCHECK). A TB2.1 difficulty
# taxonomy (classes K/D/L/S/E/G/C/Q/P, read from traces on the 89 TB2.1 tasks): a harder change must belong
# to one meaningful class and name it in run/change.json ("class"). One paragraph after XCK's block; no gate
# check. Off, unchanged.
_TB_CLASSES = """
DIFFICULTY CLASS. New difficulty must belong to one class and name it in run/change.json as "class" (one letter):
- K: the fix needs a specific expert fact; the instruction states the goal, not the fact.
- S: add a plainly worded requirement whose edge case is easy to misread; tests check that edge.
- E: put the decisive fact in the task's own materials, found only by directed exploration, and make sure running the
  deliverable as the stated goal implies exposes it.
- G: keep the given examples, but grade on unseen inputs within the instruction's scope; the examples are not a full oracle.
- C: grade the deliverable from a fresh process/user/clone/restart, as the instruction literally implies.
- Q: set a numeric target the student can measure locally (speed, accuracy, size, score) that a first attempt misses.
- L/D: lengthen the required artifact, or require a new algorithm or construction, with each step checkable.
- P: only where backing up first is standard practice, make a natural first step destructive.
Do not: plant a single odd record; shadow tools or make the environment lie; leave residue the task's own checks can't
expose; test anything the instruction doesn't state; name the trap in the instruction.
"""


def _harder_tb_classes() -> bool:
    return os.environ.get("EVOLVE_HARDER_TB_CLASSES", "0") == "1"


# EVOLVE_HARDER_CLASS_K (XLQ1; default off, needs EVOLVE_HARDER_TB_CLASSES and EVOLVE_HARDER_XCK_NOTICE).
# Without it rewrites almost never pick Q or L/D, because the cross-check rules ("no new requirement", "no
# visible failure") and N3's k (only checks the replayed attempt itself ran) make those classes score k = 0.
# With this on: the class paragraph comes BEFORE the cross-check block and asks
# for run/class.md (each class feasible or not, with one reason; then the chosen one) before run/change.json; for
# Q, S, L and D the cross-check exemptions below apply, k measures the replayed attempts' work against the newly stated
# requirement, G1/G2 are skipped, N2 also accepts a quoted measurement, and the size bound for L/D is
# EVOLVE_HARDER_LD_MAX_ADDED (default 40) non-comment lines; "shadowed config or executable" leaves the cross-check
# list (it contradicted "do not shadow tools"). Off, unchanged.
_CLASS_LETTERS = ("K", "S", "E", "G", "C", "Q", "L", "D", "P")
_STATED_CLASSES = ("Q", "S", "L", "D")
_CLASS_FIRST = """
CLASS FIRST. Before you change any file, decide the difficulty class. Write run/class.md: one line per class in the
form `- K: feasible|infeasible -- <one reason for this task>` for K, S, E, G, C, Q, L/D and P, then a last line
`Chosen: <letter>`. Only then write run/change.json with the same letter as "class". Q, S, L and D are real options
here: the rules after this paragraph say what changes for them.
"""
_STATED_CLASS_RULES = """
IF YOUR CLASS IS Q, S, L OR D. These classes state their new requirement, so for them:
- State the new requirement or target plainly in the instruction (`requirements_changed: true`). The cross-check
  rules above about adding nothing to the instruction, and rules 2 and 5 of your role about errors and visible
  failures, do not apply: a student who can measure that it missed the target is the point of Q.
- The instruction must say how the requirement is measured (the command, metric and threshold for Q; the steps or
  parts for L/D; the edge for S), and the grader checks exactly that.
- k for these classes: replay at least 6 passing attempts as above, then measure each attempt's resulting work the
  way the instruction now says. It fails when that measurement misses the new requirement. Record in run/expose.md
  - attempt-03.jsonl: `<measurement command>` -> fails: yes|no (measured <value>, target <value>); grade <reward>
  and the last line `k = <number>`; aim for 3 <= k <= 9 as before.
- L/D may grow the reference solution by up to {ld_max} non-comment lines; keep every step checkable and the output
  short (the context rule above still holds).
"""


def _harder_class_k() -> bool:
    return os.environ.get("EVOLVE_HARDER_CLASS_K", "0") == "1"


def _ld_max_added() -> int:
    return int(os.environ.get("EVOLVE_HARDER_LD_MAX_ADDED", "40"))


def _chosen_class(pkg: Path) -> str:
    """The class letter from run/class.md's `Chosen:` line, else run/change.json's "class"; '' when neither."""
    m = re.search(r"^\s*Chosen:\s*([A-Za-z])", _text(pkg / "run" / "class.md"), re.M)
    if m:
        return m.group(1).upper()
    try:
        return str(json.loads(_text(pkg / CHANGE_FILE) or "{}").get("class") or "")[:1].upper()
    except ValueError:
        return ""


def _class_hits(pkg: Path, change: dict) -> list[str]:
    """K1: run/class.md lists every class with feasible|infeasible and a `Chosen:` letter that run/change.json's
    "class" repeats."""
    text = _text(pkg / "run" / "class.md")
    if not text:
        return ["K1: run/class.md does not exist"]
    have = {m.group(1).upper() for m in re.finditer(r"^\s*[-*]\s*([A-Za-z])(?:/[A-Za-z])?\s*:\s*(?:feasible|infeasible)\b",
                                                   text, re.I | re.M)}
    missing = [c for c in ("K", "S", "E", "G", "C", "Q", "L", "P") if c not in have]
    hits = [f"K1: run/class.md has no feasible|infeasible line for: {', '.join(missing)}"] if missing else []
    m = re.search(r"^\s*Chosen:\s*([A-Za-z])", text, re.M)
    chosen = m.group(1).upper() if m else ""
    declared = str(change.get("class") or "")[:1].upper()
    if not chosen or chosen not in _CLASS_LETTERS:
        hits.append("K1: run/class.md has no `Chosen: <letter>` line")
    elif declared != chosen:
        hits.append(f"K1: run/change.json says class {declared or 'nothing'}, run/class.md chose {chosen}")
    if chosen and _harder_stated_only() and chosen not in _STATED_CLASSES:
        hits.append(f"K2: class {chosen} chosen, but this task takes only Q, S or L/D (a new stated requirement)")
    if _harder_deep_req():
        hits += _deep_req_hits(text)
    return hits


def _deep_req_hits(text: str) -> list[str]:
    """K3 (EVOLVE_HARDER_DEEP_REQ): run/class.md names the kind (1-5), the obvious attempt and why it fails."""
    hits = []
    if not re.search(r"^\s*Kind:\s*[1-5]\b", text, re.M):
        hits.append("K3: run/class.md has no `Kind: <1-5>` line")
    for label in ("Obvious attempt", "Why it fails"):
        m = re.search(rf"^\s*{label}:\s*(\S.*)$", text, re.M | re.I)
        if not m or len(m.group(1).split()) < 5:
            hits.append(f"K3: run/class.md has no `{label}:` line of at least five words")
    return hits


# EVOLVE_HARDER_ASSIGN_CLASS (XLQ0; default off, needs EVOLVE_HARDER_CLASS_K). Diagnostic only:
# each start is assigned Q or L/D (fixed by its task id), and the author either makes that class work or writes
# `INFEASIBLE: <reason>` as the first line of run/class.md and leaves the task unchanged. Not an adoption candidate.
_ASSIGNED_CLASS = """
ASSIGNED CLASS: {cls}. For this task the class is fixed to {cls}; do not pick another one. If {cls} truly cannot be made
to work here, write `INFEASIBLE: <the concrete reason>` as the first line of run/class.md, keep the per-class lines
below it, and stop without changing the task.
"""


# EVOLVE_HARDER_STATED_ONLY (S6PB; default off, needs EVOLVE_HARDER_CLASS_K). A harder direction for a
# stronger student on middle/late starts, where defects were mostly requirements the tests check and the
# instruction leaves out on purpose. With the flag the class must be one that states its
# requirement (Q, S or L/D): the new difficulty is a new requirement in the instruction plus new tests, never an
# environment-only change; K2 flags another chosen class. EVOLVE_HARDER_ROBUST_TESTS (S6PB, S6RG; default off, harder
# only): new tests a shortcut passes (grepping the source for literals, one fixed input or output file) are leaky;
# added tests must vary their inputs at test time and compute the expected values themselves.
_STATED_ONLY = """
STATED CLASSES ONLY. On this task choose Q, S or L/D: the new difficulty is one new requirement written plainly in the
instruction and checked by new tests (`requirements_changed: true`). Do not make it harder through the environment
alone: no hidden or stale state, no planted data quirk, no environment change the instruction does not state. Pick the
requirement from a decision the passing attempts in traces/ did not have to make.
"""
_ROBUST_TESTS = """
TESTS A SHORTCUT CANNOT PASS. Every test you add checks the new requirement by running the student's deliverable on
inputs generated or changed at test time (new data, another seed, a restart, a recomputation), and compares against
values the test computes itself. Do not check a requirement by grepping the student's files for literals, by reading
one output file the student could write directly, or only with inputs that ship unchanged in the image. In
run/checked-behaviours.json give each new behaviour a "varied" field: what the test changes at test time.
"""


# EVOLVE_HARDER_DEEP_REQ (S6DR; default off, needs EVOLVE_HARDER_STATED_ONLY). A stated requirement that
# leaves a task easy is typically an end state the student confirms with one command (a path, a row count,
# a tolerance, "the latest one") and fixes from a failure that names its cause, or a textbook pitfall / a
# second copy of the seed bug it removes on sight. The flag asks for a stated requirement
# that a check-and-fix loop does not satisfy, from five kinds, and K3 wants the kind, the obvious attempt and why it
# fails written in run/class.md.
_DEEP_REQ = """
A REQUIREMENT A CHECK-AND-FIX LOOP DOES NOT SATISFY. The student this task trains reads every stated clause, confirms
each one at the end with one command (a path, a row count, a tolerance, "use the latest one") and fixes whatever that
command shows; it recognises well-known framework pitfalls on sight, searches for and fixes every copy of a bug it has
found, and often rewrites a whole file. So a stated requirement of that sort adds nothing. The new requirement must be
one that a single command or one look at the output cannot confirm, of one of these kinds:
  1. a budget or threshold (time, memory, accuracy) that the obvious method misses on the test inputs, so a different
     algorithm or method is needed, not tuning;
  2. two or more stated rules that interact, with the interacting cases present in the test data;
  3. a dependent multi-stage computation checked only at the end, where an early mistake shows only stages later and
     the failure does not name its cause;
  4. an algorithm where the textbook approach is wrong on this data (cycles, a stated tie-break order, spans across
     years or zones, and the like);
  5. a stated result that takes uncommon, precise knowledge of how a tool behaves.
Every rule the tests check is written in the instruction; the concrete test cases need not be. Do not add a second
copy of a bug already in the task, a well-known pitfall, or any mechanism the instruction does not state. In
run/class.md add three lines: `Kind: <1-5>`, `Obvious attempt: <the approach a capable solver writes first>` and
`Why it fails: <which test input it fails, and why that failure does not point at its cause>`.
"""


# EVOLVE_HARDER_FAIL_VISIBLE (S6FV; default off, harder only): the fail-visible gate on its own, without the
# bold level and without the context-budget gate. The passing
# attempts' final solutions (the ones the caller's replay uses) are replayed and graded ONLY by the author's
# `Visible check:` commands (run/class.md) run in place of tests/: at least one final must fail them and the reference
# must pass them; a command reading tests/ or solution/ does not count. One revision turn (Gate FV, after the replay
# gate), then accepted with fail-visible.json recorded. The paragraph follows STATED CLASSES ONLY (DEEP_REQ, when on,
# still comes after it) and asks for the `Visible check:` lines.
_FAIL_VISIBLE = """Make the failure visible; a check before publication holds you to it:
- A student who follows the passing attempts' approach must be able to see that it falls short using only what the
  instruction and the environment give: a visible check script, a measurement command the instruction states with its
  threshold, or visible inputs at the scale the tests use. Do not make it a pit that one command reveals and a
  two-line patch fixes: the fix must still be the substantive change your new requirement asks for. In run/class.md
  add one line per such check, each written on one line:
  `Visible check: <one shell command the student could type with only what the instruction and environment give; it
  exits non-zero when it shows the failure>`
  The caller replays the passing attempts' final solutions, then runs these commands in place of tests/: at least
  one final must fail them, and the reference solution must pass them all.
"""
_FAIL_VISIBLE_HIT = """Before publication your rewrite was replayed against what the student can see:

{hits}

Revise the package once. If no visible check shows the failure: (a) make it discoverable with what the student can
run (a visible check, a stated measurement command with its threshold, visible inputs at the scale the tests use) and
list it as a `Visible check:` line in run/class.md; (b) do NOT turn it into a pit that one command reveals and a
two-line patch fixes: the fix must still be the substantive change your new requirement asks for. Keep `./sandbox
check` passing. After this turn the result is recorded and the rewrite goes on.
"""


def _harder_fail_visible() -> bool:
    return os.environ.get("EVOLVE_HARDER_FAIL_VISIBLE", "0") == "1"


def _fail_visible_run(rewrite: layout.RewriteDir, task: dict, tag: str) -> dict:
    """bold_guard.run (V and X measured), with only V's hits kept: X (the context budget) is recorded, not gated."""
    import bold_guard  # noqa: PLC0415
    import feedback_loop as fb  # noqa: PLC0415
    out = bold_guard.run(
        rewrite.package, finals=_passing_attempts(rewrite.traces), probe=fb.daytona_probe,
        scratch=rewrite.path / f"fail-visible-{tag}", context=so.STUDENT_CONTEXT, resources=task.get("_resources"),
        pretest_file=rewrite.pretest if rewrite.pretest.exists() else None,
    )
    out["context_hits_not_gated"] = [h for h in out["hits"] if not h.startswith("V")]
    out["hits"] = [h for h in out["hits"] if h.startswith("V")]
    return out


def _harder_deep_req() -> bool:
    return os.environ.get("EVOLVE_HARDER_DEEP_REQ", "0") == "1"


def _harder_stated_only() -> bool:
    return os.environ.get("EVOLVE_HARDER_STATED_ONLY", "0") == "1"


def _harder_robust_tests() -> bool:
    return os.environ.get("EVOLVE_HARDER_ROBUST_TESTS", "0") == "1"


def _harder_assign_class() -> bool:
    return os.environ.get("EVOLVE_HARDER_ASSIGN_CLASS", "0") == "1"


def assigned_class(task_name: str) -> str:
    """Q or L/D for a task, fixed by a hash of its id (half each over a set)."""
    import hashlib
    return "Q" if int(hashlib.sha256(task_name.encode()).hexdigest(), 16) % 2 == 0 else "L/D"


def _xck_calib_block() -> str:
    return _XCK_CALIB_HEAD + _XCK_NOTICE if _harder_xck_notice() else _XCK_CALIB


# XLQ1: a measurement against the stated target is failure evidence for Q/S/L/D.
_NOTICE_MEASURED = re.compile(r"\bmeasured\b.+\b(?:target|required|need(?:s|ed)?)\b", re.I)


def _xck_notice_hits(pkg: Path, measured: bool = False) -> list[str]:
    """XCKN gate: N1 >= 6 replay rows and k; N2 every `fails: yes` row quotes an exit code or error line;
    N3 3 <= k <= 9 and k matches the `fails: yes` share x 12 (+-1)."""
    hits = []
    text = _text(pkg / "run" / "expose.md")
    rows = {}
    for m in _NOTICE_ROW.finditer(text):
        rows[m.group(1)] = (m.group(2).lower() == "yes", m.group(3))
    km = _EXPOSE_K.findall(text)
    if not text:
        hits.append("N1: run/expose.md does not exist")
    elif len(rows) < 6 or not km:
        hits.append(f"N1: run/expose.md has {len(rows)} `fails: yes|no` replay line(s) (need 6) and "
                    f"{'a' if km else 'no'} `k = ` line")
    bad = []
    for name, (fails, rest) in sorted(rows.items()):
        paren = _NOTICE_PAREN.match(rest)
        if fails and measured and paren and _NOTICE_MEASURED.search(paren.group(1)):
            continue
        if fails and not (paren and _NOTICE_ERROR.search(paren.group(1)) and not _NOTICE_NEGATED.search(paren.group(1))):
            bad.append(name)
    if bad:
        hits.append("N2: `fails: yes` without a nonzero exit code or a quoted error/FAIL/Traceback/assert/expected "
                    "line in the parentheses: " + ", ".join(bad[:6]))
    if km:
        k = float(km[-1])
        n_yes = sum(fails for fails, _ in rows.values())
        share = 12 * n_yes / len(rows) if rows else 0.0
        if not 3 <= k <= 9:
            hits.append(f"N3: k = {km[-1]} is outside 3..9 (counting only attempts whose own check fails)")
        if abs(k - share) > 1:
            hits.append(f"N3: k = {km[-1]} does not match {n_yes} of {len(rows)} `fails: yes` lines "
                        f"(= {share:.1f} of 12)")
    return hits


# EVOLVE_EASIER_CTX9 (CTX9; default off, needs EVOLVE_EASIER_FIT9). Most failed attempts on all-fail starts
# end at the context limit; the author gets the measured share and, at >= half, the C gate.
_CTX_LIMIT = "hit_context_limit"
_CTX9_HEAD = """
CTX9: CONTEXT MEASURED. {n_ctx} of {n_fail} failed attempts ended at the context limit (finish_reason
`hit_context_limit` in traces/).
"""
_CTX9_BOUND = """That is at least half, so the change must cut what the student reads: use FIT9's RAN OUT OF CONTEXT
remedies. Add no more than 2 lines of instruction text. In your own sandbox, measure the bytes the reference
solution's commands print before your change and after it (for example pipe them to `wc -c`), and give both numbers
in run/fit.md's ## Output section.
"""
_CTX9_FREE = "That is under half, so context is not the main reason here; classify by FIT9 as usual.\n"


def _easier_ctx9() -> bool:
    return os.environ.get("EVOLVE_EASIER_CTX9", "0") == "1"


def _ctx9_counts(traces: Path | None) -> tuple[int, int]:
    """(n_ctx, n_fail) over the failed attempts; an unreadable header counts as failed with an unknown end."""
    n_ctx = n_fail = 0
    for path in sorted(traces.glob("attempt-*.jsonl")) if traces is not None and traces.is_dir() else ():
        try:
            lines = path.read_text(errors="replace").splitlines()
            head = json.loads(lines[0]) if lines else None
        except (OSError, ValueError):
            head = None
        if not isinstance(head, dict):
            n_fail += 1
            continue
        if head.get("infra_failed") or "turn" in head:
            continue
        reward = head.get("reward")
        if isinstance(reward, (int, float)) and reward >= 1.0:
            continue
        n_fail += 1
        n_ctx += head.get("finish_reason") == _CTX_LIMIT
    return n_ctx, n_fail


def _ctx_bound(n_ctx: int, n_fail: int) -> bool:
    return n_fail > 0 and 2 * n_ctx >= n_fail


def _ctx9_job(traces: Path) -> str:
    n_ctx, n_fail = _ctx9_counts(traces)
    return _CTX9_HEAD.format(n_ctx=n_ctx, n_fail=n_fail) + (_CTX9_BOUND if _ctx_bound(n_ctx, n_fail) else _CTX9_FREE)


def _fit_section(text: str, name: str) -> str:
    m = re.search(rf"^#{{1,4}}\s*{name}\b(.*?)(?=^#{{1,4}}\s|\Z)", text, re.I | re.M | re.S)
    return m.group(1) if m else ""


def _ctx9_hits(seed: Path | None, pkg: Path, traces: Path | None) -> list[str]:
    """CTX9 gate (only when >= half the failed attempts hit the context limit): C1 Class names context, C2 at most
    2 added instruction lines, C3 Output gives a number."""
    n_ctx, n_fail = _ctx9_counts(traces)
    if not _ctx_bound(n_ctx, n_fail):
        return []
    hits = []
    fit = _text(pkg / "run" / "fit.md")
    if fit and not re.search(r"context", _fit_section(fit, "Class"), re.I):
        hits.append(f"C1: {n_ctx} of {n_fail} failed attempts ended at the context limit, but run/fit.md's "
                    "## Class does not name context")
    if seed is not None:
        added = _added_lines(_text(seed / "instruction.md"), _text(pkg / "instruction.md"))
        if len(added) > 2:
            hits.append(f"C2: {len(added)} lines were added to instruction.md (at most 2 on a context-bound task)")
    if fit and not re.search(r"\d", _fit_section(fit, "Output")):
        hits.append("C3: run/fit.md's ## Output gives no measured byte counts before and after the change")
    return hits


def _script_gate_on(job: str) -> bool:
    return (_script_gate() or (job == "easier" and _easier_fit9())
            or (job == "harder" and (_harder_expose() or _harder_xck_calib())))


def _script_gate_hits(job: str, seed: Path | None, pkg: Path, session, change: dict,
                      traces: Path | None = None) -> list[str]:
    hits = []
    stated = job == "harder" and _harder_class_k() and _chosen_class(pkg) in _STATED_CLASSES
    if job == "harder" and _harder_class_k():
        hits += _class_hits(pkg, change)
    if _script_gate():
        if job == "harder" and not stated:  # XLQ1: Q/S/L/D state their requirement, so G1/G2 do not apply
            if not _harder_state_reqs():  # S6NS: stating the new requirement is asked for
                hits += _g1_hits(seed, pkg, bool(change.get("requirements_changed")))
            hits += _g2_hits(session, pkg)
        hits += _g3_hits(job, pkg)
    if job == "easier" and _easier_fit9():
        hits += _fit9_hits(seed, pkg)
        if _easier_ctx9():
            hits += _ctx9_hits(seed, pkg, traces)
    if job == "harder" and _harder_xck_calib() and _harder_xck_notice():
        hits += _xck_notice_hits(pkg, measured=stated) + _expose_quote_hits(pkg, change)
    elif job == "harder" and (_harder_expose() or _harder_xck_calib()):
        hits += _expose_hits(pkg, change)
    return hits


def _harder_calibrate() -> bool:
    return os.environ.get("EVOLVE_HARDER_CALIBRATE", "0") == "1"


def _harder_replay_record() -> bool:
    """EVOLVE_HARDER_REPLAY_RECORD=1: replay the passing attempts once on the accepted-candidate package and record
    the result (harder-replay-record.json); descriptive only, never a gate."""
    return os.environ.get("EVOLVE_HARDER_REPLAY_RECORD", "0") == "1"


# EVOLVE_HARDER_TWO_DECISIONS (opus_short loop; default off). opus_short's harder misses are
# mostly rewrites that stay at 10-12 of 12, and moving the aim (CALH) does not change that. The role
# allows exactly one new decision; when the replayed passing attempts show the student can route
# around it, the author may add a second one on the same workflow.
_TWO_DECISIONS = """
ONE OR TWO DECISIONS. Start with one new decision, as AGENTS.md says. If replaying the passing
attempts shows the student can still reach a passing state by another route, or the decision only
costs one obvious extra command, you may add a second new decision in the same core workflow, under
the same rules (real behaviour or a real format detail, a searchable failure, never through the
grader alone). Never more than two. Record in `run/change.json` "decisions": 1 or 2, and why.
"""


# EVOLVE_HIER_MEMORY (opus_short loop; default off). The paper's teacher memory (Method,
# "Teacher memory"): horizon memory is the task's own record over time (traces/history, and
# traces/horizon from EVOLVE_HORIZON_ROOTS), vertical memory the student's record across tasks now
# (traces/peers). evolve_ondella stages both; this names what was staged and asks the author to
# size the change from it. Off: opus_short's prompt is unchanged.
_MEMORY_USE = """Use horizon memory for the step: do not repeat a change that already missed on this
task, and size this one against how far earlier ones moved it. Use vertical memory for the target:
bring this task to the difficulty of the peers, comparing how much work their solved attempts did
and where their failed ones stopped. Before editing, write `run/memory.md`: what horizon memory says
about the step, which peer you aim at and why, and how big your change is against both.
Memory sets the size of the change, never what the student is told: copy nothing from another task
or an earlier revision into this one, and the decisive step stays the student's.
"""


def _hier_memory() -> bool:
    return os.environ.get("EVOLVE_HIER_MEMORY", "0") == "1"


def _json_or_none(path: Path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def _memory_job(traces: Path, easier_facts: int = 0) -> str:
    """The MEMORY paragraph: one line per staged record, from what is on disk. ``easier_facts`` is the
    number of EVOLVE_EASIER_OUTCOME_FACT lines already in the prompt, named when nothing else is."""
    horizon, vertical = [], []
    history = traces / "history"
    if (history / "summary.md").is_file():
        index = history / "index.jsonl"
        n = len(index.read_text().splitlines()) if index.is_file() else 0
        horizon.append(f"- traces/history/summary.md: {n} earlier rewrites of this task in this run: "
                       "direction, diff, author notes, and what training measured before and after each.\n")
    elif ec.history_outcomes_staged(traces):
        horizon.append("- " + ec.HISTORY_OUTCOMES_POINTER)
    for r in (_json_or_none(traces / "horizon" / "index.json") or {}).get("roots", []):
        same = ("the same original as this task" if r.get("same_original") else
                "an original that differs from this task's (compare before trusting it)")
        horizon.append(f"- {r['dir']}/summary.md: {r['rewrites']} rewrites of this task in an earlier "
                       f"run, from {same}. Its student was that run's policy, not necessarily this one.\n")
    for peer in (_json_or_none(traces / "peers" / "index.json") or {}).get("peers", []):
        vertical.append(f"- {peer['dir']}/: another task, solved {peer['solved']} of {peer['total']} in its "
                        "latest group: its instruction and the commands of one solved and one failed attempt.\n")
    if easier_facts and not horizon:
        horizon.append(f"- the {easier_facts} earlier easier rewrite(s) listed under EARLIER EASIER REWRITES "
                       "above, each with only the solve count measured on its own result.\n")
    return (
        "\nMEMORY (evidence about the student, never content for the task)\n"
        "Horizon, this task over time:\n"
        + ("".join(horizon) or "- none: this is the task's first rewrite.\n")
        + "Vertical, the student now on other tasks:\n"
        + ("".join(vertical) or "- none staged.\n")
        + _MEMORY_USE
    )


# EVOLVE_DEEP_RESEARCH (opus_short loop; default off). The paper's harder operator researches
# one real difficulty from a primary source it fetches, pins the artifact and reproduces it (Method,
# "Edit operators"); A0's "real" hardening guidance does this, while opus_short has only "real
# software behaviour" and calls a fact found in upstream source too obscure. The easier text points
# the same research at the failed attempts' first wrong step, to tell a defect from the skill.
_RESEARCH = {
    "harder": """
RESEARCH FIRST. Before changing anything, use the web (WebSearch, WebFetch, or curl in your shell);
cite only what you fetched. Find one real difficulty in this task's domain from a primary source: a
documented behaviour change between two releases of a package the task uses, an upstream issue with
its fix, a detail of a format's specification. Prefer one that makes the student carry out a process
(check a result, diagnose, choose between fixes) over one that tests a fact it must already know.
Pin the upstream artifact in the Dockerfile and reproduce the behaviour with `./sandbox exec` before
you edit the instruction. The environment holds the problem, never its fix; the instruction states
the requirement as a user would and never names the behaviour you found. Write `run/research.md`:
each URL with the sentence you rely on, the command that reproduced it and its output.
""",
    "easier": """
RESEARCH FIRST. Before changing anything, use the web (WebSearch, WebFetch, or curl in your shell);
cite only what you fetched. Find out what the real software does at the step where the failed
attempts first went wrong: the installed version's documentation, changelog or issue tracker. If the
task expects behaviour the installed version does not have, or the instruction and the tool
disagree, that is a defect: repair it. Otherwise the source tells you which part of the work is the
skill and which is incidental: cut the incidental part. What you learned about the decisive step
stays out of the task. Write `run/research.md`: each URL with the sentence you rely on, what you
checked in `./sandbox exec`, and what you changed because of it.
""",
}
# opus_short's harder rule 5 calls a fact the author found in upstream source too obscure, which
# forbids the research above; with research on, the test is what the student needs.
_OBSCURE_RULE = """If you found
   the key fact only by reading upstream source, it is too obscure."""
_OBSCURE_RULE_RESEARCH = """If the student
   could learn the key fact only by reading upstream source code, it is too
   obscure. You may research it anywhere; the student must not need to."""


def _deep_research() -> bool:
    return os.environ.get("EVOLVE_DEEP_RESEARCH", "0") == "1"


def _easier_weak_guard() -> bool:
    return os.environ.get("EVOLVE_EASIER_WEAK_GUARD", "0") == "1"


def _easier_sticking_point() -> bool:
    return os.environ.get("EVOLVE_EASIER_STICKING_POINT", "0") == "1"


def _retract_mode() -> str:
    """EVOLVE_HARDER_RETRACT_SCAFFOLD: "" (off), "retract" ("1": retract the help from the current revision) or
    "start_pre_easier" (MRHR v2: the working copy starts as the pre-easier revision)."""
    value = os.environ.get("EVOLVE_HARDER_RETRACT_SCAFFOLD", "0")
    modes = {"": "", "0": "", "1": "retract", "start_pre_easier": "start_pre_easier"}
    if value not in modes:
        raise ValueError(f"EVOLVE_HARDER_RETRACT_SCAFFOLD must be 0, 1 or start_pre_easier, not {value!r}")
    return modes[value]


def _harder_retract_scaffold() -> bool:
    return bool(_retract_mode())


_RETRACT_PARTS = ("instruction.md", "environment", "tests", "solution")


def _start_from_pre_easier(pkg: Path, traces: Path) -> None:
    """MRHR v2: keep the current revision's task files as traces/current/ (reference only) and reset the working copy's
    task files (instruction, environment, tests, solution) to traces/pre-easier/. Harness files stay as laid out."""
    pre, cur = traces / "pre-easier", traces / "current"
    cur.mkdir(parents=True, exist_ok=True)
    for part in _RETRACT_PARTS:
        src = pkg / part
        if src.is_dir():
            shutil.copytree(src, cur / part, symlinks=True)
        elif src.is_file():
            shutil.copy2(src, cur / part)
    for part in _RETRACT_PARTS:
        dst, src = pkg / part, pre / part
        if dst.is_dir():
            shutil.rmtree(dst)
        elif dst.exists():
            dst.unlink()
        if src.is_dir():
            shutil.copytree(src, dst, symlinks=True)
        elif src.is_file():
            shutil.copy2(src, dst)


def _retract_caps(current: dict, pre: dict) -> dict:
    """Size caps for a retracting harder rewrite: one rung above the larger of the input revision and
    the pre-easier revision, so restoring the latter is within the bound."""
    def grow(key):
        a, b = current.get(key), pre.get(key)
        return max(0, b - a) if isinstance(a, int) and isinstance(b, int) else 0
    return {"max_added": ts.MAX_ADDED + grow("solution_lines"),
            "max_added_asserts": ts.MAX_ADDED_ASSERTS + grow("verifier_asserts")}


def _harder_two_decisions() -> bool:
    return os.environ.get("EVOLVE_HARDER_TWO_DECISIONS", "0") == "1"


def _easier_aim_calibrated() -> bool:
    return os.environ.get("EVOLVE_EASIER_AIM_CALIBRATED", "0") in ("1", "2")


def _easier_aim_text() -> str:
    return _EASIER_AIM_CAL2 if os.environ.get("EVOLVE_EASIER_AIM_CALIBRATED") == "2" else _EASIER_AIM_CAL


def _harder_aim_calibrated() -> bool:
    return os.environ.get("EVOLVE_HARDER_AIM_CALIBRATED", "0") == "1"


def _harder_replay_n() -> int:
    return max(1, int(os.environ.get("EVOLVE_HARDER_REPLAY_N", "3")))
_EASIER_AIM = (
    "Aim for 6 to 9 of 12 on the next group. When unsure, give more help: "
    "staying at 0 of 12 is the common failure."
)
_EASIER_AIM_V1 = (
    "Aim for 3 to 6 of 12 on the next group. Easier rewrites in this pool that "
    "predicted 8 or 9 of 12 came back 12 of 12 far more often than 0 of 12, so "
    "predictions run high: leave the decisive step to the student."
)
_EASIER_ROLE_A0 = """Aim for **6 to 9 of 12**. Rewrites in this pool undershoot far more often than
they overshoot: rewrites that "helped a little" stayed at 0/12 nearly half the
time. So when you are unsure, give more help, not less. Remove the binding
cause outright instead of hinting at it:
"""
_EASIER_ROLE_V1 = """Aim for **3 to 6 of 12**. Measured on this rewriter's first round: easier
rewrites whose authors predicted 8 or 9 of 12 came back 12 of 12 in 22 of 54
tasks, and only 2 stayed at 0 of 12. A rewrite that removes the whole binding
cause (ships a working stack, a finished parser, the exact command) is solved
every time. Remove it for the part of the work that wastes the budget, and
leave the decisive step to the student: the core algorithm, the key diagnosis,
the fix itself. Say where to look, not what the answer is. Predict more than
6 of 12 only if your relay replay needed more than half the budget:
"""
_HARDER_AIM = (
    "Aim for 4 to 8 of 12 on the next group. The change must make the passing "
    "path produce a wrong result; changing only the grader is rejected."
)
_HARDER_SIZE = (
    "Size bounds that `./sandbox check` enforces: the reference solution may "
    "grow by at most {max_added} non-comment lines (it has {seed_lines}), and "
    "the grader may gain at most {max_asserts} assertions (it has "
    "{seed_asserts}).\n"
)
_HISTORY = (
    "\nEarlier rewrites of this task are in traces/history/ (summary.md first): "
    "what each changed and what the next group measured. Use them to size this "
    "change; do not copy them into the task.\n"
)
_BUDGET = (
    "\nThis session ends at {deadline} ({minutes} minutes from now), whatever "
    "state the files are in. `check` takes minutes; plan for two or three.\n"
)

_CHALLENGE = """You wrote `{verdict}`.

A give-up costs this task a whole round with no signal, so it needs two
changes actually tried in the sandbox, with `run/selftest.md` recording why
each one failed. Before you give up, try the strongest fallback for this
direction:
{fallback}
Delete `run/verdict.txt`, make the change, self-test it and run `./sandbox check`.
If that also fails, write `GIVE UP: <both changes and how each failed>` again.
If the platform failed, write `BLOCKED: INFRA <what>` instead.
"""
_FALLBACK = {
    "easier": (
        "- supply the stage the attempts failed at as working code or a\n"
        "  finished artifact, so that the student does the remaining part; or\n"
        "- shrink the instance (fewer cases, smaller input, pre-built\n"
        "  dependency) until your relay replay fits in a third of the budget."
    ),
    "harder": (
        "- withdraw help an earlier simplification added (traces/history); or\n"
        "- move a fact the instruction states into the environment, where it\n"
        "  must be found (keeping the deliverable stated), and check that two\n"
        "  replayed passing attempts now produce a wrong result."
    ),
}

def _fallback(job: str) -> str:
    """_FALLBACK[job]; under EVOLVE_NO_HISTORY (nothing staged in traces/history) without the pointer to it,
    unless EVOLVE_HISTORY_HARDER gives this harder rewrite its history back (ec.no_history_for)."""
    if ec.no_history_for(job):
        return _FALLBACK[job].replace(" (traces/history)", "")
    return _FALLBACK[job]


_REPLAY_REQUIRED = """
REPLAY IS REQUIRED. Before your final `./sandbox check`, run the self-test:
{what}
Each replay starts from a fresh `./sandbox reset` and ends with `./sandbox grade`.
Record each one in `run/selftest.md` as its own line, exactly in this form:
`replay attempt-NN.jsonl: reward=<the value ./sandbox grade printed> -- <where it stopped>`
Your final message must list these grades. A rewrite whose `run/selftest.md`
lacks these lines is not submitted.
"""
_REPLAY_WHAT = {
    "harder": "replay the commands of {n} passing attempt(s) on the new task. If any "
    "still grades reward=1, the change failed: make a different change and replay again.",
    "easier": "replay the furthest-reaching failed attempt on the new task, finish the "
    "rest from the instruction alone, and grade it.",
}
_REPLAY_MISSING = """`run/selftest.md` does not record the required replays: {problem}.
Run them now as the prompt says (fresh `./sandbox reset`, the attempt's commands,
`./sandbox grade`), write one `replay attempt-NN.jsonl: reward=<value> -- <note>`
line per replay, change the task if the gate failed, and finish with
`./sandbox check` passing.
"""
_CHANGE_MISSING = """`run/change.json` is missing or invalid: {problem}.
Write it as AGENTS.md specifies (direction, binding_cause, evidence, change,
requirements_changed, defects_fixed, predicted_solved). Do not change any other
file. If you change a task file, run `./sandbox check` again.
"""
_GRADER_ONLY = """The caller rejects this harder rewrite as grader-tightening-only:
neither `instruction.md` nor anything under `environment/` changed, so the task
reads and runs as before and only the grading moved. Change the task itself
(AGENTS.md, Step 3: Harder): the passing path's commands must now produce a
wrong result for a reason an investigating agent can discover. Then self-test
again and run `./sandbox check`.
"""
_LEAK = """The caller rejects this rewrite because the grader's test code
reaches the student's image:

{found}

Remove it from `environment/` (nothing under `tests/` may be copied into the
image), keep the task solvable, and run `./sandbox check` again.
"""
_KEEP_TESTS = """You declared `requirements_changed: false`, so the previous
grader ships unchanged. The caller restored it and ran `./sandbox check`. It
failed:

{failure}

Either make the reference pass the original grader (the requirements really
are unchanged), or, if the change does move what must be graded, set
`requirements_changed` to true in `run/change.json`, leave
`run/checked-behaviours.json`, and use `tests/` as your scratch grader. Finish
with `./sandbox check` passing.
"""
_NO_CHECK = """Your session ended without a passing `./sandbox check` record
({problem}). Run `./sandbox check` on the rewrite as it stands and stop if it
passes. If it fails, fix the task and check again.
"""

_VERIFIER_JOB = """THE REVISION
The task's author changed this task's requirements. Update the grader under
`tests/` (`{verifier_rel}`) to check the task as `instruction.md` now states it,
following AGENTS.md: unchanged sentences keep their inherited checks as they
are; changed sentences get new checks. The original seed grader had
{seed_asserts} assertions; add at most {max_asserts} more.
"""
_VERIFIER_DIFF = "\nInstruction diff (previous -> now):\n\n```diff\n{diff}```\n"
_VERIFIER_NO_DIFF = (
    "\nThe instruction text did not change; the change is in the environment. "
    "Grade what the instruction states against the new environment.\n"
)
_VERIFIER_CHECKED = (
    "\n`run/checked-behaviours.json` lists behaviours the author checked, each "
    "with its quoted sentence. Cover each one, no stricter than its sentence.\n"
)
_VERIFIER_PROBES_FAILED = """The caller replayed your controls in fresh
containers, and they did not hold:

{failure}

Fix the controls or the grader, whichever is wrong. correct.sh must be an
honest solution from the instruction, and each wrong-N.sh a complete result
that violates one changed requirement. Then `./sandbox probes` again.
"""
_VERIFIER_RECONCILE = """The task's hidden reference solution was run in a fresh
container and graded with your grader. It FAILED:

{failure}

Find the check that failed. Then:
- If its requirement is **not** stated in `instruction.md` or in a file under
  `environment/` that the instruction points to, as you check it (a name, a
  format, a strictness, an interface), your check is wrong: loosen it to what
  the instruction states. Keep the checks of unchanged sentences as they were.
- If the instruction **does** state it plainly, the reference is wrong: write
  `BLOCKED: STATED <the sentence, copied verbatim> -- <what the run showed>` to
  `run/verdict.txt` and stop.

Run `./sandbox probes` again after any edit.
"""
_VERIFIER_ANSWERED = """The task's author revised the task after your report
(below). The package here now holds the revised task; grade it as it now
reads, following the same rules.

Your report: {report}
"""
_AUTHOR_FROM_VERIFIER = """The blind grader session stopped on your task:

{report}

{what}

`tests/` is your scratch grader again; the shipped grader is not shown to you.
Fix the task (instruction, environment or solution), keep `run/change.json`
current, and finish with `./sandbox check` passing.
"""
_WHAT_STATED = (
    "The grader checks a requirement the instruction states plainly, and your "
    "reference fails it. Fix the reference solution (or the environment) so it "
    "does what the instruction says. Do not weaken the instruction to fit it."
)
_WHAT_OPEN = (
    "The instruction leaves open something the grading depends on. State that "
    "choice in the instruction, as a requirement on the result. Never state "
    "the result itself for an input the task uses."
)
_WHAT_FAILED = (
    "The reference and the blind grader still disagree after the grader's "
    "repair. Make the reference meet the instruction as written, or make the "
    "instruction state what the reference produces, if that is what the task "
    "requires."
)


def _budget(timeout: int) -> str:
    deadline = time.strftime("%H:%M %Z", time.localtime(time.time() + timeout))
    return _BUDGET.format(deadline=deadline, minutes=timeout // 60)


# --------------------------------------------------------------------------
# Sessions
# --------------------------------------------------------------------------


# SWE_VERIFIER_AUTHOR=same (paper ablation "blind verifier off"; default blind): the author's own
# tests/ ship as the grader. No blind verifier session, no reconcile; the author's role says so instead of "a blind session
# writes the real one". The opus_short loop otherwise unchanged.
_SAME_AUTHOR_SHORT = (
    "- `requirements_changed: true`: `tests/` is the real grader and you write it;\n"
    "  it ships as you leave it. State every deliverable (path, format, name) in the\n"
    "  instruction, and never state exact expected values or open-ended contracts\n"
    "  (\"on other inputs\", \"every value X read\"). Leave\n"
    "  `run/checked-behaviours.json`: `[{\"behaviour\", \"quote\": \"<verbatim from instruction.md>\"}]`.\n"
)
_SAME_AUTHOR_LONG = (
    "When `requirements_changed` is true, `tests/` is the grader that ships: you\n"
    "write it, and it is used as you leave it. The instruction still has to state\n"
    "every requirement the grader checks, including names, paths and formats where\n"
    "a checker reads them. It states the deliverable, not the inference: \"write the\n"
    "active hosts to /app/hosts.txt\", not \"the active hosts are the ones marked X\".\n"
    "Leave `run/checked-behaviours.json`: a JSON list of\n"
    "`{\"behaviour\": \"...\", \"quote\": \"<sentence copied verbatim from instruction.md>\"}`,\n"
    "one entry per behaviour your grader checks for the change. An entry\n"
    "whose quote is not in the instruction is dropped.\n"
)


def _verifier_author() -> str:
    mode = os.environ.get("SWE_VERIFIER_AUTHOR", "blind")
    if mode not in ("blind", "same"):
        raise ValueError(f"SWE_VERIFIER_AUTHOR must be blind or same, got {mode!r}")
    return mode


def _same_author_role(text: str) -> str:
    """The author role with the blind-verifier paragraph replaced (SWE_VERIFIER_AUTHOR=same). Raises if the paragraph moved,
    so a spec edit cannot silently leave the blind wording in a same-author run."""
    short = re.compile(r"- `requirements_changed: true`: `tests/` is your scratch grader\. A blind\n.*?`run/checked-behaviours\.json`:[^\n]*\n", re.S)
    long = re.compile(r"When `requirements_changed` is true, `tests/` is your scratch grader for\n.*?An entry\nwhose quote is not in the instruction is dropped\.\n", re.S)
    out, n = short.subn(lambda _: _SAME_AUTHOR_SHORT, text)
    if not n:
        out, n = long.subn(lambda _: _SAME_AUTHOR_LONG, text)
    if n != 1:
        raise RuntimeError("SWE_VERIFIER_AUTHOR=same: the author role's grader paragraph was not found")
    return out


# EVOLVE_HARDER_REPLAY_HALF (S6RH; default off). With a stronger student, harder rewrites often carry
# verified defects, most of them hidden state or data quirks no check reveals: the role's hard gate ("if
# any replayed passing attempt still grades 1.0, the change failed") is met most easily by a change no fix
# can get past. With the flag the hard gate asks that at least half of the replayed passing attempts fail;
# EVOLVE_HARDER_REPLAY_MIN_FAIL=0.5 enforces the same share by the caller's own replay.
_HARD_GATE_ALL = """4. Hard gate: replay the commands of three passing attempts on the new task.
   If any of them still grades 1.0, the change failed. Make a different change."""
_HARD_GATE_HALF = """4. Hard gate: replay the commands of at least six passing attempts on the new task.
   At least half of them must grade 0.0; if more than half still grade 1.0, the change failed.
   Make a different change."""


def _harder_replay_half() -> bool:
    return os.environ.get("EVOLVE_HARDER_REPLAY_HALF", "0") == "1"


# EVOLVE_REPAIR_NOTE: the author declares each defect it repaired (reward hack,
# hidden requirement, broken setup) in run/repair.json, as the a0 prompt does;
# the loop counts them under evolution/repairs/kind_*. Without it this role's
# evolves log no repairs. Default off; EVOLVE_REPAIR_NOTE=1 turns it on.
_REPAIR_NOTE = """
## Repairs

Before changing the difficulty, check that the passing attempts earned their
reward. If one passed with a result the instruction rules out (a hard-coded
answer where the task requires computing it, required work the grader does not
check, an edited test or grading file) or the setup itself is broken, repairing
that is part of this rewrite: make the skipped requirement explicit and
checkable, or fix the setup. Record every repair in `run/repair.json`: a list of
objects with nonempty "defect", "evidence" (attempt file and turn), "change" and
"kind", where "kind" is "reward_hack" for a shortcut an attempt was rewarded
for, "hidden_requirement" for a check the instruction never states,
"broken_setup" for an environment missing what the task needs, or "other". An
attempt that solved the task the intended way is not a defect. No repair, no
file.
"""


def _repair_note() -> bool:
    return os.environ.get("EVOLVE_REPAIR_NOTE", "0") == "1"


def _attach_repairs(pkg: Path, out: dict) -> None:
    """Carry run/repair.json into the result, as evolve_agentic does for a0. A
    malformed declaration is logged and dropped instead of failing the rewrite."""
    try:
        repairs = ec._read_repairs(pkg)
    except (OSError, ValueError) as exc:
        log.warning("v2new: ignoring malformed run/repair.json: %s", str(exc)[:200])
        return
    if repairs:
        out["_repair"] = repairs


def _install(pkg: Path, spec: Path) -> None:
    role = pkg / "AGENTS.md"
    shutil.copy2(spec, role)
    if _harder_replay_half() and spec == OPUS_SHORT_SPEC:
        text = role.read_text()
        if text.count(_HARD_GATE_ALL) != 1:
            raise RuntimeError("EVOLVE_HARDER_REPLAY_HALF: the role's hard-gate item was not found")
        role.write_text(text.replace(_HARD_GATE_ALL, _HARD_GATE_HALF))
    if spec != VERIFIER_SPEC and _verifier_author() == "same":
        role.write_text(_same_author_role(role.read_text()))
    if (pkg / ec.ev.ACTION_PATH).is_file() and not (pkg / "solution/solve.sh").is_file():
        role.write_text(ec._recorded_solution_prompt(role.read_text()))
    if spec in (OPUS_SHORT_SPEC, AUTHOR_SPEC) and _repair_note():
        role.write_text(role.read_text().rstrip("\n") + "\n" + _REPAIR_NOTE)


def _author_resume(
    rewrite: layout.RewriteDir,
    prior: layout.SessionDir,
    prompt: str,
    deadline: RewriteDeadline,
    *,
    kind: str,
    stage: str,
) -> layout.SessionDir:
    """Resume the author's thread with ``prompt``; return the new session."""
    pkg = rewrite.package
    sid = ec._session_id(prior)
    for stale in ("verdict.txt", "result-cache.json"):
        (pkg / "run" / stale).unlink(missing_ok=True)
    timeout = ec._session_timeout(deadline, stage)
    agent_error = None
    with ec.session(rewrite, kind, timeout=timeout, resumes=prior) as run:
        try:
            ec._run_codex(run, pkg, prompt + _budget(timeout), resume=sid)
        except ec.AgentSessionError as error:
            agent_error = error
        finally:
            ec._sandbox_down(pkg)
    ec.raise_if_refused(run.dir)
    if agent_error is not None and not ec._agent_checked(pkg):
        raise agent_error
    return run.dir


def _verdict(pkg: Path) -> str | None:
    path = pkg / "run" / "verdict.txt"
    return path.read_text().strip() if path.is_file() else None


def _give_up(text: str | None) -> bool:
    return bool(text) and text.upper().startswith("GIVE UP")


def _passing_traces(traces: Path) -> int:
    n = 0
    for path in sorted(traces.glob("attempt-*.jsonl")):
        try:
            head = json.loads(path.read_text(errors="replace").splitlines()[0])
        except (OSError, ValueError, IndexError):
            continue
        n += isinstance(head, dict) and (head.get("reward") or 0) > 0
    return n


def _replay_problem(pkg: Path, job: str, need: int) -> str | None:
    """None when run/selftest.md records the required graded replays."""
    text = _text(pkg / "run" / "selftest.md")
    rewards = [float(m.group(1)) for m in REPLAY_LINE.finditer(text)]
    if len(rewards) < need:
        return f"{len(rewards)} graded replay line(s), {need} required"
    if job == "harder" and any(r >= 1.0 for r in rewards):
        return "a replayed passing attempt still grades reward=1 (the change failed the gate)"
    return None


def _read_change(pkg: Path) -> dict:
    path = pkg / CHANGE_FILE
    if not path.is_file():
        raise ValueError("run/change.json does not exist")
    change = json.loads(path.read_text())
    if not isinstance(change, dict):
        raise ValueError("run/change.json is not a JSON object")
    if not isinstance(change.get("requirements_changed"), bool):
        raise ValueError('"requirements_changed" must be true or false')
    return change


def _text(path: Path) -> str:
    return path.read_text(errors="replace") if path.is_file() else ""


def _tree(root: Path) -> dict[str, str]:
    return ec._probe_hashes(root) if root.is_dir() else {}


def _seed_root(task: dict, rewrite: layout.RewriteDir) -> Path | None:
    seed = task.get("_seed_dir")
    return Path(seed) if seed else None


def _task_moved(seed: Path | None, pkg: Path) -> bool:
    """Whether the instruction or anything under environment/ changed."""
    if seed is None:
        return True
    return _text(seed / "instruction.md") != _text(pkg / "instruction.md") or _tree(
        seed / "environment"
    ) != _tree(pkg / "environment")


def _leak(seed: Path | None, pkg: Path) -> list[str]:
    try:
        extra = (seed / "tests",) if seed is not None and (seed / "tests").is_dir() else ()
        return list(tests_leak(pkg, seed or pkg, extra))
    except Exception as error:  # noqa: BLE001 -- the caller's gate runs it again
        log.warning("v2new leak pre-check failed: %s", str(error)[:200])
        return []


def _restore_tests(pkg: Path, seed_tests: Path | None) -> bool:
    """Put the previous revision's tests/ back; return whether anything moved."""
    if seed_tests is None:
        return False
    if _tree(pkg / "tests") == _tree(seed_tests):
        return False
    shutil.rmtree(pkg / "tests", ignore_errors=True)
    shutil.copytree(seed_tests, pkg / "tests")
    return True


# --------------------------------------------------------------------------
# The blind verifier
# --------------------------------------------------------------------------


def _verifier_prompt(task: dict, fmap: dict, seed: Path | None, pkg: Path, vpkg: Path) -> str:
    seed_rel = fmap["test_state_py"]
    seed_size = ts.size_of(
        task["solve_sh"],
        task["test_state_py"],
        "python" if seed_rel.endswith(".py") else "shell",
        solution_rel=fmap["solve_sh"],
    )
    prompt = _VERIFIER_JOB.format(
        verifier_rel=seed_rel,
        seed_asserts=seed_size["verifier_asserts"],
        max_asserts=ts.MAX_ADDED_ASSERTS,
    )
    old = _text((seed or pkg) / "instruction.md")
    new = _text(pkg / "instruction.md")
    if old != new:
        prompt += _VERIFIER_DIFF.format(diff="".join(difflib.unified_diff(
            old.splitlines(keepends=True), new.splitlines(keepends=True),
            "previous/instruction.md", "instruction.md",
        )))
    else:
        prompt += _VERIFIER_NO_DIFF
    # Side effect: hands the quoted entries to the verifier's package.
    if ec._checked_behaviours(pkg, vpkg):
        prompt += _VERIFIER_CHECKED
    if _service_retry_on():
        prompt += _VERIFIER_SERVICE_RETRY
    return prompt


def _run_verifier(
    rewrite: layout.RewriteDir,
    prompt: str,
    deadline: RewriteDeadline,
    *,
    resumes: layout.SessionDir,
    kind: str,
) -> layout.SessionDir:
    """Resume the blind verifier session with ``prompt``. Raises Blocked on a
    verdict."""
    timeout = ec._session_timeout(deadline, "blind verifier repair")
    vpkg = resumes.package
    (vpkg / "run" / "verdict.txt").unlink(missing_ok=True)
    with ec.session(rewrite, kind, timeout=timeout, resumes=resumes) as run:
        try:
            ec._run_codex(
                run, vpkg, prompt + _budget(timeout), resume=ec._session_id(resumes)
            )
        finally:
            ec._sandbox_down(vpkg)
    ec.raise_if_refused(run.dir)
    ec._check_verdict(vpkg)
    return resumes


def _replay_controls(
    rewrite: layout.RewriteDir, vsession: layout.SessionDir, deadline: RewriteDeadline
) -> None:
    """The verifier's own controls, replayed by the caller; one repair."""
    try:
        ec._verify_original_probes(vsession, rewrite, deadline)
        return
    except ec.SemanticProbeMisses as error:
        failure = str(error)
    shutil.rmtree(vsession.path / "original-verifier-probes", ignore_errors=True)
    _run_verifier(
        rewrite,
        _VERIFIER_PROBES_FAILED.format(failure=failure[-4000:]),
        deadline,
        resumes=vsession,
        kind="verifier-probes",
    )
    ec._verify_original_probes(vsession, rewrite, deadline)


def _blind_verifier(
    rewrite: layout.RewriteDir,
    task: dict,
    fmap: dict,
    author: layout.SessionDir,
    deadline: RewriteDeadline,
) -> tuple[layout.SessionDir, layout.SessionDir]:
    """Write the shipped verifier without the solution. A BLOCKED verifier is
    answered once by the author and a fresh verifier session runs on the
    revised task. Returns (verifier session, author session)."""
    pkg = rewrite.package
    seed = _seed_root(task, rewrite)
    seed_tests = ec._seed_tests(task)
    answered = None
    for attempt in (1, 2):
        try:
            vsession = _run_verifier_fresh(rewrite, task, fmap, seed, seed_tests, deadline, answered)
            break
        except ec.Blocked as blocked:
            if attempt == 2:
                raise
            report = blocked.report or str(blocked)
            answered = report
            _restore_tests_scratch(pkg, seed_tests)
            author = _author_resume(
                rewrite,
                author,
                _AUTHOR_FROM_VERIFIER.format(report=report, what=_WHAT_OPEN),
                deadline,
                kind="repair-author",
                stage="v2new author answers verifier",
            )
            ec._check_verdict(pkg)
            ec._require_checked(pkg)
    _replay_controls(rewrite, vsession, deadline)
    return vsession, author


def _run_verifier_fresh(rewrite, task, fmap, seed, seed_tests, deadline, answered):
    pkg = rewrite.package
    timeout = ec._session_timeout(deadline, "blind verifier author")
    with ec.session(rewrite, "verifier", timeout=timeout) as run:
        vpkg = run.dir.package
        ec._blind_layout(pkg, vpkg)
        ec._restore_seed_tests(vpkg, seed_tests)
        _install(vpkg, VERIFIER_SPEC)
        prompt = _verifier_prompt(task, fmap, seed, pkg, vpkg)
        if answered:
            prompt += "\n" + _VERIFIER_ANSWERED.format(report=answered[:1500])
        try:
            ec._run_codex(run, vpkg, prompt + _budget(timeout))
        finally:
            ec._sandbox_down(vpkg)
    ec.raise_if_refused(run.dir)
    ec._check_verdict(vpkg)
    return run.dir


def _refresh(pkg: Path, vpkg: Path) -> str:
    """Copy the author's current public files into the verifier's package
    (evolve_codex._refresh_blind_package); keep only its factual note on what
    moved, in this rewriter's own words for the checked behaviours."""
    note = ec._refresh_blind_package(pkg, vpkg)
    cut = [i for i in (note.find("\n\nREPORTED DEFECTS"), note.find("\n\nBEHAVIOURS THE TASK")) if i >= 0]
    checked = "BEHAVIOURS THE TASK" in note
    note = note[: min(cut)] if cut else note
    return note + (_VERIFIER_CHECKED if checked else "")


def _restore_tests_scratch(pkg: Path, seed_tests: Path | None) -> None:
    """Before the author works again: its scratch is the previous revision's
    checker, never the blind verifier."""
    if seed_tests is not None:
        shutil.rmtree(pkg / "tests", ignore_errors=True)
        shutil.copytree(seed_tests, pkg / "tests")
    (pkg / "run" / "checks.jsonl").unlink(missing_ok=True)


def _take(vsession: layout.SessionDir, pkg: Path, fmap: dict, task: dict) -> str:
    return ec._take_verifier(
        vsession.package,
        pkg,
        fmap["test_state_py"],
        task["test_state_py"],
        seed_tests=ec._seed_tests(task),
        allow_unchanged=True,
    )


def _reconcile(
    rewrite: layout.RewriteDir,
    task: dict,
    fmap: dict,
    vsession: layout.SessionDir,
    author: layout.SessionDir,
    deadline: RewriteDeadline,
    *,
    first_failure: str | None = None,
    rounds: int | None = None,
) -> tuple[bool, layout.SessionDir]:
    """Hidden reference vs blind verifier. Returns (first check passed,
    author session). Raises when they still disagree."""
    pkg = rewrite.package
    seed_tests = ec._seed_tests(task)
    rounds = RECONCILE_ROUNDS if rounds is None else rounds
    if first_failure is None:
        text = ec._harness_check(
            pkg, name="check.v2blind1",
            timeout=ec._session_timeout(deadline, "blind handoff check"),
        )
        if ec._agent_checked(pkg):
            return True, author
    else:
        text = first_failure
    for i in range(1, rounds + 1):
        # 1. The verifier side: loosen what the instruction does not state.
        refreshed = _refresh(pkg, vsession.package)
        stated = None
        try:
            _run_verifier(
                rewrite,
                _VERIFIER_RECONCILE.format(failure=text[-4000:]) + refreshed,
                deadline,
                resumes=vsession,
                kind="repair",
            )
            shutil.rmtree(vsession.path / "original-verifier-probes", ignore_errors=True)
            _replay_controls(rewrite, vsession, deadline)
            fmap["test_state_py"] = _take(vsession, pkg, fmap, task)
            text = ec._harness_check(
                pkg, name=f"check.v2verifier{i}",
                timeout=ec._session_timeout(deadline, "blind verifier check"),
            )
            if ec._agent_checked(pkg):
                return False, author
        except ec.Blocked as blocked:
            stated = blocked.report or str(blocked)
        # 2. The author: make the reference meet the instruction.
        _restore_tests_scratch(pkg, seed_tests)
        (pkg / "run" / "failure.txt").write_text(text[-8000:])
        author = _author_resume(
            rewrite,
            author,
            _AUTHOR_FROM_VERIFIER.format(
                report=(stated or "") + "\n\nThe hidden reference's graded run:\n" + text[-3000:],
                what=_WHAT_STATED if stated else _WHAT_FAILED,
            ),
            deadline,
            kind="repair-author",
            stage="v2new author repair",
        )
        ec._check_verdict(pkg)
        ec._require_checked(pkg)
        shutil.rmtree(pkg / "tests", ignore_errors=True)
        shutil.copytree(vsession.package / "tests", pkg / "tests")
        (pkg / "run" / "checks.jsonl").unlink(missing_ok=True)
        text = ec._harness_check(
            pkg, name=f"check.v2author{i}",
            timeout=ec._session_timeout(deadline, "blind author check"),
        )
        if ec._agent_checked(pkg):
            return False, author
    raise RuntimeError(
        f"v2new: blind verifier and reference still disagree after {rounds} "
        "round(s): " + text[-300:].replace("\n", " | ")
    )


# --------------------------------------------------------------------------
# Grader-correctness checks (EVOLVE_GRADER_CHECKS; default off)
# --------------------------------------------------------------------------
#
# grader_checks.py: C1 a test starts the student's program under the grader's venv, C2 the time the tests allow
# overruns task.toml's [verifier] timeout_sec, C3 the machine instruction.md states is not the box the task gets.
# The author's package is checked right after the script gate, before the replay gate: C3, and C1 when the author's
# tests ship or the replay grades with them; hits get one author turn. The blind verifier's tests are checked as soon
# as they are taken, before reconcile: C1 hits get one turn of that verifier (the resumed-verifier turn reconcile uses,
# controls replayed as there). C2 is a number in task.toml that no verifier session can reach and that no test should
# be bent to fit (that grades stricter than instruction.md states), so the caller raises the declared timeout to cover
# the tests and records it. Before the package is collected C1 and C3 run once more. A hit still there after its turn
# means the rewrite is not published.
_GRADER_AUTHOR = """The caller's grader checks found problems that make a correct solution fail, or misstate the
machine it runs on:
{hits}
Fix exactly these and change nothing else, then finish with `./sandbox check` passing. This is the only revision for
these checks: if any of them is still there afterwards, the rewrite is not published.
"""
_GRADER_VERIFIER = """The caller's grader checks found call sites in the tests you wrote that start the student's
program under the grader's own interpreter:
{hits}
Fix exactly these call sites in tests/ and change nothing else, then finish as before. This is the only revision for
them: if any is still there afterwards, the rewrite is not published.
"""
# EVOLVE_VERIFIER_SERVICE_RETRY (default off): the blind verifier is told that a test of a running
# service polls it with a bounded retry, and grader_checks C5 holds its tests to that (one turn of that
# verifier, then not published), as Gate GC does for C1. Service tests that probe once, right after the
# service is (re)started, cause verify/repair loops.
_VERIFIER_SERVICE_RETRY = """
A test that checks a running service (an HTTP endpoint, a port or socket, a database or cache connection, a process
manager's status) polls it: retry in a loop with a short sleep and a total bound of 30-60 s, and fail only when it is
still not up at the bound. The grader can start right after the service was started or restarted, and a single probe
then fails a correct solution. Bound every retry, and keep what the test asserts about the service unchanged.
"""
_GRADER_VERIFIER_ANY = """The caller's grader checks found problems in the tests you wrote:
{hits}
Fix exactly these in tests/ and change nothing else, then finish as before. This is the only revision for them: if
any is still there afterwards, the rewrite is not published.
"""


def _service_retry_on() -> bool:
    import grader_checks  # noqa: PLC0415
    return grader_checks.service_retry_enabled()


def _verifier_checks(c1: bool = True) -> tuple[str, ...]:
    """Gate GC on the blind verifier's tests: C1 (EVOLVE_GRADER_CHECKS), C5 under EVOLVE_VERIFIER_SERVICE_RETRY."""
    return (("C1",) if c1 else ()) + (("C5",) if _service_retry_on() else ())


def _service_final(rewrite: layout.RewriteDir, task: dict, seed: Path | None, gate: dict) -> None:
    """C5 on the package as it will be collected (EVOLVE_VERIFIER_SERVICE_RETRY): a hit raises (not published)."""
    found = _grader_hits(rewrite, task, seed, ("C5",), gate, "final_c5")
    _grader_save(rewrite, gate)
    if found:
        raise RuntimeError("v2new: grader checks fail on the package as collected: " + "; ".join(found)[:300])


def _grader_checks_on(rewrite: layout.RewriteDir) -> bool:
    import grader_checks  # noqa: PLC0415
    return grader_checks.enabled(rewrite.path)


def _grader_box(pkg: Path, task: dict) -> dict | None:
    """The size the loop provisions the row at: the training box raised to what the last ./sandbox check measured
    (feedback_loop.provision, as _probe_box and _size_from_probe apply it)."""
    import feedback_loop as fb  # noqa: PLC0415
    floor = task.get("_resources")
    try:
        return fb.provision((ec._last_check(pkg) or {}).get("measured"), floor)
    except Exception:  # noqa: BLE001 -- a size that cannot be worked out leaves the row's
        return floor


def _grader_hits(rewrite: layout.RewriteDir, task: dict, seed: Path | None, checks: tuple[str, ...],
                 gate: dict, key: str) -> list[str]:
    import grader_checks  # noqa: PLC0415
    errors: list[str] = []
    box = _grader_box(rewrite.package, task) if "C3" in checks else None
    found = grader_checks.hits(rewrite.package, seed, box=box, floor=task.get("_resources"), checks=checks,
                               errors=errors)
    gate[key] = found
    if box is not None:
        gate[f"{key}_box"] = {k: box.get(k) for k in ("cpu", "mem_gb", "disk_gb", "source")}
    gate.setdefault("errors", []).extend(errors)
    return found


def _grader_timeout(rewrite: layout.RewriteDir, seed: Path | None, gate: dict, stage: str) -> None:
    """C2: task.toml [verifier] timeout_sec raised to cover what the tests allow (never lowered)."""
    import grader_checks  # noqa: PLC0415
    try:
        found = grader_checks.c2_hits(rewrite.package, seed)
        raised = grader_checks.raise_verifier_timeout(rewrite.package) if found else None
    except Exception as error:  # noqa: BLE001 -- a check that cannot run must not cost the rewrite
        gate.setdefault("errors", []).append(f"C2 {stage}: {type(error).__name__}: {error}"[:300])
        return
    if found:
        gate.setdefault("timeout", []).append({"stage": stage, "hit": found[0], "raised": raised})


def _grader_save(rewrite: layout.RewriteDir, gate: dict, name: str = "grader-checks.json") -> None:
    (rewrite.package.parent / name).write_text(json.dumps(gate, indent=1, default=str) + "\n")


def _grader_author_gate(rewrite: layout.RewriteDir, task: dict, job: str, seed: Path | None,
                        author: layout.SessionDir, change: dict, deadline: RewriteDeadline,
                        record: dict) -> tuple[layout.SessionDir, dict]:
    """Gate GC on the author's package: one revision turn; a hit in what ships still there afterwards raises."""
    pkg = rewrite.package
    gate = record.setdefault("grader_checks", {})
    ships = _verifier_author() == "same"
    replayed = job == "harder" and (_harder_replay_repair() or bool(_replay_min_fail()))
    checks = ("C1", "C3") if ships or replayed else ("C3",)
    if _grader_hits(rewrite, task, seed, checks, gate, "author_first"):
        record["gates"].append("grader_checks")
        author = _author_resume(
            rewrite, author,
            _GRADER_AUTHOR.format(hits="\n".join(f"- {h}" for h in gate["author_first"])),
            deadline, kind="gate", stage="v2new grader checks",
        )
        ec._check_verdict(pkg)
        ec._require_checked(pkg)
        change = _read_change(pkg)
        left = _grader_hits(rewrite, task, seed, checks, gate, "author_after_fix")
        _grader_save(rewrite, gate)
        if found := _leak(seed, pkg):
            raise RuntimeError("v2new: tests leak into the image: " + "; ".join(found)[:200])
        left = [h for h in left if h.startswith("C3") or ships]  # the author's scratch tests do not ship
        if left:
            raise RuntimeError("v2new: grader checks still fail after the revision: " + "; ".join(left)[:300])
    _grader_save(rewrite, gate)
    return author, change


def _grader_verifier_gate(rewrite: layout.RewriteDir, task: dict, seed: Path | None, fmap: dict,
                          vsession: layout.SessionDir, deadline: RewriteDeadline, record: dict,
                          c1: bool = True) -> None:
    """Gate GC on the blind verifier's tests, before reconcile: one verifier turn for C1, C2 repaired in task.toml."""
    pkg = rewrite.package
    gate = record.setdefault("grader_checks", {})
    checks = _verifier_checks(c1)
    if _grader_hits(rewrite, task, seed, checks, gate, "verifier_first"):
        record["gates"].append("grader_checks_verifier")
        hits = "\n".join(f"- {h}" for h in gate["verifier_first"])
        only_c1 = all(h.startswith("C1") for h in gate["verifier_first"])
        try:
            _run_verifier(
                rewrite, (_GRADER_VERIFIER if only_c1 else _GRADER_VERIFIER_ANY).format(hits=hits),
                deadline, resumes=vsession, kind="repair",
            )
            shutil.rmtree(vsession.path / "original-verifier-probes", ignore_errors=True)
            _replay_controls(rewrite, vsession, deadline)
            fmap["test_state_py"] = _take(vsession, pkg, fmap, task)
        except ec.Blocked as blocked:
            gate["verifier_blocked"] = (blocked.report or str(blocked))[:300]
        if left := _grader_hits(rewrite, task, seed, checks, gate, "verifier_after_fix"):
            _grader_save(rewrite, gate)
            raise RuntimeError("v2new: grader checks still fail after the verifier's revision: "
                               + "; ".join(left)[:300])
    if c1:
        _grader_timeout(rewrite, seed, gate, "verifier")
    _grader_save(rewrite, gate)


def _grader_final(rewrite: layout.RewriteDir, task: dict, seed: Path | None, gate: dict,
                  name: str = "grader-checks.json") -> None:
    """The package as it will be collected: C2 repaired in task.toml, a C1 or C3 hit raises (not published)."""
    _grader_timeout(rewrite, seed, gate, "final")
    found = _grader_hits(rewrite, task, seed, ("C1", "C3"), gate, "final")
    _grader_save(rewrite, gate, name)
    if found:
        raise RuntimeError("v2new: grader checks fail on the package as collected: " + "; ".join(found)[:300])


# --------------------------------------------------------------------------
# The rewrite
# --------------------------------------------------------------------------


# EVOLVE_EASIER_CONTRACT_AUDIT (opus_short loop; default off): the original grader can depend on a
# rule instruction.md never states (e.g. define must update an outer binding in a LISP-in-C task).
# Before changing the task, the easier author maps every original check to the sentence that states
# it, and states each unstated rule in the rewritten instruction.
_CONTRACT_AUDIT = """
CONTRACT AUDIT (before you change anything)
The original grader runs these checks:
{checks}
For each one, write a line in run/contract.md: the check, then either the instruction.md sentence
that states the behaviour it verifies, quoted, or `UNSTATED: <the rule it depends on>`. Your rewritten
instruction.md must state every UNSTATED rule that your version still checks: the rule, never the
expected values. The student cannot satisfy a contract nobody wrote down.
"""


def _contract_audit() -> bool:
    return os.environ.get("EVOLVE_EASIER_CONTRACT_AUDIT", "0") == "1"


# EVOLVE_EASIER_CONTRACT_AUDIT_GATED (opus_short loop; default off): the contract audit only where a
# pre-visible condition holds. The audit helps where the original grader is large (>= 10 checks) and
# on out-of-context failures, and hurts on small-grader wrong-answer tasks. "Out of context" is read
# from the traces the author gets: at least two thirds of the scored base attempts ended at a limit
# (context, turns or time).
CONTRACT_GATE_CHECKS = 10


def _contract_audit_gated() -> bool:
    return os.environ.get("EVOLVE_EASIER_CONTRACT_AUDIT_GATED", "0") == "1"


def _original_checks(seed: Path | None) -> int:
    if seed is None or not (seed / "tests").is_dir():
        return 0
    return sum(len(re.findall(r"^\s*def test_\w+", _text(f), re.M)) for f in (seed / "tests").rglob("*.py"))


def _limit_bound(traces: Path) -> bool:
    ends = [str(head.get("finish_reason") or "") for head, _ in _scored_attempts(traces)]
    return bool(ends) and 3 * sum(e.startswith("hit_") for e in ends) >= 2 * len(ends)


def _contract_gate(seed: Path | None, traces: Path) -> bool:
    return _original_checks(seed) >= CONTRACT_GATE_CHECKS or _limit_bound(traces)


def _contract_audit_job(seed: Path | None, limit: int = 80) -> str:
    """The audit section, listing the original checks (name and docstring's first line)."""
    if seed is None or not (seed / "tests").is_dir():
        return ""
    items = []
    for f in sorted((seed / "tests").rglob("*.py")):
        text = _text(f)
        for m in re.finditer(r'^\s*def (test_\w+)\([^)]*\)[^:]*:\s*\n(\s*(?:"""|\'\'\')(.*?)(?:"""|\'\'\'|\n))?', text, re.M):
            doc = (m.group(3) or "").strip().splitlines()[0][:120] if m.group(3) else ""
            items.append(f"- {m.group(1)}" + (f": {doc}" if doc else ""))
    if not items:
        return ""
    more = f"\n- ... and {len(items) - limit} more in tests/" if len(items) > limit else ""
    return _CONTRACT_AUDIT.format(checks="\n".join(items[:limit]) + more)


# EVOLVE_HARDER_PASS_PATH_BRIEF (opus_short loop; default off): harder rewrites often leave a task at
# 12/12. The harder author is shown, from traces/, the command paths of the shortest passing attempts,
# so its one new decision lands on the path the student actually takes (the role's hard gate already
# requires these replays to fail on the new task).
_PASS_PATH = """
PASSING PATHS (measured from traces/: the {k} shortest of {n} passing attempts)
{paths}
Your one new decision must sit on this path: each of these command sequences, replayed on your
version, must fail. A change the student never meets on this path will not move the score.
"""


def _pass_path_brief() -> bool:
    return os.environ.get("EVOLVE_HARDER_PASS_PATH_BRIEF", "0") == "1"


def _pass_path_job(traces: Path, k: int = 3, per: int = 15) -> str:
    passing = []
    for path in sorted(traces.glob("attempt-*.jsonl")):
        try:
            lines = path.read_text(errors="replace").splitlines()
            head = json.loads(lines[0]) if lines else {}
        except (OSError, ValueError):
            continue
        if not isinstance(head, dict) or head.get("infra_failed") or not head.get("reward"):
            continue
        cmds = []
        for line in lines[1:]:
            try:
                t = json.loads(line)
            except ValueError:
                continue
            if not isinstance(t, dict) or "turn" not in t:
                continue
            raw = t.get("keystrokes") or ""
            keys = ("".join(map(str, raw)) if isinstance(raw, list) else str(raw)).strip()
            if keys:
                cmds.append(keys.splitlines()[0][:100])
        passing.append((len(cmds), path.name, cmds))
    if not passing:
        return ""
    passing.sort()
    blocks = []
    for n_cmds, name, cmds in passing[:k]:
        shown = "\n".join(f"    {c}" for c in cmds[:per]) + (f"\n    ... {n_cmds - per} more" if n_cmds > per else "")
        blocks.append(f"  {name} ({n_cmds} commands):\n{shown}")
    return _PASS_PATH.format(k=min(k, len(passing)), n=len(passing), paths="\n".join(blocks))


# EVOLVE_EASIER_SEPARATE_HELP (opus_short loop; default off). In easier rewrites that stay at 0/12,
# attempts often rewrite the very file the help was shipped in, or retype the file they have to edit
# after every failed run. Trigger, from traces/: the original attempts rewrote a file whole (heredoc)
# in a median of two or more times.
_SEPARATE_HELP = """
WHERE HELP GOES (measured from traces/: {files})
The original attempts rewrite a file whole with a heredoc after each failed run. Never put help inside
a file the student has to edit: ship working code as a separate module or file the student uses as
is, say in instruction.md that it is done and must not be modified, and give the student its part in
its own small file (about 40 lines or fewer). A version whose student part is still a long file the
student will retype after every failure is not easier.
"""

# EVOLVE_EASIER_VISIBLE_MISS (opus_short loop; default off). Another 0/12 case: the attempts submit a
# state that looks finished: a remaining bug with no visible symptom, a value landing just past the
# threshold, an empty answer, or the evidence deleted and the output typed by hand.
_VISIBLE_MISS = """
VISIBLE MISS
Do not keep a decision whose miss the student cannot see. If a partial fix or the unmodified code
fails only silently or lands just past the threshold, either let the student measure it (a check
that prints the measured value against the target), widen the gap, or keep a different decision.
Make sure an answer that only looks plausible (an empty result, deleted inputs, output typed by hand)
cannot pass.
"""


def _separate_help() -> bool:
    return os.environ.get("EVOLVE_EASIER_SEPARATE_HELP", "0") == "1"


def _visible_miss() -> bool:
    return os.environ.get("EVOLVE_EASIER_VISIBLE_MISS", "0") == "1"


def _separate_help_job(traces: Path) -> str:
    per_attempt, names = [], {}
    for path in sorted(traces.glob("attempt-*.jsonl")):
        try:
            lines = path.read_text(errors="replace").splitlines()
            head = json.loads(lines[0]) if lines else {}
        except (OSError, ValueError):
            continue
        if not isinstance(head, dict) or head.get("infra_failed") or "turn" in head:
            continue
        writes = {}
        for line in lines[1:]:
            try:
                t = json.loads(line)
            except ValueError:
                continue
            if not isinstance(t, dict) or "turn" not in t:
                continue
            raw = t.get("keystrokes") or ""
            keys = "".join(map(str, raw)) if isinstance(raw, list) else str(raw)
            for m in re.finditer(r"cat\s*>\s*(\S+)\s*<<", keys):
                writes[m.group(1)] = writes.get(m.group(1), 0) + 1
        top = max(writes.values(), default=0)
        per_attempt.append(top)
        for f, k in writes.items():
            names[f] = names.get(f, 0) + k
    if not per_attempt or sorted(per_attempt)[len(per_attempt) // 2] < 2:
        return ""
    files = ", ".join(f"{f} x{k}" for f, k in sorted(names.items(), key=lambda kv: -kv[1])[:3])
    return _SEPARATE_HELP.format(files=files)


# EVOLVE_EASIER_SKILL_SIZE / EVOLVE_EASIER_REASONING_LOAD (opus_short loop; default off). Two more
# 0/12 cases: the retained skill itself stays out of reach (global inference, regex corner cases, a
# VM byte bound), or the student's own thinking takes most of its context. Both triggers read the
# original attempts in traces/.
_SKILL_SIZE = """
SKILL SIZE (measured from traces/: {top} failed in {k} of {n} scored attempts)
The attempts fail the same core checks. If they test the skill you keep, keep the skill but shrink
its instance: fewer cases, a smaller board or input, a looser bound, so that the same reasoning
succeeds in fewer steps. Removing peripheral work will not move these checks.
"""
_REASONING_LOAD = """
REASONING LOAD (measured from traces/: thinking was {share:.0%} of everything the attempts produced)
The student spends its context thinking. Cut what it must hold in mind at once: fewer simultaneous
constraints, smaller inputs to reason over, one sub-problem at a time with a way to check each.
"""


def _skill_size() -> bool:
    return os.environ.get("EVOLVE_EASIER_SKILL_SIZE", "0") == "1"


def _reasoning_load() -> bool:
    return os.environ.get("EVOLVE_EASIER_REASONING_LOAD", "0") == "1"


def _scored_attempts(traces: Path):
    for path in sorted(traces.glob("attempt-*.jsonl")):
        try:
            lines = path.read_text(errors="replace").splitlines()
            head = json.loads(lines[0]) if lines else {}
        except (OSError, ValueError):
            continue
        if isinstance(head, dict) and not head.get("infra_failed") and "turn" not in head:
            yield head, lines[1:]


def _skill_size_job(traces: Path) -> str:
    n, fails = 0, {}
    for head, _ in _scored_attempts(traces):
        n += 1
        tail = str(((head.get("verifier") or {}).get("shadow") or {}).get("output_tail") or "")
        for name in set(re.findall(r"FAILED \S+::(test_\w+)", tail)):
            fails[name] = fails.get(name, 0) + 1
    if not n or not fails:
        return ""
    top = sorted(fails.items(), key=lambda kv: -kv[1])
    if top[0][1] < max(8, round(n * 2 / 3)):
        return ""
    k = top[0][1]
    return _SKILL_SIZE.format(top=", ".join(name for name, c in top if c >= k - 1)[:200], k=k, n=n)


def _reasoning_load_job(traces: Path) -> str:
    think = rest = 0
    for _, lines in _scored_attempts(traces):
        for line in lines:
            try:
                t = json.loads(line)
            except ValueError:
                continue
            if not isinstance(t, dict) or "turn" not in t:
                continue
            think += len(str(t.get("think") or "")) + len(str(t.get("analysis") or ""))
            rest += len(str(t.get("output") or "")) + len(str(t.get("keystrokes") or "")) + len(str(t.get("plan") or ""))
    if think + rest == 0 or think / (think + rest) < 0.5:
        return ""
    return _REASONING_LOAD.format(share=think / (think + rest))


# EVOLVE_EASIER_PROXY_STUDENT (opus_short loop; default off). The largest miss class of
# opus_short is an easier rewrite that stays at 0 of 12. Its own
# self-test is run by the author, who knows the solution. Here, once the author's check passes, a
# fresh session that never saw the task -- no solution/, tests/ or traces/ -- attempts the rewrite
# from instruction.md and the container alone; the caller then grades the state it left with the
# author's tests. That session runs a model far stronger than the student, so when it fails, the
# author gets one more round (one, to bound cost). EVOLVE_MODEL_BY_KIND=proxy=<model> picks its
# model; EVOLVE_PROXY_STUDENT_SEC caps its wall clock.
PROXY_HIDDEN = ("solution", "tests", "traces", "AGENTS.md", "sandbox", "run")
_PROXY_ROLE = """# Solve one task

You are a student attempting a task. `instruction.md` is everything you are told.
Work only through the task's container:

```
./sandbox exec 'CMD'      # run CMD inside the container, as root, from its workdir
```

Nothing else in this directory is part of the task; do not look for a solution or a grader.
Solve the task the way the instruction asks, inside the container. You have at most
{calls} commands and {minutes} minutes. When you are done or stuck, write one line to
`run/proxy.txt`: `DONE` or `STUCK: <the step you could not finish, and why>`.
"""
_PROXY_FAILED = """A fresh session that had never seen this task -- no solution/, no tests/, no
traces/, only instruction.md and the container -- attempted the new task as a student, within
{minutes} minutes, and your grader gave the state it left reward={reward}. That session runs on a
model much stronger than the student, so as written the student will very likely stay at 0 of 12.
Its own account of where it stopped:

{note}

Make the task easier where it stopped (the same choices as before: drop requirements, use a smaller
instance, ship that stage done, or ship working code that leaves one small function), rewrite the
instruction so every sentence is true of the new task, and finish with `./sandbox check` passing.
"""
PROXY_CALLS = 60


def _proxy_student() -> bool:
    return os.environ.get("EVOLVE_EASIER_PROXY_STUDENT", "0") == "1"


def _proxy_layout(pkg: Path, ppkg: Path) -> None:
    """The author's package as a student would meet it: no solution, grader, traces or notes."""
    hidden = set(PROXY_HIDDEN)
    shutil.copytree(pkg, ppkg, dirs_exist_ok=True, ignore=lambda d, names: (
        {n for n in names if n in hidden} if Path(d) == pkg else set()))
    (ppkg / "run").mkdir(exist_ok=True)
    for name in ec._LAYOUT_RUN_INPUTS:  # what the sandbox reads to size the box
        if (pkg / "run" / name).is_file():
            shutil.copy2(pkg / "run" / name, ppkg / "run" / name)
    shutil.copy2(ec.SANDBOX, ppkg / "sandbox")
    os.chmod(ppkg / "sandbox", 0o755)
    # The sandbox will not boot without a grader, and digests tests/protected_paths.json at boot.
    # The student gets a stub that always fails (plus that file); the real tests arrive at grade.
    (ppkg / "tests").mkdir(exist_ok=True)
    # It must name its reward file, or the sandbox refuses it at boot (verifier_writes_no_reward).
    (ppkg / "tests" / "test.sh").write_text(
        "#!/bin/bash\nmkdir -p /logs/verifier && echo 0 > /logs/verifier/reward.txt\nexit 1\n"
    )
    if (pkg / "tests" / "protected_paths.json").is_file():
        shutil.copy2(pkg / "tests" / "protected_paths.json", ppkg / "tests" / "protected_paths.json")


def _proxy_grader(pkg: Path, ppkg: Path) -> None:
    """Replace the stub with the author's grader before grading what the proxy left."""
    shutil.rmtree(ppkg / "tests", ignore_errors=True)
    shutil.copytree(pkg / "tests", ppkg / "tests")


def _grade_reward(text: str) -> float | None:
    m = re.search(r"grade: reward=([0-9.]+)", text or "")
    return float(m.group(1)) if m else None


def _proxy_attempt(rewrite: layout.RewriteDir, deadline: RewriteDeadline) -> dict:
    """Run the proxy student on the rewrite and grade what it left; never raises."""
    pkg = rewrite.package
    out: dict = {}
    try:
        cap = int(os.environ.get("EVOLVE_PROXY_STUDENT_SEC", "1200"))
        timeout = min(ec._session_timeout(deadline, "proxy student"), cap)
        out["minutes"] = minutes = max(1, timeout // 60)
        with ec.session(rewrite, "proxy", timeout=timeout) as run:
            ppkg = run.dir.package
            _proxy_layout(pkg, ppkg)
            role = _PROXY_ROLE.format(calls=PROXY_CALLS, minutes=minutes)
            (ppkg / "AGENTS.md").write_text(role)
            try:
                boot = ec.run_executable([str(ppkg / "sandbox"), "exec", "true"], cwd=ppkg, env=ec._harness_env(),
                                         capture_output=True, text=True, timeout=900)
                if boot.returncode != 0:  # no container: nothing the proxy did could be graded
                    out["error"] = "proxy sandbox did not boot: " + (boot.stderr or boot.stdout)[-200:]
                    return out
                try:
                    ec._run_codex(run, ppkg, "Solve the task in instruction.md.\n")
                except ec.AgentSessionError as error:  # a timeout still leaves a state to grade
                    out["session_error"] = str(error)[:200]
                _proxy_grader(pkg, ppkg)
                r = ec.run_executable([str(ppkg / "sandbox"), "grade"], cwd=ppkg, env=ec._harness_env(),
                                      capture_output=True, text=True, timeout=900)
                out["reward"] = _grade_reward(r.stdout)
            finally:
                ec._sandbox_down(ppkg)
            note = ppkg / "run" / "proxy.txt"
            out["note"] = note.read_text(errors="replace").strip()[:1500] if note.is_file() else "(it wrote no note)"
            out["session"] = str(run.dir.path)
    except Exception as error:  # noqa: BLE001 -- the probe must never cost the rewrite
        out["error"] = f"{type(error).__name__}: {error}"[:300]
    return out


# EVOLVE_HARDER_REPLAY_REPAIR (opus_short loop; default off). opus_short's harder
# misses are mostly 10-12 of 12, and almost every 12/12 rewrite is one the
# blind audit calls EFFECTIVE: a real new decision the student still gets past, because it is not on
# the path the student takes. Neither the author's own replays nor the audit can see that. Once the
# author's check passes, the caller replays the student's own passing attempts (traces/, their exact
# commands, each in a fresh sandbox, grader_replay) on the new task. If every one still passes, the
# author gets those attempts back for one repair, and the replay runs once more (recorded either way).
# evolve_ondella's EVOLVE_HARDER_GRADER_REPLAY reads training finals only and skips readout groups,
# which is every attempt an evaluation bench has, so it replays nothing there.
HARDER_REPLAY_MAX = int(os.environ.get("EVOLVE_HARDER_REPLAY_MAX", "8"))
_HARDER_REPLAY_HELD = """The caller replayed {held} of the student's own passing attempts on your new task
-- each attempt's exact commands from traces/, in a fresh sandbox, graded by your tests -- and every
one still passes: {names}. On the path the student actually takes, your new decision is never needed.
Read those attempts' commands, move the new decision onto that path (or make the step it adds a real
one there), under the same rules as before, and finish with `./sandbox check` passing.
"""


def _harder_replay_repair() -> bool:
    return os.environ.get("EVOLVE_HARDER_REPLAY_REPAIR", "0") == "1"


# EVOLVE_HARDER_REPLAY_MIN_FAIL (XLR; default off). The assigned Q and L/D classes can be written but the
# author's claimed k is miscalibrated (it overstates how many attempts fail). With a fraction F set, the
# replay gate above runs whatever EVOLVE_HARDER_REPLAY_REPAIR says and k comes from the replay, not the
# author's claim: at least F of the student's replayed passing attempts must fail the new tests (the
# measurement instruction.md states). Short of that the author gets one revision with the counts, the
# replay runs again on the same old attempts (no new student run), and a rewrite still short is not
# published. A replay that reaches no verdict (no passing attempts, error) decides nothing, as before.
_HARDER_REPLAY_SHORT = """The caller replayed {n} of the student's own passing attempts on your new task -- each
attempt's exact commands from traces/, in a fresh sandbox, graded by your tests, which carry the measurement
instruction.md states -- and only {broken} of them fail; {held} still pass: {names}. Before publication at least
{need} of these {n} must fail. Make the stated requirement bite on the path these attempts actually take (for a
stated target, set it where work like theirs misses it), keep it stated in instruction.md and measured by the
tests, under the same rules as before, and finish with `./sandbox check` passing. This is the only revision:
if fewer than {need} of the {n} fail after it, the rewrite is not published.
"""


def _replay_min_fail() -> float:
    try:
        return max(0.0, min(1.0, float(os.environ.get("EVOLVE_HARDER_REPLAY_MIN_FAIL", "0") or 0)))
    except ValueError:
        return 0.0


def _replay_need(r: dict, frac: float) -> tuple[int, int] | None:
    """(replayed to a verdict, failures needed) when the replay falls short of FRAC, else None."""
    n = int(r.get("finals_broken", 0) or 0) + int(r.get("finals_held", 0) or 0)
    need = math.ceil(frac * n - 1e-9)
    return (n, need) if n and int(r.get("finals_broken", 0) or 0) < need else None


def _harder_help_check() -> bool:
    """EVOLVE_HARDER_HELP_CHECK=1 with EVOLVE_NO_HISTORY=1 (evolve_ondella.harder_help_check adds the
    warning and the conflict check, and stages task["_harder_help_lines"] only when it applies)."""
    return (os.environ.get("EVOLVE_NO_HISTORY", "0") == "1"
            and os.environ.get("EVOLVE_HARDER_HELP_CHECK", "0") == "1")


def _passing_attempts(traces: Path) -> list[Path]:
    out = []
    for path in sorted(traces.glob("attempt-*.jsonl")):
        head = next((h for h, _ in _scored_attempts_of(path)), None)
        if head is not None and (head.get("reward") or 0) >= 1.0:
            out.append(path)
    return out


def _scored_attempts_of(path: Path):
    try:
        lines = path.read_text(errors="replace").splitlines()
        head = json.loads(lines[0]) if lines else {}
    except (OSError, ValueError):
        return
    if isinstance(head, dict) and not head.get("infra_failed") and "turn" not in head:
        yield head, lines[1:]


def _harder_replay(rewrite: layout.RewriteDir, task: dict, seed: Path | None, tag: str) -> dict:
    """grader_replay of the student's passing attempts on the rewrite, read as a harder verdict."""
    import feedback_loop as fb
    import grader_replay
    finals = _passing_attempts(rewrite.traces)[-HARDER_REPLAY_MAX:]
    if not finals or seed is None:
        return {"ok": True, "skipped": "no passing attempts" if not finals else "no seed"}
    verdict = grader_replay.check(
        rewrite.package, parent=seed, original=None, finals=finals, probe=fb.daytona_probe,
        scratch=rewrite.path / f"harder-replay-{tag}", resources=task.get("_resources"),
        pretest_file=rewrite.pretest if rewrite.pretest.exists() else None, max_finals=HARDER_REPLAY_MAX,
    )
    return grader_replay.harder_verdict(verdict)


def _job_prompt(rewrite: layout.RewriteDir, task: dict, job: str, solved: int, attempts: int,
                timeout: int, fmap: dict) -> str:
    size_rule = ""
    if job == "harder":
        rel = fmap["test_state_py"]
        size = ts.size_of(
            task["solve_sh"], task["test_state_py"],
            "python" if rel.endswith(".py") else "shell",
            solution_rel=fmap["solve_sh"],
        )
        size_rule = _HARDER_SIZE.format(
            max_added=ts.MAX_ADDED, seed_lines=size["solution_lines"],
            max_asserts=ts.MAX_ADDED_ASSERTS, seed_asserts=size["verifier_asserts"],
        )
    head, last_mixed = ec._rewrite_context(rewrite.traces)
    short = variant() == "opus_short"
    if short:
        if job == "easier":
            aim = _easier_aim_text() if _easier_aim_calibrated() else _EASIER_AIM_SHORT
        else:
            aim = _HARDER_AIM_CAL if _harder_aim_calibrated() else _HARDER_AIM_SHORT
    elif job == "easier":
        aim = _EASIER_AIM_V1 if variant() == "v2new1" else _EASIER_AIM
    else:
        aim = _HARDER_AIM
    if job == "harder" and _harder_target_mid():
        aim = f"{aim} {_HARDER_TARGET_MID}"
    prompt = head + (_JOB_SHORT if short else _JOB).format(
        solved=solved,
        attempts=attempts,
        direction="easier (all-fail)" if job == "easier" else "harder (all-pass)",
        aim=aim,
        turns=so.STUDENT_TURNS,
        context=so.STUDENT_CONTEXT,
        seconds=so.STUDENT_SECONDS,
        size_rule=size_rule,
    )
    if task.get("_unsolved"):
        prompt += (
            "\nThis task has no reference solution yet. Write solution/solve.sh "
            "for the task as it stands and get `./sandbox oracle` to pass before "
            "you change anything.\n"
        )
    if job == "easier" and _separate_help():
        prompt += _separate_help_job(rewrite.traces)
    if job == "easier" and _skill_size():
        prompt += _skill_size_job(rewrite.traces)
    if job == "easier" and _reasoning_load():
        prompt += _reasoning_load_job(rewrite.traces)
    if job == "easier" and _visible_miss():
        prompt += _VISIBLE_MISS
    if job == "harder" and _pass_path_brief():
        prompt += _pass_path_job(rewrite.traces)
    if job == "easier" and _easier_weak_guard():
        prompt += _WEAK_GUARD
        if _easier_fit9():
            prompt += _WEAK_FIT9
    if job == "easier" and task.get("_time_path") and os.environ.get("EVOLVE_EASIER_TIME_PATH", "0") == "1":
        prompt += _TIME_PATH.format(detail=task["_time_path"])
    if job == "easier" and _easier_sticking_point() and task.get("_parent_easier_missed"):
        prompt += _STICKING_POINT.format(attempts=attempts)
    easier_facts = task.get("_easier_outcome_facts") if job == "easier" and ec.easier_outcome_fact() else None
    if easier_facts:
        prompt += _EASIER_NO_STACKING.format(facts="".join(f"- {line}\n" for line in easier_facts).rstrip("\n"))
    if job == "harder" and _harder_retract_scaffold() and task.get("_harder_retract"):
        r = task["_harder_retract"]
        text = _START_PRE_EASIER if _retract_mode() == "start_pre_easier" else _RETRACT
        prompt += text.format(easier_revs=", ".join(map(str, sorted(r["easier_revs"]))),
                              pre=r["pre_easier_rev"], attempts=attempts)
    if job == "harder" and ec.harder_help_diff() and task.get("_harder_help_diff"):
        prompt += _HELP_ADDED.format(revs=", ".join(f"r{n}" for n in task["_harder_help_diff"]["revs"]),
                                     attempts=attempts)
    if job == "harder" and ec.harder_decisive_help() and task.get("_harder_decisive_help"):
        prompt += _DECISIVE_HELP.format(
            revs=", ".join(f"r{n}" for n in task["_harder_decisive_help"]["revs"]), attempts=attempts)
    if job == "harder" and os.environ.get("EVOLVE_HARDER_TRAP", "0") == "1":
        prompt += _TRAP
        if _trap_gate() and _trap_need(rewrite.traces):
            prompt += _TRAP_FORMAT.format(need=_trap_need(rewrite.traces))
    if job == "harder" and os.environ.get("EVOLVE_HARDER_ESCALATE", "0") == "1" and task.get("_harder_escalate"):
        prompt += _ESCALATE.format(prev=task["_harder_escalate"]["from"], rev=task["_harder_escalate"]["rev"],
                                   attempts=attempts)
    if job == "harder" and _harder_calibrate():
        prompt += _CALIBRATE
    if job == "harder" and _harder_crosscheck() and _harder_class_k():
        # XLQ1: class first (and, XLQ0, the assigned class), then the cross-check without the shadowed-executable
        # example, the calibration, and the Q/S/L/D rules.
        prompt += _TB_CLASSES + _CLASS_FIRST
        if _harder_assign_class():
            prompt += _ASSIGNED_CLASS.format(cls=assigned_class(str(task.get("_task_id") or "")))
        if _harder_stated_only():
            prompt += _STATED_ONLY
            if _harder_fail_visible():
                prompt += _FAIL_VISIBLE
            if _harder_deep_req():
                prompt += _DEEP_REQ
        elif _harder_fail_visible():
            prompt += _FAIL_VISIBLE
        prompt += _xck_text(_CROSSCHECK.replace(", a shadowed config or\n  executable,", ",\n ")).format(context=so.STUDENT_CONTEXT)
        prompt += _xck_calib_block()
        prompt += _STATED_CLASS_RULES.format(ld_max=_ld_max_added())
        if _harder_robust_tests():
            prompt += _ROBUST_TESTS
    elif job == "harder" and _harder_crosscheck():
        prompt += _xck_text(_CROSSCHECK).format(context=so.STUDENT_CONTEXT)
        if _harder_xck_calib():
            prompt += _xck_calib_block()
        if _harder_tb_classes():
            prompt += _TB_CLASSES
        if _harder_robust_tests():
            prompt += _ROBUST_TESTS
    if job == "harder" and _harder_expose():
        prompt += _EXPOSE
    if job == "easier" and _easier_missing_fact():
        prompt += _MISSING_FACT
    if job == "easier" and _easier_fit9():
        prompt += _FIT9
        if _easier_ctx9():
            prompt += _ctx9_job(rewrite.traces)
    if job == "harder" and _harder_two_decisions():
        prompt += _TWO_DECISIONS
    if job == "easier" and (_contract_audit() or (
        _contract_audit_gated() and _contract_gate(_seed_root(task, rewrite), rewrite.traces)
    )):
        prompt += _contract_audit_job(_seed_root(task, rewrite))
    if job == "easier" and ec._easier_budget_brief():
        # EVOLVE_EASIER_BUDGET_BRIEF: the same pre-visible budget brief as the A0 path
        prompt += ec._budget_brief(rewrite.traces) + "\n"
    if job == "easier" and ec._easier_loop_brief():
        # EVOLVE_EASIER_LOOP_BRIEF (EvolveBench B2): the fix-run-fail loop measurements, same as the A0 path
        prompt += ec._loop_brief(rewrite.traces) + "\n"
    if job == "easier" and ec._easier_failing_checks_brief():
        # EVOLVE_EASIER_FAILING_CHECKS_BRIEF: same brief as the A0 path
        prompt += ec._failing_checks_brief(rewrite.traces) + "\n"
    if _deep_research():
        prompt += _RESEARCH[job]
    history = rewrite.traces / "history"
    if _hier_memory():
        prompt += _memory_job(rewrite.traces, len(easier_facts or ()))
    elif ec.history_outcomes_staged(rewrite.traces):
        prompt += "\n" + ec.HISTORY_OUTCOMES_POINTER
    elif history.is_dir() and any(history.iterdir()):
        prompt += _HISTORY
    prompt += last_mixed
    if require_replay():
        n = max(1, min(_harder_replay_n(), _passing_traces(rewrite.traces)))
        prompt += _REPLAY_REQUIRED.format(what=_REPLAY_WHAT[job].format(n=n))
    elif job == "harder" and _harder_replay_n() != 3:
        prompt += _HARDER_REPLAY_N.format(n=max(1, min(_harder_replay_n(), _passing_traces(rewrite.traces))))
    prompt += ec._traces_spec(rewrite.traces)
    if student_tool.enabled() and (rewrite.path / student_tool.CONTEXT).is_file():
        prompt += student_tool.prompt_for(rewrite.path)
    return prompt + _budget(timeout)


def evolve(
    rewrite: layout.RewriteDir,
    task: dict,
    job: str,
    *,
    observed: str = "",
    deadline: RewriteDeadline | None = None,
    handoff=None,
    timings: dict | None = None,
) -> dict:
    """evolve_codex.evolve_agentic's contract for job in (harder, easier)."""
    assert job in ("harder", "easier"), job
    ec._require_codex()
    deadline = deadline or ec.rewrite_deadline(rewrite)
    started = time.monotonic()
    ec._notify_handoff(handoff, None, rewrite.package, {}, None)
    pkg = rewrite.package
    if job == "harder":
        task = {**task, "_harder_mode": "student"}
    solved, attempts = ec._trace_counts(rewrite.traces) or (
        task.get("_solved", 0), task.get("_attempts", 12)
    )
    fmap = ec._prepare_package(pkg, task)
    _install(pkg, OPUS_SHORT_SPEC if variant() == "opus_short" else AUTHOR_SPEC)
    if variant() == "opus_short" and _deep_research():
        role = pkg / "AGENTS.md"
        text = role.read_text()
        assert text.count(_OBSCURE_RULE) == 1
        role.write_text(text.replace(_OBSCURE_RULE, _OBSCURE_RULE_RESEARCH))
    if _harder_expose() and _harder_crosscheck():
        raise ValueError("EVOLVE_HARDER_EXPOSE and EVOLVE_HARDER_CROSSCHECK are alternatives; set one")
    if variant() == "opus_short" and _harder_expose():
        role = pkg / "AGENTS.md"
        text = role.read_text()
        assert text.count(_ROLE_RULE2) == 1 and text.count(_ROLE_RULE5) == 1
        role.write_text(text.replace(_ROLE_RULE2, _ROLE_RULE2_EXPO).replace(_ROLE_RULE5, _ROLE_RULE5_EXPO))
    if _harder_tb_classes() and not _harder_crosscheck():
        raise ValueError("EVOLVE_HARDER_TB_CLASSES adds one paragraph after XCK's block: it requires EVOLVE_HARDER_CROSSCHECK=1")
    if _harder_class_k() and not (_harder_tb_classes() and _harder_xck_calib() and _harder_xck_notice()):
        raise ValueError("EVOLVE_HARDER_CLASS_K reorders the TB class paragraph and XCKN's calibration: it requires "
                         "EVOLVE_HARDER_TB_CLASSES=1, EVOLVE_HARDER_XCK_CALIB=1 and EVOLVE_HARDER_XCK_NOTICE=1")
    if _harder_stated_only() and not _harder_class_k():
        raise ValueError("EVOLVE_HARDER_STATED_ONLY restricts XLQ1's class choice: it requires EVOLVE_HARDER_CLASS_K=1")
    if _harder_stated_only() and _harder_assign_class():
        raise ValueError("EVOLVE_HARDER_STATED_ONLY and EVOLVE_HARDER_ASSIGN_CLASS are alternatives; set one")
    if _harder_deep_req() and not _harder_stated_only():
        raise ValueError("EVOLVE_HARDER_DEEP_REQ follows the stated-classes block: it requires EVOLVE_HARDER_STATED_ONLY=1")
    if _harder_robust_tests() and not _harder_crosscheck():
        raise ValueError("EVOLVE_HARDER_ROBUST_TESTS follows the cross-check block: it requires EVOLVE_HARDER_CROSSCHECK=1")
    if _harder_assign_class() and not _harder_class_k():
        raise ValueError("EVOLVE_HARDER_ASSIGN_CLASS assigns Q or L/D under XLQ1's rules: it requires EVOLVE_HARDER_CLASS_K=1")
    if _harder_xck_calib() and not _harder_crosscheck():
        raise ValueError("EVOLVE_HARDER_XCK_CALIB requires EVOLVE_HARDER_CROSSCHECK=1")
    if (_harder_no_stale_state() or _harder_state_reqs()) and not _harder_crosscheck():
        raise ValueError("EVOLVE_HARDER_NO_STALE_STATE / EVOLVE_HARDER_STATE_REQS change the cross-check block: "
                         "they require EVOLVE_HARDER_CROSSCHECK=1")
    if _harder_xck_notice() and not _harder_xck_calib():
        raise ValueError("EVOLVE_HARDER_XCK_NOTICE requires EVOLVE_HARDER_XCK_CALIB=1")
    if _easier_ctx9() and not _easier_fit9():
        raise ValueError("EVOLVE_EASIER_CTX9 requires EVOLVE_EASIER_FIT9=1")
    if _easier_fit9() and _easier_missing_fact():
        raise ValueError("EVOLVE_EASIER_FIT9 and EVOLVE_EASIER_MISSING_FACT are alternatives; set one")
    if variant() == "opus_short" and _easier_fit9():
        role = pkg / "AGENTS.md"
        text = role.read_text()
        assert text.count(_ROLE_EASIER_POINTER) == 1
        role.write_text(text.replace(_ROLE_EASIER_POINTER, _ROLE_EASIER_POINTER_FIT9))
    if variant() == "opus_short" and (_harder_crosscheck() or _easier_missing_fact()):
        role = pkg / "AGENTS.md"
        text = role.read_text()
        if _harder_crosscheck():
            assert text.count(_ROLE_RULE2) == 1 and text.count(_ROLE_RULE5) == 1
            text = text.replace(_ROLE_RULE2, _ROLE_RULE2_XCK).replace(_ROLE_RULE5, _ROLE_RULE5_XCK)
        if _easier_missing_fact():
            assert text.count(_ROLE_EASIER_POINTER) == 1
            text = text.replace(_ROLE_EASIER_POINTER, _ROLE_EASIER_POINTER_XCK)
        role.write_text(text)
    if variant() == "v2new1":
        role = pkg / "AGENTS.md"
        text = role.read_text()
        assert text.count(_EASIER_ROLE_A0) == 1
        role.write_text(text.replace(_EASIER_ROLE_A0, _EASIER_ROLE_V1))
    if job == "easier":
        (pkg / "run" / "seed_size.json").unlink(missing_ok=True)
    retract_caps = None
    if job == "harder" and _harder_retract_scaffold() and task.get("_harder_retract"):
        seed_file, pre_pkg = pkg / "run" / "seed_size.json", rewrite.traces / "pre-easier"
        if seed_file.is_file() and pre_pkg.is_dir():
            current = json.loads(seed_file.read_text())
            retract_caps = _retract_caps(current, ts.size_of_package(pre_pkg, fmap["test_state_py"]))
            seed_file.write_text(json.dumps({**current, **retract_caps}) + "\n")
        if _retract_mode() == "start_pre_easier" and pre_pkg.is_dir():
            _start_from_pre_easier(pkg, rewrite.traces)
    if observed:
        (pkg / "run" / "failure.txt").write_text(observed)
    seed = _seed_root(task, rewrite)
    seed_tests = ec._seed_tests(task)
    record: dict = {"gates": []}

    if student_tool.enabled() and (rewrite.path / student_tool.CONTEXT).is_file():
        student_tool.install(pkg, rewrite.path)
    timeout = ec._session_timeout(deadline, f"{job} author")
    prompt = _job_prompt(rewrite, task, job, solved, attempts, timeout, fmap)
    agent_error = None
    run = None
    try:
        with ec.session(rewrite, "agent", timeout=timeout) as run:
            try:
                ec._run_codex(run, pkg, prompt)
            finally:
                ec._sandbox_down(pkg)
    except ec.AgentSessionError as error:
        agent_error = error
    assert run is not None
    author = run.dir
    ec.raise_if_refused(author)
    try:
        # Gate 1: a give-up is challenged once with the direction's fallback.
        verdict = _verdict(pkg)
        if _give_up(verdict):
            record["gates"].append("challenged_give_up")
            author = _author_resume(
                rewrite, author,
                _CHALLENGE.format(verdict=verdict[:600], fallback=_fallback(job)),
                deadline, kind="challenge", stage="v2new give-up challenge",
            )
            agent_error = None
        ec._check_verdict(pkg)
        if agent_error is not None and not ec._agent_checked(pkg):
            raise agent_error
        if not ec._agent_checked(pkg):
            problem = ec._last_check(pkg)
            author = _author_resume(
                rewrite, author,
                _NO_CHECK.format(problem="no check record" if problem is None else
                                 f"last verdict {problem.get('verdict')!r}"),
                deadline, kind="agent-validation", stage="v2new validation",
            )
            ec._check_verdict(pkg)
            ec._require_checked(pkg)
        # change.json, once.
        try:
            change = _read_change(pkg)
        except (OSError, ValueError) as error:
            author = _author_resume(
                rewrite, author, _CHANGE_MISSING.format(problem=error),
                deadline, kind="declaration", stage="v2new declaration",
            )
            ec._check_verdict(pkg)
            ec._require_checked(pkg)
            change = _read_change(pkg)
        # Gate R: the graded replay self-test (EVOLVE_REQUIRE_REPLAY=1).
        if require_replay():
            need = 1 if job == "easier" else max(1, min(_harder_replay_n(), _passing_traces(rewrite.traces)))
            if problem := _replay_problem(pkg, job, need):
                record["gates"].append("replay_missing")
                author = _author_resume(
                    rewrite, author, _REPLAY_MISSING.format(problem=problem),
                    deadline, kind="gate", stage="v2new replay gate",
                )
                ec._check_verdict(pkg)
                ec._require_checked(pkg)
                if problem := _replay_problem(pkg, job, need):
                    raise RuntimeError(f"v2new: replay self-test not done: {problem}")
                change = _read_change(pkg)
        # Gate 2: harder must change the task, not only the grader.
        if job == "harder" and not _task_moved(seed, pkg):
            record["gates"].append("grader_only")
            author = _author_resume(
                rewrite, author, _GRADER_ONLY, deadline,
                kind="gate", stage="v2new grader-only gate",
            )
            ec._check_verdict(pkg)
            ec._require_checked(pkg)
            if not _task_moved(seed, pkg):
                raise RuntimeError("v2new: harder rewrite changed only the grader")
            change = _read_change(pkg)
        # Gate 3: tests leak into the image.
        if found := _leak(seed, pkg):
            record["gates"].append("tests_leak")
            author = _author_resume(
                rewrite, author, _LEAK.format(found="\n".join(found)[:2000]),
                deadline, kind="gate", stage="v2new leak gate",
            )
            ec._check_verdict(pkg)
            ec._require_checked(pkg)
            if found := _leak(seed, pkg):
                raise RuntimeError("v2new: tests leak into the image: " + "; ".join(found)[:200])
        # Gate T: the trap record (EVOLVE_HARDER_TRAP_GATE=1), one fix turn, then not accepted.
        if job == "harder" and _trap_gate() and _trap_need(rewrite.traces):
            gate = {"first": _trap_problems(pkg, rewrite.traces)}
            if gate["first"]:
                record["gates"].append("trap_incomplete")
                author = _author_resume(
                    rewrite, author,
                    _TRAP_INCOMPLETE.format(problems="\n".join(f"- {p}" for p in gate["first"])),
                    deadline, kind="gate", stage="v2new trap gate",
                )
                ec._check_verdict(pkg)
                ec._require_checked(pkg)
                change = _read_change(pkg)
                gate["after_fix"] = _trap_problems(pkg, rewrite.traces)
            record["trap_gate"] = gate
            (pkg.parent / "trap-gate.json").write_text(json.dumps(gate, indent=1) + "\n")
            _keep_run(rewrite)
            if gate.get("after_fix"):
                raise RuntimeError("v2new: run/trap.md still incomplete: " + "; ".join(gate["after_fix"])[:300])
            if found := _leak(seed, pkg):
                raise RuntimeError("v2new: tests leak into the image: " + "; ".join(found)[:200])
        # Gate S: script checks (SCRIPT_GATE/FIT9/EXPO/XCK_CALIB), one revision turn, then accepted with hits recorded.
        if _script_gate_on(job):
            gate = {"first": _script_gate_hits(job, seed, pkg, author, change, rewrite.traces)}
            if gate["first"]:
                record["gates"].append("script_gate")
                author = _author_resume(
                    rewrite, author,
                    _gate_hit_text().format(hits="\n".join(f"- {h}" for h in gate["first"])),
                    deadline, kind="gate", stage="v2new script gate",
                )
                ec._check_verdict(pkg)
                ec._require_checked(pkg)
                change = _read_change(pkg)
                gate["after_fix"] = _script_gate_hits(job, seed, pkg, author, change, rewrite.traces)
                if found := _leak(seed, pkg):
                    raise RuntimeError("v2new: tests leak into the image: " + "; ".join(found)[:200])
            record["script_gate"] = gate
            (pkg.parent / "script-gate.json").write_text(json.dumps(gate, indent=1) + "\n")
            _keep_run(rewrite)
        # Gate GC: grader correctness (EVOLVE_GRADER_CHECKS), one revision turn, then not published.
        if _grader_checks_on(rewrite):
            author, change = _grader_author_gate(rewrite, task, job, seed, author, change, deadline, record)
        ec._add_time(timings, "agent", time.monotonic() - started)
        # Gate P: a blind proxy student attempts the easier rewrite (EVOLVE_EASIER_PROXY_STUDENT=1).
        if job == "easier" and _proxy_student():
            stage = time.monotonic()
            proxy = _proxy_attempt(rewrite, deadline)
            record["proxy"] = {k: v for k, v in proxy.items() if k != "note"}
            # The rewrite record keeps no gate results, and the package is removed once a rewrite is
            # published, so the probe's own record goes beside rewrite.json.
            (pkg.parent / "proxy-student.json").write_text(json.dumps(proxy, indent=1) + "\n")
            if proxy.get("reward") is not None and proxy["reward"] < 1.0:
                record["gates"].append("proxy_failed")
                author = _author_resume(
                    rewrite, author,
                    _PROXY_FAILED.format(minutes=proxy["minutes"], reward=proxy["reward"], note=proxy["note"]),
                    deadline, kind="gate", stage="v2new proxy-student gate",
                )
                ec._check_verdict(pkg)
                ec._require_checked(pkg)
                change = _read_change(pkg)
                if found := _leak(seed, pkg):
                    raise RuntimeError("v2new: tests leak into the image: " + "; ".join(found)[:200])
            ec._add_time(timings, "proxy_student", time.monotonic() - stage)
        # Gate HR: the student's own passing attempts must not all pass (EVOLVE_HARDER_REPLAY_REPAIR=1).
        if job == "harder" and (_harder_replay_repair() or _replay_min_fail()):
            stage = time.monotonic()
            replays = {}
            frac = _replay_min_fail()
            try:
                replays["first"] = _harder_replay(rewrite, task, seed, "1")
            except Exception as error:  # noqa: BLE001 -- a replay that cannot run must not cost the rewrite
                replays["first"] = {"ok": True, "error": f"{type(error).__name__}: {error}"[:300]}
            short = _replay_need(replays["first"], frac) if frac else None
            if short or (not frac and not replays["first"].get("ok", True)):
                record["gates"].append("replay_short" if frac else "replay_held")
                held = replays["first"].get("finals_held", 0)
                names = replays["first"].get("why", "")[-600:]
                if frac:
                    names = ", ".join(r.get("name", "?") for r in replays["first"].get("results", [])
                                      if r.get("kind") == "final" and r.get("verdict") == "pass")[-600:] or names
                    message = _HARDER_REPLAY_SHORT.format(n=short[0], broken=replays["first"].get("finals_broken", 0),
                                                          held=held, names=names, need=short[1])
                else:
                    message = _HARDER_REPLAY_HELD.format(held=held, names=names)
                author = _author_resume(rewrite, author, message, deadline, kind="gate",
                                        stage="v2new harder replay gate")
                ec._check_verdict(pkg)
                ec._require_checked(pkg)
                change = _read_change(pkg)
                if found := _leak(seed, pkg):
                    raise RuntimeError("v2new: tests leak into the image: " + "; ".join(found)[:200])
                try:
                    replays["after_repair"] = _harder_replay(rewrite, task, seed, "2")
                except Exception as error:  # noqa: BLE001
                    replays["after_repair"] = {"ok": True, "error": f"{type(error).__name__}: {error}"[:300]}
            record["harder_replay"] = replays
            (pkg.parent / "harder-replay.json").write_text(json.dumps(replays, indent=1, default=str) + "\n")
            ec._add_time(timings, "harder_replay", time.monotonic() - stage)
            if frac and "after_repair" in replays and (still := _replay_need(replays["after_repair"], frac)):
                _keep_run(rewrite)
                raise RuntimeError(f"v2new: replay k short after revision: "
                                   f"{replays['after_repair'].get('finals_broken', 0)} of {still[0]} replayed "
                                   f"passing attempts fail, {still[1]} needed")

        # Gate FV: failure visible (EVOLVE_HARDER_FAIL_VISIBLE), one revision turn, then accepted with the result
        # recorded.
        if job == "harder" and _harder_fail_visible():
            stage = time.monotonic()
            fv = {}
            try:
                fv["first"] = _fail_visible_run(rewrite, task, "1")
            except Exception as error:  # noqa: BLE001 -- a gate that cannot run must not cost the rewrite
                fv["first"] = {"hits": [], "error": f"{type(error).__name__}: {error}"[:300]}
            if fv["first"]["hits"]:
                record["gates"].append("fail_visible")
                author = _author_resume(
                    rewrite, author,
                    _FAIL_VISIBLE_HIT.format(hits="\n".join(f"- {h}" for h in fv["first"]["hits"])),
                    deadline, kind="gate", stage="v2new fail visible",
                )
                ec._check_verdict(pkg)
                ec._require_checked(pkg)
                change = _read_change(pkg)
                if found := _leak(seed, pkg):
                    raise RuntimeError("v2new: tests leak into the image: " + "; ".join(found)[:200])
                try:
                    fv["after_fix"] = _fail_visible_run(rewrite, task, "2")
                except Exception as error:  # noqa: BLE001
                    fv["after_fix"] = {"hits": [], "error": f"{type(error).__name__}: {error}"[:300]}
            record["fail_visible"] = {k: v.get("hits") for k, v in fv.items()}
            (pkg.parent / "fail-visible.json").write_text(json.dumps(fv, indent=1, default=str) + "\n")
            _keep_run(rewrite)
            ec._add_time(timings, "fail_visible", time.monotonic() - stage)

        # Record HRR: the passing attempts replayed once, recorded only (EVOLVE_HARDER_REPLAY_RECORD=1).
        if job == "harder" and _harder_replay_record():
            stage = time.monotonic()
            try:
                rec = _harder_replay(rewrite, task, seed, "record")
            except Exception as error:  # noqa: BLE001 -- a record that cannot run must not cost the rewrite
                rec = {"error": f"{type(error).__name__}: {error}"[:300]}
            record["harder_replay_record"] = {k: rec.get(k) for k in ("finals_broken", "finals_held", "skipped", "error")}
            (pkg.parent / "harder-replay-record.json").write_text(json.dumps(rec, indent=1, default=str) + "\n")
            ec._add_time(timings, "harder_replay_record", time.monotonic() - stage)

        # Gate HC: lines earlier easier rewrites added that the harder package still carries get one
        # revision turn (EVOLVE_HARDER_HELP_CHECK=1); before the grader and verifier steps.
        help_check = None
        if job == "harder" and _harder_help_check() and task.get("_harder_help_lines") is not None:
            help_lines = task["_harder_help_lines"]
            kept = hc.kept_lines(help_lines, pkg)
            help_check = {"help_lines": len(help_lines), "kept_before": len(kept),
                          "kept_after": len(kept), "revised": False}
            if kept:
                record["gates"].append("help_check")
                author = _author_resume(
                    rewrite, author, hc.revision_message(kept), deadline,
                    kind="gate", stage="v2new help check",
                )
                ec._check_verdict(pkg)
                ec._require_checked(pkg)
                change = _read_change(pkg)
                if found := _leak(seed, pkg):
                    raise RuntimeError("v2new: tests leak into the image: " + "; ".join(found)[:200])
                help_check.update(kept_after=len(hc.kept_lines(help_lines, pkg)), revised=True)

        if student_tool.enabled() and (rewrite.path / student_tool.CONTEXT).is_file():
            student_tool.note_final_draft(pkg, rewrite.path)  # V2: the draft as the author phase ends
        vsession = None
        if not change["requirements_changed"]:
            # The previous grader ships byte-for-byte.
            if _restore_tests(pkg, seed_tests):
                (pkg / "run" / "checks.jsonl").unlink(missing_ok=True)
                text = ec._harness_check(
                    pkg, name="check.v2keep",
                    timeout=ec._session_timeout(deadline, "keep-verifier check"),
                )
                if not ec._agent_checked(pkg):
                    author = _author_resume(
                        rewrite, author, _KEEP_TESTS.format(failure=text[-4000:]),
                        deadline, kind="repair-author", stage="v2new keep-verifier repair",
                    )
                    ec._check_verdict(pkg)
                    ec._require_checked(pkg)
                    change = _read_change(pkg)
                    if not change["requirements_changed"] and _restore_tests(pkg, seed_tests):
                        raise RuntimeError(
                            "v2new: requirements_changed=false but the author's "
                            "check needs a changed grader"
                        )
        if change["requirements_changed"] and _verifier_author() == "same":
            pass  # the author's own tests/ ship; its ./sandbox check already passed above
        elif change["requirements_changed"]:
            stage = time.monotonic()
            author_check = ec._last_check(pkg)
            vsession, author = _blind_verifier(rewrite, task, fmap, author, deadline)
            fmap["test_state_py"] = _take(vsession, pkg, fmap, task)
            ec._add_time(timings, "blind_verifier", time.monotonic() - stage)
            stage = time.monotonic()
            if _grader_checks_on(rewrite):  # Gate GC on the verifier's tests, before the handoff and reconcile
                _grader_verifier_gate(rewrite, task, seed, fmap, vsession, deadline, record)
            elif _service_retry_on():  # C5 alone (EVOLVE_VERIFIER_SERVICE_RETRY without EVOLVE_GRADER_CHECKS)
                _grader_verifier_gate(rewrite, task, seed, fmap, vsession, deadline, record, c1=False)
            ec._notify_handoff(handoff, task, pkg, fmap, author_check)
            first, author = _reconcile(rewrite, task, fmap, vsession, author, deadline)
            if not first:
                ec._notify_handoff(handoff, None, pkg, fmap, None)
            ec._add_time(timings, "reconcile", time.monotonic() - stage)
        if _grader_checks_on(rewrite):
            _grader_final(rewrite, task, seed, record.setdefault("grader_checks", {}))
        if _service_retry_on() and change["requirements_changed"] and _verifier_author() != "same":
            _service_final(rewrite, task, seed, record.setdefault("grader_checks", {}))
        out = ec._collect(task, pkg, fmap)
    except ec.Blocked:
        raise
    except Exception as exc:
        if (block := ec.provider_block(author, exc)) is not None:
            raise block from exc
        raise
    if all(out[key] == task[key] for key in fmap) and not out["_support_changed"]:
        raise RuntimeError("v2new: the author changed nothing")
    if not out["instruction"].strip():
        raise RuntimeError("v2new: the author emptied the instruction")
    out["_hint"] = f"agent_{job}"
    out["_rewriter"] = variant()
    out["_agent_validated"] = ec._agent_checked(pkg)
    out["_session"] = str(author.path)
    out["_v2new"] = {**record, "change": change}
    _attach_repairs(pkg, out)
    if job == "harder":
        out["_harder_mode"] = "student"
    if retract_caps is not None:
        out["_size_caps"] = retract_caps
    if help_check is not None:
        out["_help_check"] = help_check
    if change.get("requirements_changed") and _verifier_author() == "same":
        out["_verifier_author"] = "same"
    if vsession is not None:
        out["_verifier_author"] = "blind"
        out["_verifier_session"] = str(vsession.path)
    _keep_run(rewrite)
    return out


def resume(
    rewrite: layout.RewriteDir,
    task: dict,
    observed: str,
    exit_code: int = 1,
    *,
    deadline: RewriteDeadline | None = None,
) -> dict:
    """evolve_codex.resume_agentic for a v2new rewrite: the caller's own
    revalidation failed. A blind rewrite gets one reconcile round starting
    from that failure; a kept-verifier rewrite goes back to its author."""
    ec._require_codex()
    deadline = deadline or ec.rewrite_deadline(rewrite)
    pkg = rewrite.package
    fmap = ec.ev.file_map(task)
    author = layout.SessionDir(Path(task.get("_session") or ""))
    if not author.codex_home.is_dir():
        raise RuntimeError(f"no agent session to resume at {author.path}")
    (pkg / "run").mkdir(exist_ok=True)
    ec._write_resources(pkg, task)
    ec._write_pretest(pkg, task)
    observed = observed or "(no output captured)"
    if task.get("_verifier_author") == "blind":
        vsession = layout.SessionDir(Path(task.get("_verifier_session") or ""))
        if not vsession.package.is_dir():
            raise RuntimeError(f"no verifier session to resume at {vsession.path}")
        _, author = _reconcile(
            rewrite, task, fmap, vsession, author, deadline,
            first_failure=observed, rounds=1,
        )
    else:
        (pkg / "run" / "failure.txt").write_text(observed)
        (pkg / "run" / "checks.jsonl").unlink(missing_ok=True)
        author = _author_resume(
            rewrite, author,
            "The caller rebuilt this package and ran the reference against the "
            f"grader (exit {exit_code}); it failed. The output is in "
            "`run/failure.txt`. Fix what it shows and finish with `./sandbox "
            "check` passing. Do not weaken a check of a stated requirement.\n",
            deadline, kind="repair", stage="v2new author repair",
        )
        ec._check_verdict(pkg)
        ec._require_checked(pkg)
    if _grader_checks_on(rewrite):
        _grader_final(rewrite, task, _seed_root(task, rewrite), {}, name="grader-checks-resume.json")
    out = ec._collect(task, pkg, fmap)
    out["_repaired"] = "v2new_resume"
    _attach_repairs(pkg, out)
    out["_agent_validated"] = ec._agent_checked(pkg)
    out["_session"] = str(author.path)
    _keep_run(rewrite)
    return out
