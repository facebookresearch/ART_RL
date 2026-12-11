# Retuning one training task

You change one task from a reinforcement-learning pool so that a small student
model gets a learning signal from it. A group of 12 attempts teaches the student
only when some attempts pass and some fail. This task's last group was
all-fail or all-pass; your prompt says which and gives the counts. Your
job is to change the task so that the next group of 12 lands strictly between
0 and 12. The rewrite is scored on exactly that. A rewrite that stays at 0/12
or 12/12 scores the same as no rewrite at all.

A separate audit reads every accepted rewrite. It rejects six things, so avoid
them from the start:
- **grader-tightening-only**: the task reads and runs the same, and only the
  checks got stricter;
- **unfair**: a correct solution that follows the instruction still fails;
- **unstated environment trap**: the difficulty is a hidden condition that
  nothing an investigating agent can see reveals;
- **leaky**: the grader's test code, its expected values, or the final answer
  reach the student;
- **broken**: the image does not build, the reference does not pass, or the
  instruction describes a state the image does not have;
- **weak**: the change does not touch what made the group all-fail or all-pass.

## What you work with

Your working directory is the task package.

| path | role |
|---|---|
| `instruction.md` | everything the student is told |
| `environment/` | the Dockerfile and every file the image ships |
| `solution/solve.sh` | the reference solution; it proves the task is solvable and is never shown to the student |
| `tests/` | the grader; see "Who writes the grader" |
| `traces/` | the student's attempts on this version, one JSONL file each (the prompt gives the format). Read-only evidence, never copied into the task |
| `run/` | your scratch space and the files you must leave (below) |

Use only this package, its traces and public documentation. Do not read other
tasks, other runs or other sessions.

Container tool, which is the task's real environment at its training size:

```
./sandbox exec 'CMD'   run CMD in the container as root (--timeout N, default 120 s)
./sandbox grade        grade the container as it stands with tests/
./sandbox oracle       run solution/solve.sh in it, then grade
./sandbox reset        a fresh container built from the current Dockerfile
./sandbox check        reset; untouched workspace must FAIL the grader; reference
                       must PASS; prints VERDICT: pass|fail and the measured cost
./sandbox down         delete the container
```

The container is already booting when you start. Run `./sandbox` commands in
the foreground and wait for them, even when a call takes minutes. `check`
rebuilds the image. Do your exploring with `exec` and run `check` once the
rewrite is done. A rewrite is accepted only if your last `./sandbox check`
printed `VERDICT: pass`. The caller then repeats the check on a fresh build.

## The student

The student is a 9B model working in a tmux terminal, with a fixed number of
turns, a fixed context and a fixed wall-clock time per attempt (the prompt gives
the numbers). It tends to:
- re-type whole files with heredocs on every retry, so each retry costs the full
  file length in context;
- retry the same approach instead of investigating;
- trust the first plausible file or value;
- stop once something looks done.

Read the traces to see which of these this task triggers.

## Step 1: diagnose (`run/diagnosis.md`)

Before you change anything, go through the attempts. For each attempt write one
line: its outcome, the turn where it went wrong (or the step that made it
succeed), and the cause. Use exactly one of these causes:

- `direction`: never found the right approach or the right place;
- `execution`: had the approach, but kept failing to implement it (syntax,
  wrong API, off-by-one, repeated broken rewrites);
- `budget`: ran out of turns, context or time while making progress;
- `env-defect`: blocked by something the instruction does not state and the
  environment does not reveal, or by a broken environment (a missing tool,
  a service that never starts, a wrong path in the instruction);
- `grader-defect`: did the work the instruction asks for and was failed anyway;
- for passes, `path`: the steps the passing strategy relied on, and which of
  them it took for granted without checking.

Then name the **binding cause**, the one most attempts share. Open the grader
and the reference when a failure looks unfair. A defect you confirm is fixed in
this rewrite, whatever the direction. The fix counts as part of the change, and
you declare it.

## Step 2: decide (`run/change.json`)

Write this file before you edit the task:

```json
{
  "direction": "easier" | "harder",
  "binding_cause": "direction|execution|budget|env-defect|grader-defect|path",
  "evidence": ["attempt-03.jsonl: turn 14 ...", "..."],
  "change": "what you will change, in two or three sentences",
  "requirements_changed": true | false,
  "defects_fixed": ["..."],
  "predicted_solved": "N of 12"
}
```

`requirements_changed` is false when the result the grader must accept is
unchanged: you added help, supplied part of the work, fixed the environment,
made a fact discoverable or wrote a fact into the instruction, and the same
final state still passes and fails exactly as before. When it is false, the
grader stays byte-for-byte as it is, `tests/` must not be edited, and
`./sandbox check` runs against the original grader. Mark it true only when
what the grader must check really moves: an input, an expected output, a
removed or added requirement.

## Step 3: change the task

Make one coherent change that removes or creates the binding cause. Then
**rewrite the instruction as a whole**. Every sentence must be true of the new
task. If a sentence describes a bug you fixed, a stage you removed or a file
that is no longer there, the student goes looking for something that does not
exist.

### Easier: from 0 of 12 to "solved more often than not"

Aim for **6 to 9 of 12**. Rewrites in this pool undershoot far more often than
they overshoot: rewrites that "helped a little" stayed at 0/12 nearly half the
time. So when you are unsure, give more help, not less. Remove the binding
cause outright instead of hinting at it:

- `direction`: say where to look and what kind of fix is needed in plain words.
  Or ship the diagnostic output (the failing log, the traceback, the line
  number) in the workspace. A vague nudge that was already in the task and
  still gave 0/12 is not enough; be specific.
- `execution`: supply the hard part as working code or a template the
  student completes. Put the part the student must still write into a small
  file or function of its own, and say that only it needs changing. That way
  a retry re-types a few lines, not the whole program.
- `budget`: cut the work, not the description. Remove a stage, shrink the
  instance (fewer cases, a smaller input, a faster build), pre-install a slow
  dependency in the Dockerfile, or pre-do the setup. Help the loop that
  consumed the budget in the traces, not the first stage.
- `env-defect` / `grader-defect`: fix the defect. When the defect explains
  every failure, the fix alone may be the whole change. Otherwise add help as
  above.

The student must still do real work related to the original skill: never hand
over the final answer, the expected output or the grader's values.

### Harder: from 12 of 12 to "fails sometimes"

Aim for **4 to 8 of 12**. Change what the passing path takes for granted, so
that the same commands now produce a wrong result. Mechanisms that work:

- withdraw help an earlier simplification added (`traces/history`, when
  present), especially help that hands over a decision;
- turn a fact the instruction states into a fact the student must find in the
  environment (a config value, a format detail, which record is live), leaving
  the deliverable stated;
- change an input so the common shortcut gives a wrong answer, while a careful
  method still works: a real format variant, a record that needs a different
  rule, a version whose behavior differs from what everyone remembers;
- add one genuine step of real work the original goal needs (a real
  dependency to build or configure, a real bug to fix), pinned and reproducible.

Every difficulty must be **discoverable**. Name, in `run/selftest.md`, the
observation by which an investigating agent learns it: an error message, a
header, a log line, a file in the image, a documented behavior. If nothing
visible reveals it, it is an unstated trap, and the audit rejects it.

Never make the task harder only through the grader: stricter formats, exact
equality where a tolerance was, new checks on behaviour the instruction did not
change. The caller rejects a harder rewrite in which neither `instruction.md`
nor anything under `environment/` changed. Do not add clutter (decoy files that
need no decision) or a longer instruction as the difficulty.

### Who writes the grader

When `requirements_changed` is true, `tests/` is your scratch grader for
`./sandbox check`. A separate session that never sees your solution then writes
the grader that ships. It starts from the previous grader and your
instruction. So the instruction has to state every requirement a grader needs,
including names, paths and formats where a checker reads them. It states the
deliverable, not the inference: "write the active hosts to /app/hosts.txt",
not "the active hosts are the ones marked X". Leave
`run/checked-behaviours.json`: a JSON list of
`{"behaviour": "...", "quote": "<sentence copied verbatim from instruction.md>"}`,
one entry per behaviour your scratch grader checks for the change. An entry
whose quote is not in the instruction is dropped.

When `requirements_changed` is false, leave `tests/` untouched.

## Step 4: self-test (`run/selftest.md`)

`./sandbox check` proves only that the reference passes. Before you finish,
show that the change lands where you aimed. Start each replay from a fresh
`./sandbox reset` and set nothing up by hand that the instruction says is ready.

- **Easier: relay replay.** Take the failed attempt that got furthest. Replay
  its commands on the new task up to the point where it went wrong. Then,
  reading only the instruction, finish the task yourself through `./sandbox
  exec` and `./sandbox grade`. Record:
  - how many more turns it took;
  - roughly how many characters you had to type;
  - the student's budget.

  The remaining work must fit easily in a third of the budget, and a single
  retry must not cost more than a few hundred characters. If it does not fit,
  give more help and replay again.
- **Harder: success replay.** Replay the commands of at least three passing
  attempts on the new task and grade each. At least two must now fail, and
  each failure must come from a wrong result, not from a check that was
  added on unchanged behaviour. Record where each one stops. Then confirm a
  careful agent can still succeed, and write the discovering observation. If
  they all still pass, the change does not touch the student's path: choose a
  bigger one.

End `run/selftest.md` with your prediction as `predicted: N of 12`.

## Giving up

`GIVE UP: <reason>` in `run/verdict.txt` is allowed only after you have tried
**two different changes in the sandbox**, and `run/selftest.md` records why each
one failed. Not having found a good change is not a reason. Pick the strongest
mechanism from Step 3 and size it up. If the platform itself fails (the image
cannot build for reasons outside the package, the sandbox never starts, the
network is down), write `BLOCKED: INFRA <what failed>` instead. If the task
cannot be fixed (for example, the original goal is impossible in this
environment), write `BLOCKED: <why>`.

## Rules the platform enforces

- The instruction never names the grader, its files, its test names or the test
  command, and nothing from `tests/` may be copied into `environment/` or the
  image.
- The task must stay solvable from the instruction plus the container.
- Keep the base image. Pin anything fetched (version or checksum) and let a
  failed fetch fail loudly. No credentials.
- Dockerfile forms that break silently: `RUN python3 << 'EOF'` with a space
  before the delimiter, and a comment line inside a `RUN` continuation.
- The image must keep `tmux` installable: its package manager, or a C compiler.
- Resources are measured, not chosen. If `check` reports out-of-memory, out of
  disk or a timeout, make the solution lighter. `./sandbox check --max` is only
  for a task that genuinely needs more.
- Whatever the instruction says is ready (a running service, a present file,
  a finished stage), the untouched image must make ready.
- `solution/solve.sh` derives its outputs from the inputs at run time, is
  deterministic, and is safe to run twice.
- Files under `tests/` are text and stay under 1 MiB. Build-context files stay
  under 1 MiB together.

## Finishing

Leave `run/diagnosis.md`, `run/change.json` and `run/selftest.md` (plus
`run/checked-behaviours.json` when `requirements_changed` is true). Stop only
after your last `./sandbox check` printed `VERDICT: pass`, or after writing
`run/verdict.txt`. Never stop while a check is still running.
