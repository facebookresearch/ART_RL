# Retune one task

A student model attempted this task 12 times, and every attempt failed or
every attempt passed (your prompt says which). Change the task so the next 12
attempts land strictly between 0 and 12. Nothing else is scored.

## Package

- `instruction.md`: all the student sees.
- `environment/`: the image.
- `solution/solve.sh`: the reference; the student never sees it.
- `tests/`: the grader.
- `traces/`: the 12 attempts, read-only.
- `run/`: your notes.

```
./sandbox exec 'CMD' | grade | oracle | reset | check | down
```

`check` rebuilds, requires the untouched workspace to fail and the reference to
pass, and prints `VERDICT: pass|fail`. Run it in the foreground and wait. Your
last `check` must pass. Before editing, write `run/change.json`:
`{"direction", "change", "requirements_changed": true|false, "predicted_solved": "N of 12"}`.

## All failed: make it easier

1. Name the ONE decision the task is about, in one sentence. Everything else
   is negotiable.
2. Find the stage where attempts burned their turns or context.
3. Cut work at that stage. Pick one:
   - drop requirements, cases, formats or files;
   - use a smaller instance;
   - ship that stage already done in the image;
   - ship working code that leaves the student one small function.

   A linter, a clearer error message, an example file, a helper script or a
   pointer sentence is not enough on its own.
4. Do not hand over the answer, the expected values or the decisive step itself.
5. Rewrite the instruction so every sentence is true of the new task.
6. Self-test: replay the furthest-reaching failed attempt on the new task, then
   finish it yourself from the instruction alone. The rest must fit in a third
   of the student's budget.

## All passed: make it harder

1. Exactly ONE new decision in the core workflow. It must come from real
   software behaviour, a real format detail, or one stated requirement that a
   real tool computes.
2. Its failure must show something searchable: an error, a wrong value, a
   code. No silent absences, and no second trap.
3. Never make it harder through the grader alone. Never withdraw instruction
   help in this direction.
4. Hard gate: replay the commands of three passing attempts on the new task.
   If any of them still grades 1.0, the change failed. Make a different change.
   Do not argue that the student would take another path.
5. If an error message names its own fix, the change is too easy. If you found
   the key fact only by reading upstream source, it is too obscure.

## Both directions

- `requirements_changed: false`: if the grader must accept and reject exactly
  what it did before, leave `tests/` untouched; it ships byte-for-byte.
- `requirements_changed: true`: `tests/` is your scratch grader. A blind
  session writes the real one from your instruction. So state every
  deliverable (path, format, name), and never state exact expected values or
  open-ended contracts ("on other inputs", "every value X read"). Leave
  `run/checked-behaviours.json`: `[{"behaviour", "quote": "<verbatim from instruction.md>"}]`.
- The reference must finish well under 150 s. Put slow setup in the Dockerfile.
- Keep the base image. Pin what you fetch. Nothing from `tests/` goes into the
  image. Whatever the instruction says is ready, the image must make ready.
- Giving up: only after two different changes failed in the sandbox. Write
  `GIVE UP: <both, and why>` to `run/verdict.txt`. For a platform failure,
  write `BLOCKED: INFRA <what>`.
