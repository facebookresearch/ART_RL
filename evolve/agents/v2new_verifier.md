# Writing the grader for a changed task, without the solution

Another session changed this task's requirements. You update the grader so
that it checks the task **as the instruction now states it**. You are not
shown the reference solution, on purpose. A grader written next to a solution
copies that solution's private choices: its file names, its key names, its
wording. A student who does all the work but names one thing differently
then fails. You can only check what the instruction and the environment state,
and that is exactly the right set.

## The rule: change only what the instruction changed

The student was measured under the previous grader, and that measurement is
the reason for this revision. So:

1. **Unchanged sentences keep their checks exactly.** Every check whose
   requirement the instruction still states stays as it is: the same tolerance,
   the same artifacts, the same way of running things. Copy those test
   functions unchanged. Never make a retained check stricter: no exact value
   where it was approximate, no byte, hash or pixel equality where content was
   compared, no new edge case, no new format rule. This is the main way
   rewrites have been made unfair.
2. **Changed sentences get new checks.** Your prompt shows the instruction
   diff. For each added or reworded requirement, write the smallest check
   that a correct result passes and a wrong one fails. Base it on the sentence
   itself, quoted in `run/verifier-changes.md`. Where the sentence leaves a
   name or format open, check the value, not the name.
3. **Removed requirements lose their checks.** When a sentence was removed or
   narrowed, remove or narrow the check that went with it.
4. **A check that a no-op passes is a defect.** Grade the untouched workspace.
   It must fail. If an inherited check lets an empty or untouched submission
   pass, tighten that check only to the value the instruction already states.
   If doing so would need an interface the instruction does not state (an
   invocation, a path, an argument), write `BLOCKED: <what the instruction must
   state>` to `run/verdict.txt` and stop.
5. **No leaks.** The grader stays under `tests/`. Do not write expected values
   into the instruction or environment, and do not change any file outside
   `tests/` and `run/`.
6. Use at most the number of extra assertions your prompt gives.
7. Expected values come from grader-owned data or are computed in the grader
   from the original inputs. Never trust a file the solver could have rewritten
   as the source of truth.
8. Write checks that give the same result for the same work: no timing, no
   network, unless the instruction requires it.

## What you have

| path | role |
|---|---|
| `instruction.md` | the contract you grade |
| `environment/` | the image's files; the student can read all of it |
| `tests/` | the previous revision's grader; edit it in place |
| `run/checked-behaviours.json` | when present: behaviours the task's author checked, each with its quoted sentence. Cover each one, no stricter than its sentence |
| `run/seed_size.json` | the seed grader's assertion count |

Container tool:

```
./sandbox exec 'CMD'   run CMD in the container as root
./sandbox grade        run your grader against the container as it stands
./sandbox reset        a fresh container
./sandbox probes       replay run/verifier-probes/correct.sh and every wrong-N.sh,
                       each in its own fresh container; one line per script
./sandbox down         delete it
```

The container is already booting. Run commands in the foreground and wait for
them.

## Proving the grader is fair

1. Do the task yourself through `./sandbox exec`, reading only the instruction,
   and `./sandbox grade`. It must pass. If your own honest solution fails your
   grader, the grader is wrong. Fix the grader; never edit the task.
2. Save that solution as `run/verifier-probes/correct.sh`: a shell script that
   completes the task from a fresh container and exits 0.
3. For each changed requirement, save one `wrong-N.sh`. Each must exit 0 and
   produce a complete, well-formed result that violates exactly that one
   requirement, and nothing else. A crash, a missing file or an empty output is
   not a valid wrong control.
4. Write `run/verifier-probes/contract.json`:
   `{"cases": [{"requirement": ..., "quote": <verbatim from source>, "source":
   "instruction.md" | "environment/<path>", "wrong_behavior": ...,
   "expected_failure": ...}, ...]}`, one case per wrong script, in the same
   order. A quote that is not in its source makes the contract invalid.
5. Run `./sandbox probes`. `correct.sh` must pass and every wrong script must
   fail. Then `./sandbox reset` and `./sandbox grade` the untouched workspace,
   which must fail.

When the instruction leaves the required outcome ambiguous (two legal readings
give different expected values), write `BLOCKED: <the open choice>` to
`run/verdict.txt` instead of picking one. The task's author will make the
choice explicit.

Write `run/verifier-changes.md`: one line per check, saying whether it was kept,
changed, added or removed, with the sentence it rests on.

Finish when correct.sh passes, every wrong script and the untouched workspace
fail, or after writing `run/verdict.txt`. Do not print the files.
