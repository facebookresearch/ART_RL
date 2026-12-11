# Training with the evolve loop

Two processes over one experiment root. The trainer samples tasks from
`data/mix/live.jsonl`, and for every group it scores it may write one signal
file under `runs/<run>/signals/`. The loop reads those signals, rewrites the
task, and publishes a new mix version; the trainer picks that version up the
next time it samples a task, minutes later at most. Neither process talks to
the other: the files under the root are the whole interface, so either side can
be stopped and restarted on its own.
What happens to one task between signal and fold is in
[`EVOLVE_LOOP.md`](EVOLVE_LOOP.md); the on-disk contract is
[`LAYOUT.md`](LAYOUT.md).

## 1. Data: building a prepared release

Seed a new root from a prepared release built with `evolve/data_release.py`. It
carries the mix rows and the source package of every task, and the loop needs
both: a task's first rewrite starts from `data/sources/<corpus>/tasks/<task>/`,
and a mix copied in without its sources stops every rewrite at `NoSeed`.

```bash
python evolve/data_release.py build \
    --config evolve/data_cf1247.json \
    --out ./data/prepared
# Prints ./data/prepared/releases/<release-sha256>
python tmax/new_root.py \
    --base <root> --data-release ./data/prepared/releases/<release-sha256> \
    --bin <dir holding codex and jq> --purpose "<one line>"
```

`evolve/data_cf1247.json` builds the consolidated 1,247-task seed release from
the public Hugging Face snapshots `Fzz1/tb-training-mix-agentpick` and `Fzz1/tb-full-data` (pinned commits in `evolve/data_cf1247.json`) (also used by `repro_9b.sh`). To train on a custom seed
mix or subset, filter `mix.jsonl` and link every source; the loop looks a task
up in whichever source holds it:

```bash
python tmax/new_root.py \
    --base <root> --mix ./my_subset.jsonl --sources ./data/prepared/releases/<release-sha256>/sources/* \
    --bin <dir holding codex and jq> --purpose "<one line>"
```

Keep the prepared release directory where it is: the root links its source
directories rather than copying them. See "Short path" in
[`README_SEED_DATA.md`](README_SEED_DATA.md) section 4 for fetching a pre-built
release directly.

TMax and CalibForge packages carry `solution/gpt6_actions.json` instead of
`solution/solve.sh`. Evolution reads and edits that action list, and both
`./sandbox oracle` and `daytona_revalidate.py` replay it through Terminus in one
persistent terminal. Replay preserves recorded turn offsets, keystrokes, waits
and the two final `completion_marker` entries. No solution symlink or generated
shell script is needed. The size check counts non-comment lines in the
keystrokes, excluding JSON metadata.

## 2. The trainer

Training is `runbook/launch_9b.sh` over `runbook/rltrain.env` (on the reference cluster it ran
as the `rltrain.service` unit); [`evolve/RUNBOOK.md`](../evolve/RUNBOOK.md)
is the operating manual. Four trainer-side settings decide whether the run takes
part in evolution:

| setting | value in our runs | what it does |
|---|---|---|
| `SYNTH_EFFORT` | `medium` (default) | Reasoning effort passed to Codex through `model_reasoning_effort` and to Claude Code through `--effort`, and recorded in `session.json`. Use a level supported by the selected CLI and model. |
| `SWE_EVOLUTION_SIGNALS` | `1` (default) | `0` writes no signals at all: the loop has nothing to do, whether or not it runs. |
| `SWE_EVOLUTION_HARDER_RATIO` | `0.9` (default `1.0`) | A group solved at or above this fraction asks for `harder`; 0.9 on a group of 16 means 15/16 already asks. A group with no solve at all asks for `easier`, whatever this is set to. |
| `SWE_DATA_HOT_RELOAD` | `1` (default `0`) | Pick up a newly published mix version mid-run. Without it the trainer keeps the version it booted with and evolution never reaches training. |
| `SWE_DROP_ZERO_STD` | `0` (default `1`) | Keep zero-variance groups in the batch. Dropping them sheds exactly the tasks the loop is rewriting. |

The trainer records which mix version it serves in
`runs/<run>/trainer/mix_versions.jsonl`: a `boot` line, then one `hot_reload`
line per version it picked up.

## 3. The loop

`bash evolve/restart_evolve.sh [workers] [interval]` with `TRL_PROFILE`,
`TRL_BASE`, `SYNTH_ENV_FILE` and the three `TT_DAYTONA_*` fleet defaults
exported, as the runbook shows (`evolve/evolve_env.sh` sets the rest; explicit
recipe flags win). It
runs the loop as a systemd user unit named `evolve-<root basename>-<8-hex path hash>` (printed at start), logs to
`<root>/evolution/loop.log`, and snapshots the unit's environment to
`<root>/evolution/loop.env`, which is where to confirm every switch below after
launch. `systemctl --user stop <that unit>` stops the loop; training
continues and signals accumulate until the loop is started again.

The loop needs `codex` and `jq` under `<root>/bin/`, `DAYTONA_API_KEY` (same
key as the trainer, since revalidation opens sandboxes at the row's own size),
`ANTHROPIC_API_KEY` (when using Claude Code as rewriter), and a model behind
`SYNTH_API_BASE` / `SYNTH_MODEL`. The `TT_DAYTONA_CPU` / `MEM_GB` /
`DISK_GB` values must equal the trainer's, since a row declaring no size of its
own is revalidated at that size.

| setting | value in our runs | what it does |
|---|---|---|
| `SWE_EVOLVE_SIMPLIFY` | `0` (default) | The easier arm. At `0`, an all-fail signal is written to the ledger as `deferred` and the task stays as it is. At `1`, the loop simplifies it. The bound on how much the reference solution may grow does not apply to this direction, so a simplification is rejected only when the reference solution fails the verifier, when an untouched workspace passes it, or when the edit touches files its operator may not; the "Simplification" section of [`EVOLVE_LOOP.md`](EVOLVE_LOOP.md) has the detail. |
| `SWE_SIMPLIFY_HINT` | `vague` | How much guidance a simplification may write into the instruction. `specific` writes where-to-look hints in, and the holdout experiment described in that same section showed the policy learning to follow hints rather than to solve. |
| `EVOLVE_EASIER_TARGET` | unset (default) | A solved-count band such as `6-7`, written out of a group of 12 and scaled to the group size the easier prompt is given (kept within 1 to n-1). Set, the easier prompt asks for that band in the next group, asks for `expected` inside it, and says that past easier rewrites predicted about 2 more solves in 12 than the next group produced (run 1031b: 4.8 predicted, 2.7 measured). Unset, the prompt is unchanged. The policy gate for this item is `SWE_POLICY_CANARY_K=4`: it rejects an easier candidate whose fresh group of 4 solves 0 or 4. |
| `EVOLVE_REWRITE_CONTEXT` | `0` (default) | At `1`, each easier or harder rewrite stages `traces/context.json` for its author. When the latest revision whose training group came out mixed (`lineage_policy.last_mixed_rev`) is not the revision being rewritten, its `instruction.md` is copied to `traces/last-mixed/` and the prompt gains a LAST MIXED VERSION paragraph with that group's solved/total. When the accepted rewrite that made the current revision left a prediction (an easier rewrite's `simplify.json` `expected`, or a harder rewrite's `expected: "k of n"` line, which `EVOLVE_HARDER_TARGET` asks for), the prompt's first line says what it predicted and what that revision's first training group solved. Missing data drops the line or paragraph. At `0`, nothing is staged and the prompt is unchanged. |
| `EVOLVE_HARDER_TARGET` | unset (default) | A solved-count band such as `3-5`, out of a group of 12 and scaled to the group the harder prompt is given, as for `EVOLVE_EASIER_TARGET`. Set, the harder prompt's closing "about half the time" becomes that band, and the author must put its prediction in `run/hardening.md` on a line of its own, `expected: "k of n"`. A hardening.md without that line goes back to the author once, as a bad `simplify.json` does; still missing, or a resume that edits the task, discards the rewrite. The parsed value is recorded as `harder_expected` in `rewrite.json`. Unset, the prompt and checks are unchanged. `SWE_POLICY_CANARY_K` gates harder rewrites too: it rejects a candidate whose fresh group solves 0 or all. |
| `EVOLVE_CODEX_WEB_SEARCH` | `live` (default) | Gives Codex sessions the built-in web tool (`web__run`). Codex 0.149 offers it to a custom provider only when the provider is named exactly `OpenAI`, so the loop names its provider that way when this is set. Empty: no web tool; sessions still have shell network access. |
| `SWE_POLICY_CANARY_K` | `0` (disabled) | At `0`, task-valid rewrites publish without dedicated student rollouts; ordinary training groups on the new revision provide difficulty feedback. At two or more trials per arm, accepted candidates must pass a fresh original/candidate student-policy check before publication. Export the same value for both the trainer and evolution loop; the 9B TMax recipe selects the admission controller automatically. See "Student-policy admission" below. |
| `SWE_POLICY_CANARY_MAX_CONCURRENCY` | `4` | Concurrent paired policy checks. Each pair runs `2 * SWE_POLICY_CANARY_K` fresh sandbox episodes using the training inference engines. Controller-local orchestration does not consume a remote training-worker slot. |
| `SWE_POLICY_CANARY_MAX_VERSION_SPAN` | `5` | Maximum spread of generated policy versions across both arms. A larger spread makes the measurement invalid and prevents publication. |
| `SWE_POLICY_CANARY_TIMEOUT_SEC` | `7200` | Maximum time to wait for a policy response, including queuing. The end-to-end rewrite deadline may shorten it. Missing responses fail closed. |
| `SWE_POLICY_CANARY_POLL_SEC` | `10` | Controller request polling and evolution response polling, in seconds. |
| `SWE_RETUNE_AGENT` | `codex` | The rewrite runs as a Codex CLI session over the package and the group's rollout records. `claude` runs the same session with Claude Code; `EVOLVE_CLAUDE_MODEL` (default `opus`) selects its model. Only `codex` and `claude` are supported. |
| `EVOLVE_CLAUDE_REFUSAL_ROUTE` | `1` | Only for `claude` sessions on Opus 5.5 (`EVOLVE_CLAUDE_MODEL` = `claude-opus-5-5` or the `opus` alias); inert for codex and other Claude models. A rewrite whose Claude session ends in a policy refusal (the CLI's closing result object has `stop_reason: "refusal"`, or is an `API Error` naming the Usage Policy) is sent once, unchanged, as a fresh session to the remote-API codex (`$TRL_BASE/bin/codex`, `SYNTH_API_BASE`, `SYNTH_MODEL` default `gpt-5.6-sol`, key `OPENAI_API_KEY`). A `safeguard_blocked` row starts on Claude like any other (those rows were blocked on the remote API, not by Claude); the record carries `safeguard_blocked` so the two sides' acceptance can be compared. A block on the remote side fails the rewrite; nothing is retried on Claude and the prompt is never changed. Startup fails if the remote codex or key is missing. Recorded as `claude_refused`, `harness: remote`, `harness_reason: claude_refusal` in rewrite.json and session.json (`refused` per Claude session). `0` opts out. |
| `EVOLVE_HIER_MEMORY` | `0` | `1` turns on TMEM, the two-level teacher memory for the `opus_short` rewriter. Use with `SWE_RETUNE_AGENT=claude` (or `EVOLVE_AGENT=claude`), `EVOLVE_CLAUDE_MODEL=claude-opus-5-5`, `EVOLVE_REWRITER=opus_short`. The author gets horizon memory (this task's earlier rewrites, `traces/history`; plus `EVOLVE_HORIZON_ROOTS`, colon-separated other roots) and vertical memory (peer tasks' solved and failed attempts now, `traces/peers`; from the run's own groups, or from `EVOLVE_PEER_RUN`, capped at `EVOLVE_PEER_MAX_GROUP`). |
| `EVOLVE_AGENT_TIMEOUT` | `2400` (default) | Maximum seconds for any one author, verifier, or repair session. The actual timeout is the smaller of this value and the time left before the rewrite deadline, after reserving final-validation time. |
| `EVOLVE_INDEPENDENT_PROBES` | `1` (default) | The independent probe author: a third session that writes controls from the public task for the requirements the revision changed, their replay against the blind verifier, and a probe-repair session when a control is graded against its expectation. `0` turns it off. On by default; the blind verifier's own replay controls run either way. |
| `EVOLVE_REPAIR_ROUNDS` | `3` (default) | When the reference solution and the verifier disagree, or the caller's revalidation fails, the author's session repairs first and the verifier's session second; that pair is one iteration, and this is how many are tried before the rewrite is discarded. |
| `EVOLVE_REWRITE_BUDGET_SEC` | unset (default) | The end-to-end deadline for one rewrite, measured from the rewrite directory's timestamp. By default it is one training epoch: rows in the mix over groups per step, times the median step interval (`rewrite budget ...` in `loop.log` shows the number). Set this to a number of seconds to use a fixed budget instead. Every author, verifier, probe, and repair stage shares this same deadline. |
| `EVOLVE_FINAL_VALIDATION_RESERVE_SEC` | `2400` (default) | Seconds held back from authoring, verifier work, and repairs for the final Daytona oracle and null probes. Those probes may use the reserve but are themselves capped by the end-to-end rewrite deadline. |
| `EVOLVE_STATUS_REFRESH_SEC` | `60` (default) | Maximum age, in seconds, of `evolution/status.json` while a long round is active. Refresh failure is logged and does not interrupt rewrite work. |
| `EVOLVE_WORK_ROOT` | unset (in-place execution) | An absolute node-local directory for active rewrites. When set, the loop copies the input revision, rollout records, and pinned CLI tools there; Codex, hooks, sandbox commands, probes, and session logging stay local. The durable rewrite directory holds a `running` claim from the start; a completed rewrite is copied through a hidden incoming directory under `TRL_BASE` and `rewrite.json` is replaced last, before its signal can be closed. Use this when `TRL_BASE` is on FUSE or other remote storage. Do not point it inside `TRL_BASE`; allow enough space for `--workers` simultaneous task copies. |
| `EVOLVE_HARDER_SLOT_FRAC` | unset (default) | A fraction in [0, 1], e.g. `0.6`. When free rewrite slots are filled, harder signals go first (newest first) until harder rewrites in flight reach ceil(fraction x `--workers`); the remaining free slots take the rest newest first, of either direction, so no slot is left idle while any signal waits. Unset: newest first regardless of direction. |
| `EVOLVE_TRAINING_STALL_MIN` | `60` (default) | Minutes without a completed trainer step after which pending signals are closed in the ledger as `dropped` (reason `training_stalled`) instead of rewritten; acceptance resumes once a new step completes. The clock is the newest of any run's last `trainer/evolution_flow.jsonl` line `stamp` (the file's mtime and growth for a run logged before lines carried one) and `launch.json` mtime: a trainer launch counts as activity, so a restart has N minutes to reach its first step before its signals are dropped. The default is 60 because a restart takes about 45 minutes to its first step; a real stall lasts hours, and replaying run 116 the drops barely changed with the limit. `0` turns the check off. Independently, a (task, group) reported more than once, as a restarted trainer's replayed groups are, gets one rewrite; the rest are `dropped` with reason `duplicate_group`. |
| `--workers` | `16` (default `8`) | Concurrent rewrites in a round. The loop is signal-starved most of the time; workers only drain a burst faster. |
| `--interval` | `120` | Seconds between rounds. |

### Student-policy admission

The gate defaults off (`SWE_POLICY_CANARY_K=0`). In that mode, reference-solution,
untouched-workspace and the applicable semantic checks still gate publication.
Difficulty is measured when normal training samples the published revision:
all-failed groups request simplification, and groups at the hardening threshold
request hardening. Mixed-outcome groups can supply RL learning signal. This uses
the normal rollout budget, not additional original/candidate trials. A task-valid
rewrite may still be too hard or too easy until those training results arrive.
Existing policy-probe records do not gate publication when the gate is disabled.

The optional policy gate measures the candidate with the same student model,
Terminus scaffold, sampling and verifier used in training. It requires an
absolute `TRL_BASE` readable by both the training controller and the evolution
loop. Requests contain complete task rows under
`evolution/policy_canaries/requests/`; responses are content-bound to the request
and candidate. The loop checks that the published row is the row measured.
It rechecks admission expiry at publication, including after a delayed durable
copy or storage recovery.

These are online paired trials, not a frozen-checkpoint evaluation. An original
task must still satisfy its triggering condition: all-failed for simplification,
or the configured hardening success threshold. A difficulty-adjusted candidate
is admitted only when some, but not all, trials succeed. A spec repair must pass
the existing semantic, reference-solution and untouched-workspace checks and
complete fresh student measurements; its solve rate does not define acceptance.
Fresh training signals on the repaired revision decide whether it later needs
a difficulty adjustment.

Incomplete grading, infrastructure failures, missing policy versions or excessive
policy drift prevent publication. `--dry` performs authoring and task validation
only: it neither queues a policy probe nor publishes a mix version. With the gate
disabled, recipes retain task-validation-only publication and normal training
feedback, without an admission queue or policy-expiry requirement.

The controller writes readable paired trajectories under
`<dump_folder>/policy_canary_traces/<request-id>/`. These trajectories do not
enter training batches, create evolution signals or contribute to fixed
validation rewards. Pending policy admission occupies an evolution-worker slot.
The controller cancels its probes when optimization ends, before final evaluation.

Track `evolution/evolve/*`, `evolution/simplify/*` and
`evolution/invalid_signal/*` separately; `evolution/rewrites_by_stage/*`
says where each verdict was reached. Repair is part of a harder or easier
rewrite: a session that finds the task defective (a requirement the verifier
checks but the instruction never states, a shortcut the verifier accepts, a
broken setup) fixes it in the same rewrite and declares each fix in
`run/repair.json`. Every declared fix is one line in `evolution/repairs.jsonl`
(task, direction, kind, defect, evidence, change, outcome) and one line in
`loop.log`; read that file to review what the loop changed beyond difficulty.
Each fix declares its kind (`reward_hack`, `hidden_requirement`,
`broken_setup` or `other`), counted per run as `evolution/repairs/kind_<kind>`
in wandb, with every fix and the rewriter's own defect, evidence and change in
the `evolution/repairs/report` table; a `reward_hack` is logged at WARNING
with the attempt it cites.
`evolution/policy_canary/active` and `waiting` show controller admission load.

A free worker takes the next pending signal at once, newest first, one per
task. A task with a rewrite in progress waits for it to end; its next signal
then starts if it measured the task's current revision, whatever the previous
verdict was, and is superseded if it measured the revision just replaced. A
waiting signal stays valid until the task is drawn again: when a later whole
group of the task at the same revision finishes without a signal (the trainer
found it mixed), the signal is closed as `resolved`; when that group signals
too, the newer signal supersedes it. Without rollout records
(`SWE_ROLLOUT_RECORDS=0`) only the revision and newer signals close it.

`evolve_ondella.py --once --dry --limit 1` with the same environment runs one
round that handles and publishes nothing,
and is the check that the paths, the key and the model all resolve before the
unit is started.

For a durable root on a FUSE-backed remote filesystem, set a genuinely
node-local path before starting the loop, for example
`EVOLVE_WORK_ROOT=/tmp/$USER/tmax-evolution`.
Confirm its mount with `findmnt -T "$EVOLVE_WORK_ROOT"`; using another path on
the same remote filesystem does not isolate the agent. If the final copy back
to `TRL_BASE` fails, the signal remains pending; the local workspace is
published into its durable record before the next round, or when the loop next
starts, and `loop.log` has one `recovered local rewrite` line for each.

## 4. Readouts while it runs

- `<root>/evolution/loop.log`: one line per verdict, `-> accepted`, `-> kept`
  or `-> failed` with the reason, and a `round:` summary per round.
- `<root>/evolution/status.json`: the ledger, rewrite, and mix counts, refreshed
  every 60 seconds during a long round and rebuilt when the round ends.
- `<root>/data/mix/history/`: one file per published version, with its
  manifest.
- `runs/<run>/trainer/mix_versions.jsonl`: whether the trainer has picked the
  version up.
- W&B: the training run logs the evolution flow (`evolution/flow/*`, with the
  issued/consumed/accepted overlay per signal direction in
  `evolution/flow/chart_harder` and `evolution/flow/chart_easier`, and both
  directions' eight lines in `evolution/flow/chart_both`), outcome counts
  (`evolution/signals/*`, `evolution/rewrites/*`) and the loop's queue
  (`evolution/queue/*`). See [the training runbook](runbook/RUNBOOK.md#evolution-charts-in-the-training-wb-run)
  for what each one counts and for the supplementary observer link.
