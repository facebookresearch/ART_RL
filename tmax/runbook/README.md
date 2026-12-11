# Run TerminalWorld + TMax RL

Use this entry point for Qwen3.5-9B training, Terminal-Bench 2.1 (TB 2.1) evaluation, and the Codex
evolution loop on a provisioned Linux B300 host with systemd user services.
The example reserves six GPUs: two for training, three for rollouts, and one
for evaluation. It starts two evolution workers.

To reproduce the 9B ART-RL paper run end to end with your own keys,
see [REPRO_9B.md](REPRO_9B.md) (`repro_9b.sh --dry-run`). The
35B-A3B and 122B-A10B MoE recipes are documented in [REPRO_MOE.md](REPRO_MOE.md).

## Already have a prepared experiment

Create one configuration file from [run.env.example](run.env.example), outside
the checkout. Set the experiment, model, venv, TB JSONL, and synthesis credential
paths once. Copy [`profiles/example.env`](profiles/example.env) to
`profiles/<name>.env` and select it with `TRL_PROFILE=<name>`; its `TRL_TT`
must name your checkout. Each user needs a separate profile and experiment root.

Set `TRL_CKPT_ROOT` in the run config or the profile to a directory on the
trainer host's local disk. Each run checkpoints to `$TRL_CKPT_ROOT/<run name>`,
and `runs/<run>/checkpoints` links there; `SWE_CKPT_FOLDER` names one folder
instead. `start.sh` and `launch_9b.sh` refuse to start when neither is set (a
resume with `RL_RESUME_FROM` reuses the previous run's folder).

From the repository root:

```bash
bash tmax/runbook/start.sh /absolute/path/run.env --dry-run
bash tmax/runbook/start.sh /absolute/path/run.env
```

The first command records a launch manifest and creates a dry-run directory;
it starts no trainer, evaluation, or evolution process. The second starts the
trainer and evolution as systemd user services, so closing the terminal does
not stop them. It refuses to replace services already running for that root.

TB evaluation is explicitly **89 tasks, 5 attempts per task, every 20 steps**.
The bare `launch_9b.sh` recipe disables evaluation by default; use this entry
point and configuration for the combined experiment.

Daytona credentials are read from `~/.config/daytona/env`. The synthesis
credential file is named by `SYNTH_ENV_FILE`; the root's `bin/` must provide
authenticated `codex` and `jq`. Keep credentials outside the repository.

## Score a checkpoint on TB 2.1

[`eval.sh`](eval.sh) runs the eval-only recipe `rl_grpo_qwen3_5_9b_tmax_tb2_eval`
(zero training steps, one validation pass) with the sampling and scaffold settings
the inline evaluation uses: 89 tasks x 5 attempts, temperature 1.0, 120 turns.
It needs no profile, run config or experiment root. Build the TB 2.1 JSONL once,
then point the launcher at it, a model directory and a new output directory:

```bash
python -m tmax.prepare_tb2_1_data --out /abs/tb2_1_eval.jsonl
export TRL_MODEL=/abs/Qwen3.5-9B TRL_VENV=/abs/training-venv DAYTONA_API_KEY=...
SWE_TB2_DATA=/abs/tb2_1_eval.jsonl SWE_TB2_CKPT=/abs/run/checkpoints/step-100 \
  bash tmax/runbook/eval.sh --out /abs/new-eval-dir --dry-run
```

`SWE_TB2_CKPT` is a native DCP step directory; leave it unset to score the HF
weights in `TRL_MODEL` (the base model, or an HF export passed with `--model`).
`--daytona-env FILE` reads the key from a file instead. Set `RL_GPUS`,
`SWE_DP_SHARD` and `SWE_GEN_DP` for your GPUs (default: 5 GPUs, 2 + 3). Drop
`--dry-run` to start; scores and traces land under the output directory
(`stdout.log`, `trainer/validation_traces/`). `eval.sh --help` lists every input.

## When to prepare data

**Merging code does not require rerunning every preparer.**

| Situation | Action |
| --- | --- |
| Code changed; prepared data is unchanged | Pull your checkout, then start a new run from the existing root. |
| HF data or the row format changed | Prepare a new data version before the next run. |
| Starting a separate experiment | Create a new root from a seed mix. |
| Resuming training | Set `RL_RESUME_FROM` to the previous run directory in the config. Keep its experiment root. |

The preparers are alternatives for different inputs, not a chain:

| Input | Tool | Output |
| --- | --- | --- |
| TerminalWorld / RTS task packages | `prepare_rts_data.py` | Rows for that corpus; quality filtering and sizing are separate. |
| Published TMax reaudit | `prepare_tmax_reaudit_data.py` | One resolved HF snapshot, checked TMax rows, integrity hooks and protected lists. |
| Original AI2 TMax corpus | `prepare_tmax_data.py` | Original-corpus rows; this is not the reaudit input. |
| Consolidated seed mix | `repro_9b.sh` (or `--seed-release DIR`) | Prepares or reuses the seed mix (`mix.jsonl`) and source packages before initializing the experiment root. |
| Terminal-Bench 2.1 | `prepare_tb2_1_data.py` | Separate evaluation JSONL. Never concatenate it into training data. |

The recommended entry point is [`repro_9b.sh`](repro_9b.sh), which prepares (or reuses via `--seed-release DIR`) the seed mix, initializes the experiment root, and launches [`start.sh`](start.sh):

```text
tmax/runbook/repro_9b.sh [--seed-release DIR] → tmax/new_root.py → start.sh
```

## First experiment from seed data

This step assumes the model, locked training environment, and credentials are
already provisioned. For a new machine, use the environment instructions in
[RUNBOOK.md](RUNBOOK.md) once, then run [`repro_9b.sh`](repro_9b.sh) directly
(see [REPRO_9B.md](REPRO_9B.md)):

```bash
bash tmax/runbook/repro_9b.sh --root /abs/exp/qwen35-9b --venv /abs/venv \
  --model /abs/Qwen3.5-9B --ckpt-root /abs/local-ckpt --dry-run
```

`repro_9b.sh` prepares the seed mix and Terminal-Bench 2.1 eval JSONL, creates
the experiment root, and invokes [`start.sh`](start.sh). Pass `--seed-release DIR`
to reuse an already prepared seed directory (or `--seed-config FILE` to point at
a custom seed configuration).

To initialize an experiment root manually from an existing prepared seed
directory (`/absolute/path/seed-release`):

```bash
set -a
. /absolute/path/run.env
set +a
export TRL_TT="$PWD" PYTHONPATH="$PWD:$PWD/backbone/torchtitan/core"
PY="$TRL_VENV/bin/python"

"$PY" "$TRL_TT/tmax/new_root.py" --base "$TRL_BASE" \
  --data-release /absolute/path/seed-release \
  --profile "$TRL_PROFILE" --bin /absolute/path/bin \
  --purpose "ART-RL with TB-2.1 evaluation and evolution"
bash "$TRL_TT/tmax/runbook/start.sh" /absolute/path/run.env --dry-run
```

The preparer defaults to HF `main`, resolves it once, and downloads all three
files at that commit. Pass `--revision <commit-or-tag>` to reproduce a release.
No source-code SHA or row/column-count update is needed for compatible data
publishes. The output manifest records the commit and file hashes; package
content hashes, task membership, required columns and hook pairing still have
to agree. Local `--parquet/--tar [--peaks]` inputs are also supported, with their
hashes recorded and no claimed Hub identity.

TMax RAM and disk allocations come from that snapshot's current total peaks.
No environment baseline is subtracted, and older agent/oracle sizing cannot
override them. The preparer, mix builder, `derive_sizing --peer`, and final apply
step share `resource_sizing.py`: 1.3 times the measured peak, rounded up to GiB,
with a 1 GiB floor and 8/10 GiB caps. Censored RAM remains null in the measurement
table and receives an explicit **6 GiB allocation policy**; disk is sized
independently. Missing uncensored measurements use the explicit 2 GiB fallback.
The new full table drops historical resource/baseline columns and carries separate
`peak_ram_is_measurement` / `peak_disk_is_measurement` flags. Previous HF revisions
remain available for existing experiments.

An existing `--source-dir/<commit>` is never overwritten. To reuse one, skip
the download/preparation command and set `TMAX_SOURCES` to that version's
`data/sources` directory. Keep it for the lifetime of experiments that reference
it: `new_root` resolves these source links once, and breeding copies its r0
packages from them. A new HF publish does not refresh existing roots, mixes,
holdouts or audited sizing files. Schema changes that remove/change required
fields still need a consumer update.

Inspect the preparation counts and manifest before starting: unresolved task
IDs or missing measurement files must be resolved, not accepted as a smaller
dataset. Sizing above applies to a fresh seed before any run, including its
held-out tail; it does not resize an existing experiment's validation data.

## See results and stop

Under the configured experiment root:

| What | Where |
| --- | --- |
| Training and inline evaluation log | `runs/latest/stdout.log` |
| Exact code, configuration, and input | `runs/latest/launch.json`, `runs/latest/inputs/` |
| Rollout traces | `runs/latest/rollouts/` |
| Evolution log and decisions | `evolution/loop.log`, `evolution/ledger.jsonl` |
| Data versions | `data/mix/history/` |

With the run config loaded, inspect or stop the two services:

```bash
systemctl --user status "train-$(basename "$TRL_BASE")" "evolve-$(basename "$TRL_BASE")"
systemctl --user stop "train-$(basename "$TRL_BASE")" "evolve-$(basename "$TRL_BASE")"
```

Evaluation is part of the trainer process. Stopping the trainer stops its
evaluation too. The longer [RUNBOOK.md](RUNBOOK.md) covers tuning and debugging.

## Watch accuracy while tasks evolve

The runbook starts one W&B companion named `accuracy-<training-run-id>` in the
training run's project. It updates every five minutes without restarting training.
Select the trainer and companion in the project workspace to see training,
evaluation and task evolution together.

The observer publishes three W&B Custom Charts, backed by complete snapshots.
They are separate from the standard history line plots used for training metrics.
Use full-width panels to keep titles and event rows readable. Event details
appear on hover instead of overlapping text labels.

- **Unchanged task accuracy** compares epochs using the intersection of tasks
  with scored results in every observed epoch, the same original content hash,
  and no fold by snapshot time. Every point uses the same cohort. Later folds or
  new epochs can change the intersection, so each snapshot recomputes the whole
  curve. Hover for task count, valid attempts and the range of generator versions
  at group claim. The latest epoch can still be incomplete. This observes unchanged
  training tasks; fixed TB pass@5 remains the independent evaluation.
- **Rewrite accuracy** plots the last scored old-version observation completed
  before publication against the first scored new-version observation. Points
  below the diagonal have lower observed accuracy after rewriting. Hover for task,
  revisions, attempt counts and the two model versions. Model updates between
  observations confound the effect of rewriting. A missing new observation
  produces no point, not zero accuracy. The observer joins observations within
  one training run only. If training resumes in a new run, an old observation
  before the restart and a new observation after it will not appear as a pair.
- **Task timeline** selects a task through **Edit panel → Chart fields → task**:
  enter the ID in the first text field, leave the data-column dropdown unchanged,
  then click **Apply**. W&B hides Vega's inline input. The chart shows rewrite
  start/end, fold publication, task admission and actual training updates, with
  global epoch boundaries. Hover for revision, epoch, Step and trace-access
  evidence. Admission with the new content revision proves that the new version
  was taken; publication alone does not. With no accuracy pair yet, the panel
  defaults to a task that has a fold so the task events remain visible.

Trace evidence distinguishes returned rollout-body content, a read command without
confirmed body output, no matching evidence, and missing session records. It covers
recorded Codex agent sessions. Reading traces does not establish that they caused
a particular edit; the source tool calls and outputs remain in the observer's
local `trace-evidence/` cache for inspection.

The observer is enabled by `RL_OBSERVE_REWARDS=1` in the shared defaults. Set it
to 0 in the run config to disable it. Logs, input caches, snapshots, and the W&B
URL (`wandb.json`) stay under `runs/<run>/observer/`. It stops after W&B reports
that the training run ended.

For an existing run, attach the observer from your checkout with an output
directory you own:

```bash
"$TRL_VENV/bin/python" evolve/observe_rewards.py \
  --root /absolute/path/to/experiment --run exact-run-directory-name \
  --out /absolute/path/to/observer-output --upload --watch
```

Keep that output directory when restarting to reuse the cached inputs. Omit
`--upload --watch` for one local snapshot. Stop only the observer with
`systemctl --user stop observe-<run-directory-name>`.

Before uploading, smoke-test one real task with a separate output directory and
`--task <task-id>` (without `--upload --watch`). This writes its timeline and
comparison to the snapshot JSON and cannot replace the full W&B view.
