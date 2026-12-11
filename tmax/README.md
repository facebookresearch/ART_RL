# tmax terminal-agent RL (Qwen3.5-9B GDN)

## Which doc

| You want to | Read |
| --- | --- |
| Know what the project is trying to show | [`GOAL.md`](GOAL.md) |
| Run the recipe yourself: your own GPUs and Daytona key, nothing else provisioned | [`README_TERMINALWORLD.md`](README_TERMINALWORLD.md) |
| Turn a published seed corpus into a training JSONL | [`README_SEED_DATA.md`](README_SEED_DATA.md) |
| Start a run with the evolution loop, on a host that already has a profile in `runbook/profiles/` | [`runbook/README.md`](runbook/README.md) |
| Understand the loop that re-tunes the task pool while a run trains, and where its code is | [`EVOLVE_LOOP.md`](EVOLVE_LOOP.md) |
| Look up an env var, a recipe, or how a rollout is graded | this file |
| Build the environment from zero, or debug a run | [`runbook/RUNBOOK.md`](runbook/RUNBOOK.md) |

The split that decides the first three: `runbook/` drives systemd user services on
a provisioned host and needs a profile registered for you, while
`README_TERMINALWORLD.md` runs the open-source entry point and needs no service
beyond a key for Daytona, the provider that boots a container per task. If nobody
has set a profile up for you, that is your entry point, and
`README_SEED_DATA.md` is the step before it. This file is a reference, not a way
in.

Post-train a Qwen model as a **terminal agent** on the AI2 tmax corpus: each task
boots its own container, the policy drives a single-`bash`-tool agent loop until it
submits, and the task's own verifier script produces a binary reward that feeds
GRPO/DPPO.

This is a faithful port of AI2's open-instruct tmax RL recipe
(`scripts/tmax/RL/qwen35_9b.sh` + `SWERLVanilluxSandboxEnv`) onto TorchTitan's RL
loop. It shares the sandbox / adapter / grading machinery with
[`examples/swe_r2e`](../backbone/torchtitan/rl/examples/swe_r2e/README.md) -- read that README first for the
harness architecture; this one covers what tmax changes and how to run it.
That shared code (`harness/sandbox/`, `harness/agents/`, `rollout/`) is used by
swe_r2e as well, so check those callsites before changing it.

The from-zero reproduction guide for the 9B TerminalWorld run, environment lock
included, is in [`runbook/RUNBOOK.md`](runbook/RUNBOOK.md). Where everything a
run and the evolve loop write lives under the experiment root, and the file
formats, is [`LAYOUT.md`](LAYOUT.md).

## How a rollout works

```
Controller (one asyncio loop)
  TMaxRollouter.run_group_rollouts(generate_fn, sample, group_size=32)
    AnthropicAdapter  <- one HTTP server (127.0.0.1:SHIM_PORT) backed by generate_fn
    per sibling (32), spread over SWE_NUM_ROLLOUT_WORKERS CPU processes:
      boot sandbox from the task's public docker image (tests baked in), as root
      TMAX_AGENT picks the host-side agent brain:
        terminus (default) -> harness/agents/terminus.py, harbor's Terminus-2
           drives a live tmux pane; see README_TERMINALWORLD.md
        miniswe            -> harness/agents/miniswe.py, mini-swe-agent v1.17.5's
           text loop: THOUGHT + one ```bash block per turn, each run as its own
           non-interactive bash process (no tmux, no shell state between turns);
           submits by `echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT`
      grade_tmax(...)  upload fixtures -> `bash /tests/test.sh` -> /logs/verifier/reward.txt
  RewardTMax -> advantage (group-centered) -> one packed TITO episode -> DPPO backward
```

One tmax-specific point:

- **Grade in place, on submit only.** The verifier inspects the container's live
  filesystem, so it runs inside the agent's own sandbox. A rollout that never
  submits scores 0 (same as the reference env).

## Layout

- `prepare_tmax_data.py` -- build the training JSONL from `allenai/tmax-15k-open-instruct`
- `prepare_tb2_1_data.py` -- build the Terminal-Bench **2.1** eval JSONL (89 tasks) in the
  same schema: upstream's verified re-cut of the TB-2.0 tasks, with binary grading
  fixtures and per-task sandbox sizing -- see its docstring
- `runbook/eval.sh` -- score a checkpoint on that JSONL (the eval-only recipe below)
- `prepare_rts_data.py` -- build a JSONL from the Recursive-Task-Synthesis corpus
  (ships a Dockerfile per task instead of an image; records `oracle_commands`)
- `backbone/torchtitan/tmax/data.py` / `env.py` -- `TMaxDataset` (train/holdout split) and the
  token env (trainer-side, so they live with the backbone)
- `backbone/torchtitan/tmax/rollouter.py` -- sandbox boot, sibling scheduling, grading, reward
  stamping (trainer-side)
- `layout.py`, `rollout_record.py` -- the paths under an experiment root and the
  rollout record format; `LAYOUT.md` is the contract they implement, and nothing
  else under `tmax/` spells a path
- `grading.py` -- `bash /tests/test.sh` -> `reward.txt`; the `RewardTMax` wrapper around it is
  `backbone/torchtitan/tmax/rubric.py`
- `backbone/torchtitan/tmax/config_registry.py` -- the recipes (below)
- `hf_upload.py` -- convert one DCP checkpoint to HF format and upload it

## Recipes

| Config | What it is |
| --- | --- |
| `rl_grpo_qwen3_5_9b_tmax` | The main recipe: Qwen3.5-9B (GDN hybrid), trainer FSDP-8, vLLM-native GDN generator |
| `rl_grpo_qwen3_4b_tmax` | Numerics control: dense Qwen3-4B in batch-invariant mode, so trainer/generator logprobs are bitwise-identical |
| `rl_grpo_qwen3_5_9b_tmax_tb2_eval` | Eval only: score a checkpoint on all 89 Terminal-Bench 2.1 tasks (`runbook/eval.sh`) |

The 9B recipe as shipped: `group_size=32`, `num_groups_per_train_step=8`,
`max_offpolicy_steps=4`, 65536 context, 16384 per-turn tokens, `drop_zero_std=True`
(terminal tasks are sparse binary, so all-fail groups would zero the gradient),
DPPO loss (unclipped `-A*ratio` + TV trust-region mask, delta 0.1) in 32 chunks,
fp32 master params with bf16 FSDP compute, fused AdamW lr 1e-6 / betas (0.9, 0.999)
/ eps 1e-8 / no weight decay, temperature 1.0, constant LR.

## Prerequisites

1. The RL env from [`backbone/torchtitan/rl/README.md`](../backbone/torchtitan/rl/README.md) (Monarch, TorchStore,
   renderers, vLLM, FA3).
2. GDN kernels for the Qwen3.5 hybrid: `pip install av torchvision flash-linear-attention`.
   The trainer's GDN backward needs a working `fla` build for your CUDA; if the
   tilelang-backed kernels fail to load, generation still works but the backward
   will not.
3. A sandbox provider key exported as `DAYTONA_API_KEY` (`dtn_...`), and
   `pip install daytona`.
4. `HF_TOKEN` for the dataset pulls, and the model's HF weights on disk
   (`--hf_assets_path`).

## Data

For the consolidated 1,247-task seed release (`evolve/data_cf1247.json`) and
prepared release workflow, see [`evolve/DATA_RELEASES.md`](../evolve/DATA_RELEASES.md).
For preparing custom Harbor-format seed corpora from Hugging Face datasets,
see [`README_SEED_DATA.md`](README_SEED_DATA.md).

```bash
# Training corpus (15K tasks).
python -m tmax.prepare_tmax_data \
    --out /path/to/tmax_train.jsonl

# Terminal-Bench 2.1 eval set (89 tasks, same schema)
python -m tmax.prepare_tb2_1_data \
    --out /path/to/tb2_1_eval.jsonl

# ...or from a local clone of github.com/harbor-framework/terminal-bench-2-1
python -m tmax.prepare_tb2_1_data \
    --tasks-root /path/to/terminal-bench-2-1 --out /path/to/tb2_1_eval.jsonl
```

> **TB-2.1** is upstream's verified re-cut of TB-2.0: same 89 task ids,
> but 10 rebuilt images, 4 timeout corrections and 27 tasks with fixed instructions /
> tests / solutions / environments. The builder ships the 7 binary grading fixtures that
> the old TB-2.0 builder silently dropped (those tasks could not score above 0 on its
> file) and emits per-task `daytona_cpu/mem_gb/disk_gb`. Each row also carries its
> declared `verifier_timeout_sec` (360s to 12000s across the 89) and the rollouter
> grades on it, floored at `TMAX_EVAL_TIMEOUT_SEC`, so nothing needs setting for a
> full-suite eval. Four tasks whose own reference solution now fails on rotted
> external resources (qemu-startup, qemu-alpine-ssh, build-cython-ext,
> mcmc-sampling-stan) get an environment-only patch that follows the upstream fix PR.
> mcmc-sampling-stan's patch, and the qemu tasks' agent-side apt fix, are a
> Dockerfile layer on the task image, so those rows carry `dockerfile`.
> `_RESOURCE_OVERRIDES` resizes 12 tasks whose trials filled the declared 10 GB disk (which
> Daytona enforces and Harbor's Modal/Docker backends do not) to 20 GB, and gives
> extract-moves-from-video 2 CPU / 4 GB instead of 1 CPU / 2 GB; compile-compcert and
> mteb-leaderboard get 4 GB more memory. All three were OOM-killed at their declared size.
> `--no-env-patches` emits the published tree as is.
> build-pov-ray stays unpatched: povray.org blocked its download for a period, the
> download is part of the task, and it is reachable from Daytona again as of
> 2026-10-16. The JSONL feeds `SWE_TB2_DATA` (standalone eval) or
> `SWE_TB2_VAL_DATA` (inline validation); numbers from older TB-2.0 runs are not
> directly comparable to TB-2.1 ones.

Each row is `{prompt, label, metadata{instance_id, image, workdir, tmax{test_sh,
fixtures, reward_path}}}` -- see the module docstrings for the full contract.

### Harbor seed corpora (Dockerfile-based)

Harbor-format seed corpora (such as Recursive-Task-Synthesis, arXiv:2608.05466,
or other task-tree datasets) share the same layout and verifier contract as
Terminal-Bench, so `prepare_rts_data.py` and `grading.py` apply directly. See
[`README_SEED_DATA.md`](README_SEED_DATA.md) for the full layout, filtering
columns, and end-to-end download and preparation instructions. Two things
differ from pre-built image corpora and drive the pipeline:

1. **Tasks ship Dockerfiles rather than pre-built images.** Each row carries its
   `dockerfile` text (plus `build_context` when the Dockerfile copies local files
   in) and Daytona builds it server-side. Daytona caches the result, so only the
   first sandbox per distinct Dockerfile pays for it: measured ~20-40s cold,
   ~1-2s warm.
2. **Use `oracle_commands` for difficulty filtering** rather than a static
   `difficulty` metadata field. The adapter records `oracle_commands` (the
   command count of the task's own `solution/solve.sh`) per row.

```bash
# Extract one or more Harbor task-tree shards from your seed dataset, then run:
python -m tmax.prepare_rts_data \
    --tasks-root /path/to/extracted/tasks \
    --inject-agent-runtime \
    --metadata-parquet /path/to/tasks.parquet \
    --out /path/to/seed_train.jsonl
```

Rejected tasks, all measured rather than guessed: `needs_privileged` (692 -- an
init system as PID 1, the docker socket, or `--privileged`), `copy_source_missing`
(549 -- the corpus references a file it does not ship), `build_context_too_large`
(112 -- over 1 MiB of COPY sources), `verifier_writes_no_reward` (1). Two more
apply to what sits under `tests/` beside the verifier, since those files ride in
the row as text: `tests_fixtures_too_large` (over 1 MiB together) and
`tests_fixture_binary` (a file that is not UTF-8; it used to be dropped silently).

**Pick the pool to match the turn budget.** A rollout capped at `SWE_MAX_TURNS`
turns cannot solve a task whose oracle needs more commands than that, and such
tasks are dead weight: they fail every sibling, so `drop_zero_std` discards the
group and the rollouts are spent for nothing. On the full corpus 47% of tasks need
more than 128 commands, which showed up as `group_all_failed_frac` pinned at 0.81.

```bash
# Only tasks whose oracle fits a 128-turn budget with 2x exploration headroom.
python -m tmax.prepare_rts_data \
    --tasks-root s0/tasks ... --max-oracle-commands 96 \
    --out /path/to/rts_oc96.jsonl
```

| `--max-oracle-commands` | tasks | share of corpus |
| --- | --- | --- |
| (none) | 36,130 | 96% |
| 128 | 19,107 | 53% |
| 96 | 14,593 | 40% |
| 64 | 9,453 | 26% |

**Optional: pre-warm the build cache.** Without it the first sandbox per distinct
Dockerfile pays a ~25s build, and with `group_size` siblings starting at once a
cold step is slow. Touching each task once beforehand (create + delete) populates
Daytona's cache; measured ~6900 tasks/hour at 32-way concurrency. Warm in the
order the dataset will consume (`random.Random(seed).shuffle` over the training
slice) so the warmed prefix is the one used first.

## Run

The trainer takes one 8-GPU host (FSDP-8). Each generator is a separate vLLM
engine of `tensor_parallel_degree` GPUs, so the 9B recipe (generator TP-1) wants
`--num-generators 8` on a second 8-GPU host -- data-parallel engines, since one
engine's decode cannot keep hundreds of concurrent agents fed. Launching across
hosts is your own job scheduler's problem; the process to start is:

```bash
export DAYTONA_API_KEY=dtn_...
export SWE_PROMPT_DATA=/path/to/tmax_train.jsonl
export SWE_MAX_CONTEXT_LEN=65536      # match the recipe context; default 32768 truncates
export SWE_ROLLOUT_CONCURRENCY=512    # concurrently-active sandboxes (see limits below)
export SWE_NUM_ROLLOUT_WORKERS=8      # CPU processes for agent orchestration, off the controller GIL
export SWE_TB2_VAL_DATA=/path/to/tb2_1_eval.jsonl   # see the note below; required

python -m backbone.torchtitan.rl.train \
    --module backbone.torchtitan.tmax \
    --config rl_grpo_qwen3_5_9b_tmax \
    --num-generators 8 \
    --hf_assets_path /path/to/Qwen3.5-9B
```

**Validation has to be given something to score, or the recipe refuses to build.**
`SWE_HOLDOUT_N` defaults to 0, so the training JSONL reserves no validation slice,
and `config_registry` raises `SWE_HOLDOUT_N=0 requires a separate SWE_TB2_VAL_DATA
dataset or disabled validation (SWE_VAL_SAMPLES=0)` before the trainer starts. Pick
one: `SWE_TB2_VAL_DATA` (a benchmark JSONL, above), `SWE_HOLDOUT_N=32` (reserve the
last 32 training rows), or `SWE_VAL_SAMPLES=0` (no validation at all).

On the reference cluster the process is started by `TRL_PROFILE=<name> ./launch_9b.sh` in
`runbook/`: it creates `$TRL_BASE/runs/tmax-9b--<stamp>/`, writes `launch.json`
there, hardlinks the mix it loads into `inputs/mix.jsonl`, points `runs/latest`
at it and exports the directory as `TRL_RUN_DIR`; the trainer writes only under
it (stdout, checkpoints link, rollout records, signals, advisories: `LAYOUT.md`).
`--dry-run` creates all of that and exits before the trainer starts, and
`RL_RESUME_FROM=<run>` makes a new run directory that resumes that run's
checkpoints. The runbook has the rest.

Inline Terminal-Bench 2.1 as the periodic validation (instead of a tmax holdout
slice), on its own generator so training does not stall:

```bash
export SWE_TB2_VAL_DATA=/path/to/tb2_1_eval.jsonl   # k=5, temperature 1.0, top_p 1.0
export SWE_NUM_EVAL_GENERATORS=1                 # also flips validation to run_async
export SWE_VAL_INTERVAL=25
```

Eval an existing checkpoint only, with the inline pass's sampling and scaffold
settings (`--dry-run` prints them and the command without starting anything):

```bash
TRL_MODEL=/path/to/Qwen3.5-9B TRL_VENV=/path/to/venv \
SWE_TB2_DATA=/path/to/tb2_1_eval.jsonl SWE_TB2_CKPT=/path/to/dcp_checkpoint \
bash tmax/runbook/eval.sh --out /path/to/new-eval-dir
```

## Knobs worth knowing

Everything below is read from the environment in `config_registry.py` /
`rollouter.py`, so it lands in the W&B run config.

| Variable | Default | Why you'd change it |
| --- | --- | --- |
| `SWE_PROMPT_DATA` | (required) | Training JSONL |
| `SWE_MAX_CONTEXT_LEN` | 32768 | Adapter context budget; set 65536 for the full recipe |
| `SWE_ROLLOUT_CONCURRENCY` | 16 | Active sandboxes. Above `(off+1) * groups * group_size = 1280` there is no schedulable work left |
| `SWE_NUM_ROLLOUT_WORKERS` | 8 | 0 keeps everything in-process (GIL-bound) |
| `TT_DAYTONA_CREATE_CONCURRENCY` | 16 | Per-worker sandbox-create parallelism; lower it if the provider rate-limits (429) |
| `SWE_TRAIN_STEPS` | 100 | Optimizer steps |
| `SWE_GROUP_SIZE` / `SWE_NUM_GROUPS_PER_TRAIN_STEP` / `SWE_OFFPOLICY_STEPS` | 32 / 8 / 4 | The async/GRPO shape |
| `SWE_LOSS` | `dppo` | `dapo` or `grpo` for an A/B; `sc` for score centering (below) |
| `SWE_SC_WEIGHT` / `SWE_SC_TIS_CAP` / `SWE_SC_TOPK` | `tis` / 2.0 / 32 | Score centering's importance weight (`tis`, `mis`, `none`), TIS cap and sampler top-k; only read under `SWE_LOSS=sc` |
| `SWE_DPPO_RATIO_CAP` | 0 (off) | Truncated-IS cap; 2 tames a residual GDN train/infer logprob tail |
| `TMAX_AGENT` | `terminus` | Agent scaffold. `terminus` is harbor's Terminus-2 (README_TERMINALWORLD.md); `miniswe` is mini-swe-agent's text loop (`harness/agents/miniswe.py`); `claude_code_terminal` and `openhands` run those CLIs inside the task sandbox, as Harbor does. The list and what each needs is `harnesses.py` |
| `TMAX_TERMINUS_MAX_TURNS` | 64 | Max agent turns per episode under `terminus` |
| `TMAX_EXEC_TIMEOUT_SEC` | 120 | Per-command timeout under `miniswe`; a foreground server can otherwise burn the budget |
| `SWE_VAL_SAMPLES` / `SWE_VAL_INTERVAL` | 32 / 20 | Held-out validation size and cadence; `SWE_VAL_SAMPLES=0` turns it off |
| `SWE_HOLDOUT_N` | 0 | Training rows reserved as the validation slice. At 0 the recipe needs `SWE_TB2_VAL_DATA` or `SWE_VAL_SAMPLES=0`; see Run |
| `SWE_CKPT_INTERVAL` / `SWE_CKPT_KEEP` | 20 / 3 | Save every N steps, keep the last K on the host's local disk. One save is 109 GB and blocks the loop for 61-86 s |
| `SWE_CKPT_ASYNC` | `async` | The loop blocks only for the GPU-to-CPU copy and a thread writes the 109 GB (a synchronous save blocked it for 61-86 s). `disabled` restores that; `async_with_pinned_mem` needs a staging wait this trainer does not call, so it can copy weights the optimizer has already changed |
| `TRL_CKPT_MIRROR` / `TRL_CKPT_EXPORT` | 1 / 1 | The two timers `launch_9b.sh` starts for the root: the newest full checkpoint copied to `runs/<run>/checkpoints-mirror/`, and every step exported as bf16 weights to `runs/<run>/weights/`. `0` turns one off |
| `TRL_RUN_DIR` | set by `launch_9b.sh` | The run directory. Rollout records, signals and advisories are written under it; the format of each is in `LAYOUT.md` |
| `SWE_ROLLOUT_RECORDS` | 1 | One JSONL per rollout under `$TRL_RUN_DIR/rollouts/<task>/`: the rollout (reward, finish reason, sandbox, per-command `exec` timings) on line 1, then one line per turn with the decoded keystrokes, terminal output and reasoning (what the model actually trained on). `0` turns it off |
| `SWE_EVOLUTION_SIGNALS` | 1 | One `$TRL_RUN_DIR/signals/<task>--g<group>.json` per all-pass / all-fail group, referencing the group's rollout records; what the evolve loop reads. `0` turns it off |
| `TMAX_PANE_DUMP` | 0 | `1` writes the tmux pane transcript beside each rollout record |
| `SWE_SKIP_PROMPTS` | unset | A file of task ids, one per line, dropped at dataset load. Build it from a run's signals: `jq -r .task $TRL_RUN_DIR/signals/*.json \| sort -u` |
| `TT_ROLLOUT_LOG_LEVEL` | INFO | `DEBUG` adds one line per agent turn (prompt len, max_tokens, finish reason) |

## Reading the metrics

- **`rollout_reward/avg_train_reward` is the learning curve.** With
  `drop_zero_std=True` the trained batch is filtered to mixed-outcome groups, so
  `rollout_reward/mean` (the one on stdout) is pinned near ~0.5 by construction and
  is *not* a learning signal. This has burned us before.
- `validation/reward/mean` is avg@k and `validation/pass_at_k` is pass@k over the
  validation set; with `SWE_TB2_VAL_DATA` these are directly comparable to
  published Terminal-Bench 2.1 numbers.
- `bit_wise/logprob_diff/{abs_mean,max}` is generator-vs-trainer logprob drift.
  It is exactly 0 on prefill but not on GDN decode (chunk-parallel training vs
  recurrent decoding); a large `max` is what `SWE_DPPO_RATIO_CAP` guards against.
- `evolution/flow/*`, `evolution/signals/*` and `evolution/rewrites/*` count
  this training run's signals and rewrite attempts; `evolution/queue/*` is the
  loop's backlog. `evolution/mix_version` is read
  from `$TRL_BASE/evolution/status.json`: it is the version the loop last
  published; `trainer/mix_versions.jsonl` in the run directory says which one
  the trainer loaded, at boot and at every hot reload.

## Gotchas

- **Sandbox provider limits are the real throughput ceiling**, not GPUs. Creation
  is rate-limited (order 10/s), and `SWE_NUM_ROLLOUT_WORKERS *
  TT_DAYTONA_CREATE_CONCURRENCY` concurrent creates plus retries will trip it.
  Also budget vCPU/memory/disk per sandbox against your account quota.
- **Per-sandbox resources come from the data row.** `TT_DAYTONA_CPU`,
  `TT_DAYTONA_MEM_GB` and `TT_DAYTONA_DISK_GB` apply only to rows that declare
  nothing themselves, so measure the mix before quoting a fleet number.
- **Staleness kills rollouts at high concurrency.** A rollout whose policy version
  falls more than `SWE_OFFPOLICY_STEPS` behind is dropped; long terminal episodes
  plus create-throttling makes this the usual cause of a run stalling out.
- **The generator needs the GDN-specific settings** the recipe already sets:
  `gdn_prefill_backend=triton`, fp32 mamba SSM cache, and cudagraph
  `FULL_DECODE_ONLY`. Full cudagraph capture over mixed prefill/decode batches
  corrupts GDN output (gibberish, reward 0).
- **Context is two knobs.** The generator's `max_model_len` and the trainer
  batcher's packing width both move to 65536 together; raise one only and episodes
  get truncated or dropped at packing time.
- **The turn cap binds long before the context does.** At the shipped 64 turns,
  21% of RTS rollouts died on the cap with reward *exactly* 0, while mean context
  use was 25% of the budget and `truncation_rate` was 0. Raising it to 128 cut
  cap-deaths to ~4% and lifted the submit rate from 77% to 91%. Size the cap from
  the measured tokens/turn (~450 here: 128 x 450 = 57K, under the 63488 session
  budget) -- not from the context limit, and not from the paper's turn counts,
  which come from a different scaffold (see below).
- **A single eval-generator RPC failure used to cost the whole eval curve.** An
  eval generator idle between validation passes answers its next call with a gloo
  "connection closed by peer"; the guard now retries and only disables validation
  after repeated failures. Keep `validation.interval` small enough that the eval
  mesh is not idle past the Monarch mesh idle timeouts.
