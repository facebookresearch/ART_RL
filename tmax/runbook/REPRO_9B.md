# Reproducing the Qwen3.5-9B ART-RL run

The 9B paper run trained `Qwen/Qwen3.5-9B` for 300+ steps with Terminus-2 on
1,247 seeds while the asynchronous evolve loop rewrote saturated tasks
with Claude Code (`opus_short` rewriter with two-level teacher memory, TMEM, and
blind verifier). The exact recipe is
[`recipes/qwen35_9b.env`](recipes/qwen35_9b.env), and [`repro_9b.sh`](repro_9b.sh)
prepares the data, experiment root, and run config before starting through
[`start.sh`](start.sh).

The default configuration requires both inputs from the same ArtRL snapshot.
The pinned revision currently lacks the task archive, so the default build
stops before training. The paper's full-mix digest applies to the original 1,247 rows.
For a 1,235-row mix, the runbook checks the [reference content digest](https://huggingface.co/datasets/ArtRL/calibforge-partial/blob/b06a3de529f868658db304945a7ef816e3b4d214/README.md)
of the paper rows selected by the public task IDs. The comparison excludes row order and the
two provenance fields `metadata.source` and `metadata.corpus`. It includes the
prompts, build contexts, grading inputs, and resource allocations. The
[package check](../../evolve/PREPROCESSING.md#which-task-files-does-the-build-use)
covers files outside the training rows as well.

## Prerequisites & API Keys

1. **Linux GPU host**: 8 GPUs (H100 80 GB per GPU in the paper's 16-node run), a
   systemd user session, the CUDA training virtualenv (`uv sync --project tmax/runbook`,
   see [RUNBOOK.md](RUNBOOK.md)), and `Qwen/Qwen3.5-9B` (`hf download Qwen/Qwen3.5-9B`).
2. **Daytona API key (`DAYTONA_API_KEY`)**: required for isolated task sandboxes.
   Export it in your shell **and** write `DAYTONA_API_KEY=...` to `~/.config/daytona/env`
   (the trainer runs as a systemd user unit and reads it from there).
3. **Claude API key (`ANTHROPIC_API_KEY`)**: required by the task-rewriting coding
   agent (`claude` CLI on `PATH`; override model with `EVOLVE_CLAUDE_MODEL`, and
   optionally set `ANTHROPIC_BASE_URL`).
4. **OpenAI-compatible endpoint** (for loop chat calls & fallback sessions):
   `SYNTH_API_BASE`, `SYNTH_MODEL`, and `SYNTH_ENV_FILE` containing `OPENAI_API_KEY=...`,
   with `codex` and `jq` on `PATH`.
5. **Disk & W&B**: ~102 GB per checkpoint on host-local `--ckpt-root` (keeps last 2
   and every 20th), plus `wandb login`.

## One command

```bash
# 1. Configure sandbox + rewriter API keys
mkdir -p ~/.config/daytona && printf 'DAYTONA_API_KEY=%s\n' "$DAYTONA_API_KEY" > ~/.config/daytona/env
export DAYTONA_API_KEY=...
export ANTHROPIC_API_KEY=...
export SYNTH_ENV_FILE=$HOME/secrets/openai.env \
       SYNTH_API_BASE=https://api.openai.com/v1 \
       SYNTH_MODEL=<your-model>

# 2. Dry-run first (checks all prerequisites without writing), then remove --dry-run
bash tmax/runbook/repro_9b.sh --root /abs/exp/qwen35-9b --venv /abs/venv \
    --model /abs/Qwen3.5-9B --ckpt-root /abs/local-ckpt --dry-run
```

`--dry-run` validates every input and prints each step without modifying disk.
Dropping `--dry-run` prepares the screened seed mix automatically,
builds the 89-task Terminal-Bench 2.1 eval JSONL (`python -m tmax.prepare_tb2_1_data`),
links `codex`, `jq`, and a restricted `claude` wrapper into `<root>-inputs/bin`,
initializes the experiment root (`tmax/new_root.py`), writes
`tmax/runbook/profiles/<--profile>.env` and `<root>-inputs/qwen35_9b.run.env`,
and launches [`start.sh`](start.sh). Pass `--prepare-only` to stop after
`start.sh --dry-run`, or `--seed-release` / `--tb21` to reuse prepared artifacts.

## Multi-node launch (Slurm / Monarch TCP)

`launch_9b.sh` targets a single host (`RL_GPUS` lists local GPUs). To run across
multiple nodes (from a 2-node smoke with 1 trainer + 1 generator host, up to the
paper's 16-node 9B layout with 1 controller + 3 trainer HSDP 3x8 + 8 generator
hosts x 8 single-GPU engines + 4 TB-2.1 eval hosts x 8 single-GPU engines), use
[`launch_slurm.sh`](launch_slurm.sh) inside a Slurm allocation (or start
[`monarch_worker.py`](monarch_worker.py) per worker node and export
`RL_TRAINER_HOST_ADDRS`, `RL_GENERATOR_HOST_ADDRS`, and optionally
`RL_EVAL_GENERATOR_HOST_ADDRS` before running `python -m backbone.torchtitan.rl.train`; on
that path also `mkdir` a run directory under `$TRL_BASE/runs/` and export it as
`TRL_RUN_DIR`, or the trainer writes no signals and evolution is off).

Evolution is part of the recipe on every layout: the trainer writes zero-variance
signals under the run directory and the evolve loop rewrites those tasks. Prepare
the root once on storage every node can read, start the loop on one host that
stays up, then launch training:

```bash
# 1. Prepare the seed mix, TB-2.1 eval set and experiment root (no training yet).
#    Writes <root>-inputs/qwen35_9b.run.env: the recipe plus this root's paths.
bash tmax/runbook/repro_9b.sh --root /abs/exp/qwen35-9b --venv /abs/venv \
    --model /abs/Qwen3.5-9B --ckpt-root /abs/local-ckpt --prepare-only

# 2. Load the run config (TRL_BASE, TRL_PROFILE, the recipe) on the launching host.
set -a; . tmax/runbook/rltrain.env; . /abs/exp/qwen35-9b-inputs/qwen35_9b.run.env; set +a
export DAYTONA_API_KEY=... ANTHROPIC_API_KEY=...

# 3. Start the evolve loop (systemd user unit; logs to $TRL_BASE/evolution/loop.log).
#    Active rewrites work under EVOLVE_WORK_ROOT, by default node-local
#    ~/.cache/art-rl/evolve_work/...; set it to a node-local disk if ~/.cache is not one.
bash evolve/restart_evolve.sh "$EVOLVE_WORKERS" 120

# 4. Train: 16-node 9B layout inside `salloc -N 16` / `sbatch -N 16`. The launcher
#    creates $TRL_BASE/runs/tmax-slurm--<stamp> and exports TRL_RUN_DIR, so the
#    trainer's signals reach the loop; it refuses to start without a root.
export SWE_PROMPT_DATA=$TRL_BASE/data/mix/live.jsonl \
       RL_CONTROLLER_NODE=1 \
       SWE_DP_SHARD=8 SWE_DP_REPLICATE=3 \
       SWE_NUM_GENERATORS=64 SWE_GEN_DP=1 \
       SWE_NUM_EVAL_GENERATORS=32 SWE_EVAL_GEN_DP=1 \
       SWE_ROLLOUT_CONCURRENCY=1904 SWE_EVAL_ROLLOUT_CONCURRENCY=445 \
       SWE_NUM_EVAL_ROLLOUT_WORKERS=16 \
       SWE_PACK_GENERATORS=1 SWE_PACKED_GPU_ORDINAL_FIX=1 SWE_TS_REPLICA_DEDUP=1
bash tmax/runbook/launch_slurm.sh --dry-run   # check the split, then drop --dry-run
```

Check that evolution is live once training runs: `$TRL_BASE/runs/latest/` gains
signal files within the first steps, and `evolution/loop.log` shows rewrites
starting. `ART_RL_FIXED_TASKS=1` is the only way to launch without a root, for a
deliberate fixed-task baseline.

On a single 8-GPU host (`repro_9b.sh` / `launch_9b.sh`), the recipe keeps the
same batch (`32 x 12`, off-policy 5) and scales rollout concurrency proportionally
to generator GPUs (`1904/64 -> 89` over 3; `445/32 -> 14` over 1). On B300 GPUs,
set `SWE_GEN_BACKEND=vllm_native` (see `rltrain.env`).

## Recipe compatibility notes

The recipe pins switches added after the original paper run so behavior stays
aligned (`SWE_RESUME_JOURNAL=0`, `TT_DAYTONA_EXEC_STATUS_RETRY=0`,
`NCCL_NVLS_ENABLE=0`, `EVOLVE_PRESET=none`). Three safety improvements apply by
default:
- Daytona infrastructure drops during the agent stage are masked from the loss
  rather than scored 0 (OOM kills still score 0);
- expanded self-destruct rules prevent agent commands from killing the sandbox;
- grading guards the Daytona working directory.
