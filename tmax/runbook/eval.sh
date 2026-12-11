#!/usr/bin/env bash
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# Score one checkpoint on Terminal-Bench 2.1 with the trainer's own eval recipe.
#
#   TRL_MODEL=/path/Qwen3.5-9B TRL_VENV=/path/venv SWE_TB2_DATA=/path/tb2_1_eval.jsonl \
#     ./eval.sh --out /path/new-eval-dir --ckpt /path/run/checkpoints/step-100   # native DCP
#   ... ./eval.sh --out /path/new-eval-dir                     # base weights in TRL_MODEL
#   ... ./eval.sh --out /path/new-eval-dir --model /path/hf-ckpt   # an HF checkpoint
#   ... ./eval.sh --out /path/new-eval-dir --dry-run           # print env + command, start nothing
#
# This runs `rl_grpo_qwen3_5_9b_tmax_tb2_eval` (config_registry.py): the 9B tmax
# recipe at num_training_steps=0, so the only work is one validation pass over the
# whole JSONL through the same Daytona rollout + grading path training uses. The
# sampling and scaffold knobs below are pinned to what the training recipe's inline
# validation runs with (rltrain.env, run.env.example), so a number from here sits on
# the training curve. Each one changes what a rollout does; record any override
# beside the number.
#
# Build the TB2.1 JSONL once (89 tasks; downloads the HF mirror of
# harbor-framework/terminal-bench-2-1, or pass --tasks-root <local clone>):
#
#   python -m tmax.prepare_tb2_1_data \
#       --out /path/tb2_1_eval.jsonl
#
# Inputs (arguments win over the environment):
#   --out DIR      EVAL_OUT      new directory for this eval (must not exist or be empty)
#   --data FILE    SWE_TB2_DATA  eval JSONL (prepare_tb2_1_data.py output)
#   --ckpt DIR     SWE_TB2_CKPT  native DCP step dir to score (has .metadata); unset scores
#                                the HF weights in TRL_MODEL
#   --model DIR    TRL_MODEL     HF model dir (tokenizer, config; the weights when no --ckpt)
#   --daytona-env FILE           KEY=value file that sets DAYTONA_API_KEY (else the env)
#                  TRL_VENV      virtualenv with the training stack (bin/python)
#                  TRL_TT        checkout to run from (default: the one holding this script)
#                  RL_GPUS, SWE_DP_SHARD, SWE_GEN_DP, SWE_NUM_GENERATORS   GPU split
#
# Nothing here names a host or a path: everything comes from the arguments or the
# environment, and a missing input stops the script before anything starts.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

die() { echo "[eval] $*" >&2; exit 2; }

DRY_RUN=0
DAYTONA_ENV_FILE=${DAYTONA_ENV_FILE:-}
while [ $# -gt 0 ]; do
    case "$1" in
        --dry-run) DRY_RUN=1; shift ;;
        --out) EVAL_OUT=${2:?--out needs a directory}; shift 2 ;;
        --data) SWE_TB2_DATA=${2:?--data needs a file}; shift 2 ;;
        --ckpt) SWE_TB2_CKPT=${2:?--ckpt needs a directory}; shift 2 ;;
        --model) TRL_MODEL=${2:?--model needs a directory}; shift 2 ;;
        --daytona-env) DAYTONA_ENV_FILE=${2:?--daytona-env needs a file}; shift 2 ;;
        -h|--help) sed -n '2,36p' "${BASH_SOURCE[0]}"; exit 0 ;;
        *) die "unknown argument $1 (see --help)" ;;
    esac
done

# ---- inputs -------------------------------------------------------------------
[ -n "${EVAL_OUT:-}" ] || die "set --out DIR (or EVAL_OUT): a new directory for this eval's outputs"
[ -n "${SWE_TB2_DATA:-}" ] || die "set --data FILE (or SWE_TB2_DATA): the TB2.1 JSONL from prepare_tb2_1_data.py"
[ -s "$SWE_TB2_DATA" ] || die "SWE_TB2_DATA=$SWE_TB2_DATA is missing or empty"
[ -n "${TRL_MODEL:-}" ] || die "set --model DIR (or TRL_MODEL): the Qwen3.5-9B HF directory"
[ -s "$TRL_MODEL/config.json" ] || die "TRL_MODEL=$TRL_MODEL has no config.json"
[ -n "${TRL_VENV:-}" ] || die "set TRL_VENV: the training virtualenv"
[ -x "$TRL_VENV/bin/python" ] || die "TRL_VENV=$TRL_VENV has no bin/python"
TRL_TT=${TRL_TT:-$(cd "$HERE/../.." && pwd)}
[ -f "$TRL_TT/backbone/torchtitan/rl/train.py" ] || die "TRL_TT=$TRL_TT is not a art-rl checkout"
[ -d "$TRL_TT/backbone/torchtitan/core/torchtitan" ] \
    || die "core TorchTitan is missing at $TRL_TT/backbone/torchtitan/core/torchtitan"
SWE_TB2_CKPT=${SWE_TB2_CKPT:-}
if [ -n "$SWE_TB2_CKPT" ] && [ ! -f "$SWE_TB2_CKPT/.metadata" ]; then
    die "SWE_TB2_CKPT=$SWE_TB2_CKPT is not a native DCP step dir (no .metadata); for HF weights use --model"
fi
# A fresh output dir is what makes the checkpoint load an initial load and not a
# resume: CheckpointManager resumes from any checkpoint/ it finds under the dump dir.
if [ -e "$EVAL_OUT" ] && [ -n "$(ls -A "$EVAL_OUT" 2>/dev/null)" ]; then
    die "EVAL_OUT=$EVAL_OUT exists and is not empty; pick a new directory"
fi

# Credentials come from outside the repo: the environment, or a file you name.
if [ -n "$DAYTONA_ENV_FILE" ]; then
    [ -f "$DAYTONA_ENV_FILE" ] || die "DAYTONA_ENV_FILE=$DAYTONA_ENV_FILE does not exist"
    set -a
    # shellcheck disable=SC1090
    . "$DAYTONA_ENV_FILE"
    set +a
fi
[ -n "${DAYTONA_API_KEY:-}" ] || die "DAYTONA_API_KEY is not set (export it, or pass --daytona-env FILE)"

# ---- the eval set and its sampling (the inline-validation values) -------------
export SWE_TB2_DATA SWE_TB2_CKPT
# The recipe reads SWE_TB2_DATA; the other two point at the same file so no
# ambient training value can leak into either dataset.
export SWE_TB2_VAL_DATA=$SWE_TB2_DATA
export SWE_PROMPT_DATA=$SWE_TB2_DATA
_rows=$(grep -c . "$SWE_TB2_DATA")
export SWE_VAL_SAMPLES=${SWE_VAL_SAMPLES:-$_rows}
[ "$SWE_VAL_SAMPLES" -eq 89 ] || echo "[eval] note: scoring $SWE_VAL_SAMPLES rows; the TB2.1 set is 89" >&2
# k=5 samples per task at temperature 1.0 / top_p 1.0: not greedy, so two runs of
# the same checkpoint differ by sampling noise.
export SWE_TB2_VAL_K=${SWE_TB2_VAL_K:-5}
export SWE_TB2_VAL_TEMPERATURE=${SWE_TB2_VAL_TEMPERATURE:-1.0}
export SWE_TB2_VAL_TOP_P=${SWE_TB2_VAL_TOP_P:-1.0}
# Scaffold and context, as rltrain.env sets them for training.
export TMAX_AGENT=${TMAX_AGENT:-terminus}
export TMAX_TERMINUS_MAX_TURNS=${TMAX_TERMINUS_MAX_TURNS:-120}
export TMAX_TURN_MAX_TOKENS=${TMAX_TURN_MAX_TOKENS:-16384}
export TMAX_EXEC_TIMEOUT_SEC=${TMAX_EXEC_TIMEOUT_SEC:-120}
export SWE_TMAX_CONTEXT=${SWE_TMAX_CONTEXT:-81920}
export SWE_MAX_CONTEXT_LEN=${SWE_MAX_CONTEXT_LEN:-79872}
# The eval recipe ignores SWE_AGENT_TIMEOUT_FLOOR_SEC / SWE_TIME_BUDGET_SEC on
# purpose; these are its own overrides, set to the training run's 7200.
export SWE_EVAL_BUDGET_FLOOR_SEC=${SWE_EVAL_BUDGET_FLOOR_SEC:-7200}
export SWE_EVAL_TIME_BUDGET_SEC=${SWE_EVAL_TIME_BUDGET_SEC:-7200}
# Validation shares the global rollout semaphore: let every rollout run at once.
export SWE_ROLLOUT_CONCURRENCY=${SWE_ROLLOUT_CONCURRENCY:-$(( SWE_VAL_SAMPLES * SWE_TB2_VAL_K ))}

# ---- generator ----------------------------------------------------------------
export SWE_GEN_BACKEND=${SWE_GEN_BACKEND:-vllm_native}
export SWE_GEN_VLLM_DEFAULT_COMPILE=${SWE_GEN_VLLM_DEFAULT_COMPILE:-1}
export SWE_GPU_MEM_LIMIT=${SWE_GPU_MEM_LIMIT:-0.85}
# The weights never move in a 0-step run, so a cached prefix cannot go stale.
export SWE_GEN_PREFIX_CACHE=${SWE_GEN_PREFIX_CACHE:-1}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1} MKL_NUM_THREADS=${MKL_NUM_THREADS:-1}

# ---- GPUs ---------------------------------------------------------------------
# Same allocator as launch_9b.sh: the trainer takes the first SWE_DP_SHARD entries
# of RL_GPUS, then each generator SWE_GEN_DP. The trainer only pushes the weights
# once. The pass runs on the training generators (no separate eval generator).
export RL_GPUS=${RL_GPUS:-0,1,2,3,4}
export SWE_DP_SHARD=${SWE_DP_SHARD:-2} SWE_GEN_DP=${SWE_GEN_DP:-3}
SWE_NUM_GENERATORS=${SWE_NUM_GENERATORS:-1}
export SWE_NUM_EVAL_GENERATORS=0
[[ "$SWE_NUM_GENERATORS" =~ ^[1-9][0-9]*$ ]] || die "SWE_NUM_GENERATORS must be a positive integer"
_n=$(awk -F, '{print NF}' <<< "$RL_GPUS")
[ "$(tr ',' '\n' <<< "$RL_GPUS" | sort -u | grep -c .)" -eq "$_n" ] || die "RL_GPUS=$RL_GPUS names a device twice"
_want=$(( SWE_DP_SHARD + SWE_NUM_GENERATORS * SWE_GEN_DP ))
[ "$_want" -eq "$_n" ] || die "SWE_DP_SHARD($SWE_DP_SHARD) + $SWE_NUM_GENERATORS x SWE_GEN_DP($SWE_GEN_DP) = $_want, but RL_GPUS lists $_n GPUs"
export CUDA_VISIBLE_DEVICES=$RL_GPUS

# ---- sandboxes ----------------------------------------------------------------
# TB2.1 rows carry their own CPU/memory/disk; these apply only to rows without.
export TT_DAYTONA_EPHEMERAL=${TT_DAYTONA_EPHEMERAL:-1}
export TT_DAYTONA_CPU=${TT_DAYTONA_CPU:-1} TT_DAYTONA_MEM_GB=${TT_DAYTONA_MEM_GB:-2}
export TT_DAYTONA_MAX_MEM_GB=${TT_DAYTONA_MAX_MEM_GB:-8} TT_DAYTONA_DISK_GB=${TT_DAYTONA_DISK_GB:-2}
export TT_DAYTONA_CREATE_CONCURRENCY=${TT_DAYTONA_CREATE_CONCURRENCY:-32}
export TT_DAYTONA_CREATE_RETRIES=${TT_DAYTONA_CREATE_RETRIES:-8}
export TT_DAYTONA_TTL_MIN=${TT_DAYTONA_TTL_MIN:-300}
export TT_DAYTONA_LABEL=${TT_DAYTONA_LABEL:-tb2_1_eval}

# ---- outputs ------------------------------------------------------------------
# Not a resume, whatever the caller's shell carries from a training launch.
unset SWE_CKPT_FOLDER SWE_INITIAL_DCP_CHECKPOINT RL_RESUME_FROM
export PYTHONPATH=$TRL_TT:$TRL_TT/backbone/torchtitan/core
export TRL_RUN_DIR=$EVAL_OUT
export SWE_ROLLOUT_RECORDS=${SWE_ROLLOUT_RECORDS:-1} SWE_EVOLUTION_SIGNALS=0
# offline, not disabled: the same code path runs and nothing is uploaded.
export WANDB_MODE=${WANDB_MODE:-offline}
export WANDB_DIR=${WANDB_DIR:-$EVAL_OUT/wandb}

CMD=("$TRL_VENV/bin/python" -m backbone.torchtitan.rl.train
    --module backbone.torchtitan.tmax
    --config rl_grpo_qwen3_5_9b_tmax_tb2_eval
    --num-generators "$SWE_NUM_GENERATORS"
    --dump_folder "$EVAL_OUT/trainer"
    --hf_assets_path "$TRL_MODEL")

settings() {
    echo "--- settings this number depends on ---"
    for v in SWE_TB2_DATA SWE_TB2_CKPT TRL_MODEL SWE_VAL_SAMPLES SWE_TB2_VAL_K \
             SWE_TB2_VAL_TEMPERATURE SWE_TB2_VAL_TOP_P TMAX_AGENT TMAX_TERMINUS_MAX_TURNS \
             TMAX_TURN_MAX_TOKENS TMAX_EXEC_TIMEOUT_SEC SWE_TMAX_CONTEXT SWE_MAX_CONTEXT_LEN \
             SWE_EVAL_BUDGET_FLOOR_SEC SWE_EVAL_TIME_BUDGET_SEC SWE_GEN_BACKEND \
             SWE_GEN_VLLM_DEFAULT_COMPILE SWE_GEN_PREFIX_CACHE SWE_ROLLOUT_CONCURRENCY \
             RL_GPUS SWE_DP_SHARD SWE_GEN_DP SWE_NUM_GENERATORS TRL_TT TRL_RUN_DIR WANDB_MODE; do
        printf '  %-28s %s\n' "$v" "${!v-}"
    done
    echo "  DAYTONA_API_KEY              (set)"
    printf 'command:'; printf ' %q' "${CMD[@]}"; echo
}

if [ "$DRY_RUN" = 1 ]; then
    settings
    echo "[eval] dry run: nothing started, $EVAL_OUT not created"
    exit 0
fi

mkdir -p "$EVAL_OUT"
exec > >(tee -a "$EVAL_OUT/stdout.log") 2>&1
settings | tee "$EVAL_OUT/settings.txt"
# shellcheck disable=SC1091
. "$TRL_VENV/bin/activate"
cd "$TRL_TT"
set +e
"${CMD[@]}"
RC=$?
echo "[eval] exit=$RC out=$EVAL_OUT (scores: trainer/validation_traces/, stdout.log)"
exit $RC
