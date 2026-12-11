#!/bin/bash
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# Multi-node Slurm launcher for TorchTitan RL over Monarch TCP workers.
#
# Runs inside any multi-node Slurm allocation (sbatch -N <K> / salloc -N <K>)
# without site-specific schedulers: starts tmax/runbook/monarch_worker.py on
# each worker node via srun, waits for every TCP endpoint, exports
# RL_TRAINER_HOST_ADDRS / RL_GENERATOR_HOST_ADDRS / RL_EVAL_GENERATOR_HOST_ADDRS,
# and execs backbone.torchtitan.rl.train.
#
# Usage (inside a Slurm allocation, after sourcing your recipe/profile env):
#   bash tmax/runbook/launch_slurm.sh [extra args passed to backbone.torchtitan.rl.train]
#
# Dry-run without Slurm (prints resolved node split and exported env):
#   SLURM_JOB_NODELIST="node[00-15]" RL_CONTROLLER_NODE=1 \
#     SWE_DP_SHARD=8 SWE_DP_REPLICATE=3 SWE_NUM_GENERATORS=64 SWE_GEN_DP=1 \
#     SWE_NUM_EVAL_GENERATORS=32 SWE_EVAL_GEN_DP=1 \
#     bash tmax/runbook/launch_slurm.sh --dry-run
#
# Key environment knobs (all optional unless noted):
#   TRL_MODEL / --hf_assets_path  Qwen3.5 HF weights dir (required unless --dry-run)
#   TRL_TT                        art-rl checkout (defaults to repo root)
#   TRL_VENV                      virtualenv containing python (optional if on PATH)
#   RL_MODULE                     config module (default: backbone.torchtitan.tmax)
#   RL_CONFIG                     config name (default: rl_grpo_qwen3_5_9b_tmax)
#   RL_GPUS_PER_NODE              GPUs per worker node (default: 8)
#   RL_MONARCH_PORT               TCP port for monarch_worker.py (default: 22222)
#   RL_WORKER_WAIT_SEC            seconds to wait for workers to bind (default: 180)
#   RL_CONTROLLER_NODE            1 = reserve first node for controller only (default: 0)
#   RL_TRAINER_NODES              override trainer node count (default: ceil(trainer_ws / gpus))
#   RL_GENERATOR_NODES            override generator node count (default: ceil(gen_gpus / gpus))
#   RL_EVAL_NODES                 override eval node count (default: 0 if eval fits on gen
#                                 hosts, else ceil(eval_gpus / gpus))
#   RL_HOST_SUFFIX                optional DNS suffix appended to Slurm hostnames (default: "")
#   TRL_BASE                      experiment root (required unless TRL_RUN_DIR or ART_RL_FIXED_TASKS=1);
#                                 each launch writes under $TRL_BASE/runs/tmax-slurm--<stamp>
#   ART_RL_FIXED_TASKS            1 = no run directory, no evolution signals (fixed-task RL)
#   RL_DUMP_FOLDER                trainer dump_folder (default: ${TRL_RUN_DIR:-$PWD}/trainer)
#   RL_WORKER_LOG_PATTERN         per-node srun worker log pattern (default: ${RL_DUMP_FOLDER}/worker_logs/monarch_worker_%N.log)
set -euo pipefail

DRY_RUN=0
EXTRA_ARGS=()
for arg in "$@"; do
    if [ "$arg" = "--dry-run" ]; then
        DRY_RUN=1
    else
        EXTRA_ARGS+=("$arg")
    fi
done

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd "$HERE/../.." && pwd)
TRL_TT=${TRL_TT:-$REPO_ROOT}
export PYTHONPATH="${TRL_TT}:${TRL_TT}/backbone/torchtitan/core${PYTHONPATH:+:$PYTHONPATH}"

if [ -n "${TRL_VENV:-}" ] && [ -x "${TRL_VENV}/bin/python" ]; then
    PYTHON="${TRL_VENV}/bin/python"
else
    PYTHON="${PYTHON:-python3}"
fi

RL_MODULE=${RL_MODULE:-backbone.torchtitan.tmax}
RL_CONFIG=${RL_CONFIG:-rl_grpo_qwen3_5_9b_tmax}
RL_GPUS_PER_NODE=${RL_GPUS_PER_NODE:-8}
RL_MONARCH_PORT=${RL_MONARCH_PORT:-22222}
RL_WORKER_WAIT_SEC=${RL_WORKER_WAIT_SEC:-180}
RL_CONTROLLER_NODE=${RL_CONTROLLER_NODE:-0}
RL_HOST_SUFFIX=${RL_HOST_SUFFIX:-}

# Resolve trainer / generator / eval world sizes from the standard SWE_* env vars.
_dp_shard=${SWE_DP_SHARD:-8}
_dp_rep=${SWE_DP_REPLICATE:-1}
[ "$_dp_rep" -le 0 ] && _dp_rep=1
_tp=${SWE_TP:-1}
_cp=${SWE_CP:-1}
_pp=${SWE_PP:-1}
_trainer_ws=$(( _dp_shard * _dp_rep * _tp * _cp * _pp ))

_gen_n=${SWE_NUM_GENERATORS:-1}
_gen_dp=${SWE_GEN_DP:-1}
_gen_tp=${SWE_GEN_TP:-1}
_gen_ws=$(( _gen_dp * _gen_tp ))

_eval_n=${SWE_NUM_EVAL_GENERATORS:-0}
_eval_dp=${SWE_EVAL_GEN_DP:-0}
_eval_tp=${SWE_EVAL_GEN_TP:-0}
[ "$_eval_dp" -eq 0 ] && _eval_dp=$_gen_dp
[ "$_eval_tp" -eq 0 ] && _eval_tp=$_gen_tp
_eval_ws=$(( _eval_dp * _eval_tp ))

_ceil_div() {
    echo $(( ($1 + $2 - 1) / $2 ))
}

_trainer_nodes=${RL_TRAINER_NODES:-$(_ceil_div "$_trainer_ws" "$RL_GPUS_PER_NODE")}
_gen_total_gpus=$(( _gen_n * _gen_ws ))
_eval_total_gpus=$(( _eval_n * _eval_ws ))
_gen_nodes=${RL_GENERATOR_NODES:-$(_ceil_div "$_gen_total_gpus" "$RL_GPUS_PER_NODE")}

if [ -n "${RL_EVAL_NODES:-}" ]; then
    _eval_nodes=$RL_EVAL_NODES
elif [ "$_eval_n" -eq 0 ]; then
    _eval_nodes=0
elif [ $(( _gen_nodes * RL_GPUS_PER_NODE - _gen_total_gpus )) -ge "$_eval_total_gpus" ]; then
    # Eval fits in the generator nodes' spare GPUs (e.g. 7 gen + 1 eval on 1 node).
    _eval_nodes=0
else
    _eval_nodes=$(_ceil_div "$_eval_total_gpus" "$RL_GPUS_PER_NODE")
fi

# Resolve host list: RL_SLURM_HOSTS (space/comma list) > scontrol on SLURM_JOB_NODELIST.
_hosts=()
if [ -n "${RL_SLURM_HOSTS:-}" ]; then
    while IFS= read -r h; do
        [ -n "$h" ] && _hosts+=("$h")
    done < <(tr ', ' '\n' <<< "$RL_SLURM_HOSTS")
elif [ -n "${SLURM_JOB_NODELIST:-}" ]; then
    if command -v scontrol >/dev/null 2>&1; then
        while IFS= read -r h; do
            [ -n "$h" ] && _hosts+=("$h")
        done < <(scontrol show hostnames "$SLURM_JOB_NODELIST")
    else
        # Pure-Python Slurm hostlist expander fallback (for --dry-run off cluster).
        while IFS= read -r h; do
            [ -n "$h" ] && _hosts+=("$h")
        done < <("$PYTHON" - "$SLURM_JOB_NODELIST" <<'PY'
import re, sys
spec = sys.argv[1]
out = []
# Split top-level comma items outside [...]
parts, cur, depth = [], [], 0
for ch in spec:
    if ch == "[":
        depth += 1
    elif ch == "]":
        depth -= 1
    if ch == "," and depth == 0:
        parts.append("".join(cur))
        cur = []
    else:
        cur.append(ch)
if cur:
    parts.append("".join(cur))
for part in parts:
    m = re.fullmatch(r"([^\[\]]+)\[([^\[\]]+)\]([^\[\]]*)", part.strip())
    if not m:
        if part.strip():
            out.append(part.strip())
        continue
    pre, body, suf = m.groups()
    for seg in body.split(","):
        if "-" in seg:
            a, b = seg.split("-", 1)
            width = len(a) if a.startswith("0") else 0
            for n in range(int(a), int(b) + 1):
                out.append(f"{pre}{str(n).zfill(width)}{suf}")
        else:
            out.append(f"{pre}{seg}{suf}")
print("\n".join(out))
PY
        )
    fi
else
    echo "[launch_slurm] set SLURM_JOB_NODELIST (via sbatch/salloc) or RL_SLURM_HOSTS." >&2
    exit 2
fi

_need_nodes=$(( RL_CONTROLLER_NODE + _trainer_nodes + _gen_nodes + _eval_nodes ))
if [ "${#_hosts[@]}" -lt "$_need_nodes" ]; then
    echo "[launch_slurm] need $_need_nodes node(s) (controller=$RL_CONTROLLER_NODE + trainer=$_trainer_nodes + generator=$_gen_nodes + eval=$_eval_nodes), but allocation has ${#_hosts[@]}: ${_hosts[*]}" >&2
    exit 2
fi

_off=0
_ctrl_host=""
if [ "$RL_CONTROLLER_NODE" -eq 1 ]; then
    _ctrl_host="${_hosts[0]}"
    _off=1
fi
_trainer_hosts=("${_hosts[@]:$_off:$_trainer_nodes}")
_off=$(( _off + _trainer_nodes ))
_gen_hosts=("${_hosts[@]:$_off:$_gen_nodes}")
_off=$(( _off + _gen_nodes ))
_eval_hosts=()
if [ "$_eval_nodes" -gt 0 ]; then
    _eval_hosts=("${_hosts[@]:$_off:$_eval_nodes}")
fi

_join_addrs() {
    local out="" h
    for h in "$@"; do
        [ -n "$out" ] && out+=","
        out+="tcp://${h}${RL_HOST_SUFFIX}:${RL_MONARCH_PORT}"
    done
    echo "$out"
}

RL_TRAINER_HOST_ADDRS=$(_join_addrs "${_trainer_hosts[@]}")
RL_GENERATOR_HOST_ADDRS=$(_join_addrs "${_gen_hosts[@]}")
export RL_GPUS_PER_NODE RL_TRAINER_HOST_ADDRS RL_GENERATOR_HOST_ADDRS
if [ "$_eval_nodes" -gt 0 ]; then
    RL_EVAL_GENERATOR_HOST_ADDRS=$(_join_addrs "${_eval_hosts[@]}")
    export RL_EVAL_GENERATOR_HOST_ADDRS
else
    unset RL_EVAL_GENERATOR_HOST_ADDRS || true
fi

# Multi-node production defaults (all caller-overridable):
# - Packed single-GPU generators keep physical CUDA ordinals for RDMA NIC affinity.
# - Monarch timeouts avoid false-death crashes under high rollout concurrency.
export SWE_PACKED_GPU_ORDINAL_FIX=${SWE_PACKED_GPU_ORDINAL_FIX:-1}
export SWE_DISABLE_CUSTOM_ALL_REDUCE=${SWE_DISABLE_CUSTOM_ALL_REDUCE:-1}
export SWE_SKIP_FROZEN_WEIGHT_SYNC=${SWE_SKIP_FROZEN_WEIGHT_SYNC:-1}
export SWE_EVAL_PULL_ONLY_BEFORE_VALIDATION=${SWE_EVAL_PULL_ONLY_BEFORE_VALIDATION:-1}
export SWE_TS_REPLICA_DEDUP=${SWE_TS_REPLICA_DEDUP:-1}
export MONARCH_SUPERVISION_WATCHDOG_TIMEOUT=${MONARCH_SUPERVISION_WATCHDOG_TIMEOUT:-1000s}
export MONARCH_HOST_SPAWN_READY_TIMEOUT=${MONARCH_HOST_SPAWN_READY_TIMEOUT:-180s}
export MONARCH_MESSAGE_DELIVERY_TIMEOUT=${MONARCH_MESSAGE_DELIVERY_TIMEOUT:-300s}
export MONARCH_MESH_ATTACH_CONFIG_TIMEOUT=${MONARCH_MESH_ATTACH_CONFIG_TIMEOUT:-180s}
export MONARCH_PROC_STATE_IDLE_TIMEOUT=${MONARCH_PROC_STATE_IDLE_TIMEOUT:-1000s}
export MONARCH_ACTOR_STATE_IDLE_TIMEOUT=${MONARCH_ACTOR_STATE_IDLE_TIMEOUT:-1000s}
export MONARCH_MESH_ORPHAN_TIMEOUT=${MONARCH_MESH_ORPHAN_TIMEOUT:-24h}
export MONARCH_MESH_PROC_SPAWN_MAX_IDLE=${MONARCH_MESH_PROC_SPAWN_MAX_IDLE:-24h}

_worker_hosts=("${_trainer_hosts[@]}" "${_gen_hosts[@]}" ${_eval_hosts[@]+"${_eval_hosts[@]}"})
_worker_nodelist=$(IFS=,; echo "${_worker_hosts[*]}")

# ---- the run directory -------------------------------------------------------
# The trainer writes zero-variance signals, rollout records and the mix it read
# under TRL_RUN_DIR; with it unset it writes none of them, the evolve loop gets
# nothing to rewrite, and the run is fixed-task RL without saying so. So, as in
# launch_9b.sh, each launch gets runs/<prefix>--<UTC stamp> under the root
# (TRL_BASE), and a missing root is an error. ART_RL_FIXED_TASKS=1 is the
# explicit way to train without evolution.
if [ -z "${TRL_RUN_DIR:-}" ] && [ "${ART_RL_FIXED_TASKS:-0}" != 1 ]; then
    if [ -z "${TRL_BASE:-}" ] || [ ! -s "$TRL_BASE/data/mix/live.jsonl" ]; then
        echo "[launch_slurm] TRL_BASE=${TRL_BASE:-<unset>} is not an experiment root (no data/mix/live.jsonl)." >&2
        echo "[launch_slurm] Export TRL_BASE (the root repro_9b.sh / new_root.py prepared) so evolution runs," >&2
        echo "[launch_slurm] or set ART_RL_FIXED_TASKS=1 to train on the fixed task pool deliberately." >&2
        [ "$DRY_RUN" -eq 1 ] || exit 2
    fi
    _stamp=$(date -u +%Y%m%d-%H%M%SZ)
    TRL_RUN_DIR=${TRL_BASE:-<TRL_BASE>}/runs/tmax-slurm--$_stamp
    if [ "$DRY_RUN" -eq 0 ]; then
        mkdir -p "$TRL_BASE/runs"
        mkdir "$TRL_RUN_DIR"   # not -p: two launches in one second must not share it
        printf '{"run": "%s", "started": "%s", "launcher": "launch_slurm.sh"}\n' \
            "$(basename "$TRL_RUN_DIR")" "$_stamp" > "$TRL_RUN_DIR/launch.json"
        ln -sfn "$(basename "$TRL_RUN_DIR")" "$TRL_BASE/runs/latest.incoming"
        mv -T "$TRL_BASE/runs/latest.incoming" "$TRL_BASE/runs/latest"
    fi
fi
[ -n "${TRL_RUN_DIR:-}" ] && export TRL_RUN_DIR

RL_DUMP_FOLDER=${RL_DUMP_FOLDER:-${TRL_RUN_DIR:-$PWD}/trainer}
RL_WORKER_LOG_PATTERN=${RL_WORKER_LOG_PATTERN:-${RL_WORKER_LOG:-${RL_DUMP_FOLDER}/worker_logs/monarch_worker_%N.log}}

TRAIN_CMD=(
    "$PYTHON" -m backbone.torchtitan.rl.train
    --module "$RL_MODULE"
    --config "$RL_CONFIG"
    --num-generators "$_gen_n"
    --dump_folder "$RL_DUMP_FOLDER"
)
if [ -n "${TRL_MODEL:-}" ]; then
    TRAIN_CMD+=(--hf_assets_path "$TRL_MODEL")
fi
if [ "${#EXTRA_ARGS[@]}" -gt 0 ]; then
    TRAIN_CMD+=(${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"})
fi

echo "[launch_slurm] nodes=${#_hosts[@]} (controller=${_ctrl_host:-shared} trainer=${#_trainer_hosts[@]} generator=${#_gen_hosts[@]} eval=${#_eval_hosts[@]})"
echo "[launch_slurm] RL_GPUS_PER_NODE=$RL_GPUS_PER_NODE"
echo "[launch_slurm] TRL_RUN_DIR=${TRL_RUN_DIR:-<unset: fixed-task RL, no evolution signals>}"
echo "[launch_slurm] RL_TRAINER_HOST_ADDRS=$RL_TRAINER_HOST_ADDRS"
echo "[launch_slurm] RL_GENERATOR_HOST_ADDRS=$RL_GENERATOR_HOST_ADDRS"
[ -n "${RL_EVAL_GENERATOR_HOST_ADDRS:-}" ] && echo "[launch_slurm] RL_EVAL_GENERATOR_HOST_ADDRS=$RL_EVAL_GENERATOR_HOST_ADDRS"
echo "[launch_slurm] workers (${#_worker_hosts[@]}): $_worker_nodelist"
echo "[launch_slurm] worker_logs: $RL_WORKER_LOG_PATTERN"
echo "[launch_slurm] cmd: ${TRAIN_CMD[*]}"

if [ "$DRY_RUN" -eq 1 ]; then
    exit 0
fi

mkdir -p "$(dirname "$RL_WORKER_LOG_PATTERN")"

# Start one Monarch worker per worker node; write per-node logs so remote stdout
# is preserved for debugging, and clean workers up when the controller exits.
srun --overlap \
    --nodes="${#_worker_hosts[@]}" \
    --nodelist="$_worker_nodelist" \
    --ntasks="${#_worker_hosts[@]}" \
    --ntasks-per-node=1 \
    --kill-on-bad-exit=1 \
    --output="$RL_WORKER_LOG_PATTERN" \
    --error="$RL_WORKER_LOG_PATTERN" \
    "$PYTHON" "$HERE/monarch_worker.py" "tcp://{host}${RL_HOST_SUFFIX}:${RL_MONARCH_PORT}" &
_worker_pid=$!
trap 'kill "$_worker_pid" 2>/dev/null || true' EXIT

# Wait until every remote worker TCP port accepts connections.
_all_addrs=()
IFS=, read -r -a _t_arr <<< "$RL_TRAINER_HOST_ADDRS"
IFS=, read -r -a _g_arr <<< "$RL_GENERATOR_HOST_ADDRS"
_all_addrs+=("${_t_arr[@]}" "${_g_arr[@]}")
if [ -n "${RL_EVAL_GENERATOR_HOST_ADDRS:-}" ]; then
    IFS=, read -r -a _e_arr <<< "$RL_EVAL_GENERATOR_HOST_ADDRS"
    _all_addrs+=("${_e_arr[@]}")
fi

"$PYTHON" - "$RL_WORKER_WAIT_SEC" "${_all_addrs[@]}" <<'PY'
import socket, sys, time
timeout_sec = int(sys.argv[1])
deadline = time.time() + timeout_sec
for addr in sys.argv[2:]:
    host, port = addr.removeprefix("tcp://").rsplit(":", 1)
    while True:
        try:
            socket.create_connection((host, int(port)), timeout=5).close()
            break
        except OSError:
            if time.time() > deadline:
                sys.exit(f"[launch_slurm] Monarch worker at {addr} did not come up in {timeout_sec}s")
            time.sleep(2)
print(f"[launch_slurm] {len(sys.argv) - 2} Monarch worker(s) ready")
PY

"${TRAIN_CMD[@]}"
