#!/usr/bin/env bash
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# Reproduce the 9B ART-RL run paper Qwen3.5-9B on one GPU host: prepare the 1,235-task
# seed set and the TB2.1 eval set, create an experiment root, write a profile and a run
# config over recipes/qwen35_9b.env, and start training + the evolve loop (start.sh).
#
#   bash tmax/runbook/repro_9b.sh --root DIR --venv DIR --model DIR \
#       --ckpt-root DIR [options] [--dry-run | --prepare-only]
#
# --dry-run       check every input and print what would run; writes nothing
# --prepare-only  do everything up to the launch, then `start.sh <config> --dry-run`
#                 (which lays out one dry-run directory under <root>/runs/)
#
# Credentials, from the environment (never written by this script):
#   DAYTONA_API_KEY   in ~/.config/daytona/env (the trainer runs as a systemd user
#                     unit and reads it from there; an export alone does not reach it)
#   ANTHROPIC_API_KEY the rewriter's Claude Code; ANTHROPIC_BASE_URL optional
#   SYNTH_ENV_FILE    a file with OPENAI_API_KEY=... for the OpenAI-compatible endpoint
#   SYNTH_API_BASE    that endpoint, e.g. https://api.openai.com/v1 (/chat/completions
#                     and /responses)
#   SYNTH_MODEL       its model (OpenAI-compatible deployment)
# Tools, from PATH or CODEX_BIN / JQ_BIN / CLAUDE_BIN: codex, jq, claude.
set -euo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
CHECKOUT=$(cd "$HERE/../.." && pwd)
RECIPE=$HERE/recipes/qwen35_9b.env
RELEASE_CONFIG=$CHECKOUT/evolve/seeds.json
# sha256 of the files the 9B paper run read: the release's mix.jsonl (release 81c884bd, built by
# an older checkout) and its TB2.1 eval JSONL (TB2.1 with environment patches, 2026-10-26).
PAPER_9B_MIX_SHA=5b5d3e59bd001b0085c42cd015626a4ecc542042cd45562e09e92b0c798cae45
# training_content_sha256 of the paper rows selected by the 1,235 public IDs.
SCREENED_CONTENT_SHA=c62d9592fdbaa3103e3ba6a7d240491965c5f4dfdb79a39abbf67acdc5e420c3
PAPER_9B_TB21_SHA=40c72c14efc9043326de3ab26c23723fe44463e9378ccfd7fb8b3fcde0a693f1

usage() {
    sed -n '2,21p' "$0" | sed 's/^# \{0,1\}//'
    cat <<'EOF'

Options:
  --root DIR          new experiment root (TRL_BASE); reused if it already is one
  --venv DIR          training virtualenv (tmax/runbook/RUNBOOK.md builds it)
  --model DIR         Qwen3.5-9B HF directory (hf download Qwen/Qwen3.5-9B)
  --ckpt-root DIR     host-local checkpoint root (~102 GB per checkpoint)
  --work DIR          where the release, TB2.1 JSONL, bin/ and run config go
                      (default: <root>-inputs)
  --seed-release DIR  an already built seed release (mix.jsonl + sources/)
  --seed-config FILE  seed task config JSON (default: evolve/seeds.json)
  --tb21 FILE         an already prepared TB2.1 eval JSONL
  --gpus LIST         GPUs for the run, e.g. 0,1,2,3,4,5,6,7 (default: all visible)
  --trainer-gpus N    trainer FSDP width (default 4 with 8+ GPUs, else 2); one GPU
                      goes to TB2.1 eval, the rest are single-GPU generators
  --profile NAME      tmax/runbook/profiles/NAME.env to write/use (default qwen35-9b-local)
  --dry-run | --prepare-only | -h
EOF
}

ROOT="" VENV="" MODEL="" CKPT_ROOT="" WORK="" SEED_RELEASE="" SEED_CONFIG="" TB21="" GPUS="" TRAINER_GPUS=""
PROFILE_NAME=qwen35-9b-local MODE=run
while [ $# -gt 0 ]; do
    case "$1" in
        --root) ROOT=$2; shift 2 ;;
        --venv) VENV=$2; shift 2 ;;
        --model) MODEL=$2; shift 2 ;;
        --ckpt-root) CKPT_ROOT=$2; shift 2 ;;
        --work) WORK=$2; shift 2 ;;
        --seed-release) SEED_RELEASE=$2; shift 2 ;;
        --seed-config) SEED_CONFIG=$2; shift 2 ;;
        --tb21) TB21=$2; shift 2 ;;
        --gpus) GPUS=$2; shift 2 ;;
        --trainer-gpus) TRAINER_GPUS=$2; shift 2 ;;
        --profile) PROFILE_NAME=$2; shift 2 ;;
        --dry-run) MODE=dry; shift ;;
        --prepare-only) MODE=prepare; shift ;;
        -h|--help) usage; exit 0 ;;
        *) echo "unknown argument: $1 (see --help)" >&2; exit 2 ;;
    esac
done

PROBLEMS=0
problem() { echo "  MISSING: $*" >&2; PROBLEMS=$((PROBLEMS + 1)); }
ok() { echo "  ok: $*"; }
check() {  # good message, missing message, test command...
    local good=$1 bad=$2
    shift 2
    if "$@"; then ok "$good"; else problem "$bad"; fi
}
abspath() { realpath -m -- "$1"; }

echo "== inputs"
for v in ROOT VENV MODEL CKPT_ROOT; do
    [ -n "${!v}" ] || problem "--$(tr '[:upper:]_' '[:lower:]-' <<< "$v") is required"
done
[ -n "$ROOT" ] && ROOT=$(abspath "$ROOT")
[ -n "$VENV" ] && VENV=$(abspath "$VENV")
[ -n "$MODEL" ] && MODEL=$(abspath "$MODEL")
[ -n "$CKPT_ROOT" ] && CKPT_ROOT=$(abspath "$CKPT_ROOT")
WORK=$(abspath "${WORK:-${ROOT:-/nonexistent}-inputs}")
[ -n "$SEED_RELEASE" ] && SEED_RELEASE=$(abspath "$SEED_RELEASE")
[ -n "$SEED_CONFIG" ] && RELEASE_CONFIG=$(abspath "$SEED_CONFIG")
[ -n "$TB21" ] && TB21=$(abspath "$TB21")
case "$PROFILE_NAME" in
    ''|*/*|*.env|example*) problem "--profile must be a plain new name (not example*)" ;;
esac
PROFILE=$HERE/profiles/$PROFILE_NAME.env
PY=$VENV/bin/python
if [ -n "$VENV" ]; then
    check "venv $VENV" "no $PY" test -x "$PY"
fi
if [ -n "$MODEL" ]; then
    check "model $MODEL" "no $MODEL/config.json" test -s "$MODEL/config.json"
fi
[ -n "$CKPT_ROOT" ] && ok "checkpoints under $CKPT_ROOT/<run name>"
ok "work dir $WORK"
[ -f "$RECIPE" ] || problem "recipe $RECIPE"
if [ -z "$SEED_RELEASE" ]; then
    check "seed config $RELEASE_CONFIG" "seed config $RELEASE_CONFIG" test -s "$RELEASE_CONFIG"
    if [ -s "$RELEASE_CONFIG" ] && grep -q 'SET_40_CHAR_COMMIT_SHA' "$RELEASE_CONFIG"; then
        problem "$RELEASE_CONFIG revision is not pinned yet (set the 40-char commit SHA for ArtRL/calibforge-partial, or pass --seed-release DIR / --seed-config FILE)"
    fi
fi
if [ -z "$SEED_RELEASE" ] && [ -n "$(git -C "$CHECKOUT" status --porcelain --untracked-files=no)" ]; then
    problem "a clean checkout (preprocessing.py builds the prepared mix only from one), or --seed-release"
fi
if [ -n "$SEED_RELEASE" ]; then
    check "seed release $SEED_RELEASE" "--seed-release $SEED_RELEASE has no mix.jsonl and sources/" \
        test -s "$SEED_RELEASE/mix.jsonl" -a -d "$SEED_RELEASE/sources"
fi
if [ -n "$TB21" ]; then
    check "TB2.1 $TB21" "--tb21 $TB21" test -s "$TB21"
fi

echo "== credentials (values are not printed)"
DAYTONA_FILE=$HOME/.config/daytona/env
if [ -f "$DAYTONA_FILE" ] && grep -q '^\(export \)\{0,1\}DAYTONA_API_KEY=.' "$DAYTONA_FILE"; then
    ok "DAYTONA_API_KEY in ~/.config/daytona/env"
else
    problem "DAYTONA_API_KEY=... in ~/.config/daytona/env (the trainer unit reads it there)"
fi
check "ANTHROPIC_API_KEY set${ANTHROPIC_BASE_URL:+ (base $ANTHROPIC_BASE_URL)}" \
    "ANTHROPIC_API_KEY (the rewriter's Claude Code, set EVOLVE_CLAUDE_MODEL to override)" test -n "${ANTHROPIC_API_KEY:-}"
if [ -n "${SYNTH_ENV_FILE:-}" ] && grep -q '^OPENAI_API_KEY=.' "$SYNTH_ENV_FILE" 2>/dev/null; then
    SYNTH_ENV_FILE=$(abspath "$SYNTH_ENV_FILE")
    ok "OPENAI_API_KEY in SYNTH_ENV_FILE=$SYNTH_ENV_FILE"
else
    problem "SYNTH_ENV_FILE naming a file with a line OPENAI_API_KEY=..."
fi
check "SYNTH_API_BASE=${SYNTH_API_BASE:-}" \
    "SYNTH_API_BASE (OpenAI-compatible base URL, e.g. https://api.openai.com/v1)" test -n "${SYNTH_API_BASE:-}"
check "SYNTH_MODEL=${SYNTH_MODEL:-}" "SYNTH_MODEL" test -n "${SYNTH_MODEL:-}"

echo "== tools"
tool() {  # name, override variable
    local path=${!2:-}
    [ -n "$path" ] || path=$(command -v "$1" || true)
    if [ -n "$path" ] && [ -x "$path" ]; then
        realpath -- "$path"
    else
        echo ""
    fi
}
CODEX=$(tool codex CODEX_BIN)
JQ=$(tool jq JQ_BIN)
CLAUDE=$(tool claude CLAUDE_BIN)
for t in CODEX JQ CLAUDE; do
    name=$(tr '[:upper:]' '[:lower:]' <<< "$t")
    check "$name ${!t}" "$name on PATH (or ${t}_BIN)" test -n "${!t}"
done
if command -v systemctl >/dev/null && systemctl --user show-environment >/dev/null 2>&1; then
    ok "systemd user session"
else
    problem "a systemd user session (start.sh runs trainer and loop as user units)"
fi

echo "== layout"
if [ -z "$GPUS" ]; then
    if command -v nvidia-smi >/dev/null; then
        GPUS=$(nvidia-smi --query-gpu=index --format=csv,noheader | paste -sd, -)
    else
        GPUS=0,1,2,3,4,5,6,7
        echo "  no nvidia-smi here; assuming --gpus $GPUS"
    fi
fi
NGPU=$(awk -F, '{print NF}' <<< "$GPUS")
if [ -z "$TRAINER_GPUS" ]; then
    TRAINER_GPUS=2
    [ "$NGPU" -ge 8 ] && TRAINER_GPUS=4
fi
[[ "$TRAINER_GPUS" =~ ^[1-9][0-9]*$ ]] || { echo "--trainer-gpus must be a positive integer" >&2; exit 2; }
NGEN=$((NGPU - TRAINER_GPUS - 1))
if [ "$NGEN" -lt 1 ]; then
    problem "--gpus $GPUS leaves no generator after $TRAINER_GPUS trainer + 1 eval GPU"
    NGEN=1
fi
# the 9B paper run's load per GPU: 1904 rollouts over 64 generators, 445 eval rollouts over 32.
CONC=$(((1904 * NGEN + 32) / 64))
EVAL_CONC=$(((445 + 16) / 32))
echo "  GPUs [$GPUS]: trainer FSDP $TRAINER_GPUS, $NGEN single-GPU generator(s), 1 TB2.1 eval GPU"
echo "  rollout concurrency $CONC (the 9B paper run 1904 on 64), eval $EVAL_CONC (the 9B paper run 445 on 32)"
echo "  the 9B paper run had 24 trainer + 64 generator + 32 eval GPUs on 16 hosts; same batch"
echo "  (32 x 12, off-policy 5) here, so each step and each eval pass take far longer"

[ "$PROBLEMS" -eq 0 ] || echo "$PROBLEMS input(s) missing; see above" >&2
if [ "$MODE" != dry ] && [ "$PROBLEMS" -ne 0 ]; then
    exit 2
fi

# ---- the plan ----------------------------------------------------------------
PYENV=(env "PYTHONPATH=$CHECKOUT:$CHECKOUT/backbone/torchtitan/core")
BIN=$WORK/bin
RUN_ENV=$WORK/qwen35_9b.run.env
RELEASE=${SEED_RELEASE:-}
TB21_OUT=${TB21:-$WORK/tb2_1_eval.jsonl}

run() {  # print, and run unless this is a dry run
    printf '  $'; printf ' %q' "$@"; printf '\n'
    [ "$MODE" = dry ] || "$@"
}

profile_text() {
    cat <<EOF
# Written by repro_9b.sh for the 9B paper run reproduction.
TRL_TT=$CHECKOUT
TRL_BASE=$ROOT
TRL_VENV=$VENV
TRL_MODEL=$MODEL
SWE_TB2_VAL_DATA=$TB21_OUT
TRL_CKPT_ROOT=$CKPT_ROOT
EOF
}

run_env_text() {
    cat <<EOF
# Written by repro_9b.sh: the 9B paper run recipe, then this machine's paths and layout.
. $RECIPE
TRL_PROFILE=$PROFILE_NAME
TRL_BASE=$ROOT
TRL_VENV=$VENV
TRL_MODEL=$MODEL
SWE_TB2_VAL_DATA=$TB21_OUT
TRL_CKPT_ROOT=$CKPT_ROOT
SYNTH_ENV_FILE=${SYNTH_ENV_FILE:-}
SYNTH_API_BASE=${SYNTH_API_BASE:-}
SYNTH_MODEL=${SYNTH_MODEL:-}
${ANTHROPIC_BASE_URL:+ANTHROPIC_BASE_URL=$ANTHROPIC_BASE_URL}
RL_GPUS=$GPUS
SWE_DP_SHARD=$TRAINER_GPUS
SWE_NUM_GENERATORS=$NGEN
SWE_ROLLOUT_CONCURRENCY=$CONC
SWE_EVAL_ROLLOUT_CONCURRENCY=$EVAL_CONC
SWE_NUM_EVAL_ROLLOUT_WORKERS=$EVAL_CONC
EOF
}

# The rewriter's Claude Code, restricted the way the 9B paper run ran it: shell and file tools
# only, no web tools, MCP servers, slash commands, settings or plugin hooks.
claude_wrapper_text() {
    cat <<EOF
#!/bin/bash
export CLAUDE_CODE_DISABLE_AUTO_MEMORY=1
exec $(printf %q "$CLAUDE") "\$@" --bare --tools "Bash,Read,Edit,Write" \\
  --disallowedTools WebSearch WebFetch --disable-slash-commands --strict-mcp-config \\
  --mcp-config '{"mcpServers":{}}'
EOF
}

sha_check() {  # file, expected sha, what
    local got
    got=$(sha256sum "$1" | cut -d' ' -f1)
    if [ "$got" = "$2" ]; then
        echo "  $3: sha256 matches the file the 9B paper run read"
    else
        echo "  $3: sha256 $got differs from the 9B paper run's ${2:0:12}... (see REPRO_9B.md)"
    fi
}

echo "== 1. seed tasks (1,235 tasks)"
if [ -n "$SEED_RELEASE" ]; then
    echo "  using --seed-release $SEED_RELEASE"
else
    echo "  preparing seed mix via $RELEASE_CONFIG (pass --seed-release DIR to reuse)"
    if [ "$MODE" = dry ]; then
        run "${PYENV[@]}" "$PY" "$CHECKOUT/evolve/preprocessing.py" build \
            --config "$RELEASE_CONFIG" --out "$WORK/prepared"
        RELEASE="$WORK/prepared/releases/<release-sha256>"
    else
        mkdir -p "$WORK"
        printf '  $ %s\n' "preprocessing.py build --config $RELEASE_CONFIG --out $WORK/prepared"
        RELEASE=$("${PYENV[@]}" "$PY" "$CHECKOUT/evolve/preprocessing.py" build \
            --config "$RELEASE_CONFIG" --out "$WORK/prepared" | tail -1 | tr -d '"')
    fi
fi
if [ "$MODE" != dry ]; then
    rows=$(wc -l < "$RELEASE/mix.jsonl")
    echo "  release $RELEASE: $rows rows"
    if [ "$rows" -eq 1235 ]; then
        content_sha=$("${PYENV[@]}" "$PY" -c \
            'import sys; from tmax.reaudit_snapshot import training_content_sha256; print(training_content_sha256(sys.argv[1]))' \
            "$RELEASE/mix.jsonl")
        if [ "$content_sha" = "$SCREENED_CONTENT_SHA" ]; then
            echo "  All 1,235 training rows match the screened reference after excluding source, corpus and order."
        else
            echo "  WARNING: seed row content differs from the screened reference ($content_sha, see REPRO_9B.md)" >&2
        fi
    elif [ "$rows" -eq 1247 ]; then
        sha_check "$RELEASE/mix.jsonl" "$PAPER_9B_MIX_SHA" "seed mix"
    else
        echo "  No reference digest for a custom $rows-row mix." >&2
    fi
fi

echo "== 2. TB2.1 eval set (89 tasks, environment patches on)"
if [ -n "$TB21" ]; then
    echo "  using --tb21 $TB21"
else
    run "${PYENV[@]}" "$PY" -m tmax.prepare_tb2_1_data --out "$TB21_OUT"
fi
if [ "$MODE" != dry ]; then
    [ "$(wc -l < "$TB21_OUT")" -eq 89 ] || { echo "$TB21_OUT does not have 89 rows" >&2; exit 2; }
    sha_check "$TB21_OUT" "$PAPER_9B_TB21_SHA" "TB2.1"
fi

echo "== 3. bin/: codex, jq and the restricted claude wrapper"
if [ "$MODE" = dry ]; then
    echo "  would link $BIN/codex -> $CODEX, $BIN/jq -> $JQ and write $BIN/claude:"
    claude_wrapper_text | sed 's/^/    | /'
else
    mkdir -p "$BIN"
    ln -sfn "$CODEX" "$BIN/codex"
    ln -sfn "$JQ" "$BIN/jq"
    claude_wrapper_text > "$BIN/claude.new"
    chmod 755 "$BIN/claude.new"
    mv "$BIN/claude.new" "$BIN/claude"
fi

echo "== 4. experiment root"
if [ -f "$ROOT/experiment.json" ]; then
    echo "  $ROOT already is an experiment root; reusing it (its live mix is what trains)"
else
    run "${PYENV[@]}" "$PY" "$CHECKOUT/tmax/new_root.py" --base "$ROOT" \
        --data-release "$RELEASE" --bin "$BIN" --profile "$PROFILE_NAME" \
        --purpose "reproduction of paper Qwen3.5-9B (9B, calibforge-partial, Claude TMEM rewriter)"
fi

echo "== 5. profile $PROFILE"
if [ -f "$PROFILE" ]; then
    if [ "$(cat "$PROFILE")" != "$(profile_text)" ]; then
        echo "  $PROFILE exists with other paths; pick another --profile" >&2
        [ "$MODE" = dry ] || exit 2
    else
        echo "  unchanged"
    fi
elif [ "$MODE" = dry ]; then
    profile_text | sed 's/^/    | /'
else
    profile_text > "$PROFILE"
fi

echo "== 6. run config $RUN_ENV"
if [ "$MODE" = dry ]; then
    run_env_text | sed 's/^/    | /'
else
    mkdir -p "$WORK"
    run_env_text > "$RUN_ENV"
fi

echo "== 7. launch"
case "$MODE" in
    dry)
        run bash "$HERE/start.sh" "$RUN_ENV"
        echo "dry run: nothing was written or started"
        [ "$PROBLEMS" -eq 0 ] || exit 2
        ;;
    prepare)
        run bash "$HERE/start.sh" "$RUN_ENV" --dry-run
        echo "prepared; start with: bash $HERE/start.sh $RUN_ENV"
        ;;
    run)
        run bash "$HERE/start.sh" "$RUN_ENV"
        echo "W&B: rollout_reward/avg_train_reward is the learning curve; TB2.1 under validation/"
        ;;
esac
