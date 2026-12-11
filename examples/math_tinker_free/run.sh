#!/usr/bin/env bash
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# Single-arm ART-RL on Tinker's free tier ($0): auto-prepares the experiment root if
# needed, then runs the LoRA trainer and the asynchronous task-author loop together
# (restarting either on transient crashes and stopping the author once training finishes).
#
#   examples/math_tinker_free/run.sh [--smoke] [--dry-run] [--detach] [--base DIR] [trainer args...]
#
# Options:
#   --smoke          6-step smoke run on 16 MATH level-5 problems (8192 max tokens, ~25 min).
#   --dry-run        Validate root, rendering, grading, and loss batch with 0 Tinker API calls.
#   --detach         Run in a detached background session (outlives the calling shell).
#   --base DIR       Experiment root (default: exp/math-smoke for --smoke, else exp/math-artrl).
#   --max-tokens N   Completion token cap for trainer and author (default: 8192 smoke, 32768 full).
#   -h, --help       Show this help message and exit.
#
# Environment: TINKER_API_KEY (required unless --dry-run); LOGS; PY (default: python or python3);
# MAX_RESTARTS per process (default: 20).
set -uo pipefail
SCRIPT_PATH="$(cd "$(dirname "$0")" && pwd)/$(basename "$0")"
cd "$(dirname "$SCRIPT_PATH")/../.."

if [ -z "${PY:-}" ]; then
  if command -v python >/dev/null 2>&1; then
    PY=python
  else
    PY=python3
  fi
fi

SMOKE=0
DRY_RUN=0
DETACH=0
DETACHED=0
BASE=${BASE:-}
MAX_TOKENS=${MAX_TOKENS:-}
MAX_RESTARTS=${MAX_RESTARTS:-20}
EXTRA_ARGS=()

usage() {
  sed -n '8,23p' "$SCRIPT_PATH" | sed 's/^# \{0,1\}//'
}

while [ $# -gt 0 ]; do
  case "$1" in
    -h|--help)
      usage
      exit 0
      ;;
    --smoke)
      SMOKE=1
      shift
      ;;
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    --detach)
      DETACH=1
      shift
      ;;
    --_detached)
      DETACHED=1
      shift
      ;;
    --base)
      if [ $# -lt 2 ]; then
        echo "Error: --base requires a directory argument" >&2
        exit 2
      fi
      BASE="$2"
      shift 2
      ;;
    --base=*)
      BASE="${1#--base=}"
      shift
      ;;
    --max-tokens)
      if [ $# -lt 2 ]; then
        echo "Error: --max-tokens requires an integer argument" >&2
        exit 2
      fi
      MAX_TOKENS="$2"
      shift 2
      ;;
    --max-tokens=*)
      MAX_TOKENS="${1#--max-tokens=}"
      shift
      ;;
    *)
      EXTRA_ARGS+=("$1")
      shift
      ;;
  esac
done

if [ "$SMOKE" -eq 1 ]; then
  BASE=${BASE:-exp/math-smoke}
  LOGS=${LOGS:-logs/math_tinker_free/smoke}
  MAX_TOKENS=${MAX_TOKENS:-8192}
  MODE=smoke
  TRAIN_DEFAULTS=(--steps 6 --groups 8 --k 4 --eval-every 3 --eval-limit 8 --eval-samples 2)
  AUTHOR_DEFAULTS=(--concurrency 8)
else
  BASE=${BASE:-exp/math-artrl}
  LOGS=${LOGS:-logs/math_tinker_free/run}
  MAX_TOKENS=${MAX_TOKENS:-32768}
  MODE=full
  TRAIN_DEFAULTS=(--reference-eval-set reference)
  AUTHOR_DEFAULTS=()
fi

if [ "$DRY_RUN" -eq 0 ] && [ -z "${TINKER_API_KEY:-}" ]; then
  echo "Error: TINKER_API_KEY is not set (export TINKER_API_KEY=... or pass --dry-run)." >&2
  exit 1
fi

if [ "$DETACH" -eq 1 ] && [ "$DETACHED" -eq 0 ]; then
  mkdir -p "$LOGS"
  REEXEC=(--_detached --base "$BASE" --max-tokens "$MAX_TOKENS")
  if [ "$SMOKE" -eq 1 ]; then REEXEC+=(--smoke); fi
  if [ "$DRY_RUN" -eq 1 ]; then REEXEC+=(--dry-run); fi
  if [ ${#EXTRA_ARGS[@]} -gt 0 ]; then REEXEC+=("${EXTRA_ARGS[@]}"); fi
  LOGS="$LOGS" PY="$PY" MAX_RESTARTS="$MAX_RESTARTS" \
    nohup perl -MPOSIX -e 'POSIX::setsid(); exec @ARGV' bash "$SCRIPT_PATH" "${REEXEC[@]}" \
    > "$LOGS/launcher.log" 2>&1 < /dev/null &
  echo "[art-rl math] detached as pid $! (mode=$MODE, root=$BASE, logs=$LOGS)"
  echo "[art-rl math] follow logs:  tail -f $LOGS/train.log"
  echo "[art-rl math] check report: $PY -m examples.math_tinker_free.report $BASE"
  exit 0
fi

if [ ! -f "$BASE/data/mix/live.jsonl" ]; then
  echo "[art-rl math] preparing experiment root at $BASE ($MODE)..."
  if [ "$SMOKE" -eq 1 ]; then
    "$PY" -m examples.math_tinker_free.prepare roots --quick math_l5 --n 16 "$BASE" || exit $?
  else
    "$PY" -m examples.math_tinker_free.prepare roots "$BASE" || exit $?
  fi
fi

TRAIN_CMD=("$PY" -m examples.math_tinker_free.train --base "$BASE" --max-tokens "$MAX_TOKENS"
  ${TRAIN_DEFAULTS[@]+"${TRAIN_DEFAULTS[@]}"}
  ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"})
AUTHOR_CMD=("$PY" -m examples.math_tinker_free.author --base "$BASE"
  --max-tokens "$MAX_TOKENS" --author-max-tokens "$MAX_TOKENS"
  ${AUTHOR_DEFAULTS[@]+"${AUTHOR_DEFAULTS[@]}"})

if [ "$DRY_RUN" -eq 1 ]; then
  "${TRAIN_CMD[@]}" --dry-run || exit $?
  "${AUTHOR_CMD[@]}" --dry-run || exit $?
  exit 0
fi

mkdir -p "$LOGS"
note() { echo "$(date -u +%Y%m%d-%H%M%SZ) $*" >> "$LOGS/supervise.log"; }

supervise() {
  local name=$1 mode=$2 n=0 rc
  shift 2
  note "$name started"
  while true; do
    if [ "$mode" = "fg" ]; then
      "$@" 2>&1 | tee -a "$LOGS/$name.log"
      rc=${PIPESTATUS[0]}
    else
      "$@" >> "$LOGS/$name.log" 2>&1
      rc=$?
    fi
    if [ "$rc" -eq 0 ]; then
      note "$name finished"
      return 0
    fi
    n=$((n + 1))
    if [ "$n" -gt "$MAX_RESTARTS" ]; then
      note "$name exited $rc; restart limit reached, giving up"
      return "$rc"
    fi
    note "$name exited $rc; restart $n in 60 s"
    sleep 60
  done
}

AUTHOR_PID=""
TRAIN_PID=""
cleanup() {
  for pid in "$TRAIN_PID" "$AUTHOR_PID"; do
    if [ -n "$pid" ]; then
      pkill -P "$pid" 2>/dev/null || true
      kill "$pid" 2>/dev/null || true
    fi
  done
  exit 130
}
trap cleanup INT TERM

if [ "$DETACHED" -eq 0 ]; then
  echo "[art-rl math] root=$BASE mode=$MODE max_tokens=$MAX_TOKENS logs=$LOGS"
  echo "[art-rl math] starting trainer + asynchronous task author (Ctrl-C to stop both)"
fi

supervise author bg "${AUTHOR_CMD[@]}" --exit-when-trained &
AUTHOR_PID=$!

if [ "$DETACHED" -eq 0 ]; then
  supervise train fg "${TRAIN_CMD[@]}" --resume &
else
  supervise train bg "${TRAIN_CMD[@]}" --resume &
fi
TRAIN_PID=$!

wait "$TRAIN_PID"
train_rc=$?
if [ "$train_rc" -ne 0 ]; then
  pkill -P "$AUTHOR_PID" 2>/dev/null || true
  kill "$AUTHOR_PID" 2>/dev/null || true
  wait "$AUTHOR_PID" 2>/dev/null || true
  note "trainer failed ($train_rc); stopped author"
  exit "$train_rc"
fi

wait "$AUTHOR_PID" || true
note "all done"

if [ "$DETACHED" -eq 0 ]; then
  "$PY" -m examples.math_tinker_free.report "$BASE" || true
fi
