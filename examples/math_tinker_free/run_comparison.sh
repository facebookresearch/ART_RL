#!/usr/bin/env bash
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# Fixed-task RL and ART-RL side by side on Tinker's free tier: one trainer per root and the
# author loop on the ART-RL root, each restarted after a crash (the trainers with --resume,
# so a crash costs at most the step in flight). Run from anywhere; arguments after the
# options go to both trainers unchanged.
#
#   examples/math_tinker_free/run_comparison.sh [--detach] [trainer args...]
#
# --detach starts the whole thing in its own session and returns; it then outlives the
# shell that started it. Logs: $LOGS/{fixed-train,artrl-train,artrl-author,supervise}.log.
# Environment: TINKER_API_KEY (required); FIXED, ARTRL (roots, default exp/math-fixed and
# exp/math-artrl); LOGS (default logs/math_tinker_free/compare); PY (default python);
# MAX_TOKENS (default 32768); MAX_RESTARTS per process (default 20).
set -u
cd "$(dirname "$0")/../.."
LOGS=${LOGS:-logs/math_tinker_free/compare}
FIXED=${FIXED:-exp/math-fixed}
ARTRL=${ARTRL:-exp/math-artrl}
if [ -z "${PY:-}" ]; then
  if command -v python >/dev/null 2>&1; then
    PY=python
  else
    PY=python3
  fi
fi
MAX_TOKENS=${MAX_TOKENS:-32768}
MAX_RESTARTS=${MAX_RESTARTS:-20}

if [ "${1:-}" = "--detach" ]; then
  shift
  mkdir -p "$LOGS"
  nohup perl -MPOSIX -e 'POSIX::setsid(); exec @ARGV' bash "$0" "$@" \
    > "$LOGS/launcher.log" 2>&1 < /dev/null &
  echo "detached as pid $!; logs in $LOGS"
  exit 0
fi
if [ -z "${TINKER_API_KEY:-}" ]; then
  echo "TINKER_API_KEY is not set" >&2
  exit 1
fi
mkdir -p "$LOGS"

note() { echo "$(date -u +%Y%m%d-%H%M%SZ) $*" >> "$LOGS/supervise.log"; }

# supervise NAME CMD...: rerun CMD until it exits 0, at most MAX_RESTARTS times.
supervise() {
  local name=$1 n=0 rc
  shift
  note "$name started"
  while true; do
    "$@" >> "$LOGS/$name.log" 2>&1
    rc=$?
    if [ $rc -eq 0 ]; then
      note "$name finished"
      return 0
    fi
    n=$((n + 1))
    if [ $n -gt "$MAX_RESTARTS" ]; then
      note "$name exited $rc; restart limit reached, giving up"
      return 1
    fi
    note "$name exited $rc; restart $n in 60 s"
    sleep 60
  done
}

TRAIN=("$PY" -m examples.math_tinker_free.train --resume --max-tokens "$MAX_TOKENS"
  --reference-eval-set reference "$@")
supervise fixed-train "${TRAIN[@]}" --base "$FIXED" &
supervise artrl-train "${TRAIN[@]}" --base "$ARTRL" &
supervise artrl-author "$PY" -m examples.math_tinker_free.author --base "$ARTRL" \
  --exit-when-trained --max-tokens "$MAX_TOKENS" --author-max-tokens "$MAX_TOKENS" &
wait
note "all done"
