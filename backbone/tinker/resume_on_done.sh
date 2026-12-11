#!/usr/bin/env bash
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# Keep a Tinker run going to its --max-steps across stops it can resume from: waits for the
# current run's `event=done`, and when that run ended on its own --max-steps below the target
# here, or on Tinker's "checkpoint storage limit" (the trainer's log says so), starts
# run_smoke.sh --resume-from <run> with the given arguments and a spend guard on the new run,
# then watches the new run the same way. Any other ending is logged and left alone.
#
#   systemd-run --user --unit=resume-<root> bash resume_on_done.sh <run dir> <env file> \
#     <guard ceiling usd> <log> <rank> <lr> <budget|cap=usd> --max-steps N [train.py args...]
set -uo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
RUN=$1 ENVF=$2 GUARD=$3 LOG=$4; shift 4
ROOT=$(dirname "$(dirname "$RUN")"); UNIT=tinker-$(basename "$ROOT")
TARGET=$(printf "%s\n" "$@" | grep -A1 -x -- --max-steps | tail -1)
say() { echo "$(date -u +%FT%TZ) $*" >> "$LOG"; }
n=0
while :; do
  say "waiting run=$RUN target_steps=$TARGET"
  until grep -q "event=done " "$RUN/trainer/tinker.log" 2>/dev/null; do sleep 20; done
  line=$(grep "event=done " "$RUN/trainer/tinker.log" | tail -1 | cut -c1-200)
  steps=$(sed -n 's/.* steps=\([0-9]*\).*/\1/p' <<< "$line")
  say "done line: $line"
  while systemctl --user is-active -q "$UNIT"; do sleep 5; done
  unitlog=$(ls -t "$ROOT"/logs/tinker-unit--*.log | head -1)
  if [[ $line == *reason=max_steps* ]] && [ "${steps:-0}" -lt "$TARGET" ]; then
    why="max_steps $steps < $TARGET"
  elif grep -q "checkpoint storage limit" "$unitlog"; then
    why="checkpoint storage limit"
  else
    say "done for good or not resumable here (steps=$steps); stopping"; exit 0
  fi
  say "resuming: $why"
  (cd "$HERE" && TINKER_ENV_FILE=$ENVF bash run_smoke.sh "$@" --resume-from "$RUN" >> "$LOG" 2>&1)
  sleep 30
  NEW=$(readlink -f "$ROOT/runs/latest")
  [ "$NEW" != "$(readlink -f "$RUN")" ] || { say "latest did not move; giving up"; exit 1; }
  n=$((n + 1))
  systemd-run --user --unit="spend-guard-$(basename "$ROOT")-r$n" --collect \
    bash "$HERE/spend_guard.sh" "$UNIT" "$NEW" "$GUARD" "$ROOT/logs/spend-guard.log" >> "$LOG" 2>&1
  say "resumed new_run=$NEW unit=$(systemctl --user is-active "$UNIT"); guard ceiling_usd=$GUARD"
  RUN=$NEW
done
