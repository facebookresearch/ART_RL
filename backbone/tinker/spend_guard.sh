#!/usr/bin/env bash
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# Stop a Tinker trainer unit once its run's spend reaches a ceiling the run was
# started above: a backstop for a cap lowered after launch (train.py fixes its own
# --budget-usd / --root-cap-usd at start). Checks once a minute, logs each check
# that crosses 90% and the stop; exits when the unit is gone.
#
#   systemd-run --user --unit=spend-guard-<root> bash spend_guard.sh <unit> <run dir> <ceiling usd> <log>
set -uo pipefail
UNIT=$1 RUN=$2 CEIL=$3 LOG=$4
echo "$(date -u +%FT%TZ) start unit=$UNIT run=$RUN ceiling_usd=$CEIL" >> "$LOG"
while systemctl --user is-active -q "$UNIT"; do
  spent=$(tail -1 "$RUN/trainer/spend.jsonl" 2>/dev/null | python3 -c 'import json,sys; print(json.loads(sys.stdin.read())["spent_usd"])' 2>/dev/null || echo 0)
  if python3 -c "import sys; sys.exit(0 if float('$spent') >= float('$CEIL') else 1)"; then
    echo "$(date -u +%FT%TZ) stop spent_usd=$spent >= ceiling_usd=$CEIL" >> "$LOG"
    systemctl --user stop "$UNIT"
    break
  fi
  python3 -c "import sys; sys.exit(0 if float('$spent') >= 0.9 * float('$CEIL') else 1)" \
    && echo "$(date -u +%FT%TZ) near spent_usd=$spent ceiling_usd=$CEIL" >> "$LOG"
  sleep 60
done
echo "$(date -u +%FT%TZ) exit unit=$UNIT state=$(systemctl --user is-active "$UNIT")" >> "$LOG"
