#!/usr/bin/env bash
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# Start the Tinker trainer as a systemd user unit on this host.
#
#   [TINKER_ENV_FILE=<run env>] bash run_smoke.sh <lora rank> <lr> <budget usd | cap=<usd>> [extra train.py args...]
#
# <budget usd> bounds this run's Tinker spend; cap=<usd> bounds every run in the
# root together (train.py --root-cap-usd), which is what a resumed run wants.
# Reads TINKER_ENV_FILE (default smoke.env beside it), the profile it names, ~/.config/daytona/env and the
# Tinker key file the env file names (TINKER_SECRET_FILE, with TINKER_API_KEY). The unit
# is tinker-<root basename>; train.py writes everything under the run directory
# it creates in the root, and this script's own output goes to
# $TRL_BASE/logs/tinker-unit--<stamp>.log.
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
[ $# -ge 3 ] || { sed -n '2,14p' "$0"; exit 2; }
RANK=$1 LR=$2 BUDGET=$3; shift 3
case $BUDGET in
  cap=*) BUDGET_FLAG="--root-cap-usd ${BUDGET#cap=}" ;;
  *) BUDGET_FLAG="--budget-usd $BUDGET" ;;
esac
ENVF=$(realpath "${TINKER_ENV_FILE:-$HERE/smoke.env}")
set -a
. "$ENVF"
. "$HERE/../../tmax/runbook/profiles/$TRL_PROFILE.env"
set +a
[ "$(cd "$TRL_TT" && pwd -P)" = "$(cd "$HERE/../.." && pwd -P)" ] \
  || { echo "profile $TRL_PROFILE names TRL_TT=$TRL_TT, but this script is in another checkout"; exit 2; }
[ -d "$TRL_TT/backbone/torchtitan/core/torchtitan" ] \
  || { echo "missing core TorchTitan at $TRL_TT/backbone/torchtitan/core/torchtitan" >&2; exit 2; }
SECRET=${TINKER_SECRET_FILE:?set TINKER_SECRET_FILE (an env file with TINKER_API_KEY) in the run env file}
[ -r "$SECRET" ] || { echo "no $SECRET"; exit 2; }
STAMP=$(date -u +%Y%m%d-%H%M%SZ)
UNIT=tinker-$(basename "$TRL_BASE")
mkdir -p "$TRL_BASE/logs"
LOG=$TRL_BASE/logs/tinker-unit--$STAMP.log
# LimitNOFILE: one process holds every in-flight rollout (torchtitan spreads them
# over SWE_NUM_ROLLOUT_WORKERS processes), and the Daytona client alone pools up
# to 250 API plus 250 toolbox connections; the user manager's soft default of
# 1024 leaves too little beside that. The trainer logs its count in fds.jsonl.
systemd-run --user --unit="$UNIT" --collect --working-directory="$TRL_BASE" \
  -p LimitNOFILE=5120 \
  -p EnvironmentFile="$ENVF" \
  -p EnvironmentFile="$HERE/../../tmax/runbook/profiles/$TRL_PROFILE.env" \
  -p EnvironmentFile="$SECRET" \
  bash -c "set -a; . ~/.config/daytona/env; set +a; export PYTHONPATH=$TRL_TT:$TRL_TT/backbone/torchtitan/core; \
    exec $TRL_VENV/bin/python -m backbone.tinker.train \
      --lora-rank $RANK --lr $LR $BUDGET_FLAG $* >> $LOG 2>&1"
sleep 5
echo "unit $UNIT: $(systemctl --user is-active "$UNIT"); log $LOG"
