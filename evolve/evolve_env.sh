#!/bin/bash
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# The evolve loop's environment for one experiment root, shared by
# restart_evolve.sh (the unit) and a foreground dev round. Source it with
# TRL_PROFILE, TRL_BASE and SYNTH_ENV_FILE set (TRL_VENV too, unless the profile
# names it); it exports everything evolve_ondella.py reads and leaves PY, TT,
# EVO, UNIT and LOG set for the caller.
#
#   TRL_PROFILE=example TRL_BASE=<root> SYNTH_ENV_FILE=<env file> TT_DAYTONA_CPU=1 \
#     TT_DAYTONA_MEM_GB=2 TT_DAYTONA_DISK_GB=2 . evolve_env.sh
#
# The three TT_DAYTONA_* are the trainer's fleet defaults and have to match its
# launch env: a row declaring no daytona_* of its own is verified at this size.
# No apostrophe in a ${var:?word} message: the word is quote-parsed, so a lone
# ' opens a string and the whole file stops parsing.
: "${TRL_PROFILE:?name the profile whose checkout this is; see tmax/runbook/profiles/}"
: "${TT_DAYTONA_CPU:?the per-sandbox vCPU default the trainer runs with}"
: "${TT_DAYTONA_MEM_GB:?the per-sandbox memory default the trainer runs with, GiB}"
: "${TT_DAYTONA_DISK_GB:?the per-sandbox disk default the trainer runs with, GiB}"
# The profile says which checkout runs, and that is the answer -- not where
# this file happens to sit. Two people launch from one account here and every
# path on the box carries the same name, so a script that infers its checkout
# from its own location runs whichever tree it was copied into and says
# nothing. Locating the profile is the only thing the script's position is used
# for; after that TRL_TT is the profile's, and so is everything derived from
# it. TRL_BASE is the experiment root: the ambient one wins, the profile's
# line is the default.
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PROFILE=$HERE/../tmax/runbook/profiles/$TRL_PROFILE.env
[ -f "$PROFILE" ] || { echo "[env] no profile $TRL_PROFILE at $PROFILE" >&2; return 2 2>/dev/null || exit 2; }
TT=$(sed -n 's/^TRL_TT=//p' "$PROFILE")
[ -n "$TT" ] && [ -d "$TT" ] || { echo "[env] profile $TRL_PROFILE names TRL_TT=$TT, which is not a directory" >&2; return 2 2>/dev/null || exit 2; }
TRL_BASE=${TRL_BASE:-$(sed -n 's/^TRL_BASE=//p' "$PROFILE")}
[ -n "$TRL_BASE" ] && [ -d "$TRL_BASE" ] || { echo "[env] TRL_BASE=$TRL_BASE is not a directory" >&2; return 2 2>/dev/null || exit 2; }
EVO=$TT/evolve
case "$HERE" in "$TT"/*) ;; *) echo "[env] running $TT (profile $TRL_PROFILE); this script was invoked from $HERE" >&2 ;; esac
# The training venv: the loop's interpreter, and the one daytona_revalidate
# and ./sandbox run in. TRL_VENV is the name the runbook and launch_9b.sh use;
# the ambient one wins, the profile's line is the default.
TRL_VENV=${TRL_VENV:-$(sed -n 's/^TRL_VENV=//p' "$PROFILE")}
[ -n "$TRL_VENV" ] || { echo "[env] set TRL_VENV (the training virtualenv) in the environment or in $PROFILE" >&2; return 2 2>/dev/null || exit 2; }
PY=$TRL_VENV/bin/python
# shellcheck source=../tmax/runbook/unit_name.sh
. "$TT/tmax/runbook/unit_name.sh"
UNIT=evolve-$(art_rl_unit_suffix "$TRL_BASE")
LOG=$TRL_BASE/evolution/loop.log
# Active rewrites work on node-local disk and publish into the root when done
# (evolve/rewrite_workspace.py). On a root on network or FUSE storage, working
# in place is slow and breaks outright where the mount lacks ftruncate (every
# ./sandbox call and semantic probe fails), so local is the default. Point it at
# a node-local disk if ~/.cache is not one; EVOLVE_WORK_ROOT=none works in place.
EVOLVE_WORK_ROOT=${EVOLVE_WORK_ROOT:-${XDG_CACHE_HOME:-$HOME/.cache}/art-rl/evolve_work/${UNIT#evolve-}}
if [ "$EVOLVE_WORK_ROOT" = none ]; then
  unset EVOLVE_WORK_ROOT
else
  case "$EVOLVE_WORK_ROOT" in /*) ;; *) echo "[env] EVOLVE_WORK_ROOT=$EVOLVE_WORK_ROOT must be absolute" >&2; return 2 2>/dev/null || exit 2 ;; esac
  mkdir -p "$EVOLVE_WORK_ROOT"
  export EVOLVE_WORK_ROOT
fi

# Without the daytona env, structural revalidation fails `no_docker`; without
# SYNTH_ENV_FILE the loop dies at startup with `no OPENAI_API_KEY`.
# shellcheck disable=SC1090
. ~/.config/daytona/env
: "${SYNTH_ENV_FILE:?set SYNTH_ENV_FILE to the env file holding the rewriter model credentials}"
export SYNTH_ENV_FILE
export TRL_PROFILE TRL_BASE TRL_VENV TRL_TT=$TT PYTHONPATH=$TT
# Optional rewriter preset path (explicit recipe flags win; unset or `none` loads none).
if [ -n "${EVOLVE_PRESET:-}" ] && [ "$EVOLVE_PRESET" != none ]; then
  [ -f "$EVOLVE_PRESET" ] || { echo "[env] EVOLVE_PRESET=$EVOLVE_PRESET not found" >&2; return 2 2>/dev/null || exit 2; }
  # shellcheck disable=SC1090
  . "$EVOLVE_PRESET"
  export EVOLVE_PRESET
fi
# Agentic retune with the full rollout records as files, no chat fallback; a
# vague hint level, since specific where-to-look hints teach hint-following.
# The easier arm defaults off. An explicit opt-in replays deferred 0/k signals.
export SWE_RETUNE_AGENT=${SWE_RETUNE_AGENT:-codex} SWE_SIMPLIFY_HINT=${SWE_SIMPLIFY_HINT:-vague}
export SWE_EVOLVE_SIMPLIFY=${SWE_EVOLVE_SIMPLIFY:-0}
# Default hardening follows student traces without an operator menu or declaration.
# Set to 1 before launch to restore the fixed shortlist.
export TT_DAYTONA_CPU TT_DAYTONA_MEM_GB TT_DAYTONA_DISK_GB
mkdir -p "$TRL_BASE/evolution"
