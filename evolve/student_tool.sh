#!/bin/bash
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# The author's student tool (student_tool.py, EVOLVE_STUDENT_TOOL=1): `./student help` lists the subcommands.
# evolve_ondella copies this file into the package as ./student; the caller exports EVOLVE_HARNESS_DIR (as for
# ./sandbox), with $HERE as the fallback for running the script in place.
set -uo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PY=${TRL_VENV_PY:-}
if [ -z "$PY" ]; then
    if [ -n "${TRL_VENV:-}" ] && [ -x "$TRL_VENV/bin/python" ]; then
        PY="$TRL_VENV/bin/python"
    else
        PY=$(command -v python3 || command -v python) || {
            echo "student: no python found (set TRL_VENV_PY or TRL_VENV)" >&2
            exit 3
        }
    fi
fi
exec "$PY" "${EVOLVE_HARNESS_DIR:-$HERE}/student_tool.py" --pkg "$HERE" "$@"
