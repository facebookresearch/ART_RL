#!/bin/bash
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

set -u

mkdir -p /logs/verifier

# Check if we're in a valid working directory
if [ "$PWD" = "/" ]; then
    echo "Error: No working directory set. Please set a WORKDIR in your Dockerfile before running this script."
    echo 0 > /logs/verifier/reward.txt
    exit 1
fi

if [ -x /opt/verifier/bin/python ]; then
  PYTHON=/opt/verifier/bin/python
elif command -v python3 >/dev/null 2>&1; then
  PYTHON=python3
elif command -v python >/dev/null 2>&1; then
  PYTHON=python
else
  echo "Error: no Python interpreter found. Use the TB2 verifier base image."
  echo 0 > /logs/verifier/reward.txt
  exit 1
fi

if ! "$PYTHON" -c "import sys; sys.path[:]=[p for p in sys.path if p not in ('','.')]; sys.path.append(__import__('os').getcwd()); import pytest" >/dev/null 2>&1; then
  echo "Error: pytest is not installed for $PYTHON. Use the TB2 verifier base image."
  echo 0 > /logs/verifier/reward.txt
  exit 1
fi

# Install a package the tests import if it is not already there
"$PYTHON" -c 'import sys; sys.path[:]=[p for p in sys.path if p not in ("",".")]; sys.path.append(__import__("os").getcwd()); import runpy; sys.argv[0]="pip"; runpy.run_module("pip", run_name="__main__", alter_sys=True)' install pyyaml==6.0.2 --quiet 2>/dev/null || true

"$PYTHON" -c 'import sys; sys.path[:]=[p for p in sys.path if p not in ("",".")]; sys.path.append(__import__("os").getcwd()); import runpy; sys.argv[0]="pytest"; runpy.run_module("pytest", run_name="__main__", alter_sys=True)' --ctrf /logs/verifier/ctrf.json /tests/test_outputs.py -rA

if [ $? -eq 0 ]; then
  echo 1 > /logs/verifier/reward.txt
else
  echo 0 > /logs/verifier/reward.txt
fi
