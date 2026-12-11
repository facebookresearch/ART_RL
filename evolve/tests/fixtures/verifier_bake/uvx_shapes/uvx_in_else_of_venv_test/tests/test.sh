#!/bin/bash
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# Install curl
apt-get update
apt-get install -y curl

# Install uv
curl -LsSf https://astral.sh/uv/0.9.5/install.sh | sh

source $HOME/.local/bin/env

# Check if we're in a valid working directory
if [ "$PWD" = "/" ]; then
    echo "Error: No working directory set. Please set a WORKDIR in your Dockerfile before running this script."
    exit 1
fi

# Use the image's virtual environment when it has one
if [ -d "/opt/venv" ]; then
    source /opt/venv/bin/activate
    pip install pytest==8.4.1 pytest-json-ctrf==0.3.5
    pytest --ctrf /logs/verifier/ctrf.json /tests/test_outputs.py -rA
else
    uvx \
      -p 3.12 \
      -w pytest==8.4.1 \
      -w pytest-json-ctrf==0.3.5 \
      pytest --ctrf /logs/verifier/ctrf.json /tests/test_outputs.py -rA
fi


if [ $? -eq 0 ]; then
  echo 1 > /logs/verifier/reward.txt
else
  echo 0 > /logs/verifier/reward.txt
fi
