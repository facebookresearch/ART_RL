#!/usr/bin/env bash
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

set -u

readonly CF_RESULT_ROOT="/logs/verifier"
readonly CF_CTRF_FILE="${CF_RESULT_ROOT}/ctrf.json"
readonly CF_REWARD_FILE="${CF_RESULT_ROOT}/reward.txt"
mkdir -p "${CF_RESULT_ROOT}"

CF_UVX_BIN="$(command -v uvx 2>/dev/null || true)"
if [[ -z "${CF_UVX_BIN}" ]]; then
  readonly CF_BOOTSTRAP="/tmp/fixture-install-uv.sh"
  readonly CF_BIN_DIR="/tmp/fixture-uv-bin"
  if command -v curl >/dev/null 2>&1; then
    curl --fail --silent --show-error --location \
      "https://astral.sh/uv/0.9.5/install.sh" --output "${CF_BOOTSTRAP}"
  elif command -v python3 >/dev/null 2>&1; then
    python3 -c 'import sys; sys.path[:]=[p for p in sys.path if p not in ("",".")]; sys.path.append(__import__("os").getcwd()); import sys, urllib.request; open(sys.argv[1], "wb").write(urllib.request.urlopen(sys.argv[2]).read())' \
      "${CF_BOOTSTRAP}" "https://astral.sh/uv/0.9.5/install.sh"
  else
    printf '%s\n' 0 > "${CF_REWARD_FILE}"
    exit 127
  fi
  UV_INSTALL_DIR="${CF_BIN_DIR}" sh "${CF_BOOTSTRAP}"
  CF_UVX_BIN="${CF_BIN_DIR}/uvx"
fi

readonly CF_PYTHON_RELEASE="3.13"
readonly CF_PYTEST_PACKAGE="pytest==8.4.1"
readonly CF_CTRF_PACKAGE="pytest-json-ctrf==0.3.5"
"${CF_UVX_BIN}" \
  -w "${CF_CTRF_PACKAGE}" \
  -p "${CF_PYTHON_RELEASE}" \
  -w "${CF_PYTEST_PACKAGE}" \
  pytest /tests/test_outputs.py -q --ctrf "${CF_CTRF_FILE}"
CF_TEST_STATUS=$?

if (( CF_TEST_STATUS == 0 )); then
  printf '%s\n' 1 > "${CF_REWARD_FILE}"
else
  printf '%s\n' 0 > "${CF_REWARD_FILE}"
fi
exit "${CF_TEST_STATUS}"
