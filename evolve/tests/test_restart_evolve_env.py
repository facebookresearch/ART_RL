# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import re
import subprocess
import sys
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "restart_evolve.sh"


def unit_env(env_lines):
    """Run restart_evolve.sh's environment filter on `env` output."""
    body = re.search(r"env \| python3 -c '(.*?)' >", SCRIPT.read_text(), re.S).group(1)
    out = subprocess.run(
        [sys.executable, "-c", body],
        input="\n".join(env_lines),
        check=True, text=True, capture_output=True,
    ).stdout
    return dict(line.split("=", 1) for line in out.splitlines())


def test_unit_keeps_proxy_and_evolve_variables():
    kept = unit_env([
        "HTTPS_PROXY=http://proxy:8080",
        "https_proxy=http://proxy:8080",
        "NO_PROXY=localhost",
        "no_proxy=localhost",
        "EVOLVE_WORK_ROOT=/local/work",
        "SSH_AUTH_SOCK=/tmp/agent",
    ])
    assert kept["HTTPS_PROXY"] == '"http://proxy:8080"'
    assert kept["https_proxy"] == '"http://proxy:8080"'
    assert kept["NO_PROXY"] == kept["no_proxy"] == '"localhost"'
    assert kept["EVOLVE_WORK_ROOT"] == '"/local/work"'
    assert "SSH_AUTH_SOCK" not in kept
