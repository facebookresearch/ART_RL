# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import os
import re
import shutil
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
        check=True,
        text=True,
        capture_output=True,
    ).stdout
    return dict(line.split("=", 1) for line in out.splitlines())


def test_unit_keeps_proxy_and_evolve_variables():
    kept = unit_env(
        [
            "HTTPS_PROXY=http://proxy:8080",
            "https_proxy=http://proxy:8080",
            "NO_PROXY=localhost",
            "no_proxy=localhost",
            "EVOLVE_WORK_ROOT=/local/work",
            "SSH_AUTH_SOCK=/tmp/agent",
        ]
    )
    assert kept["HTTPS_PROXY"] == '"http://proxy:8080"'
    assert kept["https_proxy"] == '"http://proxy:8080"'
    assert kept["NO_PROXY"] == kept["no_proxy"] == '"localhost"'
    assert kept["EVOLVE_WORK_ROOT"] == '"/local/work"'
    assert "SSH_AUTH_SOCK" not in kept


def sourced_env(tmp_path, **extra):
    """Source evolve_env.sh from a scratch checkout and return what it sets."""
    repo = Path(__file__).resolve().parents[2]
    checkout = tmp_path / "checkout"
    (checkout / "evolve").mkdir(parents=True)
    (checkout / "tmax/runbook/profiles").mkdir(parents=True)
    shutil.copy2(repo / "evolve/evolve_env.sh", checkout / "evolve")
    shutil.copy2(repo / "tmax/runbook/unit_name.sh", checkout / "tmax/runbook")
    (checkout / "tmax/runbook/profiles/t.env").write_text(f"TRL_TT={checkout}\n")
    root = tmp_path / "run" / "root"
    root.mkdir(parents=True)
    home = tmp_path / "home"
    (home / ".config/daytona").mkdir(parents=True)
    (home / ".config/daytona/env").write_text("DAYTONA_API_KEY=x\n")
    synth = tmp_path / "synth.env"
    synth.write_text("")
    env = {
        "PATH": os.environ["PATH"],
        "HOME": str(home),
        "TRL_PROFILE": "t",
        "TRL_BASE": str(root),
        "TRL_VENV": str(tmp_path / "venv"),
        "SYNTH_ENV_FILE": str(synth),
        "TT_DAYTONA_CPU": "1",
        "TT_DAYTONA_MEM_GB": "2",
        "TT_DAYTONA_DISK_GB": "10",
        **extra,
    }
    out = subprocess.run(
        [
            "bash",
            "-c",
            f'. "{checkout}/evolve/evolve_env.sh" && '
            'echo "UNIT=$UNIT" && echo "WORK=${EVOLVE_WORK_ROOT-<unset>}"',
        ],
        env=env,
        check=True,
        text=True,
        capture_output=True,
    ).stdout
    return dict(line.split("=", 1) for line in out.splitlines()), home


def test_work_root_defaults_to_node_local_cache(tmp_path):
    got, home = sourced_env(tmp_path)
    assert got["UNIT"].startswith("evolve-root-")
    suffix = got["UNIT"][len("evolve-") :]
    assert got["WORK"] == f"{home}/.cache/art-rl/evolve_work/{suffix}"
    assert Path(got["WORK"]).is_dir()


def test_work_root_explicit_value_and_opt_out(tmp_path):
    got, _ = sourced_env(tmp_path, EVOLVE_WORK_ROOT=str(tmp_path / "local"))
    assert got["WORK"] == str(tmp_path / "local")
    got, _ = sourced_env(tmp_path / "b", EVOLVE_WORK_ROOT="none")
    assert got["WORK"] == "<unset>"
