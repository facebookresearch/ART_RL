# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Exercise the startup script without GPUs or real systemd services."""

import hashlib
import os
import shutil
import subprocess
from pathlib import Path

import pytest


def unit_suffix(root):
    resolved = os.path.realpath(root)
    digest = hashlib.sha256(resolved.encode()).hexdigest()[:8]
    return f"{os.path.basename(resolved)}-{digest}"


@pytest.fixture
def starter(tmp_path):
    source = Path(__file__).resolve().parents[2] / "tmax/runbook"
    checkout = tmp_path / "checkout"
    runbook = checkout / "tmax/runbook"
    runbook.mkdir(parents=True)
    for name in ("start.sh", "rltrain.env", "unit_name.sh"):
        shutil.copy2(source / name, runbook / name)
    (runbook / "profiles").mkdir()
    (runbook / "profiles/test.env").write_text(f"TRL_TT={checkout}\n")
    root = tmp_path / "experiment"
    suffix = unit_suffix(root)
    binaries = tmp_path / "tools"
    binaries.mkdir()

    def script(path, body):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("#!/usr/bin/env bash\nset -eu\n" + body)
        path.chmod(0o755)

    script(binaries / "sleep", "exit 0\n")
    script(
        binaries / "systemctl",
        """
echo "systemctl $*" >> "$TEST_TRACE"
case "$2" in
  show-environment) exit 0 ;;
  is-active) test -f "$TEST_STATE/${!#}" ;;
  stop) rm "$TEST_STATE/${!#}" ;;
esac
""",
    )
    script(
        binaries / "systemd-run",
        """
echo "systemd-run" >> "$TEST_TRACE"
if [ "${FAIL_TRAIN:-0}" = 1 ]; then exit 1; fi
touch "$TEST_STATE/train-$TEST_SUFFIX"
while [ "$1" != bash ]; do shift; done
"$@"
""",
    )
    script(
        runbook / "launch_9b.sh",
        """
echo "train ${1:-start} TB=$SWE_VAL_SAMPLES K=$SWE_TB2_VAL_K eval=$SWE_NUM_EVAL_GENERATORS" >> "$TEST_TRACE"
""",
    )
    script(
        checkout / "evolve/restart_evolve.sh",
        """
echo "evolve $*" >> "$TEST_TRACE"
touch "$TEST_STATE/evolve-$TEST_SUFFIX"
""",
    )
    (checkout / "backbone/torchtitan/core/torchtitan").mkdir(parents=True)
    for relative in ("venv/bin/python", "experiment/bin/codex", "experiment/bin/jq"):
        script(tmp_path / relative, "exit 0\n")
    for relative in (
        "model/config.json",
        "experiment/data/mix/live.jsonl",
        "tb.jsonl",
        "synth.env",
    ):
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("{}\n")
    config = tmp_path / "run.env"
    config.write_text(
        f"""TRL_PROFILE=test
TRL_BASE={root}
TRL_VENV={tmp_path}/venv
TRL_MODEL={tmp_path}/model
SWE_TB2_VAL_DATA={tmp_path}/tb.jsonl
SYNTH_ENV_FILE={tmp_path}/synth.env
TRL_CKPT_ROOT={tmp_path}/ckpt
RL_GPUS=0,1,2,3,4,5
SWE_VAL_SAMPLES=89
SWE_TB2_VAL_K=5
SWE_NUM_EVAL_GENERATORS=1
SWE_EVAL_GEN_DP=1
"""
    )
    state = tmp_path / "state"
    state.mkdir()
    trace = tmp_path / "trace"
    env = {
        **os.environ,
        "HOME": str(tmp_path),
        "PATH": f"{binaries}:{os.environ['PATH']}",
        "DAYTONA_API_KEY": "test-key",
        "TEST_TRACE": str(trace),
        "TEST_STATE": str(state),
        "TEST_SUFFIX": suffix,
    }

    def run(*args, **overrides):
        result = subprocess.run(
            ["bash", str(runbook / "start.sh"), str(config), *args],
            env={**env, **overrides},
            text=True,
            capture_output=True,
        )
        return result, trace.read_text()

    return run, state, suffix


def test_dry_run_starts_no_services(starter):
    run, _, _ = starter
    result, trace = run("--dry-run")
    assert result.returncode == 0, result.stderr
    assert "train --dry-run TB=89 K=5 eval=1" in trace
    assert "systemd-run" not in trace
    assert "evolve 2 120" not in trace


def test_start_passes_eval_config_to_trainer_and_starts_loop(starter):
    run, state, suffix = starter
    result, trace = run()
    assert result.returncode == 0, result.stderr
    assert "evolve 2 120" in trace
    assert "train start TB=89 K=5 eval=1" in trace
    assert (state / f"train-{suffix}").exists()


def test_existing_training_is_not_replaced(starter):
    run, state, suffix = starter
    (state / f"train-{suffix}").touch()
    result, trace = run()
    assert result.returncode == 2
    assert "already running" in result.stderr
    assert "systemd-run" not in trace


def test_failed_training_launch_stops_the_new_loop(starter):
    run, state, suffix = starter
    result, trace = run(FAIL_TRAIN="1")
    assert result.returncode == 1
    assert f"systemctl --user stop evolve-{suffix}" in trace
    assert not (state / f"evolve-{suffix}").exists()


def test_missing_checkpoint_root_is_refused_before_anything_starts(starter, tmp_path):
    run, state, suffix = starter
    config = tmp_path / "run.env"
    config.write_text(
        "".join(
            line
            for line in config.read_text().splitlines(True)
            if not line.startswith("TRL_CKPT_ROOT=")
        )
    )
    (tmp_path / "trace").touch()
    result, trace = run(TRL_CKPT_ROOT="", SWE_CKPT_FOLDER="", RL_RESUME_FROM="")
    assert result.returncode == 2
    assert "set TRL_CKPT_ROOT" in result.stderr
    assert trace == ""
    assert not (state / f"evolve-{suffix}").exists()


def test_missing_core_backbone_is_refused_before_the_loop_starts(starter, tmp_path):
    run, state, suffix = starter
    shutil.rmtree(tmp_path / "checkout/backbone/torchtitan/core/torchtitan")
    result, trace = run()
    assert result.returncode == 2
    assert "missing core TorchTitan" in result.stderr
    assert "evolve 2 120" not in trace
    assert not (state / f"evolve-{suffix}").exists()


def test_unit_suffix_tells_roots_with_one_basename_apart(tmp_path):
    helper = Path(__file__).resolve().parents[2] / "tmax/runbook/unit_name.sh"
    names = []
    for run in ("a", "b"):
        root = tmp_path / run / "root"
        root.mkdir(parents=True)
        out = subprocess.run(
            ["bash", "-c", f'. "{helper}"; art_rl_unit_suffix "$1"', "-", str(root)],
            check=True,
            text=True,
            capture_output=True,
        ).stdout
        assert out == unit_suffix(root)
        names.append(out)
    assert names[0] != names[1] and names[0].startswith("root-")
