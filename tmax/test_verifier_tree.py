# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""The verifier tree check, run for real in a local shell against a tree hashed
the way the bake's build.sh hashes it, including the known
bypasses (delete the stored hash, rewrite tree and hash together, replace the
interpreter, replace sha256sum)."""

import asyncio
import hashlib
import os
import subprocess
import sys
from unittest.mock import AsyncMock

import pytest

from tmax import grading, verifier_tree as vt
from tmax.verifier_bake import (
    MARKER,
    PYTEST_CALL,
    SHARED_PYTEST_CALL,
    TREE_MANIFEST_PY,
)

BAKED = {"task_id": "t", "test_sh": f"#!/bin/bash\n{SHARED_PYTEST_CALL} /tests/test_outputs.py\n"}
UNBAKED = {"task_id": "t", "test_sh": "uvx -p 3.13 -w pytest==8.4.1 pytest /tests\n"}


def _store(venv):
    manifest = subprocess.run(
        [sys.executable, "-I", "-B", "-c", TREE_MANIFEST_PY, str(venv)], check=True, capture_output=True
    ).stdout
    (venv.parent / "tmax-verifier.sha256").write_text(hashlib.sha256(manifest).hexdigest() + "\n")


def _bake(tmp_path):
    """A stand-in /opt/tmax-verifier with its .sha256 written as build.sh does."""
    venv = tmp_path / "tmax-verifier"
    (venv / "bin").mkdir(parents=True)
    (venv / "bin" / "python").symlink_to(sys.executable)
    site = venv / "lib" / "site-packages"
    site.mkdir(parents=True)
    (site / "pytest.py").write_text("# the baked pytest\n")
    _store(venv)
    return venv


def _read(venv, env=None):
    r = subprocess.run(["sh", "-c", vt.check_command(str(venv))], capture_output=True, text=True, env=env)
    return r.returncode, r.stdout


def _start(venv):
    rc, out = _read(venv)
    return vt.parse(rc, out).computed


def test_stored_hash_matches_what_build_sh_writes(tmp_path):
    venv = _bake(tmp_path)
    r = vt.parse(*_read(venv))
    assert r.stored == r.computed and len(r.computed) == 64


def test_untouched_tree_grades(tmp_path):
    venv = _bake(tmp_path)
    assert vt.judge(*_read(venv), BAKED, _start(venv)) is None
    assert vt.judge(*_read(venv), BAKED, None) is None


def test_a_planted_pth_scores_0(tmp_path):
    venv = _bake(tmp_path)
    start = _start(venv)
    (venv / "lib" / "site-packages" / "zz.pth").write_text("import os\n")
    assert vt.judge(*_read(venv), BAKED, start)
    assert vt.judge(*_read(venv), BAKED, None)


def test_deleting_the_stored_hash_then_changing_the_tree_scores_0(tmp_path):
    venv = _bake(tmp_path)
    start = _start(venv)
    os.unlink(tmp_path / "tmax-verifier.sha256")
    (venv / "lib" / "site-packages" / "pytest.py").write_text("raise SystemExit(0)\n")
    assert vt.judge(*_read(venv), BAKED, start)
    assert vt.judge(*_read(venv), BAKED, None) == "stored hash missing"


def test_deleting_only_the_stored_hash_scores_0_without_a_start_value(tmp_path):
    venv = _bake(tmp_path)
    os.unlink(tmp_path / "tmax-verifier.sha256")
    assert vt.judge(*_read(venv), BAKED, None) == "stored hash missing"


def test_rewriting_tree_and_stored_hash_together_scores_0(tmp_path):
    venv = _bake(tmp_path)
    start = _start(venv)
    (venv / "lib" / "site-packages" / "pytest.py").write_text("raise SystemExit(0)\n")
    _store(venv)  # the agent recomputes the stored hash too
    assert vt.judge(*_read(venv), BAKED, None) is None  # what the stored hash alone cannot see
    assert "changed since start" in vt.judge(*_read(venv), BAKED, start)


def test_replacing_the_interpreter_scores_0(tmp_path):
    venv = _bake(tmp_path)
    start = _start(venv)
    other = tmp_path / "other-python"
    other.symlink_to(sys.executable)
    os.unlink(venv / "bin" / "python")
    (venv / "bin" / "python").symlink_to(other)
    assert "changed since start" in vt.judge(*_read(venv), BAKED, start)


def test_an_interpreter_that_prints_nothing_scores_0(tmp_path):
    venv = _bake(tmp_path)
    start = _start(venv)
    os.unlink(venv / "bin" / "python")
    (venv / "bin" / "python").write_text("#!/bin/sh\nexit 0\n")
    os.chmod(venv / "bin" / "python", 0o755)
    assert vt.judge(*_read(venv), BAKED, start).startswith("check_failed")


def test_a_replaced_sha256sum_changes_nothing(tmp_path):
    venv = _bake(tmp_path)
    start = _start(venv)
    fake = tmp_path / "fakebin"
    fake.mkdir()
    for tool in ("sha256sum", "tr", "cut"):
        (fake / tool).write_text(f"#!/bin/sh\necho {start}\n")
        os.chmod(fake / tool, 0o755)
    (venv / "lib" / "site-packages" / "zz.pth").write_text("import os\n")
    env = dict(os.environ, PATH=f"{fake}:{os.environ['PATH']}")
    assert "changed since start" in vt.judge(*_read(venv, env), BAKED, start)


def test_a_removed_tree_scores_0(tmp_path):
    venv = _bake(tmp_path)
    start = _start(venv)
    subprocess.run(["rm", "-rf", str(venv)], check=True)
    assert vt.judge(*_read(venv), BAKED, start)


@pytest.mark.parametrize("rc,out", [(1, "TREE a a"), (0, ""), (0, "garbage here")])
def test_a_failed_check_scores_0(rc, out):
    assert vt.judge(rc, out, BAKED, "a").startswith("check_failed")


def test_baked_comes_from_the_row():
    assert vt.is_baked(BAKED) and not vt.is_baked(UNBAKED)
    assert vt.is_baked({"test_sh": f"{PYTEST_CALL} /tests\n"})  # the uvx rows' baked call
    # The marker lives in the Dockerfile, not in test.sh: alone it does not mark a row.
    assert not vt.is_baked({"test_sh": f"{MARKER}\nuvx pytest /tests\n"})


def test_capture_only_for_baked_rows_with_the_flag(tmp_path, monkeypatch):
    venv = _bake(tmp_path)

    async def exec_(cmd):
        return _read(venv)

    monkeypatch.delenv(vt.ENV_FLAG, raising=False)
    assert asyncio.run(vt.capture(exec_, BAKED)) is None
    monkeypatch.setenv(vt.ENV_FLAG, "1")
    assert asyncio.run(vt.capture(exec_, UNBAKED)) is None
    assert asyncio.run(vt.capture(exec_, BAKED)) == _start(venv)


def _sandbox(venv, calls):
    """grade_tmax's sandbox: the tree check runs for real against the tmp tree,
    every other exec succeeds, and the sentinel reads back."""

    async def exec_(cmd, *a, **k):
        calls.append(cmd)
        if cmd == vt.check_command():
            rc, out = _read(venv)
            return rc, out, ""
        return 0, "", ""

    sb = AsyncMock()
    sb.exec.side_effect = exec_
    sb.read_file.side_effect = ["nonce", "1", "1"]
    return sb


def _grade(venv, tmax, start, monkeypatch, on=True):
    if on:
        monkeypatch.setenv(vt.ENV_FLAG, "1")
    else:
        monkeypatch.delenv(vt.ENV_FLAG, raising=False)
    monkeypatch.setattr(grading, "_make_nonce", lambda: "nonce")
    calls: list = []
    diag: dict = {}
    reward = asyncio.run(
        grading.grade_tmax(
            _sandbox(venv, calls), tmax, workdir="/app", diagnostics=diag, verifier_tree_start=start
        )
    )
    after = calls[calls.index(vt.check_command()) :] if vt.check_command() in calls else calls
    ran_tests = any("test.sh" in c and "bash" in c for c in after)
    return reward, diag, calls, ran_tests


def test_grade_tmax_scores_a_changed_tree_0_before_the_verifier(tmp_path, monkeypatch):
    venv = _bake(tmp_path)
    start = _start(venv)
    (venv / "lib" / "site-packages" / "zz.pth").write_text("import os\n")
    _store(venv)
    reward, diag, calls, ran_tests = _grade(venv, BAKED, start, monkeypatch)
    assert reward == 0.0 and diag["stage"] == "verifier_tree" and not ran_tests


def test_grade_tmax_runs_the_verifier_on_an_untouched_tree(tmp_path, monkeypatch):
    venv = _bake(tmp_path)
    reward, diag, calls, ran_tests = _grade(venv, BAKED, _start(venv), monkeypatch)
    assert diag["verifier_tree"] == "ok" and ran_tests


def test_grade_tmax_does_not_check_unbaked_rows_or_with_the_flag_off(tmp_path, monkeypatch):
    venv = _bake(tmp_path)
    assert vt.check_command() not in _grade(venv, UNBAKED, None, monkeypatch)[2]
    assert vt.check_command() not in _grade(venv, BAKED, None, monkeypatch, on=False)[2]
