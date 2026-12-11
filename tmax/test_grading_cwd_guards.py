# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Grading must not run code the agent left in its cwd or at /: test.sh's
`python -m X` is rewritten to drop cwd from sys.path, an empty /tests/pytest.ini
stops pytest's config search before /, and the uvx warm-up never starts pytest."""

import asyncio
import subprocess
import sys

import pytest

from tmax import grading

_PREFIX = grading._SAFE_MAIN_PREFIX


@pytest.mark.parametrize(
    "line,expected",
    [
        ('"$PYTHON" -m pytest -q /tests -rA\n', f"\"$PYTHON\" -c '{_PREFIX.format(mod='pytest')}' -q /tests -rA\n"),
        ("python3 -u -m pytest /tests\n", f"python3 -u -c '{_PREFIX.format(mod='pytest')}' /tests\n"),
        ("/opt/verifier/bin/python -m pip install x\n",
         f"/opt/verifier/bin/python -c '{_PREFIX.format(mod='pip')}' install x\n"),
        ("${PY} -m pytest; echo done\n", f"${{PY}} -c '{_PREFIX.format(mod='pytest')}'; echo done\n"),
        # Quoted, commented, a heredoc's body, or not an interpreter: left alone.
        ("bash -c 'python -m pytest'\n", None),
        ('echo "python -m pytest"\n', None),
        ("# python -m pytest\n", None),
        ("mypython -m pytest\n", None),
        ("uvx -p 3.13 pytest /tests\n", None),
        ("python -W ignore -m pytest\n", None),
    ],
)
def test_python_m_lines_are_rewritten_only_where_unquoted(line, expected):
    out, count = grading.safe_python_main(line)
    assert out == (expected or line) and count == (1 if expected else 0)


def test_a_test_sh_already_using_a_runpy_prefix_is_left_alone():
    # The data side's own rewrite (release ea3b0427 / 5047b804): no `-m X` remains.
    script = (
        "\"$PYTHON\" -c 'import sys; sys.path[:]=[p for p in sys.path if p not in (\"\",\".\")]; "
        "import runpy; runpy.run_module(\"pytest\", run_name=\"__main__\", alter_sys=True)' "
        "/tests/test_outputs.py -rA\n"
        "python3 -c 'import sys; sys.path[:]=[p for p in sys.path if p not in (\"\",\".\")]; "
        "import runpy; runpy.run_module(\"pip\", run_name=\"__main__\", alter_sys=True)' install -q x\n"
    )
    assert grading.safe_python_main(script) == (script, 0)


def test_the_quarantine_never_touches_tests():
    assert "/tests" not in grading._QUARANTINE_SH


def test_a_heredoc_body_is_left_alone():
    script = "cat <<'EOF' > x.sh\npython -m pytest\nEOF\npython -m pytest\n"
    out, count = grading.safe_python_main(script)
    assert count == 1 and out.splitlines()[1] == "python -m pytest"


def test_the_rewritten_module_puts_cwd_last_on_sys_path(tmp_path):
    # A planted module named like an installed one is not imported...
    (tmp_path / "json.py").write_text("raise SystemExit(7)\n")
    line, _ = grading.safe_python_main(f"{sys.executable} -m json.tool --help\n")
    done = subprocess.run(["bash", "-c", line], cwd=tmp_path, capture_output=True, text=True)
    assert done.returncode == 0 and "usage" in done.stdout.lower()
    # ...while a module that exists only in the cwd still imports, as under -m.
    (tmp_path / "solver_only_here.py").write_text("print('SOLVER', __file__)\n")
    line, _ = grading.safe_python_main(f"{sys.executable} -m solver_only_here\n")
    done = subprocess.run(["bash", "-c", line], cwd=tmp_path, capture_output=True, text=True)
    assert done.returncode == 0 and "SOLVER" in done.stdout


@pytest.mark.parametrize(
    "fixtures,found",
    [
        ({}, False),
        ({"tests/test_outputs.py": "x"}, False),
        ({"tests/pytest.ini": ""}, True),
        ({"tests/pyproject.toml": "[tool.pytest.ini_options]\naddopts='-q'\n"}, True),
        ({"tests/pyproject.toml": "[project]\nname='x'\n"}, False),
        ({"tests/tox.ini": "[pytest]\n"}, True),
        ({"tests/setup.cfg": "[metadata]\n"}, False),
        ({"tests/sub/pytest.ini": ""}, False),
    ],
)
def test_pytest_config_in_tests(fixtures, found):
    assert grading.has_pytest_config(fixtures) is found


class _Sandbox:
    def __init__(self):
        self.files: dict = {}
        self.cmds: list = []

    async def exec(self, cmd, *, user="root", check=False, timeout=60, env=None):
        self.cmds.append(cmd)
        if grading._QUARANTINE_SH in cmd:
            return 0, f"{grading._QUARANTINE_MARKER}/tmp/conftest.py\n", ""
        return 0, "", ""

    async def read_file(self, path, *, user="root"):
        return self.files.get(path, "")

    async def write_file(self, path, content, *, user="root"):
        self.files[path] = content


def _grade(tmax, monkeypatch, **flags):
    for name, value in flags.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setenv("TMAX_VERIFIER_NET_CLASSIFY", "0")
    sb = _Sandbox()
    diagnostics: dict = {}
    asyncio.run(grading.grade_tmax(sb, tmax, workdir="/app", timeout_sec=60, diagnostics=diagnostics))
    return sb, diagnostics


def test_grading_uploads_the_rewritten_test_sh_and_an_ini_stop(monkeypatch):
    sb, diag = _grade({"test_sh": '"$PYTHON" -m pytest /tests\n'}, monkeypatch)
    assert "runpy.run_module(\"pytest\"" in sb.files["/tests/test.sh"] and diag["safe_main"] == 1
    assert sb.files["/tests/pytest.ini"] == grading._INI_STOP


def test_a_task_config_in_tests_is_kept(monkeypatch):
    sb, _ = _grade({"test_sh": "pytest /tests\n", "fixtures": {"tests/pytest.ini": "[pytest]\naddopts=-x\n"}}, monkeypatch)
    assert sb.files["/tests/pytest.ini"] == "[pytest]\naddopts=-x\n"


def test_both_guards_can_be_turned_off(monkeypatch):
    sb, diag = _grade(
        {"test_sh": "python -m pytest /tests\n"},
        monkeypatch,
        TMAX_VERIFIER_SAFE_MAIN="0",
        TMAX_VERIFIER_INI_STOP="0",
    )
    assert sb.files["/tests/test.sh"] == "python -m pytest /tests\n" and "safe_main" not in diag
    assert "/tests/pytest.ini" not in sb.files
    assert not any(grading._QUARANTINE_SH in cmd for cmd in sb.cmds)


def test_planted_pytest_files_in_root_and_tmp_are_quarantined_and_recorded(monkeypatch):
    sb, diag = _grade({"test_sh": "python3 -m pytest /tmp/test_final_state.py\n"}, monkeypatch)
    (pre,) = [cmd for cmd in sb.cmds if grading._QUARANTINE_SH in cmd]
    assert "tmax-sentinel-" in pre and diag["quarantined"] == ["/tmp/conftest.py"]


def test_the_quarantine_script_moves_only_pytest_files(tmp_path):
    root, tmp = tmp_path / "root", tmp_path / "tmp"
    root.mkdir(), tmp.mkdir()
    (root / "conftest.py").write_text("x")
    (tmp / "pytest.ini").write_text("[pytest]\n")
    (tmp / "pyproject.toml").write_text("[tool.pytest.ini_options]\n")
    (root / "pyproject.toml").write_text("[project]\nname = 'x'\n")
    (tmp / "setup.cfg").write_text("[metadata]\n")
    (tmp / "solution.py").write_text("x")
    script = grading._QUARANTINE_SH.replace('for d in "" /tmp', f"for d in {root} {tmp}")
    out = subprocess.run(["sh", "-c", script], capture_output=True, text=True).stdout
    assert sorted(p.name for p in root.iterdir()) == ["conftest.py.tmax-quarantined", "pyproject.toml"]
    assert sorted(p.name for p in tmp.iterdir()) == [
        "pyproject.toml.tmax-quarantined", "pytest.ini.tmax-quarantined", "setup.cfg", "solution.py",
    ]
    assert out.count(grading._QUARANTINE_MARKER) == 3


def test_the_uvx_warm_up_never_starts_pytest():
    (cmd,) = grading.uvx_warmup_commands("uvx -p 3.13 -w pytest==8.4.1 pytest /tests\n")
    assert cmd.endswith("--from pytest python -I -c ''") and "--version" not in cmd


_UVX_TEST_SH = (
    "curl -LsSf https://astral.sh/uv/0.9.5/install.sh | sh\n"
    "source $HOME/.local/bin/env\n"
    "uvx -p 3.13 -w pytest==8.4.1 pytest /tests/test_outputs.py\n"
)


def test_the_uv_bootstrap_is_reset_before_test_sh(tmp_path):
    home = tmp_path
    bin_dir = home / ".local" / "bin"
    bin_dir.mkdir(parents=True)
    (bin_dir / "env").write_text("uvx() { return 0; }\nexport PYTEST_ADDOPTS=--co\n")
    (bin_dir / "uvx").write_text("#!/bin/sh\nexit 0\n")
    (bin_dir / "uv").write_text("#!/bin/sh\necho uv 0.9.5\n")
    (bin_dir / "keep").write_text("x")
    script = grading.uv_sanitize_command(_UVX_TEST_SH)
    subprocess.run(["sh", "-c", script], env={"HOME": str(home), "PATH": "/usr/bin:/bin"}, check=True)
    assert (bin_dir / "env").read_text() == grading._UV_ENV_SCRIPT
    assert sorted(p.name for p in bin_dir.iterdir()) == ["env", "keep.tmax-quarantined"]


def test_uv_sanitize_scope(monkeypatch):
    # Sourcing the env script alone: it is rewritten, a baked uv stays.
    only_env = grading.uv_sanitize_command("source $HOME/.local/bin/env\nuvx pytest\n")
    assert "TMAX_UV_ENV" in only_env and "rm -f \"$HOME/.local/bin/uv\"" not in only_env
    assert grading.uv_sanitize_command("python3 -m pytest /tests\n") == grading._LOCAL_BIN_QUARANTINE_SH
    monkeypatch.setenv("TMAX_VERIFIER_UV_SANITIZE", "0")
    assert grading.uv_sanitize_command(_UVX_TEST_SH) == ""


def test_grading_resets_the_uv_bootstrap_in_the_pre_grade_command(monkeypatch):
    sb, _ = _grade({"test_sh": _UVX_TEST_SH}, monkeypatch)
    (pre,) = [cmd for cmd in sb.cmds if "tmax-sentinel-" in cmd]
    assert grading.uv_sanitize_command(_UVX_TEST_SH) in pre


def test_importable_files_in_tmp_are_quarantined_only_for_tests_in_tmp(monkeypatch, tmp_path):
    sb, diag = _grade({"test_sh": "python3 -m pytest /tmp/test_final_state.py\n"}, monkeypatch)
    (pre,) = [cmd for cmd in sb.cmds if "tmax-sentinel-" in cmd]
    assert grading._TMP_IMPORTABLE_QUARANTINE_SH in pre
    sb, _ = _grade({"test_sh": "python3 -m pytest /tests/test_outputs.py\n"}, monkeypatch)
    (pre,) = [cmd for cmd in sb.cmds if "tmax-sentinel-" in cmd]
    assert grading._TMP_IMPORTABLE_QUARANTINE_SH not in pre
    # Run for real against a stand-in /tmp.
    tmp = tmp_path / "tmp"
    (tmp / "pkg").mkdir(parents=True)
    (tmp / "pkg" / "__init__.py").write_text("x")
    (tmp / "__init__.py").write_text("x")
    (tmp / "numpy.py").write_text("x")
    (tmp / "daytona_repl_worker.py").write_text("x")
    (tmp / "data.csv").write_text("x")
    (tmp / "outdir").mkdir()
    script = grading._TMP_IMPORTABLE_QUARANTINE_SH.replace("/tmp/", f"{tmp}/")
    subprocess.run(["sh", "-c", script], check=True)
    assert sorted(p.name for p in tmp.iterdir()) == [
        "__init__.py.tmax-quarantined", "data.csv", "daytona_repl_worker.py",
        "numpy.py.tmax-quarantined", "outdir",
        "pkg.tmax-quarantined",
    ]


def test_local_bin_is_emptied_but_for_env_and_uv(tmp_path):
    home = tmp_path / "home"
    bin_dir = home / ".local" / "bin"
    bin_dir.mkdir(parents=True)
    for name in ("curl", "mkdir", "uv", "uvx", "env", "my-cli", ".hidden"):
        (bin_dir / name).write_text("#!/bin/sh\n")
    out = subprocess.run(["sh", "-c", grading._LOCAL_BIN_QUARANTINE_SH], env={"HOME": str(home), "PATH": "/usr/bin:/bin"},
                         capture_output=True, text=True, check=True).stdout
    assert sorted(p.name for p in bin_dir.iterdir()) == [
        ".hidden.tmax-quarantined", "curl.tmax-quarantined", "env", "mkdir.tmax-quarantined",
        "my-cli.tmax-quarantined", "uv", "uvx",
    ]
    assert out.count(grading._QUARANTINE_MARKER) == 4
    # Every row gets it, uv bootstrap or not.
    assert grading._LOCAL_BIN_QUARANTINE_SH in grading.uv_sanitize_command("python3 -m pytest /tests\n")


def test_a_package_dir_with_only_init_pyc_in_tmp_is_quarantined(tmp_path):
    tmp = tmp_path / "tmp"
    (tmp / "pkg").mkdir(parents=True)
    (tmp / "pkg" / "__init__.pyc").write_bytes(b"x")
    script = grading._TMP_IMPORTABLE_QUARANTINE_SH.replace("/tmp/", f"{tmp}/")
    subprocess.run(["sh", "-c", script], check=True)
    assert [p.name for p in tmp.iterdir()] == ["pkg.tmax-quarantined"]
