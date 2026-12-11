# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""verifier_bake over the test.sh shapes the task corpus has, and its call from fold.

The packages under fixtures/verifier_bake/ are synthetic: environment/Dockerfile
and tests/test.sh of a generic task (plus tests/test_outputs.py where the tests'
own use of curl or uv matters), one package per test.sh shape. uvx_shapes/ holds
the release forms; hardened_shapes/ the hardened forms of a later data revision
(sys.path prefix, `export PATH=... && unset PYTEST_ADDOPTS PYTEST_PLUGINS`,
runpy pytest, an empty tests/pytest.ini).
"""

from __future__ import annotations

import difflib
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from tmax import grading, verifier_bake as vb

FIXTURES = Path(__file__).parent / "fixtures" / "verifier_bake"
PKGS = FIXTURES / "uvx_shapes"
STD = ("pytest", "pytest==8.4.1", "pytest-json-ctrf==0.3.5")

# task -> (python, requirements) when baked, or the skip reason's start.
EXPECTED = {
    # the common shape: apt curl, astral installer, source env, uvx -p 3.13
    "apt_curl_source_env": ("3.13", STD),
    # ensure_uv() function plus `if ! ensure_uv; then ... fi`
    "ensure_uv_function": ("3.13", STD),
    # values through readonly variables, uvx through "${CF_UVX_BIN}", -w before -p
    "readonly_vars_cf_uvx_bin": (
        "3.13",
        ("pytest", "pytest-json-ctrf==0.3.5", "pytest==8.4.1"),
    ),
    # installer in a retry loop
    "installer_retry_loop": ("3.13", STD),
    # `source env || export PATH=...`
    "source_env_or_export_path": ("3.13", STD),
    # --index / --index-strategy, Python 3.11, torch
    "index_options_py311": ("3.11", None),
    # apt installs more than curl: the update and the install stay
    "apt_installs_more_than_curl": ("3.13", STD),
    # uvx only in the else branch of an /opt/venv test
    "uvx_in_else_of_venv_test": ("3.12", STD),
    # pytest path through "$TEST_PATH"
    "pytest_path_variable": ("3.13", STD),
    # unpinned -w numpy -w scipy, Python 3.12
    "unpinned_withs_py312": ("3.12", STD + ("numpy", "scipy")),
    # tests curl a local server; the image installs curl itself
    "tests_curl_image_has_curl": ("3.13", STD),
    # tests curl, and only test.sh's apt step would install it
    "tests_curl_only_bootstrap_installs": "the tests use curl",
    # uvx inside an if/else with a fallback
    "uvx_if_else_fallback": "test.sh line not recognised",
    # grades with the image's own pytest
    "image_pytest_no_uvx": "test.sh runs no uvx pytest call",
    # the TB2 verifier base image: grades with the solver-shared /opt/verifier
    "shared_opt_verifier": "shared",
    # the tests run `uv sync` / `uv run` themselves
    "tests_run_uv": "the tests run uv themselves",
    # uv pip install --system beside uvx
    "uv_pip_system_beside_uvx": "test.sh line not recognised",
}


def fake_lock(req: vb.Request) -> str:
    names = [re.split(r"[\[<>=!~ ;]", r, maxsplit=1)[0] for r in req.requirements]
    pins = {}
    for r in req.requirements:
        m = re.match(r"([\w.-]+)==(\S+)", r)
        if m:
            pins[m.group(1)] = m.group(2)
    return "".join(
        f"{n}=={pins.get(n, '1.0')} \\\n    --hash=sha256:{'0' * 64}\n"
        for n in dict.fromkeys(names)
    )


def _copy(task: str, tmp_path: Path) -> Path:
    dst = tmp_path / task
    shutil.copytree(PKGS / task, dst)
    return dst


def test_every_fixture_has_an_expectation():
    assert sorted(p.name for p in PKGS.iterdir()) == sorted(EXPECTED)


@pytest.mark.parametrize("task", sorted(EXPECTED))
def test_outcome(task):
    want = EXPECTED[task]
    got = vb.plan(PKGS / task)
    if want == "shared":
        assert isinstance(got, vb.Plan) and got.mode == "shared" and got.request is None, got
        return
    if isinstance(want, str):
        assert isinstance(got, vb.Skip), got
        assert got.reason.startswith(want), got.reason
        return
    assert isinstance(got, vb.Plan), got
    python, reqs = want
    assert got.request.uv_version == "0.9.5"
    assert got.request.python == python
    if reqs is not None:
        assert got.request.requirements == reqs


def test_index_options_travel():
    p = vb.plan(PKGS / "index_options_py311")
    assert p.request.index_args == (
        "--index", "https://download.pytorch.org/whl/cpu",
        "--index-strategy", "unsafe-best-match",
    )
    assert p.request.requirements[0] == "pytest" and "pytest==8.4.1" in p.request.requirements
    assert "torch==2.2.0" in p.request.requirements
    args = p.request.resolver_args()
    assert args[:2] == ["--default-index", vb.INDEX_URL]
    assert args[2:] == list(p.request.index_args)


def _bakeable():
    return sorted(t for t, w in EXPECTED.items() if not isinstance(w, str))


def _shared():
    return sorted(t for t, w in EXPECTED.items() if w == "shared")


@pytest.mark.parametrize("task", _bakeable())
def test_rewrite_only_removes_bootstrap_and_swaps_the_call(task):
    """Every line test.sh loses is uv bootstrap or the uvx call; the only line
    it gains is the baked call, with the pytest arguments as they were."""
    old = (PKGS / task / "tests/test.sh").read_text()
    p = vb.plan(PKGS / task)
    new = p.test_sh
    added, dropped = [], []
    for line in difflib.ndiff(old.splitlines(), new.splitlines()):
        if line.startswith("+ "):
            added.append(line[2:])
        elif line.startswith("- "):
            dropped.append(line[2:])
    assert added and all(vb.PYTEST_CALL in a for a in added), added
    for d in dropped:
        s = d.strip()
        assert (
            vb._BOOTSTRAP_RE.fullmatch(s)
            or re.search(r"(?i)uvx|^-[pw] |^--(index|index-strategy) |^pytest ", s)
        ), d
    # The pytest arguments, character for character: what followed each uvx
    # call on its line follows the baked call.
    after_old = [
        old[old.index(call) + len(call):].split("\n", 1)[0] for call in p.uvx_calls
    ]
    after_new = [x.split(vb.PYTEST_CALL, 1)[1] for x in new.splitlines() if vb.PYTEST_CALL in x]
    assert after_old == after_new
    assert ("--ctrf" in old) == ("--ctrf" in new)


@pytest.mark.parametrize("task", _bakeable() + _shared())
def test_rewritten_script_parses_and_leaves_no_download(task):
    new = vb.plan(PKGS / task).test_sh
    r = subprocess.run(["bash", "-n"], input=new, text=True, capture_output=True)
    assert r.returncode == 0, r.stderr
    # The harness's own prestage reads nothing to fetch from it.
    assert grading.uv_prestage_version(new) is None
    assert grading.uv_python_requests(new) == []
    assert not re.search(r"\buvx?\b|astral\.sh", vb._code_text(new))
    # uvx rows: the grading env's bin first on PATH for the pytest command only,
    # as uvx put it; shared rows: PATH untouched
    prefixed = new.count('PATH="/opt/tmax-verifier/bin:$PATH" ')
    assert prefixed == (1 if vb.plan(PKGS / task).mode == "uvx" else 0)


def test_apt_update_stays_when_an_install_stays():
    new = vb.plan(PKGS / "apt_installs_more_than_curl").test_sh
    assert "apt-get update" in new and "apt-get install -y curl wget unzip" in new
    p = vb.plan(PKGS / "apt_curl_source_env")
    assert "apt-get" not in p.test_sh and p.residual_network == []
    assert vb.plan(PKGS / "apt_installs_more_than_curl").residual_network == [
        "apt-get update",
        "apt-get install -y curl wget unzip",
    ]


def test_ctrf_and_args_preserved_exactly():
    p = vb.plan(PKGS / "apt_curl_source_env")
    assert (
        f"{vb.PYTEST_CALL} --ctrf /logs/verifier/ctrf.json /tests/test_outputs.py -rA"
        in p.test_sh.splitlines()
    )
    p = vb.plan(PKGS / "readonly_vars_cf_uvx_bin")
    assert (
        f'{vb.PYTEST_CALL} /tests/test_outputs.py -q --ctrf "${{CF_CTRF_FILE}}"'
        in p.test_sh.splitlines()
    )
    assert 'readonly CF_CTRF_FILE="${CF_RESULT_ROOT}/ctrf.json"' in p.test_sh


def test_bake_files_and_dockerfile(tmp_path):
    pkg = _copy("unpinned_withs_py312", tmp_path)
    result = vb.bake(pkg, lock=fake_lock)
    assert result.status == "baked", result.reason
    files = result.files
    assert set(files) == {
        "environment/Dockerfile",
        "tests/test.sh",
        "environment/verifier/requirements.lock",
        "environment/verifier/tree_manifest.py",
        "environment/verifier/manifest.json",
        "environment/verifier/build.sh",
    }
    assert files["environment/verifier/build.sh"] == vb.BUILD_SH
    df = files["environment/Dockerfile"]
    original = (pkg / "environment/Dockerfile").read_text()
    assert df.startswith(original.rstrip("\n"))
    tail = df[len(original.rstrip("\n")):]
    assert vb.MARKER in tail
    assert f"COPY --from=ghcr.io/astral-sh/uv:{vb.BUILD_UV} /uv /opt/tmax-verifier-build/uv" in tail
    assert "COPY --from=ghcr.io/astral-sh/uv:0.9.5 /uv /opt/tmax-verifier-build/uv-pinned" in tail
    assert (
        "COPY verifier/requirements.lock verifier/tree_manifest.py verifier/build.sh "
        "/opt/tmax-verifier-build/" in tail
    )
    assert (
        "RUN sh /opt/tmax-verifier-build/build.sh uvx 3.12 --default-index https://pypi.org/simple"
        in tail
    )
    assert "/opt/verifier" not in tail.replace("/opt/tmax-verifier", "")
    # Nothing lands on PATH or changes the agent's environment.
    assert not re.search(r"(?m)^\s*(ENV|WORKDIR|ENTRYPOINT|CMD|USER)\b", tail)
    m = json.loads(files["environment/verifier/manifest.json"])
    assert m["mode"] == "uvx" and m["venv"] == "/opt/tmax-verifier"
    assert m["tree_sha256"] == "/opt/tmax-verifier.sha256"
    assert m["python_request"] == "3.12"
    assert m["requirements"] == list(STD + ("numpy", "scipy"))
    assert m["versions"] == {
        "pytest": "8.4.1", "pytest-json-ctrf": "0.3.5", "numpy": "1.0", "scipy": "1.0"
    }
    assert files["environment/verifier/tree_manifest.py"] == vb.TREE_MANIFEST_PY


def test_build_context_and_row_carry_the_bake(tmp_path):
    """The row builder ships the lock and script as build context and puts the
    manifest on the row for the harness."""
    from tmax import prepare_rts_data as prd

    pkg = _copy("apt_curl_source_env", tmp_path)
    (pkg / "instruction.md").write_text("do the task\n")
    (pkg / "environment/files").mkdir()
    (pkg / "environment/files/data_generator.py").write_text("print(1)\n")
    vb.write(pkg, vb.bake(pkg, lock=fake_lock))
    row, why = prd._to_row(str(pkg))
    assert row is not None, why
    md = row["metadata"]
    assert set(md["build_context"]) >= {
        "verifier/requirements.lock", "verifier/tree_manifest.py"
    }
    assert md["tmax"]["verifier_bake"]["venv"] == "/opt/tmax-verifier"
    assert "verifier/build.sh" in md["build_context"]
    assert vb.PYTEST_CALL in md["tmax"]["test_sh"]


def test_non_root_final_user_is_restored(tmp_path):
    pkg = _copy("apt_curl_source_env", tmp_path)
    df = pkg / "environment/Dockerfile"
    df.write_text(df.read_text() + "USER app\n")
    tail = vb.bake(pkg, lock=fake_lock).files["environment/Dockerfile"].split(vb.MARKER)[1]
    lines = [x for x in tail.splitlines() if x.startswith("USER")]
    assert lines == ["USER root", "USER app"]


def test_bake_is_idempotent(tmp_path):
    pkg = _copy("apt_curl_source_env", tmp_path)
    vb.write(pkg, vb.bake(pkg, lock=fake_lock))
    again = vb.bake(pkg, lock=lambda r: pytest.fail("resolved twice"))
    assert again.status == "already_baked"
    # A later rewrite that put uvx back is left alone, not half-baked.
    (pkg / "tests/test.sh").write_text((PKGS / "apt_curl_source_env/tests/test.sh").read_text())
    assert vb.bake(pkg, lock=fake_lock).status == "skipped"


def test_resolution_failure_leaves_the_package(tmp_path):
    pkg = _copy("apt_curl_source_env", tmp_path)

    def boom(req):
        raise RuntimeError("index unreachable")

    r = vb.bake(pkg, lock=boom)
    assert r.status == "skipped" and "index unreachable" in r.reason and not r.files


def test_tree_manifest_sees_every_kind_of_change(tmp_path):
    ns: dict = {}
    exec(compile(vb.TREE_MANIFEST_PY, "tree_manifest", "exec"), ns)
    root = tmp_path / "verifier"
    (root / "bin").mkdir(parents=True)
    (root / "lib/site").mkdir(parents=True)
    (root / "lib/site/mod.py").write_text("x = 1\n")
    (root / "bin/python3.13").write_text("ELF")
    os.symlink("python3.13", root / "bin/python")
    base = ns["manifest"](str(root))
    assert base == ns["manifest"](str(root))
    assert b"L python3.13 bin/python\n" in base

    (root / "lib/site/mod.py").write_text("x = 2\n")
    assert ns["manifest"](str(root)) != base
    (root / "lib/site/mod.py").write_text("x = 1\n")
    assert ns["manifest"](str(root)) == base
    (root / "lib/site/mod.py").chmod(0o666)
    assert ns["manifest"](str(root)) != base
    (root / "lib/site/mod.py").chmod(0o644)
    (root / "lib/site/sitecustomize.py").write_text("")
    assert ns["manifest"](str(root)) != base
    (root / "lib/site/sitecustomize.py").unlink()
    os.remove(root / "bin/python")
    os.symlink("/usr/bin/python3", root / "bin/python")
    assert ns["manifest"](str(root)) != base


def test_fold_bakes_only_with_the_flag(tmp_path, monkeypatch):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import evolve_ondella as od

    pkg = _copy("apt_curl_source_env", tmp_path)
    monkeypatch.setattr(od, "candidate_row", lambda package, row, meta: {
        "test_sh": (Path(package) / "tests/test.sh").read_text()
    })
    monkeypatch.setattr(vb, "uv_lock", lambda req, uv="uv": fake_lock(req))
    monkeypatch.setattr(od, "strip_harness", lambda p: None)
    monkeypatch.setattr(od, "_keep_author_notes", lambda p: None)
    line = json.dumps({"metadata": {}})

    monkeypatch.delenv("EVOLVE_VERIFIER_BAKE", raising=False)
    meta = {"task": "t"}
    row = od._prepare_fold_row(pkg, line, meta, {})
    assert "uvx" in row["test_sh"] and "verifier_bake" not in meta
    assert not (pkg / "environment/verifier").exists()

    monkeypatch.setenv("EVOLVE_VERIFIER_BAKE", "1")
    row = od._prepare_fold_row(pkg, line, meta, {})
    assert vb.PYTEST_CALL in row["test_sh"]
    assert meta["verifier_bake"] == {"status": "baked", "reason": ""}
    assert (pkg / "environment/verifier/manifest.json").is_file()


def test_shared_rewrite_grades_with_the_copy():
    """A TB2-base row: the call and the PYTHON choice move to the baked copy,
    PATH is left as the image set it, and nothing names /opt/verifier."""
    task = "shared_opt_verifier"
    old = (PKGS / task / "tests/test.sh").read_text()
    p = vb.plan(PKGS / task)
    assert p.mode == "shared"
    assert (
        f"{vb.SHARED_PYTEST_CALL} --ctrf /logs/verifier/ctrf.json /tests/test_outputs.py -rA"
        in p.test_sh.splitlines()
    )
    assert 'PATH="' not in p.test_sh
    assert "if [ -x /opt/tmax-verifier/bin/python ]; then" in p.test_sh
    assert "  PYTHON=/opt/tmax-verifier/bin/python" in p.test_sh
    assert "/opt/verifier/" not in p.test_sh
    changed = [
        (a, b) for a, b in zip(old.splitlines(), p.test_sh.splitlines()) if a != b
    ]
    assert len(old.splitlines()) == len(p.test_sh.splitlines()) and len(changed) == 3
    assert vb.test_sh_is_baked(p.test_sh)


def test_shared_bake_files_and_dockerfile(tmp_path):
    pkg = _copy("shared_opt_verifier", tmp_path)
    r = vb.bake(pkg, lock=lambda req: pytest.fail("shared mode resolves nothing"))
    assert r.status == "baked", r.reason
    assert "environment/verifier/requirements.lock" not in r.files
    tail = r.files["environment/Dockerfile"].split(vb.MARKER)[1]
    assert "COPY verifier/tree_manifest.py verifier/build.sh /opt/tmax-verifier-build/" in tail
    assert "RUN sh /opt/tmax-verifier-build/build.sh shared" in tail
    m = r.manifest
    assert m["mode"] == "shared" and m["copied_from"] == "/opt/verifier"
    assert m["pytest_call"] == vb.SHARED_PYTEST_CALL and m["python_request"] is None
    # The solver's own /opt/verifier and /opt/agent stay as they were.
    assert r.files["environment/Dockerfile"].startswith(
        (pkg / "environment/Dockerfile").read_text().rstrip("\n")
    )
    vb.write(pkg, r)
    assert vb.bake(pkg).status == "already_baked"


@pytest.mark.parametrize(
    "script, reason",
    [
        ('PYTHON=python3\n"$PYTHON" -m pytest /tests/test_outputs.py\n', "test.sh's PYTHON"),
        ("/usr/bin/python3 -m pytest /tests\n", "test.sh runs no pytest call on /opt/verifier"),
        (
            "PYTHON=/opt/verifier/bin/python\n\"$PYTHON\" -m pytest /tests\n"
            "/opt/verifier/bin/pip list\n",
            "test.sh line names /opt/verifier another way",
        ),
        (
            "PYTHON=/opt/verifier/bin/python\n\"$PYTHON\" -m pytest /tests\nuv pip list\n",
            "test.sh runs uv beside",
        ),
    ],
)
def test_shared_rewrite_leaves_other_shapes(script, reason):
    got = vb.rewrite_shared_test_sh("#!/bin/bash\n" + script)
    assert isinstance(got, vb.Skip) and got.reason.startswith(reason), got


def test_v1_bake_is_not_taken_for_a_shared_image(tmp_path):
    pkg = _copy("apt_curl_source_env", tmp_path)
    df = pkg / "environment/Dockerfile"
    df.write_text(df.read_text() + "\n# tmax verifier_bake v1\nRUN true /opt/verifier\n")
    assert vb.plan(pkg).reason.startswith("the package was baked by an older verifier_bake")


# --------------------------------------------------------------------------
# build.sh, with uv and the image's interpreters stubbed (nothing is built)
# --------------------------------------------------------------------------

_STUB_UV = """#!/bin/sh
# Like uv: the interpreter lands inside the venv's directory, and `uv venv`
# refuses a directory that exists unless told --allow-existing.
echo "${0##*/} $*" >> "$LOG"
for a in "$@"; do last=$a; done
case "$1 $2" in
  "python install")
    [ "${UV_PYTHON_DOWNLOADS:-}" = never ] && exit 1
    case " $FAIL " in *" $last "*) exit 1 ;; esac
    mkdir -p "$UV_PYTHON_INSTALL_DIR" ;;
  "venv --python") [ -e "$last" ] && exit 2 ;;
  "venv --allow-existing")
    mkdir -p "$last/bin" "$last/site"
    printf '#!/bin/sh\ncase "$*" in *pytest11*) echo "-p stub_plugin" ;; *purelib*) echo %s ;; *) exec %s "$@" ;; esac\n' \
      "$last/site" "$REAL_PY" > "$last/bin/python"
    chmod +x "$last/bin/python" ;;
  "pip freeze") echo "pytest==8.4.1"; echo "pluggy==1.6.0" ;;
esac
"""


def _run_build(tmp_path, mode_args, image_pythons, fail="", build_sh=None):
    """build.sh with its /opt paths moved under tmp_path; image_pythons is
    [(dir name, executable name, version printed)]; returns the uv calls."""
    root = tmp_path / "opt"
    script = (build_sh or vb.BUILD_SH).replace("/opt/", f"{root}/")
    build = root / "tmax-verifier-build"
    build.mkdir(parents=True)
    (build / "build.sh").write_text(script)
    (build / "tree_manifest.py").write_text(vb.TREE_MANIFEST_PY)
    for uv in ("uv", "uv-pinned"):
        (build / uv).write_text(_STUB_UV)
        (build / uv).chmod(0o755)
    tools = tmp_path / "tools"
    tools.mkdir()
    for name in ("sh", "cut", "cat", "chmod", "rm", "mkdir", "ln", "echo", "env", "sed", "cp", "grep"):
        src = shutil.which(name)
        assert src, name
        os.symlink(src, tools / name)
    (tools / "chown").write_text("#!/bin/sh\nexit 0\n")
    (tools / "chown").chmod(0o755)
    dirs = []
    for d, name, version in image_pythons:
        dd = tmp_path / d
        dd.mkdir(exist_ok=True)
        (dd / name).write_text(f"#!/bin/sh\necho '{version}'\n")
        (dd / name).chmod(0o755)
        if str(dd) not in dirs:
            dirs.append(str(dd))
    log = tmp_path / "uv.log"
    env = {
        "PATH": ":".join(dirs + [str(tools)]),
        "LOG": str(log),
        "FAIL": fail,
        "REAL_PY": sys.executable,
        "UV_PYTHON_DOWNLOADS": "never",  # as the TB2 base image sets it
    }
    r = subprocess.run(
        [str(tools / "sh"), str(build / "build.sh"), *mode_args],
        env=env, capture_output=True, text=True,
    )
    assert r.returncode == 0, r.stdout + r.stderr
    assert (root / "tmax-verifier.sha256").is_file() and not build.exists()
    return log.read_text().splitlines()


def _installed(calls):
    """(uv, version) of every interpreter install, in order."""
    return [(c.split()[0], c.split()[-1]) for c in calls if c.split()[1:3] == ["python", "install"]]


def _uv(calls):
    return [c.split(" ", 1)[1] for c in calls if c.startswith("uv ")]


def test_build_takes_the_image_python_patch(tmp_path):
    calls = _run_build(tmp_path, ["uvx", "3.13", "--default-index", vb.INDEX_URL],
                       [("usr-bin", "python3", "3.13.18")])
    assert _installed(calls) == [("uv", "3.13.18")]
    assert any(c.startswith("venv --allow-existing --python 3.13.18 ") for c in _uv(calls))
    assert any(
        c.startswith("pip sync") and "--require-hashes" in c and vb.INDEX_URL in c for c in _uv(calls)
    )


def test_build_follows_uvs_path_order(tmp_path):
    # python3 in the first directory is the wrong minor; uvx moves on and takes
    # python3.12 from the next one.
    calls = _run_build(tmp_path, ["uvx", "3.12"],
                       [("a", "python3", "3.13.5"), ("b", "python3.12", "3.12.3")])
    assert _installed(calls) == [("uv", "3.12.3")]


@pytest.mark.parametrize(
    "image, request_",
    [
        ([("a", "python3", "3.12.3")], "3.13"),  # no 3.13 in the image: uvx downloads
        ([("a", "python3", "")], "3.13"),  # not CPython
        ([], "3.13"),  # no Python at all
        ([("a", "python3", "3.12.3")], "3.12.4"),  # a patch request the image misses
    ],
)
def test_build_keeps_the_request_without_a_matching_image_python(tmp_path, image, request_):
    # uvx's own download: test.sh's pinned uv picks the patch, not the build uv.
    calls = _run_build(tmp_path, ["uvx", request_], image)
    assert _installed(calls) == [("uv-pinned", request_)]
    assert any(c.startswith(f"venv --allow-existing --python {request_} ") for c in _uv(calls))


def test_build_falls_back_when_the_patch_has_no_build(tmp_path):
    calls = _run_build(tmp_path, ["uvx", "3.11"], [("a", "python3", "3.11.99")], fail="3.11.99")
    assert _installed(calls) == [("uv", "3.11.99"), ("uv-pinned", "3.11")]


def _shared_venv(tmp_path, pth=""):
    """A stand-in /opt/verifier: its python prints 3.13.9, or its
    site-packages directory when asked for purelib."""
    root = tmp_path / "opt/verifier"
    site = root / "lib/python3.13/site-packages"
    (site / "torch").mkdir(parents=True)
    (site / "torch/__init__.py").write_text("version = '2.5.1+cpu'\n")
    (site / "_virtualenv.pth").write_text("import _virtualenv\n" + pth)
    (root / "bin").mkdir()
    (root / "bin/python").write_text(
        f'#!/bin/sh\ncase "$*" in *purelib*) echo {site} ;; *) echo 3.13.9 ;; esac\n'
    )
    (root / "bin/python").chmod(0o755)
    return root


def test_build_shared_copies_opt_verifier(tmp_path):
    shared = _shared_venv(tmp_path)
    calls = _run_build(tmp_path, ["shared"], [])
    assert calls[0] == f"uv pip freeze --python {shared}/bin/python"
    assert _installed(calls) == [("uv", "3.13.9")]
    assert not any(c.startswith("pip sync") for c in _uv(calls))
    site = tmp_path / "opt/tmax-verifier/site"
    assert (site / "torch/__init__.py").read_text() == "version = '2.5.1+cpu'\n"
    # The workspace and the solver's site-packages come after the copy's own.
    assert (site / "zz_tmax_verifier_fallthrough.pth").read_text() == (
        "import sys, os; sys.path.append(os.getcwd()); "
        f'sys.path.append("{shared}/lib/python3.13/site-packages")\n'
    )


def test_build_shared_no_fallthrough_keeps_only_the_workspace(tmp_path):
    _shared_venv(tmp_path)
    _run_build(tmp_path, ["shared"], [], build_sh=vb.BUILD_SH_NO_FALLTHROUGH)
    site = tmp_path / "opt/tmax-verifier/site"
    assert (site / "torch/__init__.py").is_file()  # still a copy of /opt/verifier
    assert (site / "zz_tmax_verifier_fallthrough.pth").read_text() == (
        "import sys, os; sys.path.append(os.getcwd())\n"
    )


def test_no_fallthrough_flag_only_changes_shared_bakes(tmp_path, monkeypatch):
    shared = _copy("shared_opt_verifier", tmp_path / "s")
    monkeypatch.delenv(vb.NO_FALLTHROUGH_ENV, raising=False)
    off = vb.bake(shared, lock=lambda req: pytest.fail("shared mode resolves nothing"))
    assert off.files["environment/verifier/build.sh"] == vb.BUILD_SH
    assert off.manifest["build_script_sha256"] == hashlib.sha256(vb.BUILD_SH.encode()).hexdigest()
    assert "fallthrough_live_site" not in off.manifest
    monkeypatch.setenv(vb.NO_FALLTHROUGH_ENV, "1")
    on = vb.bake(shared, lock=lambda req: pytest.fail("shared mode resolves nothing"))
    assert on.files["environment/verifier/build.sh"] == vb.BUILD_SH_NO_FALLTHROUGH
    assert on.manifest["build_script_sha256"] == hashlib.sha256(vb.BUILD_SH_NO_FALLTHROUGH.encode()).hexdigest()
    assert on.manifest["fallthrough_live_site"] is False
    assert vb.build_script(vb.Request.__new__(vb.Request)) == vb.BUILD_SH  # uvx mode never changes


def test_build_shared_refuses_a_path_pth(tmp_path):
    _shared_venv(tmp_path, pth="/app/src\n")
    with pytest.raises(AssertionError, match=r"a \.pth in \S*/opt/verifier names a path"):
        _run_build(tmp_path, ["shared"], [])


# --------------------------------------------------------------------------
# The hardened test.sh forms of a later data revision (tests/test.sh,
# environment/Dockerfile, tests/pytest.ini), synthetic like the ones above
# --------------------------------------------------------------------------

PKGS_HARDENED = FIXTURES / "hardened_shapes"
EXPECTED_HARDENED = {
    # `export PATH="$HOME/.local/bin:$PATH" && unset PYTEST_ADDOPTS PYTEST_PLUGINS`
    "apt_curl_path_unset": "uvx",
    # the same inside ensure_uv(), under `if [ -f "$HOME/.local/bin/env" ]`
    "ensure_uv_function_path_unset": "uvx",
    # CF bootstrap whose python3 -c download carries the sys.path prefix
    "readonly_vars_syspath_prefix": "uvx",
    # `if [ ! -f "$HOME/.local/bin/uv" ]; then` around the installer
    "installer_under_uv_file_test": "uvx",
    # `... && unset ... || export PATH="$HOME/.cargo/bin:$PATH" && unset ...`
    "path_unset_or_cargo_path_unset": "uvx",
    # `export PATH="$HOME/.cargo/bin:$PATH" && unset ...`
    "cargo_path_unset": "uvx",
    # `... && unset ... || export PATH="$HOME/.local/bin:$PATH"`
    "path_unset_or_export_path": "uvx",
    # TEST_DIR="/tests"
    "test_dir_variable": "uvx",
    # uvx inside an if/else with a fallback: still not converted
    "uvx_if_else_fallback": "test.sh line not recognised",
    # shared /opt/verifier, pytest through runpy after the sys.path prefix
    "shared_runpy": "shared",
    # the same, plus `pip install` through runpy before it
    "shared_runpy_pip_install": "shared",
}


def test_every_hardened_fixture_has_an_expectation():
    assert sorted(p.name for p in PKGS_HARDENED.iterdir()) == sorted(EXPECTED_HARDENED)


@pytest.mark.parametrize("task", sorted(EXPECTED_HARDENED))
def test_hardened_outcome(task):
    want, got = EXPECTED_HARDENED[task], vb.plan(PKGS_HARDENED / task)
    if want in ("uvx", "shared"):
        assert isinstance(got, vb.Plan) and got.mode == want, got
        if want == "uvx":
            assert got.request.python == "3.13" and got.request.uv_version == "0.9.5"
            assert set(got.request.requirements) == set(STD)
    else:
        assert isinstance(got, vb.Skip) and got.reason.startswith(want), got


def _hardened(mode):
    return sorted(t for t, w in EXPECTED_HARDENED.items() if w == mode)


@pytest.mark.parametrize("task", _hardened("uvx") + _hardened("shared"))
def test_hardened_rewrite_parses_and_leaves_no_uv(task):
    p = vb.plan(PKGS_HARDENED / task)
    r = subprocess.run(["bash", "-n"], input=p.test_sh, text=True, capture_output=True)
    assert r.returncode == 0, r.stderr
    assert not re.search(r"\buvx?\b|astral\.sh|\.local/bin|\.cargo", vb._code_text(p.test_sh))
    call = vb.PYTEST_CALL if p.mode == "uvx" else vb.SHARED_PYTEST_CALL
    assert p.test_sh.count(call) == 1
    assert vb.test_sh_is_baked(p.test_sh)


@pytest.mark.parametrize("task", _hardened("uvx"))
def test_hardened_unset_stays_where_it_ran(task):
    """A top-level PATH-and-unset line loses its PATH half and keeps the
    unset; one inside the dropped bootstrap function goes with it (it ran only
    when uv was already installed, never in a fresh sandbox)."""
    old = (PKGS_HARDENED / task / "tests/test.sh").read_text()
    new = vb.plan(PKGS_HARDENED / task).test_sh
    top = re.search(r"(?m)^export PATH=.*unset PYTEST_ADDOPTS PYTEST_PLUGINS", old)
    kept = re.findall(r"(?m)^unset PYTEST_ADDOPTS PYTEST_PLUGINS$", new)
    assert len(kept) == (1 if top else 0), new
    if top:
        # in the same place: right before the line that followed it
        def next_line(text, pos):
            return next(x for x in text[pos:].split("\n")[1:] if x.strip())

        assert next_line(old, top.start()) == next_line(new, new.index(kept[0]))


def test_hardened_shared_runpy_call_and_checks():
    p = vb.plan(PKGS_HARDENED / "shared_runpy_pip_install")
    lines = p.test_sh.splitlines()
    pytest_line = next(x for x in lines if vb.SHARED_PYTEST_CALL in x)
    assert pytest_line.startswith(vb.SHARED_PYTEST_CALL + " --ctrf /logs/verifier/ctrf.json /tests/test_outputs.py")
    assert "run_module" not in pytest_line
    # pip and the `import pytest` check still run through runpy / -c on the
    # baked interpreter, as they ran on /opt/verifier's.
    pip = next(x for x in lines if 'run_module("pip"' in x)
    assert pip.startswith('"$PYTHON" -c ')
    assert any("import pytest\" >/dev/null" in x for x in lines)
    assert "  PYTHON=/opt/tmax-verifier/bin/python" in lines


@pytest.mark.parametrize("prefix", [
    # 1cd4738f: drop "" and ".", append the working directory
    'import sys; sys.path[:]=[p for p in sys.path if p not in ("",".")]; '
    'sys.path.append(__import__("os").getcwd()); ',
    # its parent ea3b0427: drop them only
    'import sys; sys.path[:]=[p for p in sys.path if p not in ("",".")]; ',
])
def test_shared_runpy_forms(prefix):
    call = (
        f"\"$PYTHON\" -c '{prefix}import runpy; sys.argv[0]=\"pytest\"; "
        "runpy.run_module(\"pytest\", run_name=\"__main__\", alter_sys=True)' /tests/test_outputs.py -rA\n"
    )
    got = vb.rewrite_shared_test_sh("#!/bin/bash\nPYTHON=/opt/verifier/bin/python\n" + call)
    assert isinstance(got, vb.Plan), got
    assert f"{vb.SHARED_PYTEST_CALL} /tests/test_outputs.py -rA" in got.test_sh.splitlines()


def test_hardened_bake_leaves_pytest_ini(tmp_path):
    """The empty tests/pytest.ini (rootdir and conftest cut-off at /tests) is
    neither read nor rewritten by the bake."""
    pkg = tmp_path / "apt_curl_path_unset"
    shutil.copytree(PKGS_HARDENED / pkg.name, pkg)
    r = vb.bake(pkg, lock=fake_lock)
    assert r.status == "baked" and "tests/pytest.ini" not in r.files
    vb.write(pkg, r)
    assert (pkg / "tests/pytest.ini").read_text() == ""


# --------------------------------------------------------------------------
# Plugins: autoload off, the baked env's own pytest11 entry points by name
# --------------------------------------------------------------------------


def test_baked_call_turns_autoload_off_and_names_its_plugins():
    shared, uvx = vb.SHARED_PYTEST_CALL, vb.PYTEST_CALL
    assert shared.startswith("PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 /opt/tmax-verifier/bin/python -B -P -s -m pytest")
    # shared rows ran with PATH as the image set it, and still do
    assert "PATH" not in shared.replace("PYTEST_DISABLE_PLUGIN_AUTOLOAD", "")
    # uvx rows: the tool env's bin first on PATH, as uvx puts it
    assert uvx == f'PATH="/opt/tmax-verifier/bin:$PATH" {shared}'
    for call in (shared, uvx):
        assert call.endswith(f"$(cat {vb.PLUGIN_ARGS})")
    assert vb.PLUGIN_ARGS.startswith(vb.VENV + "/")  # inside the hashed tree


@pytest.mark.parametrize("mode", [["uvx", "3.13"], ["shared"]])
def test_build_shadows_sitecustomize(tmp_path, mode):
    """The env's own empty sitecustomize/usercustomize come first on sys.path,
    so one planted where a .pth appends (workspace, /opt/verifier) never runs."""
    if mode == ["shared"]:
        _shared_venv(tmp_path)
    _run_build(tmp_path, mode, [("a", "python3", "3.13.18")])
    site = tmp_path / "opt/tmax-verifier/site"
    assert (site / "sitecustomize.py").read_text() == ""
    assert (site / "usercustomize.py").read_text() == ""
    manifest = (tmp_path / "opt/tmax-verifier.manifest").read_bytes()
    assert b" site/sitecustomize.py\n" in manifest and b" site/usercustomize.py\n" in manifest


def test_build_keeps_a_copied_sitecustomize(tmp_path):
    shared = _shared_venv(tmp_path)
    (shared / "lib/python3.13/site-packages/sitecustomize.py").write_text("x = 1\n")
    _run_build(tmp_path, ["shared"], [])
    assert (tmp_path / "opt/tmax-verifier/site/sitecustomize.py").read_text() == "x = 1\n"


def test_build_writes_the_plugin_args_into_the_tree(tmp_path):
    _run_build(tmp_path, ["uvx", "3.13"], [("a", "python3", "3.13.18")])
    tree = tmp_path / "opt/tmax-verifier"
    assert (tree / "pytest-plugin-args").read_text() == "-p stub_plugin\n"
    assert b" pytest-plugin-args\n" in (tmp_path / "opt/tmax-verifier.manifest").read_bytes()


def _dist(site: Path, name: str, module: str) -> None:
    d = site / f"{name}-1.0.dist-info"
    d.mkdir(parents=True)
    (d / "METADATA").write_text(f"Metadata-Version: 2.1\nName: {name}\nVersion: 1.0\n")
    (d / "entry_points.txt").write_text(f"[pytest11]\n{name} = {module}\n[console_scripts]\nx = y:z\n")


def test_plugin_list_reads_only_the_envs_own_site_packages(tmp_path):
    """The build step's listing, run in a real venv whose .pth appends a
    directory holding a planted dist-info (as the shared fall-through does)."""
    snippet = re.search(r"\"\$V/bin/python\" -I -B -c '\n(.*?)' > \"\$V/pytest-plugin-args\"", vb.BUILD_SH, re.S).group(1)
    venv = tmp_path / "venv"
    subprocess.run([sys.executable, "-m", "venv", "--without-pip", str(venv)], check=True)
    py = venv / "bin/python"
    own = Path(subprocess.run([str(py), "-I", "-c", "import sysconfig; print(sysconfig.get_paths()['purelib'])"],
                              capture_output=True, text=True, check=True).stdout.strip())
    _dist(own, "pytest_json_ctrf", "pytest_jsonctrf.plugin")
    _dist(own, "pytest_timeout", "pytest_timeout:plugin_object")
    planted = tmp_path / "workspace"
    _dist(planted, "evil", "evil_plugin")
    (own / "zz_fallthrough.pth").write_text(f"import sys; sys.path.append({str(planted)!r})\n")
    out = subprocess.run([str(py), "-I", "-B", "-c", snippet], capture_output=True, text=True, check=True).stdout
    assert out == "-p pytest_jsonctrf.plugin -p pytest_timeout\n"


def test_own_sitecustomize_shadows_one_a_pth_appends(tmp_path):
    """In a real venv whose .pth appends a directory holding sitecustomize.py
    (the shared fall-through), that module runs -- unless the env has its own."""
    venv = tmp_path / "venv"
    subprocess.run([sys.executable, "-m", "venv", "--without-pip", str(venv)], check=True)
    py = str(venv / "bin/python")
    own = Path(subprocess.run([py, "-I", "-c", "import sysconfig; print(sysconfig.get_paths()['purelib'])"],
                              capture_output=True, text=True, check=True).stdout.strip())
    planted = tmp_path / "workspace"
    planted.mkdir()
    (planted / "sitecustomize.py").write_text("print('PLANTED')\n")
    (own / "zz_fallthrough.pth").write_text(f"import sys; sys.path.append({str(planted)!r})\n")
    run = lambda: subprocess.run([py, "-B", "-P", "-s", "-c", "pass"], capture_output=True, text=True,
                                 cwd=tmp_path).stdout
    assert run() == "PLANTED\n"  # the hole
    (own / "sitecustomize.py").write_text("")
    assert run() == ""
