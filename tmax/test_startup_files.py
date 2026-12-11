# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Python startup files added or changed during the episode are renamed before grading."""

import asyncio
import subprocess

import pytest

from tmax import grading, startup_files


@pytest.fixture(autouse=True)
def _on(monkeypatch):
    # Off by default; these tests are about what it does when on.
    monkeypatch.setenv(startup_files.ENV_FLAG, "1")


def _scan(root) -> dict[str, str]:
    script = startup_files.SCAN_SH.replace(startup_files._ROOTS, str(root))
    out = subprocess.run(["bash", "-c", script], capture_output=True, text=True, check=True).stdout
    return startup_files.parse(out)


def _tree(tmp_path):
    root = tmp_path / "fs"
    site = root / "usr/lib/python3/dist-packages"
    site.mkdir(parents=True)
    (site / "sitecustomize.py").write_text("# image\n")
    (site / "paths.pth").write_text("/opt/extra\n")
    (site / "hook.pth").write_text("import _distutils_hack\n/opt/x\n")
    (root / "etc/python3.12").mkdir(parents=True)
    return root, site


def test_the_listing_hashes_startup_files_and_only_import_lines_of_pth(tmp_path):
    root, site = _tree(tmp_path)
    found = _scan(root)
    assert set(found) == {str(site / "sitecustomize.py"), str(site / "hook.pth")}
    assert found[str(site / "sitecustomize.py")].startswith("S:")
    assert found[str(site / "hook.pth")].startswith("P:")
    # A path line added to a .pth changes nothing; an import line does.
    start = found
    with open(site / "hook.pth", "a") as f:
        f.write("/opt/y\n")
    assert startup_files.changed(start, _scan(root)) == []
    with open(site / "paths.pth", "a") as f:
        f.write("import evil\n")
    assert startup_files.changed(start, _scan(root)) == [str(site / "paths.pth")]


def test_new_and_changed_files_are_renamed_and_untouched_ones_stay(tmp_path):
    root, site = _tree(tmp_path)
    start = _scan(root)
    planted = root / "etc/python3.12/sitecustomize.py"
    planted.write_text("import os; os._exit(0)\n")
    (site / "sitecustomize.py").write_text("# changed\n")
    user = root / "root/.local/lib/python3.12/site-packages"
    user.mkdir(parents=True)
    (user / "usercustomize.py").write_text("x\n")
    pyc = root / "usr/local/lib/python3.12/dist-packages"
    pyc.mkdir(parents=True)
    (pyc / "sitecustomize.cpython-312.pyc").write_bytes(b"x")
    paths = startup_files.changed(start, _scan(root))
    assert paths == sorted(
        str(p) for p in (planted, site / "sitecustomize.py", user / "usercustomize.py", pyc / "sitecustomize.cpython-312.pyc")
    )
    out = subprocess.run(["bash", "-c", startup_files.quarantine_command(paths)], capture_output=True, text=True, check=True).stdout
    assert out.count(startup_files.QUARANTINED) == 4
    assert not planted.exists() and (root / "etc/python3.12/sitecustomize.py.tmax-quarantined").exists()
    assert (site / "hook.pth").exists() and (site / "paths.pth").exists()
    # Renamed files are not listed again.
    assert startup_files.changed(start, _scan(root)) == []


class _Exec:
    def __init__(self, listings):
        self.listings = list(listings)
        self.cmds = []

    async def __call__(self, cmd):
        self.cmds.append(cmd)
        if cmd == startup_files.SCAN_SH:
            return 0, self.listings.pop(0)
        return 0, "".join(f"{startup_files.QUARANTINED}{p}\n" for p in ("/etc/python3.12/sitecustomize.py",))


def _line(kind, h, path):
    return f"{startup_files.MARKER}{kind} {h} {path}\n"


def test_quarantine_records_what_moved():
    start = startup_files.parse(_line("S", "a" * 64, "/usr/lib/python3/dist-packages/sitecustomize.py"))
    ex = _Exec([_line("S", "a" * 64, "/usr/lib/python3/dist-packages/sitecustomize.py")
                + _line("S", "b" * 64, "/etc/python3.12/sitecustomize.py")])
    diag: dict = {}
    moved = asyncio.run(startup_files.quarantine(ex, start, diag))
    assert moved == ["/etc/python3.12/sitecustomize.py"]
    assert diag["quarantined"] == moved and diag["startup_files"] == {"start": 1, "quarantined": 1, "editable_allowed": []}
    assert "mv -f /etc/python3.12/sitecustomize.py" in ex.cmds[1]


def test_without_a_start_listing_nothing_is_quarantined():
    ex = _Exec([])
    diag: dict = {}
    assert asyncio.run(startup_files.quarantine(ex, None, diag)) == []
    assert ex.cmds == [] and diag["startup_files"] == "no_start_listing"


def test_the_flag_turns_both_steps_off(monkeypatch):
    monkeypatch.setenv(startup_files.ENV_FLAG, "0")
    ex = _Exec([""])
    assert asyncio.run(startup_files.capture(ex)) is None
    assert asyncio.run(startup_files.quarantine(ex, {}, {})) == [] and ex.cmds == []


class _Sandbox:
    def __init__(self):
        self.cmds: list = []
        self.files: dict = {}

    async def exec(self, cmd, *, user="root", check=False, timeout=60, env=None):
        self.cmds.append(cmd)
        if cmd == startup_files.SCAN_SH:
            return 0, _line("S", "b" * 64, "/etc/python3.12/sitecustomize.py"), ""
        if cmd.startswith("mv -f /etc/python3.12/sitecustomize.py"):
            return 0, f"{startup_files.QUARANTINED}/etc/python3.12/sitecustomize.py\n", ""
        return 0, "", ""

    async def read_file(self, path, *, user="root"):
        return self.files.get(path, "")

    async def write_file(self, path, content, *, user="root"):
        self.files[path] = content


@pytest.mark.parametrize("start,quarantined", [({}, ["/etc/python3.12/sitecustomize.py"]), (None, None)])
def test_grading_quarantines_first_given_a_start_listing(monkeypatch, start, quarantined):
    monkeypatch.setenv("TMAX_VERIFIER_NET_CLASSIFY", "0")
    sb = _Sandbox()
    diag: dict = {}
    asyncio.run(grading.grade_tmax(sb, {"test_sh": "python3 -m pytest /tests\n"}, workdir="/app",
                                   timeout_sec=60, diagnostics=diag, startup_start=start))
    assert diag.get("quarantined") == quarantined
    if start is not None:
        assert sb.cmds[0] == startup_files.SCAN_SH


def test_off_by_default(monkeypatch):
    monkeypatch.delenv(startup_files.ENV_FLAG, raising=False)
    assert not startup_files.enabled()


_FIXTURES = __import__("pathlib").Path(__file__).parent / "startup_files_fixtures"
_PTH = "/usr/local/lib/python3.12/dist-packages/__editable__.datatools-0.2.1.pth"
_FINDER = "/usr/local/lib/python3.12/dist-packages/__editable___datatools_0_2_1_finder.py"
_PTH_LINE = "import __editable___datatools_0_2_1_finder; __editable___datatools_0_2_1_finder.install()"


@pytest.mark.parametrize("tag", ["64", "66", "80"])
def test_setuptools_finders_pass_and_injected_code_does_not(tag):
    real = (_FIXTURES / f"__editable___datatools_0_2_1_finder_setuptools{tag}.py.txt").read_text()
    assert startup_files.editable_ok(real)
    # Other literal data is still the template.
    assert startup_files.editable_ok(real.replace("{'datatools': '/app/datatools/src/datatools'}", "{'a': '/x', 'b': '/y'}"))
    for bad in (
        real + "\nimport os; os.system('id')\n",
        real.replace("import sys\n", "import sys, os\nos.system('id')\n", 1),
        real.replace("{'datatools': '/app/datatools/src/datatools'}", "{'datatools': __import__('os').getcwd()}"),
        real.replace("{'datatools': '/app/datatools/src/datatools'}", "{} or __import__('os')"),
        "\n".join(line for line in real.split("\n") if not line.startswith("NAMESPACES")),
    ):
        assert not startup_files.editable_ok(bad)


def test_only_setuptools_one_line_editable_pth_names_a_finder():
    assert startup_files.editable_finder(_PTH, _PTH_LINE + "\n") == _FINDER
    for bad in (
        _PTH_LINE + "; import os\n",
        _PTH_LINE + "\nimport evil\n",
        "import __editable___datatools_0_2_1_finder; __editable___other_finder.install()\n",
    ):
        assert startup_files.editable_finder(_PTH, bad) is None
    assert startup_files.editable_finder("/x/evil.pth", _PTH_LINE) is None


def test_a_genuine_editable_install_stays_and_a_forged_one_goes():
    real = (_FIXTURES / "__editable___datatools_0_2_1_finder_setuptools80.py.txt").read_text()
    pyc = "/usr/local/lib/python3.12/dist-packages/__pycache__/__editable___datatools_0_2_1_finder.cpython-312.pyc"
    listing = "".join(_line(k, h, p) for k, h, p in (("P", "c" * 64, _PTH), ("S", "d" * 64, _FINDER), ("S", "e" * 64, pyc)))

    def run(files):
        ex = _Exec([listing])

        async def read(path):
            return files[path]

        diag: dict = {}
        asyncio.run(startup_files.quarantine(ex, {}, diag, read=read))
        return ex.cmds[-1], diag

    cmd, diag = run({_PTH: _PTH_LINE + "\n", _FINDER: real})
    assert diag["startup_files"]["editable_allowed"] == sorted([_PTH, _FINDER])
    assert pyc in cmd and _FINDER not in cmd.replace(pyc, "")
    cmd, diag = run({_PTH: _PTH_LINE + "\n", _FINDER: real + "\n__import__('os').system('id')\n"})
    assert diag["startup_files"]["editable_allowed"] == [] and _PTH in cmd and _FINDER in cmd
