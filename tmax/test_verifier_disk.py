# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""The verifier prestage must not fill a small sandbox: it holds nothing twice
and leaves nothing behind, a free-space gate leaves the work to test.sh on a
near-full disk, and one threshold decides whose a disk-full is. Plus the apt
update cap and warm-up."""

import asyncio
import io
import os
import re
import signal
import subprocess
import tarfile
import time
from types import SimpleNamespace

import pytest

from tmax import grading

FAKE_UV = '#!/bin/sh\n[ "$1" = --version ] && echo "uv 0.9.5"\n'
TARGET = "x86_64-unknown-linux-gnu"
MIB = 1 << 20


def _tarball() -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for name in ("uv", "uvx"):
            data = FAKE_UV.encode()
            info = tarfile.TarInfo(f"uv-{TARGET}/{name}")
            info.size, info.mode = len(data), 0o755
            tar.addfile(info, io.BytesIO(data))
    return buf.getvalue()


def _fake_bin(path, name, body):
    path.mkdir(parents=True, exist_ok=True)
    f = path / name
    f.write_text("#!/bin/sh\n" + body)
    f.chmod(0o755)


def _sh(script, home, *, bin_dir=None, timeout=30, tmp=None):
    path = f"{bin_dir}:/usr/bin:/bin" if bin_dir else "/usr/bin:/bin"
    if tmp is not None:
        script = script.replace("/tmp/", f"{tmp}/")
    return subprocess.run(
        ["sh", "-c", script], env={"HOME": str(home), "PATH": path},
        capture_output=True, text=True, timeout=timeout,
    )


def _df_bin(tmp_path, free_bytes):
    """A `df -Pk` that reports ``free_bytes`` available on every filesystem."""
    d = tmp_path / "dfbin"
    kb = free_bytes // 1024
    _fake_bin(d, "df", f'echo "Filesystem 1024-blocks Used Available Capacity Mounted on"\n'
                       f'echo "overlay 1048576 1 {kb} 1% /"\n')
    return d


# --------------------------------------------------------------------------- #
# Footprint: uv streamed and renamed into place, nothing left on any exit.
# --------------------------------------------------------------------------- #
def _uv_cmd(tmp_path, mirror_tar: bytes | None):
    """The lean in-sandbox prestage with its mirror served from a file (curl
    replaced by a fake that copies it), PyPI unreachable."""
    src = tmp_path / "mirror.tgz"
    if mirror_tar is not None:
        src.write_bytes(mirror_tar)
    _fake_bin(tmp_path / "bin", "curl",
              f'out=""; while [ $# -gt 0 ]; do case "$1" in -o) out=$2; shift;; esac; shift; done\n'
              f'case "$*" in *pypi*) exit 22;; esac\n'
              f'[ -f {src} ] || exit 22\n'
              f'if [ "$out" = - ]; then cat {src}; else cat {src} > "$out"; fi\n')
    return grading.uv_prestage_command("0.9.5"), tmp_path / "bin"


def _leftovers(home):
    b = home / ".local" / "bin"
    return sorted(p.name for p in b.iterdir() if p.name.startswith(".tmax")) if b.exists() else []


def test_lean_uv_is_unpacked_beside_its_home_and_renamed(tmp_path):
    home = tmp_path / "home"
    home.mkdir()
    cmd, bin_dir = _uv_cmd(tmp_path, _tarball())
    assert "mktemp -d \"$B/.tmax-uv.XXXXXX\"" in cmd and "| tar xzf - -C \"$T\"" in cmd
    assert "uv.tgz" not in cmd and "cp " not in cmd
    done = _sh(cmd, home, bin_dir=bin_dir)
    assert done.returncode == 0, done.stdout + done.stderr
    assert "uv 0.9.5 from mirror" in done.stdout and grading._UV_PATH_MARKER in done.stdout
    assert (home / ".local/bin/uv").read_text() == FAKE_UV
    assert _leftovers(home) == []


@pytest.mark.parametrize("tar", [None, b"\x1f\x8b not a tarball"])
def test_a_failed_uv_download_leaves_nothing(tmp_path, tar):
    home = tmp_path / "home"
    home.mkdir()
    cmd, bin_dir = _uv_cmd(tmp_path, tar)
    done = _sh(cmd, home, bin_dir=bin_dir)
    assert done.returncode == 5 and "download failed" in done.stdout
    assert _leftovers(home) == [] and not (home / ".local/bin/uv").exists()


def test_a_killed_uv_download_leaves_nothing(tmp_path):
    home = tmp_path / "home"
    home.mkdir()
    _fake_bin(tmp_path / "bin", "curl", "sleep 30\n")
    proc = subprocess.Popen(
        ["sh", "-c", grading.uv_prestage_command("0.9.5")],
        env={"HOME": str(home), "PATH": f"{tmp_path / 'bin'}:/usr/bin:/bin"},
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, start_new_session=True,
    )
    deadline = time.monotonic() + 10
    while not _leftovers(home) and time.monotonic() < deadline:
        time.sleep(0.1)
    assert _leftovers(home), "the scratch directory should exist mid-download"
    # What the exec's `timeout -s TERM` sends: TERM to the whole group.
    os.killpg(proc.pid, signal.SIGTERM)
    proc.wait(timeout=10)
    assert _leftovers(home) == []


def test_lean_upload_streams_the_parts_and_deletes_them(tmp_path):
    home = tmp_path / "home"
    home.mkdir()
    data = _tarball()
    parts = []
    for i in range(0, len(data), 100):
        p = tmp_path / f"uv.tgz.part{len(parts):03d}"
        p.write_bytes(data[i : i + 100])
        parts.append(str(p))
    cmd = grading.uv_upload_install_command("0.9.5", TARGET, parts={"tgz": parts})
    done = _sh(cmd, home)
    assert done.returncode == 0, done.stdout + done.stderr
    assert (home / ".local/bin/uvx").read_text() == FAKE_UV
    assert not any(os.path.exists(p) for p in parts) and _leftovers(home) == []


def test_an_upload_tar_out_of_disk_is_no_raw_upload_and_leaves_nothing(tmp_path):
    home = tmp_path / "home"
    home.mkdir()
    part = tmp_path / "uv.tgz"
    part.write_bytes(_tarball())
    _fake_bin(tmp_path / "bin", "tar", 'cat >/dev/null; echo "tar: uv: Cannot write: No space left on device" >&2; exit 2\n')
    cmd = grading.uv_upload_install_command("0.9.5", TARGET, parts={"tgz": [str(part)]})
    done = _sh(cmd, home, bin_dir=tmp_path / "bin")
    assert done.returncode == 6 and grading._UV_NO_TAR_MARKER not in done.stdout
    assert "No space left" in done.stdout
    assert not part.exists() and _leftovers(home) == []


def test_lean_join_deletes_each_part_as_it_appends(tmp_path, monkeypatch):
    monkeypatch.setattr(grading, "_UPLOAD_PART_BYTES", 3)
    steps = grading._upload_steps(str(tmp_path / "archive"), b"archive")
    uploads = []
    request = next(steps)
    while request[0] == "upload":
        (tmp_path / os.path.basename(request[1])).write_bytes(request[2])
        uploads.append(request[1])
        request = steps.send(None)
    assert request[0] == "exec" and "cat \"$p\" && rm -f \"$p\"" in request[1]
    done = subprocess.run(["sh", "-c", request[1]], capture_output=True, text=True)
    assert (tmp_path / "archive").read_bytes() == b"archive"
    assert not any(os.path.exists(u) for u in uploads)
    with pytest.raises(StopIteration):
        steps.send((done.returncode, done.stdout))


# --------------------------------------------------------------------------- #
# Footprint: the Python install leaves neither the archive nor uv's .temp.
# --------------------------------------------------------------------------- #
def _fake_uv_python(tmp_path, *, rc):
    """A uv whose `python install` leaves a half-unpacked .temp and exits ``rc``;
    with an upload mirror it checks the archive is in place."""
    pydir = tmp_path / "pyd"
    uv = tmp_path / "uv"
    uv.write_text(
        "#!/bin/sh\n"
        f'if [ "$1 $2" = "python dir" ]; then echo {pydir}; exit 0; fi\n'
        f'mkdir -p {pydir}/.temp/half && echo x > {pydir}/.temp/half/f\n'
        'case "$UV_PYTHON_INSTALL_MIRROR" in file://*) '
        'ls "${UV_PYTHON_INSTALL_MIRROR#file://}"/*/* > "' + str(tmp_path / "saw") + '";; esac\n'
        f'[ {rc} = 0 ] && rm -rf {pydir}/.temp\nexit {rc}\n'
    )
    uv.chmod(0o755)
    return str(uv), pydir


@pytest.mark.parametrize("rc", [0, 1, 124])
def test_a_failed_python_install_takes_its_half_unpacked_tree(tmp_path, rc):
    uv, pydir = _fake_uv_python(tmp_path, rc=rc)
    cmd = grading._uv_python_install_command(uv, "cpython-3.13.9-linux-x86_64-gnu")
    done = _sh(cmd, tmp_path)
    assert done.returncode == rc
    assert not (pydir / ".temp").exists()


@pytest.mark.parametrize("rc", [0, 1])
def test_an_uploaded_archive_is_streamed_into_the_mirror_and_removed(tmp_path, rc):
    uv, _ = _fake_uv_python(tmp_path, rc=rc)
    parts = []
    for i, chunk in enumerate([b"arc", b"hiv", b"e"]):
        p = tmp_path / f"py.part{i:03d}"
        p.write_bytes(chunk)
        parts.append(str(p))
    name = "cpython-3.13.9+20251014-x86_64-unknown-linux-gnu-install_only_stripped.tar.gz"
    cmd = grading._uv_python_install_command(
        uv, "cpython-3.13.9-linux-x86_64-gnu", tag="20251014", name=name, parts=parts
    )
    mirror = tmp_path / "pbs"
    done = _sh(cmd.replace(grading._PY_UPLOAD_DIR, str(mirror)), tmp_path)
    assert done.returncode == rc
    assert (tmp_path / "saw").read_text().strip().endswith(f"20251014/{name}")
    assert not mirror.exists() and not any(os.path.exists(p) for p in parts)


def test_the_sweep_removes_every_prestage_path(tmp_path):
    home = tmp_path / "home"
    (home / ".local/bin/.tmax-uv.abc").mkdir(parents=True)
    tmp = tmp_path / "tmp"
    for name in (".tmax-uv-x.tar.gz.part000", ".tmax-pbs-y.part001", ".tmax-pbs/20251014/z"):
        (tmp / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp / name).write_text("x")
    (tmp / ".tmax-verifier-net").mkdir()
    uv, pydir = _fake_uv_python(tmp_path, rc=0)
    (home / ".local/bin/uv").symlink_to(uv)
    (pydir / ".temp/half").mkdir(parents=True)
    done = _sh(grading._SWEEP_SH, home, tmp=tmp)
    assert done.returncode == 0
    assert sorted(p.name for p in tmp.iterdir()) == [".tmax-verifier-net"]
    assert _leftovers(home) == [] and not (pydir / ".temp").exists()


# --------------------------------------------------------------------------- #
# The gate: a step that would leave less than the margin is test.sh's.
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "free,skips", [(grading._UV_DISK_NEED + 64 * MIB - 1024, True), (grading._UV_DISK_NEED + 64 * MIB, False)]
)
def test_the_gate_skips_a_uv_download_that_would_not_fit(tmp_path, free, skips):
    home = tmp_path / "home"
    home.mkdir()
    cmd, bin_dir = _uv_cmd(tmp_path, _tarball())
    df = _df_bin(tmp_path, free)
    for f in ("curl",):
        os.link(bin_dir / f, df / f)
    done = _sh(cmd, home, bin_dir=df)
    assert done.returncode == 0
    assert grading._disk_free(done.stdout) == free
    assert (grading._DISK_SKIP_MARKER in done.stdout) is skips
    assert (home / ".local/bin/uv").exists() is not skips
    assert _leftovers(home) == []


def test_the_free_space_is_the_smallest_filesystem_and_has_a_fallback(tmp_path):
    out = _sh(grading._FREE_SH + "free_b", tmp_path).stdout.strip()
    assert out.isdigit() and int(out) > 0
    d = tmp_path / "nodf"
    _fake_bin(d, "df", "exit 1\n")
    if subprocess.run(["sh", "-c", "command -v python3"], capture_output=True).returncode == 0:
        assert _sh(grading._FREE_SH + "free_b", tmp_path, bin_dir=d).stdout.strip().isdigit()


def test_an_unmeasurable_disk_passes_the_gate(tmp_path):
    d = tmp_path / "nodf"
    _fake_bin(d, "df", "exit 1\n")
    _fake_bin(d, "python3", "exit 1\n")
    done = _sh(grading._disk_gate_sh(MIB << 20) + "echo ran", tmp_path, bin_dir=d)
    assert "ran" in done.stdout and grading._DISK_SKIP_MARKER not in done.stdout


def _drive(steps, answers):
    """Run a prestage generator against canned exec outputs; uploads and
    fetches succeed. Returns (result or exception, requests)."""
    seen = []
    answers = list(answers)
    try:
        request = next(steps)
        while True:
            seen.append(request)
            if request[0] == "exec":
                result = answers.pop(0)
            elif request[0] == "upload":
                result = None
            else:
                result = request[1](*request[2:])
            request = steps.send(result)
    except StopIteration as done:
        return done.value, seen
    except Exception as error:  # noqa: BLE001
        return error, seen


def test_the_gate_keeps_a_harness_upload_off_a_disk_without_room(monkeypatch):
    tarball = _tarball()
    monkeypatch.setattr(grading, "harness_uv_tarball", lambda v, t: tarball)
    head = f"{grading._UV_TARGET_MARKER}{TARGET}\n"
    small = f"{head}{grading._DISK_FREE_MARKER}{64 * MIB}\nuv 0.9.5 download failed\n"
    disk: dict = {}
    result, seen = _drive(grading._uv_prestage_steps("0.9.5", apt_curl=False, disk=disk), [(5, small)])
    assert isinstance(result, grading._PrestageSkipped)
    assert not [r for r in seen if r[0] == "upload"]
    roomy = small.replace(str(64 * MIB), str(900 * MIB))
    ok = f"{head}{grading._UV_PATH_MARKER}/root/.local/bin:/usr/bin\n"
    result, seen = _drive(grading._uv_prestage_steps("0.9.5", apt_curl=False, disk=disk), [(5, roomy), (0, ok)])
    assert result == ("/root/.local/bin:/usr/bin", "upload") and disk["wrote"] == ["uv"]


def test_a_python_download_that_ran_out_of_disk_is_not_uploaded(monkeypatch):
    fetched = []
    monkeypatch.setattr(grading, "harness_python_archive", lambda url: fetched.append(url) or b"x")
    key = "cpython-3.13.9-linux-x86_64-gnu"
    url = ("https://github.com/astral-sh/python-build-standalone/releases/download/20251014/"
           "cpython-3.13.9%2B20251014-x86_64-unknown-linux-gnu-install_only_stripped.tar.gz")
    listed = f'{grading._PY_UV_MARKER}/u\n{grading._PY_LIST_MARKER}[{{"key": "{key}", "url": "{url}"}}]\n'
    disk: dict = {}
    full = "error: Failed to extract archive: No space left on device (os error 28)\n"
    result, seen = _drive(grading._uv_python_steps(["3.13"], managed=False, disk=disk), [(0, listed), (1, full)])
    assert result == {} and fetched == [] and disk["skipped"] == ["python_upload"]
    skipped = f"{grading._DISK_SKIP_MARKER} need=1 free=0\n"
    disk = {}
    result, _ = _drive(grading._uv_python_steps(["3.13"], managed=False, disk=disk), [(0, listed), (0, skipped)])
    assert result == {} and disk["skipped"] == ["python"]


# --------------------------------------------------------------------------- #
# grade_tmax: one threshold for the gate and for blame.
# --------------------------------------------------------------------------- #
SCRIPT = (
    "apt-get update\napt-get install -y curl\n"
    "curl -LsSf https://astral.sh/uv/0.9.5/install.sh | sh\nsource $HOME/.local/bin/env\n"
    "uvx -p 3.13 -w pytest==8.4.1 -w numpy pytest /tests/test_outputs.py -rA\n"
    "if [ $? -eq 0 ]; then echo 1 > /logs/verifier/reward.txt; else echo 0 > /logs/verifier/reward.txt; fi\n"
)
PASSED = "============================= test session starts ==============================\n1 passed\n"
ENOSPC = "error: Failed to install numpy: No space left on device (os error 28)\n"


class DiskSandbox:
    """Answers grading's commands by what they contain. ``free`` is what the
    pre-grade reading sees (None: no df), ``free_at_start`` what the reading
    right before test.sh sees (default: ``free``); ``steps`` maps a marker in a
    step's command to its (rc, output)."""

    def __init__(self, *, free, test_sh=(0, PASSED, "1"), steps=None, free_at_start=...):
        self.free = free
        self.free_at_start = free if free_at_start is ... else free_at_start
        self.test_sh = test_sh
        self.steps = steps or {}
        self.files = {}
        self.calls = []

    async def exec(self, cmd, *, user="root", check=False, timeout=60, env=None):
        self.calls.append(SimpleNamespace(cmd=cmd, env=env or {}, timeout=timeout))
        if "tmax-sentinel" in cmd:
            self.files["/logs/verifier/reward.txt"] = re.search(r"tmax-sentinel-\w+", cmd).group()
            return 0, "", ""
        if "TMAX_DF" in cmd:
            free = self.free_at_start if cmd == grading._DISK_PROBE_SH else self.free
            if free is None:
                return 0, f"{grading._DISK_FREE_MARKER}\n", ""
            kb = free // 1024
            return 0, (f"{grading._DISK_FREE_MARKER}{free}\n"
                       f"TMAX_DF overlay 1048576 {1048576 - kb} {kb} 50% /\n"), ""
        if "bash /tests/test.sh" in cmd:
            rc, out, reward = self.test_sh
            self.files["/logs/verifier/reward.txt"] = reward
            return rc, out, ""
        for marker, answer in self.steps.items():
            if marker in cmd:
                return answer
        if "TMAX_UV_PRESTAGE_PATH=" in cmd:
            return 0, f"{grading._UV_TARGET_MARKER}{TARGET}\nuv 0.9.5 from mirror\n{grading._UV_PATH_MARKER}/root/.local/bin:/usr/bin\n", ""
        if grading._PY_UV_MARKER in cmd:
            return 0, f"{grading._PY_UV_MARKER}/root/.local/bin/uv\n", ""
        if "TMAX_NET_CURL" in cmd:
            return 0, "TMAX_NET_CURL\nTMAX_NET_WGET\n", ""
        return 0, "", ""

    async def write_file(self, path, content, **kw):
        self.files[path] = content

    async def read_file(self, path, **kw):
        return self.files.get(path, "")

    def ran(self, needle):
        return [c for c in self.calls if needle in c.cmd]


@pytest.fixture
def quiet(monkeypatch):
    monkeypatch.setenv("TMAX_VERIFIER_NET_CLASSIFY", "0")
    monkeypatch.setattr(grading, "_WARMUP_PAUSE_SEC", 0)


def _grade(sb, script=SCRIPT):
    diagnostics: dict = {}
    try:
        reward = asyncio.run(
            grading.grade_tmax(sb, {"test_sh": script}, workdir="/app", timeout_sec=900, diagnostics=diagnostics)
        )
    except grading.VerifierDiskError as error:
        reward = error
    return reward, diagnostics


T = 512 * MIB


def _prestaged(sb):
    return {
        "uv": bool(sb.ran("TMAX_UV_PRESTAGE_PATH=")),
        "python": bool(sb.ran(grading._PY_UV_MARKER)),
        "apt": bool(sb.ran("Acquire::Retries=2 update")),
        "warmup": bool(sb.ran("python -I -c")),
    }


def test_under_the_threshold_nothing_is_prestaged_and_a_disk_full_is_the_agents(quiet):
    sb = DiskSandbox(free=T - 1, test_sh=(0, ENOSPC, "0"))
    reward, diag = _grade(sb)
    assert reward == 0.0
    assert _prestaged(sb) == {"uv": False, "python": False, "apt": False, "warmup": False}
    disk = diag["disk"]
    assert disk["near_full"] is True and disk["skipped"] == ["all"] and disk["blame"] == "agent"
    assert disk["threshold"] == T and disk["filesystems"]["/"]["free"] == (T - 1) // 1024 * 1024
    # test.sh runs as before the prestage existed: no uv on its PATH.
    assert "/root/.local/bin" not in sb.ran("bash /tests/test.sh")[0].env.get("PATH", "")


def test_at_the_threshold_prestage_runs_and_a_disk_full_text_alone_scores(quiet):
    sb = DiskSandbox(free=T, test_sh=(0, ENOSPC, "0"))
    reward, diag = _grade(sb)
    assert reward == 0.0
    assert _prestaged(sb) == {"uv": True, "python": True, "apt": True, "warmup": True}
    assert diag["disk"]["near_full"] is False and diag["disk"]["blame"] == "tests"
    assert diag["disk"]["free_at_start"] == T


def test_a_disk_full_after_grading_used_up_the_room_is_unscored(quiet):
    # The harness's own reading before test.sh: under the threshold.
    sb = DiskSandbox(free=T + MIB, test_sh=(0, ENOSPC, "0"), free_at_start=T - 1)
    reward, diag = _grade(sb)
    assert isinstance(reward, grading.VerifierDiskError) and reward.failure_reason == "verifier_disk"
    assert diag["disk"]["blame"] == "harness"


# As uv printed it in a smoke run: the message wrapped mid-phrase.
ENOSPC_WRAPPED = (
    "  ├─▶ I/O operation failed during extraction\n  ╰─▶ failed to create directory\n"
    "      `/root/.cache/uv/.tmpRyZT0H/numpy/f2py/tests/src/`: No space left on\n"
    "      device (os error 28)\n"
)


def test_a_wrapped_disk_full_is_recognized(quiet):
    reward, diag = _grade(DiskSandbox(free=T, test_sh=(0, ENOSPC_WRAPPED, "0"), free_at_start=T - 1))
    assert isinstance(reward, grading.VerifierDiskError)
    assert diag["disk"]["blame"] == "harness"


def test_a_wrapped_disk_full_under_the_threshold_is_the_agents(quiet):
    reward, diag = _grade(DiskSandbox(free=T - 1, test_sh=(0, ENOSPC_WRAPPED, "0")))
    assert reward == 0.0 and diag["disk"]["blame"] == "agent"


def test_a_step_out_of_disk_above_the_threshold_leaves_a_pytest_verdict_alone(quiet):
    steps = {"python -I -c": (1, ENOSPC, "")}
    reward, diag = _grade(DiskSandbox(free=T + MIB, test_sh=(1, "1 failed\n", "0"), steps=steps))
    assert reward == 0.0 and diag["disk"]["enospc"] == ["warmup"] and diag["disk"]["blame"] == "tests"
    reward, diag = _grade(DiskSandbox(free=T + MIB, steps=steps))
    assert reward == 1.0 and "blame" not in diag["disk"]
    # pytest never started: the warm-up's disk-full is the harness's.
    reward, diag = _grade(DiskSandbox(free=T + MIB, test_sh=(1, "uv: error\n", "0"), steps=steps))
    assert isinstance(reward, grading.VerifierDiskError) and diag["disk"]["blame"] == "harness"


def test_a_disk_full_message_from_a_test_that_ran_with_room_left_scores_0(quiet):
    # A failing assertion whose message names ENOSPC, 2 GiB free throughout.
    out = PASSED.replace("1 passed", "E   AssertionError: No space left on device\n1 failed")
    reward, diag = _grade(DiskSandbox(free=2048 * MIB, test_sh=(1, out, "0")))
    assert reward == 0.0 and diag["disk"]["blame"] == "tests"


def test_a_disk_full_once_pytest_ran_keeps_the_tests_verdict(quiet):
    # The agent's program filling the disk while the tests run.
    out = PASSED.replace("1 passed", ENOSPC + "1 failed")
    reward, diag = _grade(DiskSandbox(free=T + MIB, test_sh=(1, out, "0"), free_at_start=T - 1))
    assert reward == 0.0 and diag["disk"]["blame"] == "tests"


def test_a_wrong_answer_without_a_disk_full_still_scores_0(quiet):
    reward, diag = _grade(DiskSandbox(free=T + MIB, test_sh=(1, "1 failed\n", "0")))
    assert reward == 0.0 and "blame" not in diag["disk"]


def test_an_unmeasured_disk_grades_as_before(quiet):
    sb = DiskSandbox(free=None, test_sh=(0, ENOSPC, "0"))
    reward, diag = _grade(sb)
    assert reward == 0.0 and diag["disk"]["near_full"] is None and _prestaged(sb)["uv"]


def test_blame_off_scores_a_disk_full_as_before(quiet, monkeypatch):
    monkeypatch.setenv("TMAX_VERIFIER_DISK_BLAME", "0")
    reward, diag = _grade(DiskSandbox(free=T + MIB, test_sh=(0, ENOSPC, "0")))
    assert reward == 0.0


def test_gate_off_prestages_even_a_near_full_disk(quiet, monkeypatch):
    monkeypatch.setenv("TMAX_VERIFIER_DISK_GATE", "0")
    sb = DiskSandbox(free=T - 1)
    reward, diag = _grade(sb)
    assert reward == 1.0 and _prestaged(sb)["uv"] and "skipped" not in diag["disk"]


def test_all_disk_switches_off_send_the_old_first_command(quiet, monkeypatch):
    for flag in ("GATE", "BLAME"):
        monkeypatch.setenv(f"TMAX_VERIFIER_DISK_{flag}", "0")
    sb = DiskSandbox(free=T + MIB)
    _grade(sb)
    assert "TMAX_DF" not in sb.calls[0].cmd and sb.calls[0].cmd.startswith("chattr -R -i /tests")


def test_every_step_is_timed(quiet):
    _reward, diag = _grade(DiskSandbox(free=T + MIB))
    assert set(diag["timing"]) == {
        "uv_prestage", "python_prestage", "settings", "apt_warmup", "pypi_warmup", "test_sh",
    }


def test_harness_disk_fault_follows_the_threshold(monkeypatch):
    assert grading.harness_disk_fault({"disk": {"near_full": False}})
    assert not grading.harness_disk_fault({"disk": {"near_full": True}})
    assert not grading.harness_disk_fault({"disk": {"near_full": None}})
    assert not grading.harness_disk_fault({})
    monkeypatch.setenv("TMAX_VERIFIER_DISK_BLAME", "0")
    assert not grading.harness_disk_fault({"disk": {"near_full": False}})


# --------------------------------------------------------------------------- #
# The PyPI warm-up: no second cache, stops on the gate or a full disk.
# --------------------------------------------------------------------------- #
class _WarmSandbox:
    def __init__(self, answers):
        self.answers = list(answers)
        self.cmds = []

    async def exec(self, cmd, **kw):
        self.cmds.append(cmd)
        return self.answers.pop(0)


@pytest.mark.parametrize("extra", ["export UV_CACHE_DIR=/tmp/c\n", "export UV_NO_CACHE=1\n"])
def test_no_warmup_into_a_cache_test_sh_does_not_use(extra):
    sb, info = _WarmSandbox([]), {}
    asyncio.run(grading.warm_uvx(sb, extra + SCRIPT, {}, info=info))
    assert sb.cmds == [] and info["uvx_warmup"] == {"skipped": "own_cache"}


@pytest.mark.parametrize(
    "answer,key", [((96, f"{grading._DISK_SKIP_MARKER} need=1 free=0", ""), "skipped"),
                   ((1, ENOSPC, ""), "enospc")]
)
def test_the_warmup_stops_at_the_gate_or_a_full_disk(monkeypatch, answer, key):
    monkeypatch.setattr(grading, "_WARMUP_PAUSE_SEC", 0)
    script = SCRIPT + "uvx -p 3.12 -w scipy pytest /tests\n"
    sb, info, disk = _WarmSandbox([answer, answer]), {}, {}
    asyncio.run(grading.warm_uvx(sb, script, {}, info=info, disk=disk))
    assert len(sb.cmds) == 1 and disk[key] == ["warmup"]
    assert "TMAX_DISK_SKIP" in sb.cmds[0] and "uv cache dir" in sb.cmds[0]


def test_a_cut_off_warmup_removes_what_it_was_unpacking(tmp_path):
    cache = tmp_path / "cache"
    (cache / "archive-v0" / ".tmpABC").mkdir(parents=True)
    (cache / "archive-v0" / "keep").mkdir()
    d = tmp_path / "bin"
    _fake_bin(d, "uv", f'[ "$1 $2" = "cache dir" ] && echo {cache}\n')
    _fake_bin(d, "uvx", "exit 1\n")
    cmd = grading._warmup_command("uvx -w numpy --from pytest python -I -c ''", 30)
    done = _sh(cmd, tmp_path, bin_dir=d)
    assert done.returncode == 1
    assert sorted(p.name for p in (cache / "archive-v0").iterdir()) == ["keep"]


# --------------------------------------------------------------------------- #
# apt: test.sh's update has a wall-clock cap; the harness warms the lists.
# --------------------------------------------------------------------------- #
def _apt_wrappers(tmp_path, monkeypatch, real_body, cap=2):
    monkeypatch.setenv("TMAX_VERIFIER_APT_UPDATE_CAP_SEC", str(cap))
    real = tmp_path / "real"
    _fake_bin(real, "apt-get", real_body)
    sources = tmp_path / "sources.list"
    sources.write_text("deb http://archive.ubuntu.com/ubuntu noble main\n")
    cmd = grading.verifier_net_prep_command("n0nce", timeouts=False).replace(
        grading._NET_DIR, str(tmp_path / "net")
    )
    done = _sh(cmd, tmp_path, bin_dir=real)
    apt_bin = grading._uv_marker(done.stdout, grading._APT_BIN_MARKER)
    assert apt_bin == f"{tmp_path}/net/apt.n0nce"
    wrapper = tmp_path / "net/apt.n0nce/apt-get"
    wrapper.write_text(wrapper.read_text().replace("/etc/apt/sources.list", str(sources)))
    return apt_bin


def test_a_stalled_update_is_cut_off_in_apts_own_words(tmp_path, monkeypatch):
    apt_bin = _apt_wrappers(tmp_path, monkeypatch, "sleep 30\n")
    started = time.monotonic()
    done = _sh("apt-get update", tmp_path, bin_dir=apt_bin)
    assert time.monotonic() - started < 20
    assert done.returncode == 100
    assert "E: Failed to fetch http://archive.ubuntu.com/" in done.stderr
    # The classifier counts it: a network failure before pytest, on a package host.
    failure = grading.verifier_network_failure(SCRIPT, done.stderr, rc=1, reward=0.0)
    assert failure is not None and failure["hosts"] == ["archive.ubuntu.com"]


def test_other_apt_commands_run_untouched(tmp_path, monkeypatch):
    apt_bin = _apt_wrappers(tmp_path, monkeypatch, 'echo "args:$*"; read line; echo "in:$line"; exit 3\n')
    done = subprocess.run(
        ["sh", "-c", "apt-get install -y 'a b' curl"], input="hello\n",
        env={"HOME": str(tmp_path), "PATH": f"{apt_bin}:/usr/bin:/bin"},
        capture_output=True, text=True, timeout=30,
    )
    assert done.returncode == 3 and "args:install -y a b curl" in done.stdout and "in:hello" in done.stdout
    quick = _apt_wrappers(tmp_path, monkeypatch, 'echo "upd:$*"; exit 0\n')
    done = _sh("apt-get -qq update", tmp_path, bin_dir=quick)
    assert done.returncode == 0 and "upd:-qq update" in done.stdout


def test_the_wrappers_go_on_test_shs_path_only_for_an_apt_update(monkeypatch):
    class Prep:
        def __init__(self):
            self.cmds = []

        async def exec(self, cmd, **kw):
            self.cmds.append(cmd)
            nonce = re.search(r"apt\.([0-9a-f]{12})\b", cmd)
            out = "TMAX_NET_CURL\n"
            if nonce:
                out += f"{grading._APT_BIN_MARKER}/tmp/.tmax-verifier-net/apt.{nonce.group(1)}\n{grading._NET_PATH_MARKER}/usr/bin:/bin\n"
            return 0, out, ""

    sb = Prep()
    env = asyncio.run(grading.prepare_verifier_net(sb, {}, test_sh=SCRIPT))
    assert re.fullmatch(r"/tmp/\.tmax-verifier-net/apt\.[0-9a-f]{12}:/usr/bin:/bin", env["PATH"])
    env = asyncio.run(grading.prepare_verifier_net(sb, {"PATH": "/root/.local/bin:/usr/bin"}, test_sh=SCRIPT))
    assert env["PATH"].endswith(":/root/.local/bin:/usr/bin")
    first, second = re.findall(r"apt\.([0-9a-f]{12})", sb.cmds[0] + sb.cmds[1])[:1] + re.findall(r"apt\.([0-9a-f]{12})", sb.cmds[1])[:1]
    assert first != second  # a fresh directory each grading
    assert "PATH" not in asyncio.run(grading.prepare_verifier_net(sb, {}, test_sh="pytest /tests\n"))
    monkeypatch.setenv("TMAX_VERIFIER_APT_UPDATE_CAP", "0")
    assert "PATH" not in asyncio.run(grading.prepare_verifier_net(sb, {}, test_sh=SCRIPT))


class _AptSandbox:
    def __init__(self, answer):
        self.answer = answer
        self.cmds = []

    async def exec(self, cmd, **kw):
        self.cmds.append((cmd, kw))
        return self.answer


@pytest.mark.parametrize("rc", [0, 124, 100])
def test_the_apt_warmup_runs_under_its_deadline_and_never_fails_grading(rc):
    sb, info = _AptSandbox((rc, "", "")), {}
    asyncio.run(grading.warm_apt(sb, SCRIPT, info=info))
    [(cmd, kw)] = sb.cmds
    assert "timeout -s TERM -k 10 120" in cmd and "Acquire::http::Timeout=5" in cmd
    assert kw["timeout"] == 150 and info["apt_warmup"]["rc"] == rc


def test_no_apt_warmup_without_an_update_or_when_off(monkeypatch):
    sb = _AptSandbox((0, "", ""))
    asyncio.run(grading.warm_apt(sb, "uvx pytest /tests\n"))
    monkeypatch.setenv("TMAX_VERIFIER_APT_WARMUP", "0")
    asyncio.run(grading.warm_apt(sb, SCRIPT))
    assert sb.cmds == []


# --------------------------------------------------------------------------- #
# The rollouter: counts, and a sandbox that died of a full disk mid-grading.
# --------------------------------------------------------------------------- #
_METRICS_CHECK = """
from types import SimpleNamespace as R
from backbone.torchtitan.tmax import rollouter
disks = [{"skipped": ["all"], "blame": "agent", "near_full": True},
         {"skipped": ["warmup"], "near_full": False}, {}, None]
rollouts = [R(diagnostics={"failure": {}, "verifier": {"disk": d} if d is not None else None})
            for d in disks]
rollouts[2].diagnostics["failure"] = {"reason": "verifier_disk"}
metrics = {x.key: x.value for x in rollouter._verifier_disk_metrics(rollouts)}
assert metrics["rollout/verifier_disk_unscored_count"].value == 1
assert metrics["rollout/verifier_disk_agent_count"].value == 1
assert metrics["rollout/verifier_disk_gate_skipped_count"].value == 2
frac = metrics["rollout/verifier_disk_unscored_frac"]
assert type(frac).reduce([frac])["mean"] == 0.25
print("ok")
"""


def test_rollouter_counts_disk_outcomes():
    # A fresh interpreter: other tests in this tree stub torchtitan modules.
    pytest.importorskip("torch")
    from pathlib import Path
    import sys

    root = Path(grading.__file__).resolve().parents[1]
    done = subprocess.run(
        [sys.executable, "-c", _METRICS_CHECK],
        env={**os.environ, "PYTHONPATH": os.pathsep.join(p for p in (str(root), str(root / "backbone/torchtitan/core"), os.environ.get("PYTHONPATH")) if p)},
        capture_output=True, text=True, timeout=300,
    )
    assert done.returncode == 0 and done.stdout.strip().endswith("ok"), done.stderr[-2000:]
