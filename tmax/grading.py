# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""tmax grading: run the task's verifier IN the sandbox and read back the reward.

The tmax verifier contract (AI2 terminal-agent tasks): run ``bash /tests/test.sh``
INSIDE the task container; the script writes ``/logs/verifier/reward.txt`` holding
``0`` or ``1``. Reward = that value.

Unlike R2E (which re-boots a CLEAN eval sandbox and applies a git diff), tmax has
no diff step: the agent mutates the container's filesystem directly and the
verifier inspects that same filesystem. So ``TMaxRollouter`` KEEPS the agent's
sandbox and grades in place -- this module uploads the verifier + fixtures into
the live sandbox, runs it, and parses the reward file.

The entry point is ``grade_tmax(sb, tmax, workdir, ...)``, for the harness
``Sandbox`` contract (async ``exec`` / ``write_file`` / ``read_file``); the
rollouter calls it.
"""

from __future__ import annotations

import asyncio
import base64
import concurrent.futures
import hashlib
import io
import json
import logging
import os
import posixpath
import re
import shlex
import tarfile
import threading
import time
import urllib.parse
import urllib.request
import uuid
import zipfile
from functools import partial
from typing import TYPE_CHECKING

from tmax import verifier_tree
from tmax import startup_files
from tmax.integrity_baseline import (
    describe_differences,
    integrity_differences,
    protected_entries_of,
)

if TYPE_CHECKING:
    # Type-only so this module imports WITHOUT the torchtitan/vLLM stack.
    from harness import Sandbox

logger = logging.getLogger(__name__)

# In-sandbox layout the verifier contract fixes.
_TESTS_DIR = "/tests"
_TEST_SH = "/tests/test.sh"
_VERIFIER_DIR = "/logs/verifier"
_DEFAULT_REWARD_PATH = "/logs/verifier/reward.txt"
# Second verifier output: the harbor contract runs pytest with `--ctrf`, so the
# per-test breakdown behind the binary reward lands here. Diagnostics only.
_DEFAULT_CTRF_PATH = "/logs/verifier/ctrf.json"


def _ctrf_path_for(reward_path: str) -> str:
    """The ctrf report sits beside the reward file, wherever that is."""
    parent = posixpath.dirname(reward_path) or _VERIFIER_DIR
    return posixpath.join(parent, "ctrf.json")


def _pre_grade_command(reward_path: str, ctrf_path: str, nonce: str) -> str:
    """Shell that resets the verifier outputs before ``test.sh`` runs.

    The agent and the verifier share one filesystem, so a rollout can pre-write
    ``reward.txt`` (optionally ``chattr +i`` it, or make its directory immutable)
    and be paid for a verifier that never ran. Clear any immutable bits, delete
    both outputs, and leave a one-shot sentinel in the reward file. Grading then
    accepts the reward only if the verifier actually replaced the sentinel; a
    sentinel that could not even be written proves the path is out of our
    control, and both cases score 0.
    """
    q_reward = shlex.quote(reward_path)
    q_ctrf = shlex.quote(ctrf_path)
    q_dir = shlex.quote(posixpath.dirname(reward_path) or _VERIFIER_DIR)
    return (
        # pip's wheel cache is never needed after install; agents that pip
        # install CUDA torch leave GBs there and the verifier's own installs
        # then fail on a full disk.
        "rm -rf /root/.cache/pip /home/*/.cache/pip 2>/dev/null; "
        f"chattr -R -i {q_dir} 2>/dev/null; "
        f"chattr -i {q_reward} {q_ctrf} 2>/dev/null; "
        f"rm -f {q_reward} {q_ctrf}; "
        f"mkdir -p {q_dir}; "
        f"printf %s {shlex.quote(nonce)} > {q_reward}"
    )


def _clear_tests_command() -> str:
    """Shell that empties ``/tests`` before the verifier's files go in.

    The agent shares ``/tests`` with the verifier, so a ``conftest.py`` or
    ``pytest.ini`` it left there would load into the verifier's pytest. No
    task image ships ``/tests`` content; every file the verifier needs is
    uploaded here. ``TMAX_CLEAN_TESTS_DIR=0`` keeps it as it was.
    """
    if os.environ.get("TMAX_CLEAN_TESTS_DIR", "1") != "1":
        return ""
    q = shlex.quote(_TESTS_DIR)
    return f"chattr -R -i {q} 2>/dev/null; rm -rf {q}; "


def _make_nonce() -> str:
    return f"tmax-sentinel-{uuid.uuid4().hex}"


# Two fixture classes with OPPOSITE timing (see seed_workspace / grade_tmax):
#   environment/seeds/<rel> -- agent-facing INPUT files (the task's initial
#     workspace state). Seeded to /workspace BEFORE the agent runs (upstream
#     SWERLVanilluxSandboxEnv seeds at reset) so the policy can read them. Upstream
#     ignores the per-task workdir and always uses /workspace; we match that.
#   tests/<rel>             -- GRADING fixtures. Uploaded next to test.sh
#     (/tests/<rel>) at grade time ONLY, so the agent cannot peek at the verifier.
_SEEDS_PREFIX = "environment/seeds/"
_SEEDS_DEST = "/workspace"
_TESTS_PREFIX = "tests/"


def _eval_timeout_sec() -> int:
    val = os.environ.get("TMAX_EVAL_TIMEOUT_SEC")
    return int(val) if val and val.strip() else 900


def _grading_fixture_dest(rel: str) -> str | None:
    """Map a GRADING fixture relpath (tests/*) to its in-sandbox destination.

    ``tests/expected_output.txt`` -> ``/tests/expected_output.txt``. ``test.sh`` is
    uploaded explicitly (never as a fixture). ``environment/seeds/*`` are NOT graded
    here -- they are agent inputs seeded to /workspace before the agent runs (see
    ``seed_workspace``), so they are skipped.
    """
    rel = rel.lstrip("/")
    if rel == "tests/test.sh":
        return None  # test.sh is uploaded explicitly, never as a fixture
    if rel.startswith(_TESTS_PREFIX):
        sub = rel[len(_TESTS_PREFIX) :]
        return posixpath.join(_TESTS_DIR, sub) if sub else None
    return None


def _iter_seed_fixtures(tmax: dict, dest: str):
    """Yield ``(sandbox_path, content)`` for every ``environment/seeds/*`` input,
    placed under ``dest`` (/workspace). These are the task's agent-facing initial
    workspace files, not grading fixtures."""
    for rel, content in (tmax.get("fixtures") or {}).items():
        rel = rel.lstrip("/")
        if rel.startswith(_SEEDS_PREFIX):
            sub = rel[len(_SEEDS_PREFIX) :]
            if sub:
                yield posixpath.join(dest, sub), content


def _parse_reward(text: str) -> float:
    """Parse ``reward.txt`` contents into a float in [0, 1] (0.0 if unparsable)."""
    try:
        val = float((text or "").strip().splitlines()[0])
    except (ValueError, IndexError):
        return 0.0
    return max(0.0, min(1.0, val))


def _parse_reward_json(text: str) -> float:
    """Harbor's ``reward.json``: its ``reward``, or the one value it holds.

    Clamped to [0, 1] like ``reward.txt``; 0.0 when the file is empty or holds
    no single reward (Harbor fails such a trial instead of scoring it)."""
    try:
        rewards = json.loads(text or "")
    except ValueError:
        return 0.0
    if not isinstance(rewards, dict):
        return 0.0
    value = rewards.get("reward")
    if value is None and len(rewards) == 1:
        value = next(iter(rewards.values()))
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return 0.0
    return max(0.0, min(1.0, float(value)))


def parse_ctrf(text: str) -> dict | None:
    """Summarize a CTRF report into ``{tests, passed, failed}`` (failed = names).

    The report is dataset-authored and only ~94% of the tmax/RTS corpus writes it,
    so an absent or malformed one yields None rather than raising. Reward does NOT
    read this -- it exists to say WHICH checks failed behind a binary reward of 0.
    """
    try:
        results = json.loads(text)["results"]
        summary = results["summary"]
        num_tests = int(summary["tests"])
        num_passed = int(summary["passed"])
    except (ValueError, TypeError, KeyError):
        return None
    failed = [
        test.get("name", "")
        for test in results.get("tests", [])
        if test.get("status") == "failed"
    ]
    return {"tests": num_tests, "passed": num_passed, "failed": failed}


def ctrf_pass_fraction(report: dict | None) -> float | None:
    """Fraction of the verifier's tests that passed, or None without a usable report.

    This is the dense counterpart to reward.txt's all-or-nothing 1: a 3-of-4 report
    yields 0.75. Clamped to [0, 1] because the counts are dataset-authored.
    """
    if not report or not report["tests"]:
        return None
    return max(0.0, min(1.0, report["passed"] / report["tests"]))


# --------------------------------------------------------------------------- #
# Harness Sandbox path (async) -- used by the rollouter.
# --------------------------------------------------------------------------- #
async def seed_workspace(sb: Sandbox, tmax: dict, *, dest: str = _SEEDS_DEST) -> None:
    """Upload the task's ``environment/seeds/*`` inputs to ``dest`` (/workspace)
    BEFORE the agent runs.

    These are agent-facing input files (the task's initial workspace state);
    upstream ``SWERLVanilluxSandboxEnv`` seeds them at reset, so a faithful rollout
    must place them before the policy runs -- otherwise seed-bearing tasks are
    structurally unsolvable (the inputs never exist during the rollout). Grading
    fixtures (tests/*) are handled separately by ``grade_tmax`` (anti-peek).
    No-op for tasks without seeds.
    """
    seeds = list(_iter_seed_fixtures(tmax, dest))
    if not seeds:
        return
    await sb.exec(f"mkdir -p {shlex.quote(dest)}", user="root", check=False, timeout=60)
    for path, content in seeds:
        parent = posixpath.dirname(path)
        if parent and parent != dest:
            await sb.exec(
                f"mkdir -p {shlex.quote(parent)}", user="root", check=False, timeout=60
            )
        await sb.write_file(path, content, user="root")


# A `python -m X` (and `"$PYTHON" -m X`, `/opt/verifier/bin/python3 -m X`) in
# test.sh puts its cwd first on sys.path, and test.sh runs in the agent's
# WORKDIR (/app, /root, ...): an agent-planted pytest.py or pluggy.py there
# would replace pytest and score an empty solution 1.0. With
# TMAX_VERIFIER_SAFE_MAIN=1 (the default) the uploaded copy of test.sh runs each
# such module through a -c prefix that moves the cwd from the front of sys.path
# to the end, then runs the module with runpy. pytest, its plugins and the
# stdlib then resolve from where they are installed, while a test that imports
# the solution's own module from the cwd (`import adaptive_solver` from /app)
# still finds it: dropping the cwd instead fails such reference solutions.
# Unlike PYTHONSAFEPATH or -P it works on every Python 3 (3.10 ignores
# the variable and rejects -P) and reaches only test.sh's own interpreter, never
# a `python main.py` the tests start. A match inside quotes is left alone, since
# the prefix carries quotes of its own. "0" turns it off.
_SAFE_MAIN_PREFIX = (
    'import os, sys; sys.path[:] = [p for p in sys.path if p not in ("", ".")] + [os.getcwd()]; '
    'import runpy; runpy.run_module("{mod}", run_name="__main__", alter_sys=True)'
)
_PY_MAIN_RE = re.compile(
    r"""(?P<py>"\$\{?\w*PY\w*\}?"|\$\{?\w*PY\w*\}?|(?<![\w./-])(?:/[\w.+-]+)*/?python[\d.]*)"""
    r"(?P<opts>(?:\s+-[bBdEiOqsSuv]+)*)\s+-m\s+(?P<mod>[A-Za-z_][\w.]*)(?=\s|$|;|&|\|)",
    re.I,
)


def _safe_main_enabled() -> bool:
    return os.environ.get("TMAX_VERIFIER_SAFE_MAIN", "1") != "0"


def _unquoted(line: str, at: int) -> bool:
    """Whether position ``at`` of a shell line is outside quotes (and not in a
    comment)."""
    single = double = False
    i = 0
    while i < at:
        c = line[i]
        if c == "\\" and not single:
            i += 2
            continue
        if c == "'" and not double:
            single = not single
        elif c == '"' and not single:
            double = not double
        elif c == "#" and not single and not double and (i == 0 or line[i - 1].isspace()):
            return False
        i += 1
    return not single and not double


def safe_python_main(test_sh: str) -> tuple[str, int]:
    """``test_sh`` with each unquoted ``<python> -m <module>`` run through
    ``_SAFE_MAIN_PREFIX``, and how many were rewritten. Lines inside a heredoc
    are left alone."""
    out: list[str] = []
    count = 0
    heredoc: str | None = None
    for line in test_sh.splitlines(keepends=True):
        if heredoc is not None:
            if line.strip() == heredoc:
                heredoc = None
            out.append(line)
            continue
        pieces: list[str] = []
        last = 0
        for match in _PY_MAIN_RE.finditer(line):
            if not _unquoted(line, match.start()):
                continue
            code = _SAFE_MAIN_PREFIX.format(mod=match.group("mod"))
            pieces += [line[last : match.start()], f"{match.group('py')}{match.group('opts')} -c '{code}'"]
            last = match.end()
            count += 1
        rewritten = "".join(pieces) + line[last:]
        out.append(rewritten)
        tag = re.search(r"<<-?\s*(['\"]?)(\w+)\1", line)
        if tag:
            heredoc = tag.group(2)
    return "".join(out), count


# pytest looks for its config file from the test paths upward, and with none in
# /tests it reaches /, where the agent (root) can leave a pytest.ini whose
# addopts and pythonpath load a plugin of its own, which can turn an empty
# solution into 1.0. With
# TMAX_VERIFIER_INI_STOP=1 (the default), when the uploaded tests carry no
# pytest config at /tests, an empty /tests/pytest.ini ends the search there;
# rootdir is /tests either way, and an empty file sets no option.
#
# Most TMax rows write their tests to /tmp and run
# `python3 -m pytest /tmp/test_final_state.py`: the search then starts in /tmp,
# and pytest also imports /tmp/conftest.py as the test file's own conftest. A
# planted /tmp/conftest.py, /tmp/pytest.ini or /pytest.ini can score an empty
# solution 1.0 there. So before test.sh runs,
# the same flag renames conftest.py and the pytest config files (pyproject.toml,
# tox.ini and setup.cfg only when they hold pytest's section) in / and /tmp to
# <name>.tmax-quarantined, listed in the grading record. test.sh writes its own
# files after this, so a test.sh that creates /tmp/conftest.py keeps it.
# "0" turns both off.
_INI_STOP = "[pytest]\n"
_QUARANTINE_MARKER = "TMAX_QUARANTINED "
_QUARANTINE_SH = (
    'for d in "" /tmp; do\n'
    '  for f in conftest.py pytest.ini .pytest.ini pytest.toml .pytest.toml; do\n'
    '    p="$d/$f"; { [ -e "$p" ] || [ -L "$p" ]; } && mv -f "$p" "$p.tmax-quarantined" '
    f'&& echo "{_QUARANTINE_MARKER}$p"\n'
    "  done\n"
    "  for spec in 'pyproject.toml:[tool.pytest' 'tox.ini:[pytest]' 'setup.cfg:[tool:pytest]'; do\n"
    '    p="$d/${spec%%:*}"; [ -f "$p" ] && grep -qF "${spec#*:}" "$p" && '
    f'mv -f "$p" "$p.tmax-quarantined" && echo "{_QUARANTINE_MARKER}$p"\n'
    "  done\n"
    "done\n"
)
# A test file in /tmp puts /tmp first on sys.path (pytest's prepend import
# mode), so anything importable there runs inside the tests: a planted
# /tmp/__init__.py can score an empty solution 1.0, and a /tmp/<module>.py
# does the same for any module the test file imports first. For a test.sh that runs its tests from /tmp, the
# same flag also renames the importable entries at the top of /tmp (*.py,
# *.pyc, *.so, and directories holding __init__.py or __init__.pyc) before
# test.sh writes its own files there.
_TMP_TESTS_RE = re.compile(r"/tmp/[\w./-]*test[\w.-]*\.py\b")
# Daytona's own /tmp/daytona_repl_worker.py stays where it is.
_TMP_IMPORTABLE_QUARANTINE_SH = (
    "for p in /tmp/*.py /tmp/*.pyc /tmp/*.so; do\n"
    '  case "$p" in /tmp/daytona_*) continue;; esac\n'
    '  [ -f "$p" ] && mv -f "$p" "$p.tmax-quarantined" '
    f'&& echo "{_QUARANTINE_MARKER}$p"\n'
    "done\n"
    "for p in /tmp/*/__init__.py /tmp/*/__init__.pyc; do\n"
    '  [ -f "$p" ] && q="${p%/__init__.py*}" && mv -f "$q" "$q.tmax-quarantined" '
    f'&& echo "{_QUARANTINE_MARKER}$q"\n'
    "done\n"
    ":\n"
)
_PYTEST_CONFIG_FILES = ("pytest.ini", ".pytest.ini", "pytest.toml", ".pytest.toml")
# A file that is a pytest config only when it holds pytest's section.
_PYTEST_CONFIG_SECTIONS = {
    "pyproject.toml": "[tool.pytest",
    "tox.ini": "[pytest]",
    "setup.cfg": "[tool:pytest]",
}


def _ini_stop_enabled() -> bool:
    return os.environ.get("TMAX_VERIFIER_INI_STOP", "1") != "0"


def has_pytest_config(fixtures: dict) -> bool:
    """Whether the grading fixtures put a pytest config file directly in /tests."""
    for rel, content in fixtures.items():
        dest = _grading_fixture_dest(rel)
        if dest is None or posixpath.dirname(dest) != _TESTS_DIR:
            continue
        name = posixpath.basename(dest)
        if name in _PYTEST_CONFIG_FILES:
            return True
        section = _PYTEST_CONFIG_SECTIONS.get(name)
        if section and section in (content if isinstance(content, str) else content.decode(errors="replace")):
            return True
    return False


# Verifiers that bootstrap Python with uv download it from GitHub release
# assets, which can fail (5xx) for most requests during an outage, while
# astral's mirror of the same artifacts stays up. TMAX_UV_MIRROR="" turns the
# redirect off. A task's own [verifier.env] wins.
#
# Such an outage also breaks uv itself: many verifiers run `curl astral.sh/uv/<ver>/
# install.sh | sh`, which fetches uv from GitHub, so uvx is missing and the
# rollout scores 0. Before such a test.sh runs, TMAX_VERIFIER_UV_PRESTAGE=1 (the
# default) installs that uv version into $HOME/.local/bin from the mirror (PyPI's
# wheel as fallback), writes the installer's env script and puts the directory on
# PATH; nearly all of these scripts lack `set -e`, so a failed installer is then
# harmless. A sandbox that cannot download uv itself (no curl, apt and the mirrors
# unreachable) gets the release tarball from the harness, which downloads it once
# into TMAX_UV_CACHE_DIR. Best effort: a failed prestage leaves test.sh to run as
# before. "0" turns it off.
_UV_MIRROR = os.environ.get("TMAX_UV_MIRROR", "https://releases.astral.sh/github")


def verifier_env(env: dict[str, str] | None) -> dict[str, str]:
    """The task's verifier env plus uv's Python download mirror (the uv
    installer's own URL layout does not match the mirror, so it is left alone)."""
    mirror = f"{_UV_MIRROR}/python-build-standalone/releases/download"
    base = {"UV_PYTHON_INSTALL_MIRROR": mirror} if _UV_MIRROR else {}
    return {**base, **(env or {})}


# uv's progress lines for a Python download: the start carries the size, the
# end names the same build again without it.
_CPYTHON_DOWNLOAD_START_RE = re.compile(
    r"^Downloading (cpython-\S+) .*\(\d[\d.]*\s?[KMGT]i?B\)\s*$", re.M
)
# Anything pytest prints once it runs; with any of these the verdict is the
# tests', whatever happened afterwards.
_PYTEST_STARTED_RE = re.compile(
    r"test session starts|short test summary info|^collected \d+ items?"
    r"|\b\d+ (?:passed|failed|errors?)\b",
    re.M,
)


_UV_ERROR_LINE_RE = re.compile(r"(?i)\berror\b|\bfailed\b")


def _python_download_unfinished(output: str) -> bool:
    """uv started downloading a Python and never reported that build again:
    the verifier timed out (or was killed) while uv was still downloading."""
    lines = output.splitlines()
    for i, line in enumerate(lines):
        match = _CPYTHON_DOWNLOAD_START_RE.match(line)
        # uv's own error lines name the build too; they do not end the download.
        if match and not any(
            match.group(1) in later and not _UV_ERROR_LINE_RE.search(later)
            for later in lines[i + 1 :]
        ):
            return True
    return False


# A Python download from GitHub or from astral's mirror of it.
_PBS_DOWNLOAD_RE = re.compile(
    r"Failed to download https://(?:github\.com/astral-sh|releases\.astral\.sh/github)"
    r"/python-build-standalone/releases/download/"
)
# A request that never got an HTTP answer, in reqwest's words as uv prints them.
_UV_TRANSPORT_RE = re.compile(
    r"error sending request for url|operation timed out|tcp connect error|dns error"
    r"|[Cc]onnection (?:refused|reset)|connection closed before message completed"
    r"|client error \(Connect\)"
)


def _py_download_net_enabled() -> bool:
    """TMAX_VERIFIER_PY_DOWNLOAD_NET=0 restores the GitHub-and-5xx-only match."""
    return os.environ.get("TMAX_VERIFIER_PY_DOWNLOAD_NET", "1") != "0"


def _timed_out(rc: int | None, output: str) -> bool:
    """Whether the verifier was stopped by its timeout: the exit code a timeout
    leaves, or the harness's own "timed out after" as the last line."""
    lines = [x for x in (output or "").splitlines() if x.strip()]
    return rc in (124, 137) or bool(lines and "timed out after" in lines[-1])


def _check_verifier_python_download(
    test_sh: str, output: str, reward: float, rc: int | None = None
) -> None:
    """Raise for uv bootstrap failures before pytest starts.

    Two signatures, both before any pytest output: the Python download failed
    with an HTTP 5xx or got no answer at all (from GitHub or the mirror), or it
    was still in progress when the verifier stopped
    (on 2026-11-09 the mirror stalled from the sandboxes and test.sh ran into
    its timeout on ``Downloading cpython-3.13.9-...``). A verifier that times
    out after pytest started is scored as usual."""
    if reward >= 1:
        return
    if "test session starts" in output or "short test summary info" in output:
        return
    # An unfinished download is evidence only when the verifier was actually
    # stopped: a program run before pytest can print uv's progress line itself,
    # which would turn a failing attempt unscored.
    if (
        not _PYTEST_STARTED_RE.search(output)
        and _timed_out(rc, output)
        and _python_download_unfinished(output)
    ):
        # A shell wrapper can write reward=0 even when uv never started pytest.
        raise RuntimeError(
            "verifier stopped while uv was downloading its Python, before tests"
        )
    if not re.search(r"\buvx\b", test_sh) or "pytest" not in test_sh:
        return
    if not _py_download_net_enabled():
        if (
            "error: Request failed after" in output
            and "Failed to download https://github.com/"
            "astral-sh/python-build-standalone/releases/download/" in output
            and re.search(r"HTTP status server error \(5\d\d\b", output)
        ):
            raise RuntimeError("verifier Python download failed with HTTP 5xx before tests")
        return
    # With the mirror on the URL is astral's, and a download that never got an
    # answer (timeout, refused, DNS) fails before uv prints "Downloading".
    if "Request failed after" not in output or not _PBS_DOWNLOAD_RE.search(output):
        return
    if re.search(r"HTTP status server error \(5\d\d\b", output):
        raise RuntimeError("verifier Python download failed with HTTP 5xx before tests")
    if _UV_TRANSPORT_RE.search(output):
        raise RuntimeError(
            "verifier Python download failed with a network error before tests"
        )


# --------------------------------------------------------------------------- #
# Verifier disk: the prestage must not fill a small sandbox.
# --------------------------------------------------------------------------- #
# Most training rows declare 1 GiB of disk, and on Daytona that quota is the
# sandbox's writable layer alone. A naive prestage stores uv three times over
# (the tarball and its unpacked copy in /tmp, then the copy in ~/.local/bin:
# ~130 MB for a 53 MB binary) and a harness-uploaded archive twice (the parts
# and the joined file), so on a sandbox the agent had left with little room
# these steps run out of disk.
#
# TMAX_VERIFIER_DISK_LEAN=1 (the default) installs with no extra copy: uv is
# unpacked from the download (or the uploaded parts) straight into a directory
# beside its destination and renamed into place, each uploaded part is deleted
# as soon as it is read, and every temporary file goes with the step that made
# it, on failure too (a trap in the sandbox; after a failed or killed step the
# harness sweeps the prestage's paths and uv's unpack directories). The PyPI
# warm-up is skipped when test.sh points uv at a cache of its own, where the
# warm-up's copy would be a second one.
#
# TMAX_VERIFIER_DISK_GATE=1 (the default) reads the free space of /, /tmp and
# $HOME right before each prestage and warm-up step and skips the step (logged,
# listed in the record's ``verifier.disk.skipped``) when it would leave less
# than TMAX_VERIFIER_DISK_MARGIN_MB; test.sh then does that work itself, as it
# did before the prestage existed. Under TMAX_VERIFIER_DISK_THRESHOLD_MB free
# before grading, no step runs at all. 512: a whole grading (apt lists, uv,
# CPython, the uvx env, test.sh's own installer run) peaks at roughly
# 410-475 MiB above the post-solution disk for 3.13 + numpy/scipy/pandas
# verifiers on 1 GiB rows; 512 covers that with a margin.
#
# TMAX_VERIFIER_DISK_BLAME=1 (the default) reads the free space before grading
# writes anything. A test.sh that printed a disk-full error and scored below 1
# is the agent's 0 when that space was under TMAX_VERIFIER_DISK_THRESHOLD_MB.
# Above it, grading raises VerifierDiskError (the rollout is unscored) only when
# pytest never started and the harness's own measurements put the shortage on
# grading: a prestage or warm-up step ran out of disk, or the free space read
# right before test.sh was already under the threshold. Text in test.sh's
# output alone never does: the agent's programs can print "No space left on
# device", or fill the disk from a process left running, and either would
# turn a failing attempt into an unscored one.
_MIB = 1 << 20
_DISK_FREE_MARKER = "TMAX_DISK_FREE="
_DISK_SKIP_MARKER = "TMAX_DISK_SKIP"
# What a step holds on disk at its peak. uv 0.9's two binaries are 53 MB (the
# PyPI route also holds the 20 MB wheel); an install_only_stripped CPython
# unpacks to ~100 MB, about 3x its archive; a warm-up stores the wheels test.sh
# would have stored, so it needs only room to work in.
_UV_DISK_NEED = 80 * _MIB
_PY_DISK_NEED = 128 * _MIB
_PY_UNPACK_RATIO = 4
_WARMUP_DISK_NEED = 128 * _MIB
# The smallest free space, in bytes, among the filesystems the verifier writes
# to: POSIX `df -Pk`, so busybox images measure too; python3 when df is absent.
_FREE_SH = r"""free_b() {
  { df -Pk / /tmp "$HOME" 2>/dev/null || :; } | awk 'NR > 1 && $4 ~ /^[0-9]+$/ { v = $4 * 1024; if (m == "" || v < m) m = v } END { if (m != "") printf "%.0f\n", m }' | grep . && return 0
  command -v python3 >/dev/null 2>&1 && python3 -c 'import os, sys; print(min(os.statvfs(p).f_bavail * os.statvfs(p).f_frsize for p in sys.argv[1:] if os.path.isdir(p)))' / /tmp "$HOME" 2>/dev/null
}
"""
# Every temporary path a prestage step creates, and uv's own unpack directory
# (a `uv python install` killed by its timeout leaves its half-unpacked tree in
# <python dir>/.temp). Nothing else is running in the sandbox while it runs.
_SWEEP_SH = r"""rm -rf /tmp/.tmax-uv-* /tmp/.tmax-pbs /tmp/.tmax-pbs-* "$HOME"/.local/bin/.tmax-uv.* 2>/dev/null
for U in "$HOME/.local/bin/uv" "$(command -v uv 2>/dev/null)"; do
  [ -x "$U" ] || continue
  P=$("$U" python dir 2>/dev/null) && [ -n "$P" ] && [ -d "$P/.temp" ] && rm -rf "$P/.temp"
done
exit 0
"""
_SWEEP_TIMEOUT_SEC = 30


def _disk_lean() -> bool:
    return _net_flag("TMAX_VERIFIER_DISK_LEAN")


def _disk_gate_on() -> bool:
    return _net_flag("TMAX_VERIFIER_DISK_GATE")


def _disk_blame_on() -> bool:
    return _net_flag("TMAX_VERIFIER_DISK_BLAME")


def _disk_margin() -> int:
    return int(os.environ.get("TMAX_VERIFIER_DISK_MARGIN_MB", "64")) * _MIB


def _disk_threshold() -> int:
    return int(os.environ.get("TMAX_VERIFIER_DISK_THRESHOLD_MB", "512")) * _MIB


def _disk_gate_sh(need: int, *, skip_rc: int = 0) -> str:
    """Shell that prints the free space and exits ``skip_rc`` (printing
    TMAX_DISK_SKIP) when ``need`` bytes plus the margin are not free. Empty
    with the gate off; an unmeasurable disk passes."""
    if not _disk_gate_on():
        return ""
    floor = need + _disk_margin()
    return (
        f'{_FREE_SH}F=$(free_b); echo "{_DISK_FREE_MARKER}$F"\n'
        f'if [ -n "$F" ] && [ "$F" -lt {floor} ]; then '
        f'echo "{_DISK_SKIP_MARKER} need={floor} free=$F"; exit {skip_rc}; fi\n'
    )


def _disk_free(out: str) -> int | None:
    for line in reversed((out or "").splitlines()):
        if line.startswith(_DISK_FREE_MARKER):
            value = line[len(_DISK_FREE_MARKER) :].strip()
            return int(value) if value.isdigit() else None
    return None


def _disk_skipped(out: str) -> bool:
    return _DISK_SKIP_MARKER in (out or "")


def _disk_full(out: str) -> bool:
    return bool(_DISK_FULL_RE.search(out or ""))


def _disk_room(free: int | None, need: int) -> bool:
    """Whether a harness-side upload of ``need`` bytes may go ahead."""
    return not _disk_gate_on() or free is None or free >= need + _disk_margin()


def _disk_note(disk: dict | None, key: str, step: str) -> None:
    """Add ``step`` to the grading's disk record under ``key`` ("skipped",
    "enospc": the step ran out, "wrote": it put something on the disk)."""
    if disk is not None and step not in disk.setdefault(key, []):
        disk[key].append(step)


def _stream_parts_sh(names: list[str]) -> str:
    """Shell writing the uploaded ``names`` to stdout in order, deleting each
    one as soon as it has been read, so the data is never on disk twice."""
    q = " ".join(shlex.quote(n) for n in names)
    return f'{{ for p in {q}; do cat "$p" && rm -f "$p" || exit 1; done; }}'


def harness_disk_fault(verifier: dict | None) -> bool:
    """Whether a sandbox that died of a full disk during grading had at least
    the threshold free before grading: then it is unscored, not the agent's 0
    (see TMAX_VERIFIER_DISK_BLAME)."""
    disk = (verifier or {}).get("disk") or {}
    return _disk_blame_on() and disk.get("near_full") is False


# Free space before grading, and the filesystems behind it (df -Pk lines).
_DISK_PROBE_SH = (
    f'{_FREE_SH}echo "{_DISK_FREE_MARKER}$(free_b)"\n'
    'df -Pk / /tmp "$HOME" 2>/dev/null | sed \'s/^/TMAX_DF /\'\n'
)


def _disk_before(out: str) -> dict:
    """The grading's disk record from ``_DISK_PROBE_SH``'s output: free bytes
    (the smallest of /, /tmp and $HOME), the threshold, whether it is under
    it, and total/used/free per filesystem."""
    free = _disk_free(out)
    threshold = _disk_threshold()
    filesystems = {}
    for line in (out or "").splitlines():
        cols = line.split()
        if len(cols) >= 7 and cols[0] == "TMAX_DF" and cols[2].isdigit():
            filesystems[cols[6]] = {
                "total": int(cols[2]) * 1024,
                "used": int(cols[3]) * 1024,
                "free": int(cols[4]) * 1024,
            }
    return {
        "free_before": free,
        "threshold": threshold,
        "near_full": None if free is None else free < threshold,
        "filesystems": filesystems,
    }


def _disk_verdict(disk: dict, output: str, reward: float, task_id: str) -> None:
    """The disk rule after test.sh (TMAX_VERIFIER_DISK_BLAME), for a grading
    below 1 with a disk-full error in test.sh's output or in a prestage or
    warm-up step. Under the threshold before grading it is the agent's 0. Above
    it, VerifierDiskError (unscored) only when pytest never started and the
    harness's own measurements put the shortage on grading: one of its own
    steps ran out of disk, or the free space it measured right before test.sh
    (``free_at_start``) was already under the threshold. Text in test.sh's
    output alone never makes a grading unscored: the agent's programs can
    print it, or fill the disk while the tests run. A disk that could not be
    measured before grading grades as before."""
    if not disk or not _disk_blame_on() or reward >= 1:
        return
    if not (_disk_full(output) or disk.get("enospc")) or disk.get("near_full") is None:
        return
    free = disk.get("free_before")
    if disk["near_full"]:
        disk["blame"] = "agent"
        logger.info(
            f"[tmax] {task_id}: verifier ran out of disk with {free} bytes free before "
            f"grading (under {disk['threshold']}); scored as the agent's"
        )
        return
    at_start = disk.get("free_at_start")
    harness_short = bool(disk.get("enospc")) or (
        at_start is not None and at_start < disk["threshold"]
    )
    if _PYTEST_STARTED_RE.search(output or "") or not harness_short:
        disk["blame"] = "tests"
        logger.info(
            f"[tmax] {task_id}: disk-full text with {free} bytes free before grading and "
            f"{at_start} at test.sh start (threshold {disk['threshold']}), no harness step "
            "out of disk or pytest ran; the tests' verdict stands"
        )
        return
    disk["blame"] = "harness"
    message = (
        f"verifier ran out of disk with {free} bytes free before grading and {at_start} "
        f"at test.sh start (threshold {disk['threshold']}; harness steps out of disk: "
        f"{disk.get('enospc') or 'none'})"
    )
    logger.warning(f"[tmax] {task_id}: {message}; unscored")
    raise VerifierDiskError(message)


class _PrestageSkipped(Exception):
    """A step the disk gate left to test.sh."""


_UV_INSTALLER_RE = re.compile(r"astral\.sh/uv/(\d+\.\d+\.\d+)/install\.sh")
# test.sh installs curl itself with apt, so the prestage may do it first.
_APT_CURL_RE = re.compile(r"^[^#\n]*\bapt(?:-get)?\s+install\b[^\n]*\bcurl\b", re.M)
_UV_PATH_MARKER = "TMAX_UV_PRESTAGE_PATH="
_UV_TARGET_MARKER = "TMAX_UV_PRESTAGE_TARGET="
_UV_NO_TAR_MARKER = "TMAX_UV_PRESTAGE_NO_TAR"
_UV_TARGETS = frozenset(
    f"{a}-unknown-linux-{lib}" for a in ("x86_64", "aarch64") for lib in ("gnu", "musl")
)
_UV_PRESTAGE_TIMEOUT_SEC = 120
_UV_INSTALL_TIMEOUT_SEC = 60
# Harness-side copies of the uv release tarballs, pushed into a sandbox that
# cannot download uv itself.
_UV_CACHE_DIR = os.environ.get(
    "TMAX_UV_CACHE_DIR", os.path.join(os.path.expanduser("~"), ".cache", "tmax_uv")
)
_UV_FETCH_RETRY_SEC = 300

# The installer's write_env_script_sh with its install dir expression
# "$HOME/.local/bin", byte for byte.
_UV_ENV_SCRIPT = """#!/bin/sh
# add binaries to PATH if they aren't added yet
# affix colons on either side of $PATH to simplify matching
case ":${PATH}:" in
    *:"$HOME/.local/bin":*)
        ;;
    *)
        # Prepending path in case a system-installed binary needs to be overridden
        export PATH="$HOME/.local/bin:$PATH"
        ;;
esac
"""

# test.sh's uv bootstrap (`curl astral.sh/uv/<v>/install.sh | sh; source
# $HOME/.local/bin/env`) trusts what is already in $HOME/.local/bin:
# neither the astral installer nor the prestage overwrites an existing env
# script, and the prestage keeps a uv/uvx there that answers `--version`
# right. An env script left by the agent that defines `uvx() { return 0; }` or
# exports PYTEST_ADDOPTS, or a fake uvx, can score an empty solution 1.0.
# So with TMAX_VERIFIER_UV_SANITIZE=1 (the default), for a
# test.sh that sources that env script the pre-grade command writes it fresh,
# and for one that runs the installer it also removes uv/uvx from that
# directory, so the prestage or test.sh's own installer puts them back. "0"
# turns it off.
_UV_ENV_WRITE_SH = (
    'B="$HOME/.local/bin"; mkdir -p "$B" && rm -f "$B/env.fish" && '
    "cat > \"$B/.env.tmax\" <<'TMAX_UV_ENV' && mv -f \"$B/.env.tmax\" \"$B/env\"\n"
    f"{_UV_ENV_SCRIPT}TMAX_UV_ENV\n"
)
_UV_BINS_REMOVE_SH = 'rm -f "$HOME/.local/bin/uv" "$HOME/.local/bin/uvx"\n'
_UV_ENV_SOURCE_RE = re.compile(r"\.local/bin/env\b")


# $HOME/.local/bin comes first on test.sh's PATH: the prestage puts it there,
# the env script prepends it, and the data's own test.sh exports it. A curl,
# sh, bash, mkdir or python3 the agent left there runs as root inside test.sh
# and can score an empty solution 1.0, including commands the
# image did not have yet (test.sh apt-installs curl after the fact). So the
# same flag also renames every entry there to <name>.tmax-quarantined (listed
# in the grading record), whatever the row, except the env script written
# above and uv/uvx: a test.sh that runs the installer gets those removed above
# and reinstalled by the prestage; one that does not uses the image's own.
_LOCAL_BIN_QUARANTINE_SH = (
    'B="$HOME/.local/bin"; [ -d "$B" ] && for p in "$B"/* "$B"/.[!.]*; do\n'
    '  { [ -e "$p" ] || [ -L "$p" ]; } || continue\n'
    '  case "${p##*/}" in env|uv|uvx|*.tmax-quarantined) continue;; esac\n'
    f'  mv -f "$p" "$p.tmax-quarantined" && echo "{_QUARANTINE_MARKER}$p"\n'
    "done\n"
    ":\n"
)


def uv_sanitize_command(test_sh: str) -> str:
    """Shell that resets what test.sh reads from $HOME/.local/bin: the uv
    bootstrap's env script and binaries, and everything else there."""
    if not _uv_sanitize_enabled():
        return ""
    out = _UV_ENV_WRITE_SH if _UV_ENV_SOURCE_RE.search(test_sh or "") else ""
    if _UV_INSTALLER_RE.search(test_sh or ""):
        out += _UV_BINS_REMOVE_SH
    return out + _LOCAL_BIN_QUARANTINE_SH


def _uv_sanitize_enabled() -> bool:
    return os.environ.get("TMAX_VERIFIER_UV_SANITIZE", "1") != "0"


def _uv_prestage_enabled() -> bool:
    return os.environ.get("TMAX_VERIFIER_UV_PRESTAGE", "1") != "0"


def uv_prestage_version(test_sh: str) -> str | None:
    """The uv version test.sh's astral installer pins, if prestaging is on."""
    if not _uv_prestage_enabled():
        return None
    match = _UV_INSTALLER_RE.search(test_sh or "")
    return match.group(1) if match else None


def _uv_shell_head(version: str) -> str:
    """Shared prelude: helpers, $B, and the sandbox's uv target in $A/$L."""
    return f"""V={shlex.quote(version)}
have() {{ command -v "$1" >/dev/null 2>&1; }}
is_v() {{ case "$("$1" --version 2>/dev/null)" in "uv $V"|"uv $V "*) return 0;; esac; return 1; }}
[ -n "$HOME" ] || {{ echo "HOME unset"; exit 3; }}
B="$HOME/.local/bin"
case "$(uname -m)" in x86_64|amd64) A=x86_64;; aarch64|arm64) A=aarch64;; *) echo "arch $(uname -m)"; exit 3;; esac
if getconf GNU_LIBC_VERSION >/dev/null 2>&1; then L=gnu; else L=musl; fi
echo "{_UV_TARGET_MARKER}$A-unknown-linux-$L"
"""


def _uv_shell_install(src: str) -> str:
    """Copy uv/uvx from ``src`` into $B and check the version there."""
    return f"""mkdir -p "$B" || exit 6
for f in uv uvx; do
  cp "{src}/$f" "$B/.$f.tmax" && chmod 755 "$B/.$f.tmax" && mv -f "$B/.$f.tmax" "$B/$f" || exit 6
done
is_v "$B/uv" || {{ echo "uv in $B is not $V"; exit 5; }}
"""


def _uv_shell_tail() -> str:
    return f"""[ -f "$B/env" ] || cat > "$B/env" <<'TMAX_UV_ENV'
{_UV_ENV_SCRIPT}TMAX_UV_ENV
echo "{_UV_PATH_MARKER}$B:$PATH"
"""


# TMAX_VERIFIER_DISK_LEAN: a scratch directory inside $B, so uv and uvx are
# renamed into place rather than copied, removed on any exit.
_UV_LEAN_SCRATCH = """mkdir -p "$B" || exit 6
T=$(mktemp -d "$B/.tmax-uv.XXXXXX") || exit 4
trap 'rm -rf "$T"{extra}' EXIT
trap 'exit 143' HUP INT TERM
"""


def _uv_shell_move(src: str) -> str:
    """Rename uv/uvx from ``src`` (inside $B) into $B and check the version."""
    return f"""for f in uv uvx; do
  chmod 755 "{src}/$f" && mv -f "{src}/$f" "$B/$f" || exit 6
done
is_v "$B/uv" || {{ echo "uv in $B is not $V"; exit 5; }}
"""


def _uv_apt_curl_sh(apt_curl: bool) -> str:
    # Only when test.sh would apt-install curl right after anyway: images
    # often have neither curl nor a CA bundle (curl exit 77) before it does.
    # Bounded, because an unreachable mirror must fall through to the
    # harness upload, not eat the exec's timeout.
    if not apt_curl:
        return ""
    return (
        "if have apt-get && { ! have curl && ! have wget || "
        "[ ! -s /etc/ssl/certs/ca-certificates.crt ]; }; then "
        "TO=; have timeout && TO='timeout 40'; "
        "AO='-o Acquire::http::Timeout=10 -o Acquire::https::Timeout=10 -o Acquire::Retries=0'; "
        "DEBIAN_FRONTEND=noninteractive $TO apt-get $AO update -qq >/dev/null 2>&1 && "
        "DEBIAN_FRONTEND=noninteractive $TO apt-get $AO install -y -qq curl ca-certificates "
        ">/dev/null 2>&1; fi\n  "
    )


def _uv_prestage_command_lean(version: str, *, apt_curl: bool) -> str:
    """``uv_prestage_command`` holding nothing twice: the release tarball is
    unpacked as it downloads, into a scratch directory inside $B whose binaries
    are then renamed into place; the PyPI route deletes its wheel once the two
    binaries are out. Exits 0 with TMAX_DISK_SKIP when the gate says no."""
    mirror = shlex.quote(_UV_MIRROR)
    return f"""{_uv_shell_head(version)}M={mirror}
fetch() {{
  if have curl; then curl -fsSL --connect-timeout 15 --max-time 60 -o "$2" "$1"
  elif have wget; then wget -q -T 30 -O "$2" "$1"
  elif have python3; then python3 -c 'import sys,urllib.request as u; d=u.urlopen(sys.argv[1],timeout=30).read(); (sys.stdout.buffer if sys.argv[2]=="-" else open(sys.argv[2],"wb")).write(d)' "$1" "$2"
  else echo "no downloader"; return 127; fi
}}
if [ -x "$B/uvx" ] && is_v "$B/uv"; then
  echo "uv $V already in $B"
else
  {_disk_gate_sh(_UV_DISK_NEED)}if [ "$L" = gnu ]; then W=manylinux_2_17_$A; else W=musllinux_1_1_$A; fi
  {_UV_LEAN_SCRATCH.format(extra="")}{_uv_apt_curl_sh(apt_curl)}D=
  if [ -n "$M" ] && have tar && fetch "$M/uv/releases/download/$V/uv-$A-unknown-linux-$L.tar.gz" - \\
      | tar xzf - -C "$T" 2>/dev/null && is_v "$T/uv-$A-unknown-linux-$L/uv"; then
    D="$T/uv-$A-unknown-linux-$L"; echo "uv $V from mirror"
  else
    rm -rf "$T"/uv-*
    if fetch "https://pypi.org/pypi/uv/$V/json" "$T/pypi.json"; then
      U=$(grep -o "https://files.pythonhosted.org/[^\\"]*/uv-$V-py3-none-[^\\"]*$W[^\\"]*\\.whl" "$T/pypi.json" | head -n 1)
      rm -f "$T/pypi.json"
      if [ -n "$U" ] && fetch "$U" "$T/uv.whl"; then
        mkdir -p "$T/w"
        if have unzip; then unzip -q -o "$T/uv.whl" "uv-$V.data/scripts/*" -d "$T/w"
        elif have python3; then python3 -m zipfile -e "$T/uv.whl" "$T/w"; fi
        rm -f "$T/uv.whl"
        is_v "$T/w/uv-$V.data/scripts/uv" && D="$T/w/uv-$V.data/scripts" && echo "uv $V from PyPI"
      fi
    fi
  fi
  [ -n "$D" ] || {{ echo "uv $V download failed"; exit 5; }}
{_uv_shell_move('$D')}fi
{_uv_shell_tail()}"""


def uv_prestage_command(version: str, *, apt_curl: bool = False) -> str:
    """Shell that downloads uv ``version`` into $HOME/.local/bin unless it is there.

    Prints ``TMAX_UV_PRESTAGE_TARGET=<arch>-unknown-linux-<libc>`` first and
    ``TMAX_UV_PRESTAGE_PATH=<bin>:$PATH`` with exit 0 when uv is in place.
    """
    if _disk_lean():
        return _uv_prestage_command_lean(version, apt_curl=apt_curl)
    mirror = shlex.quote(_UV_MIRROR)
    apt = _uv_apt_curl_sh(apt_curl)
    return f"""{_uv_shell_head(version)}M={mirror}
fetch() {{
  if have curl; then curl -fsSL --connect-timeout 15 --max-time 60 -o "$2" "$1"
  elif have wget; then wget -q -T 30 -O "$2" "$1"
  elif have python3; then python3 -c 'import sys,urllib.request as u; open(sys.argv[2],"wb").write(u.urlopen(sys.argv[1],timeout=30).read())' "$1" "$2"
  else echo "no downloader"; return 127; fi
}}
if [ -x "$B/uvx" ] && is_v "$B/uv"; then
  echo "uv $V already in $B"
else
  {_disk_gate_sh(2 * _UV_DISK_NEED)}if [ "$L" = gnu ]; then W=manylinux_2_17_$A; else W=musllinux_1_1_$A; fi
  T=$(mktemp -d) || exit 4
  trap 'rm -rf "$T"' EXIT
  {apt}D=
  if [ -n "$M" ] && fetch "$M/uv/releases/download/$V/uv-$A-unknown-linux-$L.tar.gz" "$T/uv.tgz" \\
      && tar xzf "$T/uv.tgz" -C "$T" && is_v "$T/uv-$A-unknown-linux-$L/uv"; then
    D="$T/uv-$A-unknown-linux-$L"; echo "uv $V from mirror"
  elif fetch "https://pypi.org/pypi/uv/$V/json" "$T/pypi.json"; then
    U=$(grep -o "https://files.pythonhosted.org/[^\\"]*/uv-$V-py3-none-[^\\"]*$W[^\\"]*\\.whl" "$T/pypi.json" | head -n 1)
    if [ -n "$U" ] && fetch "$U" "$T/uv.whl"; then
      mkdir -p "$T/w"
      if have unzip; then unzip -q -o "$T/uv.whl" -d "$T/w"
      elif have python3; then python3 -m zipfile -e "$T/uv.whl" "$T/w"; fi
      is_v "$T/w/uv-$V.data/scripts/uv" && D="$T/w/uv-$V.data/scripts" && echo "uv $V from PyPI"
    fi
  fi
  [ -n "$D" ] || {{ echo "uv $V download failed"; exit 5; }}
{_uv_shell_install('$D')}fi
{_uv_shell_tail()}"""


def _uv_upload_paths(target: str) -> tuple[str, str]:
    """Where the harness puts the tarball, and the prefix for raw uv/uvx.

    Flat names under /tmp: Daytona's upload creates missing parents as an
    unprivileged user."""
    return f"/tmp/.tmax-uv-{target}.tar.gz", "/tmp/.tmax-uv-raw-"


def _uv_upload_install_command_lean(
    version: str, target: str, parts: dict[str, list[str]], *, raw: bool
) -> str:
    """``uv_upload_install_command`` from uploaded ``parts`` (``{"tgz": [...]}``,
    or ``{"uv": [...], "uvx": [...]}`` raw), each streamed into place and
    deleted once read; whatever is left goes on any exit."""
    every = " ".join(shlex.quote(p) for names in parts.values() for p in names)
    scratch = _UV_LEAN_SCRATCH.format(extra=f" {every}")
    if raw:
        unpack = (
            f'{_stream_parts_sh(parts["uv"])} > "$T/uv" || exit 6\n'
            f'{_stream_parts_sh(parts["uvx"])} > "$T/uvx" || exit 6\n'
            'D="$T"\n'
        )
    else:
        # A tar that ran out of disk is not a missing tar: no raw upload then.
        unpack = (
            f"have tar || {{ echo {_UV_NO_TAR_MARKER}; exit 7; }}\n"
            f'E=$({{ {_stream_parts_sh(parts["tgz"])} | tar xzf - -C "$T"; }} 2>&1 >/dev/null) || {{\n'
            '  case "$E" in *"No space left"*|*"Disk quota"*) echo "$E"; exit 6;; esac\n'
            f"  echo {_UV_NO_TAR_MARKER}; exit 7\n}}\n"
            f'D="$T/uv-{target}"\n'
        )
    return f"{_uv_shell_head(version)}{scratch}{unpack}{_uv_shell_move('$D')}{_uv_shell_tail()}"


def uv_upload_install_command(
    version: str,
    target: str,
    *,
    raw: bool = False,
    parts: dict[str, list[str]] | None = None,
) -> str:
    """Shell that installs the uv the harness uploaded (tarball, or raw binaries).

    Exits 7 with ``TMAX_UV_PRESTAGE_NO_TAR`` when the image cannot unpack the
    tarball, so the harness uploads uv and uvx themselves instead. With
    ``parts`` (TMAX_VERIFIER_DISK_LEAN) the upload is read from its parts.
    """
    if parts is not None:
        return _uv_upload_install_command_lean(version, target, parts, raw=raw)
    tgz, raw_prefix = _uv_upload_paths(target)
    if raw:
        unpack = (
            f"T=$(mktemp -d) || exit 4\ntrap 'rm -rf \"$T\" {raw_prefix}uv {raw_prefix}uvx' EXIT\n"
            f"mv -f {raw_prefix}uv \"$T/uv\" && mv -f {raw_prefix}uvx \"$T/uvx\" || exit 6\n"
            'D="$T"\n'
        )
    else:
        unpack = (
            f"T=$(mktemp -d) || exit 4\ntrap 'rm -rf \"$T\" {tgz}' EXIT\n"
            f"have tar && tar xzf {tgz} -C \"$T\" 2>/dev/null "
            f"|| {{ echo {_UV_NO_TAR_MARKER}; exit 7; }}\n"
            f'D="$T/uv-{target}"\n'
        )
    return f"{_uv_shell_head(version)}{unpack}{_uv_shell_install('$D')}{_uv_shell_tail()}"


def _uv_marker(out: str, marker: str) -> str | None:
    for line in reversed((out or "").splitlines()):
        if line.startswith(marker):
            return line[len(marker) :].strip() or None
    return None


def _uv_prestage_path(rc: int, out: str) -> str | None:
    return _uv_marker(out, _UV_PATH_MARKER) if rc == 0 else None


def _uv_target(out: str) -> str | None:
    target = _uv_marker(out, _UV_TARGET_MARKER)
    return target if target in _UV_TARGETS else None


_uv_fetch_locks: dict[tuple[str, str], threading.Lock] = {}
_uv_fetch_failed: dict[tuple[str, str], float] = {}
_uv_fetch_guard = threading.Lock()
# Graders waiting on the first download queue here, not in the event loop's
# default executor.
_uv_fetch_pool = concurrent.futures.ThreadPoolExecutor(
    max_workers=4, thread_name_prefix="tmax-uv-fetch"
)


def _http_get(url: str, timeout: int = 120) -> bytes:
    """``url``'s body, or raise once ``timeout`` seconds have passed in all.

    urlopen's own timeout bounds each socket operation, so a server that
    trickles bytes (as the mirror did from the sandboxes on 2026-11-09) would
    hold a download, its cache key's lock and a fetch thread for good, and the
    next source would never be tried."""
    deadline = time.monotonic() + timeout
    # urllib's default opener honours https_proxy / no_proxy from the env.
    with urllib.request.urlopen(url, timeout=timeout) as response:  # noqa: S310
        chunks = []
        while chunk := response.read1(1 << 20):
            chunks.append(chunk)
            if time.monotonic() > deadline:
                raise TimeoutError(f"{url}: not downloaded within {timeout}s")
        return b"".join(chunks)


def _uv_release_sha256(release: str) -> str | None:
    """The release's published sha256, or None when no source serves it (the
    mirror has no ``.sha256`` files; GitHub has them when it is up)."""
    for url in (f"{_UV_MIRROR}/uv/{release}.sha256", f"https://github.com/astral-sh/uv/{release}.sha256"):
        try:
            digest = _http_get(url, timeout=20).decode().split()[0].lower()
        except Exception:  # noqa: BLE001 -- try the next source
            continue
        if re.fullmatch(r"[0-9a-f]{64}", digest):
            return digest
    return None


def _uv_release_tarball(version: str, target: str) -> bytes:
    """The release tarball from astral's mirror (else GitHub), sha256-checked
    against the release's ``.sha256`` when one can be fetched."""
    release = f"releases/download/{version}/uv-{target}.tar.gz"
    urls = [f"{_UV_MIRROR}/uv/{release}"] if _UV_MIRROR else []
    urls.append(f"https://github.com/astral-sh/uv/{release}")
    errors = []
    for url in urls:
        try:
            data = _http_get(url)
        except Exception as error:  # noqa: BLE001 -- try the next source
            errors.append(f"{url}: {error!r}")
            continue
        try:
            _uv_binaries(data, target)
        except Exception as error:  # noqa: BLE001 -- not a uv release tarball
            errors.append(f"{url}: {error!r}")
            continue
        expected = _uv_release_sha256(release)
        if expected is None:
            logger.warning(f"[tmax] no sha256 published for {url}; trusting HTTPS")
        elif hashlib.sha256(data).hexdigest() != expected:
            errors.append(f"{url}: sha256 mismatch")
            continue
        return data
    raise RuntimeError("; ".join(errors))


def _uv_pypi_tarball(version: str, target: str) -> bytes:
    """PyPI's wheel for ``target`` (sha256 from PyPI), repacked in the release
    tarball's layout: ``uv-<target>/{uv,uvx}``."""
    arch, _, _, libc = target.split("-")
    tag = f"manylinux_2_17_{arch}" if libc == "gnu" else f"musllinux_1_1_{arch}"
    meta = json.loads(_http_get(f"https://pypi.org/pypi/uv/{version}/json"))
    wheel = next(
        u for u in meta["urls"] if u["filename"].endswith(".whl") and tag in u["filename"]
    )
    data = _http_get(wheel["url"])
    if hashlib.sha256(data).hexdigest() != wheel["digests"]["sha256"]:
        raise RuntimeError(f"{wheel['url']}: sha256 mismatch")
    out = io.BytesIO()
    with zipfile.ZipFile(io.BytesIO(data)) as whl, tarfile.open(fileobj=out, mode="w:gz") as tar:
        for binary in ("uv", "uvx"):
            content = whl.read(f"uv-{version}.data/scripts/{binary}")
            info = tarfile.TarInfo(f"uv-{target}/{binary}")
            info.size, info.mode = len(content), 0o755
            tar.addfile(info, io.BytesIO(content))
    return out.getvalue()


def _host_cached(key: tuple, path: str, download, what: str) -> bytes:
    """``download()``'s bytes, fetched once on the harness host and cached at
    ``path``. Concurrent callers for one ``key`` wait for the first; a failed
    download is not retried for the same key for a few minutes."""
    with _uv_fetch_guard:
        lock = _uv_fetch_locks.setdefault(key, threading.Lock())
    with lock:
        if os.path.isfile(path):
            with open(path, "rb") as f:
                return f.read()
        failed_at = _uv_fetch_failed.get(key)
        if failed_at is not None and time.monotonic() - failed_at < _UV_FETCH_RETRY_SEC:
            raise RuntimeError(f"{what}: harness download failed recently")
        try:
            data = download()
        except Exception:
            _uv_fetch_failed[key] = time.monotonic()
            raise
        os.makedirs(os.path.dirname(path), exist_ok=True)
        tmp = f"{path}.{os.getpid()}.{uuid.uuid4().hex}"
        with open(tmp, "wb") as f:
            f.write(data)
        os.replace(tmp, path)  # atomic: other processes see all or nothing
        logger.info(f"[tmax] cached {what} ({len(data)} bytes) at {path}")
        return data


def harness_uv_tarball(version: str, target: str) -> bytes:
    """uv ``version`` for ``target`` as a release-layout .tar.gz, downloaded once
    on the harness host and cached under ``TMAX_UV_CACHE_DIR``. Raises when no
    source works (and does not retry the same key for a few minutes)."""
    if target not in _UV_TARGETS or not re.fullmatch(r"\d+\.\d+\.\d+", version):
        raise ValueError(f"no uv build for {version!r} {target!r}")

    def download() -> bytes:
        try:
            return _uv_release_tarball(version, target)
        except Exception as release_error:  # noqa: BLE001 -- PyPI next
            try:
                return _uv_pypi_tarball(version, target)
            except Exception as pypi_error:  # noqa: BLE001
                raise RuntimeError(f"{release_error}; PyPI: {pypi_error!r}") from None

    path = os.path.join(_UV_CACHE_DIR, version, f"uv-{target}.tar.gz")
    return _host_cached((version, target), path, download, f"uv {version} {target}")


def _uv_binaries(tarball: bytes, target: str) -> dict[str, bytes]:
    with tarfile.open(fileobj=io.BytesIO(tarball), mode="r:gz") as tar:
        return {
            b: tar.extractfile(f"uv-{target}/{b}").read()  # pyrefly: ignore[missing-attribute]
            for b in ("uv", "uvx")
        }


class _UvPrestageFailed(Exception):
    pass


# Each upload is one sandbox RPC with a fixed deadline (60 s for the harness
# sandbox), and Daytona's upload rate varies from >1 MiB/s to under 0.1 MiB/s
# under load, so a 32 MiB Python archive in one piece can time out on every
# attempt. Parts of this size fit the deadline down to ~35 KiB/s, and a retry
# resends one part.
_UPLOAD_PART_BYTES = 2 << 20
_UPLOAD_JOINED_MARKER = "TMAX_UPLOAD_JOINED"


def _upload_parts(path: str, data: bytes):
    """Upload ``data`` as prestage requests: to ``path`` when it is small, else
    in ``_UPLOAD_PART_BYTES`` parts beside it. Returns the names uploaded."""
    if len(data) <= _UPLOAD_PART_BYTES:
        yield ("upload", path, data)
        return [path]  # noqa: B901 -- a generator protocol, not a coroutine
    parts = []
    for i in range(0, len(data), _UPLOAD_PART_BYTES):
        parts.append(f"{path}.part{len(parts):03d}")
        yield ("upload", parts[-1], data[i : i + _UPLOAD_PART_BYTES])
    return parts  # noqa: B901


def _upload_steps(path: str, data: bytes):
    """Upload ``data`` to ``path`` as prestage requests: in one piece when it is
    small, else in ``_UPLOAD_PART_BYTES`` parts beside it that the sandbox joins
    (TMAX_VERIFIER_DISK_LEAN: deleting each part as it is appended)."""
    parts = yield from _upload_parts(path, data)
    if parts == [path]:
        return
    names = " ".join(shlex.quote(p) for p in parts)
    q_path = shlex.quote(path)
    join = (
        f"{_stream_parts_sh(parts)} > {q_path} && echo {_UPLOAD_JOINED_MARKER} "
        f"|| {{ rm -f {q_path} {names}; exit 1; }}"
        if _disk_lean()
        else f"cat {names} > {q_path} && rm -f {names} && echo {_UPLOAD_JOINED_MARKER}"
    )
    rc, out = yield ("exec", join, 60)
    if rc != 0 or _UPLOAD_JOINED_MARKER not in (out or ""):
        raise _UvPrestageFailed(f"joining {path} failed (rc={rc}): {(out or '')[-300:]!r}")


def _uv_prestage_steps(version: str, *, apt_curl: bool, disk: dict | None = None):
    """The prestage as a sequence of sandbox requests, so the async harness
    sandbox and the raw sync daytona one share it. Yields ``("exec", cmd,
    timeout)`` -> ``(rc, output)``, ``("upload", path, bytes)`` -> None, or
    ``("fetch", fn, *args)`` -> ``fn(*args)`` on the harness host; returns
    ``(path, route)``. Raises ``_PrestageSkipped`` when the disk gate says no.

    The sandbox fetches uv itself first (no upload per grading). When it cannot
    (no downloader, mirrors unreachable), the harness pushes the release
    tarball it cached, or uv and uvx raw when the image has no tar.
    """
    rc, out = yield ("exec", uv_prestage_command(version, apt_curl=apt_curl), _UV_PRESTAGE_TIMEOUT_SEC)
    path = _uv_prestage_path(rc, out)
    if path:
        if f"uv {version} already in" not in out:
            _disk_note(disk, "wrote", "uv")
        return path, "sandbox"  # noqa: B901 -- a generator protocol, not a coroutine
    if _disk_skipped(out):
        raise _PrestageSkipped(f"uv: {out.strip().splitlines()[-1][:200]}")
    target = _uv_target(out)
    if target is None:
        raise _UvPrestageFailed(f"no uv target (rc={rc}): {out[-300:]!r}")
    if _disk_full(out):
        # The sandbox ran out fetching it; the upload needs the same room.
        raise _UvPrestageFailed(f"uv fetch ran out of disk (rc={rc}): {out[-300:]!r}")
    logger.info(f"[tmax] uv {version} in-sandbox fetch failed (rc={rc}); uploading {target}")
    tarball = yield ("fetch", harness_uv_tarball, version, target)
    tgz, raw_prefix = _uv_upload_paths(target)
    lean = _disk_lean()
    if lean:
        binaries = _uv_binaries(tarball, target)
        need = len(tarball) + sum(len(b) for b in binaries.values())
        if not _disk_room(_disk_free(out), need):
            raise _PrestageSkipped(f"uv upload: {need} bytes, {_disk_free(out)} free")
        names = yield from _upload_parts(tgz, tarball)
        install = uv_upload_install_command(version, target, parts={"tgz": names})
    else:
        yield from _upload_steps(tgz, tarball)
        install = uv_upload_install_command(version, target)
    rc, out = yield ("exec", install, _UV_INSTALL_TIMEOUT_SEC)
    if path := _uv_prestage_path(rc, out):
        _disk_note(disk, "wrote", "uv")
        return path, "upload"  # noqa: B901
    if _UV_NO_TAR_MARKER not in out:
        raise _UvPrestageFailed(f"uploaded uv install failed (rc={rc}): {out[-300:]!r}")
    if lean:
        parts = {}
        for name, data in binaries.items():
            parts[name] = yield from _upload_parts(f"{raw_prefix}{name}", data)
        install = uv_upload_install_command(version, target, raw=True, parts=parts)
    else:
        for name, data in _uv_binaries(tarball, target).items():
            yield from _upload_steps(f"{raw_prefix}{name}", data)
        install = uv_upload_install_command(version, target, raw=True)
    rc, out = yield ("exec", install, _UV_INSTALL_TIMEOUT_SEC)
    if path := _uv_prestage_path(rc, out):
        _disk_note(disk, "wrote", "uv")
        return path, "upload_raw"  # noqa: B901
    raise _UvPrestageFailed(f"uploaded raw uv install failed (rc={rc}): {out[-300:]!r}")


async def _sweep(sb: Sandbox, env: dict[str, str] | None) -> None:
    """Remove what a failed or killed prestage step may have left (see
    ``_SWEEP_SH``). Best effort."""
    try:
        await sb.exec(
            _SWEEP_SH, user="root", check=False, timeout=_SWEEP_TIMEOUT_SEC,
            **({"env": env} if env else {}),
        )
    except Exception as error:  # noqa: BLE001 -- best effort
        logger.warning(f"[tmax] prestage sweep failed: {error!r}")


async def _run_steps(
    sb: Sandbox,
    steps,
    env: dict[str, str] | None,
    *,
    step: str = "",
    disk: dict | None = None,
):
    """Drive a prestage generator against the harness Sandbox; its return value.

    A command that ran out of disk is noted in ``disk``; after any failed
    command or error (TMAX_VERIFIER_DISK_LEAN) the prestage's paths are swept."""
    failed = False
    try:
        request = next(steps)
        while True:
            kind = request[0]
            if kind == "exec":
                rc, out, err = await sb.exec(
                    request[1],
                    user="root",
                    check=False,
                    timeout=request[2],
                    **({"env": env} if env else {}),
                )
                result = (rc, (out or "") + (err or ""))
                if rc != 0:
                    failed = True
                    if _disk_full(result[1]):
                        _disk_note(disk, "enospc", step)
            elif kind == "upload":
                result = await sb.write_file(request[1], request[2], user="root")
            else:  # ("fetch", fn, *args): a harness-side download
                result = await asyncio.get_running_loop().run_in_executor(
                    _uv_fetch_pool, request[1], *request[2:]
                )
            request = steps.send(result)
    except StopIteration as done:
        return done.value
    except _PrestageSkipped:
        raise
    except Exception:
        failed = True
        raise
    finally:
        if failed and _disk_lean():
            await _sweep(sb, env)


async def prestage_uv(
    sb: Sandbox,
    test_sh: str,
    env: dict[str, str] | None,
    *,
    info: dict | None = None,
    disk: dict | None = None,
) -> str | None:
    """Install the uv test.sh's installer pins; return the PATH for test.sh.

    None when the script pins no uv, prestaging is off, the disk gate left it
    to test.sh, or it failed (logged). ``info["uv_prestage_route"]`` records
    how uv got there; ``disk`` collects the disk gate's record.
    """
    version = uv_prestage_version(test_sh)
    if version is None:
        return None
    steps = _uv_prestage_steps(
        version, apt_curl=bool(_APT_CURL_RE.search(test_sh)), disk=disk
    )
    started = time.monotonic()
    try:
        path, route = await _run_steps(sb, steps, env, step="uv", disk=disk)
    except _PrestageSkipped as skip:
        _disk_note(disk, "skipped", "uv")
        logger.info(f"[tmax] uv {version} prestage skipped for disk ({skip}); grading as before")
        return None
    except Exception as error:  # noqa: BLE001 -- best effort, test.sh still runs
        logger.warning(f"[tmax] uv {version} prestage failed: {error!r}; grading as before")
        return None
    if info is not None:
        info["uv_prestage_route"] = route
    if route != "sandbox":
        logger.info(
            f"[tmax] uv {version} installed by {route} in {time.monotonic() - started:.1f}s"
        )
    return path


# The interpreter uv downloads for the verifier (`uvx -p 3.13` fetches
# cpython-3.13.9, 32 MiB) has the same weakness as uv: the mirror can stall
# from the sandboxes while the harness host gets the file in a
# second, and test.sh times out on `Downloading cpython-...`. Before test.sh,
# TMAX_VERIFIER_UV_PYTHON_PRESTAGE=1 (the default) asks the sandbox's uv which
# Python each of the script's requests (`-p`/`--python`, `uv python install`,
# UV_PYTHON; the default one when it names none) would download; for each that
# is not already there, the sandbox tries `uv python install` itself for a
# bounded time, and otherwise the harness downloads the python-build-standalone
# archive (astral's mirror, then GitHub; cached in TMAX_UV_CACHE_DIR), uploads it
# and has uv install it from a file:// mirror, which checks the archive against
# the sha256 uv carries. Best effort: test.sh runs either way. "0" turns it off.
_PBS_RELEASES = "https://github.com/astral-sh/python-build-standalone/releases/download/"
_PY_REQUEST = r"(?:cpython[-@]?|python)?3(?:\.\d+){0,2}[a-z0-9.+_-]*"
_PY_FLAG_RE = re.compile(
    rf"(?:^|\s)(?:-p|--python)(?:=|\s+)['\"]?({_PY_REQUEST})['\"]?(?=$|[\s;&|])"
)
_PY_INSTALL_RE = re.compile(r"\buv\s+python\s+install\s+([^\n;&|]*)")
_PY_ENV_RE = re.compile(rf"\bUV_PYTHON=['\"]?({_PY_REQUEST})")
_UV_WORD_RE = re.compile(r"\buvx?\b")
_STABLE_CPYTHON_KEY_RE = re.compile(r"cpython-\d+\.\d+\.\d+-[a-z0-9_-]+")
_PY_UV_MARKER = "TMAX_PY_UV="
_PY_LIST_MARKER = "TMAX_PY_LIST="
_PY_OK_MARKER = "TMAX_PY_OK="
_PY_RESOLVE_TIMEOUT_SEC = 60
# How long the sandbox may try the download itself before the harness uploads.
_PY_SANDBOX_FETCH_SEC = 30
_PY_INSTALL_TIMEOUT_SEC = 120
_PY_UPLOAD_DIR = "/tmp/.tmax-pbs"


def _uv_python_prestage_enabled() -> bool:
    return os.environ.get("TMAX_VERIFIER_UV_PYTHON_PRESTAGE", "1") != "0"


def uv_python_requests(test_sh: str) -> list[str]:
    """The Python requests test.sh hands uv ("" for uv's default), or [] when
    it does not use uv or the prestage is off."""
    if not _uv_python_prestage_enabled():
        return []
    text = re.sub(r"\\\n", " ", test_sh or "")
    requests: list[str] = []
    uses_uv = False
    for line in text.splitlines():
        code = line.split("#", 1)[0] if line.lstrip().startswith("#") else line
        requests += _PY_ENV_RE.findall(code)
        if not _UV_WORD_RE.search(code):
            continue
        uses_uv = True
        requests += _PY_FLAG_RE.findall(code)
        for args in _PY_INSTALL_RE.findall(code):
            requests += [a for a in args.split() if re.fullmatch(_PY_REQUEST, a)]
    if uses_uv and not requests:
        requests = [""]
    return list(dict.fromkeys(requests))


def uv_python_resolve_command(requests: list[str], *, managed: bool = False) -> str:
    """Shell that prints the uv test.sh will use and, for each request that
    uv cannot satisfy with an interpreter already there, uv's download list."""
    find_flags = " --managed-python" if managed else ""
    reqs = " ".join(shlex.quote(r) for r in requests)
    return f"""U="$HOME/.local/bin/uv"
[ -x "$U" ] || U=$(command -v uv 2>/dev/null) || {{ echo "no uv"; exit 0; }}
echo "{_PY_UV_MARKER}$U"
for R in {reqs}; do
  "$U" python find{find_flags} ${{R:+"$R"}} >/dev/null 2>&1 && continue
  printf '{_PY_LIST_MARKER}%s\\n' "$("$U" python list ${{R:+"$R"}} --only-downloads --output-format json 2>/dev/null | tr -d '\\n')"
done
"""


def _uv_python_downloads(out: str) -> list[tuple[str, str]]:
    """``(key, url)`` of the build uv would download for each listed request:
    its newest stable CPython (what uv picks), hosted by python-build-standalone."""
    picks: dict[str, str] = {}
    for line in (out or "").splitlines():
        if not line.startswith(_PY_LIST_MARKER):
            continue
        try:
            entries = json.loads(line[len(_PY_LIST_MARKER) :])
        except ValueError:
            continue
        for entry in entries if isinstance(entries, list) else []:
            key, url = entry.get("key") or "", entry.get("url") or ""
            if _STABLE_CPYTHON_KEY_RE.fullmatch(key) and url.startswith(_PBS_RELEASES):
                picks.setdefault(key, url)
                break
    return list(picks.items())


def _pbs_release_file(url: str) -> tuple[str, str]:
    """``(tag, file name)`` of a python-build-standalone release asset URL."""
    tag, _, quoted = url[len(_PBS_RELEASES) :].partition("/") if url.startswith(
        _PBS_RELEASES
    ) else ("", "", "")
    name = urllib.parse.unquote(quoted)
    if not re.fullmatch(r"\d{8}", tag) or not re.fullmatch(
        r"cpython-[A-Za-z0-9._+-]+\.tar\.(?:gz|zst)", name
    ):
        raise ValueError(f"not a python-build-standalone asset: {url!r}")
    return tag, name


def harness_python_archive(url: str) -> bytes:
    """The python-build-standalone archive at ``url``, from astral's mirror
    (else GitHub), downloaded once on the harness host and cached under
    ``TMAX_UV_CACHE_DIR/python``. uv checks its sha256 when it installs it."""
    tag, name = _pbs_release_file(url)

    def download() -> bytes:
        urls = [url]
        if _UV_MIRROR:
            urls.insert(0, f"{_UV_MIRROR}/python-build-standalone/releases/download/"
                           f"{tag}/{urllib.parse.quote(name)}")
        errors = []
        for source in urls:
            try:
                return _http_get(source, timeout=300)
            except Exception as error:  # noqa: BLE001 -- try the next source
                errors.append(f"{source}: {error!r}")
        raise RuntimeError("; ".join(errors))

    path = os.path.join(_UV_CACHE_DIR, "python", tag, name)
    return _host_cached(("python", tag, name), path, download, name)


def _uv_python_upload_path(name: str) -> str:
    """A flat name under /tmp (see ``_uv_upload_paths``); the install command
    moves it into the mirror layout uv expects."""
    return f"{_PY_UPLOAD_DIR}-{name}"


def _uv_python_install_command(
    uv: str,
    key: str,
    *,
    tag: str = "",
    name: str = "",
    parts: list[str] | None = None,
) -> str:
    """Shell that has ``uv`` install ``key`` into its managed-Python directory:
    from its configured mirror within ``_PY_SANDBOX_FETCH_SEC``, or, given the
    uploaded archive's ``tag`` and ``name``, from a file:// mirror holding it.
    No python3.X link goes into ~/.local/bin, as with uv's own auto-download.

    TMAX_VERIFIER_DISK_LEAN: the sandbox's own try is disk-gated, an uploaded
    archive is read from its ``parts`` (deleted as they are read) straight into
    the mirror layout and removed on any exit, and a failed install takes uv's
    half-unpacked tree in <python dir>/.temp with it."""
    q_uv, q_key = shlex.quote(uv), shlex.quote(key)
    ok = f'[ "$rc" = 0 ] && echo {shlex.quote(_PY_OK_MARKER + key)}\nexit "$rc"\n'
    lean = _disk_lean()
    unpacked = (
        f'[ "$rc" = 0 ] || {{ P=$({q_uv} python dir 2>/dev/null) && [ -n "$P" ] '
        '&& rm -rf "$P/.temp"; }\n'
        if lean
        else ""
    )
    if not tag:
        return (
            f"{_disk_gate_sh(_PY_DISK_NEED)}"
            f"TO=; command -v timeout >/dev/null 2>&1 && TO='timeout {_PY_SANDBOX_FETCH_SEC}'\n"
            f"UV_PYTHON_INSTALL_BIN=0 $TO {q_uv} python install {q_key}; rc=$?\n{unpacked}{ok}"
        )
    d, dest = _PY_UPLOAD_DIR, f"{_PY_UPLOAD_DIR}/{tag}/{shlex.quote(name)}"
    install = (
        f"UV_PYTHON_INSTALL_BIN=0 UV_PYTHON_INSTALL_MIRROR=file://{d} "
        f"{q_uv} python install {q_key}; rc=$?\n"
    )
    if parts is not None:
        every = " ".join(shlex.quote(p) for p in parts)
        return (
            f"trap 'rm -rf {d} {every}' EXIT\ntrap 'exit 143' HUP INT TERM\n"
            f"rm -rf {d} && mkdir -p {d}/{tag} || exit 6\n"
            f"{_stream_parts_sh(parts)} > {dest} || exit 6\n"
            f"{install}{unpacked}{ok}"
        )
    flat = shlex.quote(_uv_python_upload_path(name))
    return (
        f"rm -rf {d} && mkdir -p {d}/{tag} && mv -f {flat} {dest} || exit 6\n"
        f"{install}rm -rf {d}\n{unpacked}{ok}"
    )


def _uv_python_steps(requests: list[str], *, managed: bool, disk: dict | None = None):
    """The interpreter prestage as sandbox requests (see ``_uv_prestage_steps``);
    returns ``{key: route}`` for every build it installed. A build the disk
    gate leaves to test.sh is noted in ``disk``, as is every later one."""
    rc, out = yield ("exec", uv_python_resolve_command(requests, managed=managed),
                     _PY_RESOLVE_TIMEOUT_SEC)
    uv = _uv_marker(out, _PY_UV_MARKER)
    routes: dict[str, str] = {}
    lean = _disk_lean()
    for key, url in _uv_python_downloads(out) if uv else []:
        rc, out = yield ("exec", _uv_python_install_command(uv, key), _PY_SANDBOX_FETCH_SEC + 30)
        if rc == 0 and _PY_OK_MARKER + key in out:
            routes[key] = "sandbox"
            _disk_note(disk, "wrote", "python")
            continue
        if _disk_skipped(out):
            _disk_note(disk, "skipped", "python")
            logger.info(f"[tmax] {key} prestage skipped for disk: {out.strip().splitlines()[-1][:200]}")
            break
        if _disk_full(out):
            # An upload needs more room than the download that ran out.
            _disk_note(disk, "skipped", "python_upload")
            logger.info(f"[tmax] {key} in-sandbox install ran out of disk; no upload")
            break
        logger.info(f"[tmax] {key} in-sandbox download failed (rc={rc}); uploading it")
        tag, name = _pbs_release_file(url)
        archive = yield ("fetch", harness_python_archive, url)
        if lean:
            need = _PY_UNPACK_RATIO * len(archive)
            if not _disk_room(_disk_free(out), need):
                _disk_note(disk, "skipped", "python_upload")
                logger.info(f"[tmax] {key} upload skipped for disk: {need} bytes, {_disk_free(out)} free")
                break
            parts = yield from _upload_parts(_uv_python_upload_path(name), archive)
            install = _uv_python_install_command(uv, key, tag=tag, name=name, parts=parts)
        else:
            yield from _upload_steps(_uv_python_upload_path(name), archive)
            install = _uv_python_install_command(uv, key, tag=tag, name=name)
        rc, out = yield ("exec", install, _PY_INSTALL_TIMEOUT_SEC)
        if rc != 0 or _PY_OK_MARKER + key not in out:
            raise _UvPrestageFailed(f"uploaded {key} install failed (rc={rc}): {out[-300:]!r}")
        routes[key] = "upload"
        _disk_note(disk, "wrote", "python")
    return routes  # noqa: B901 -- a generator protocol, not a coroutine


def _uses_managed_only(test_sh: str) -> bool:
    return "--managed-python" in test_sh or "only-managed" in test_sh


async def prestage_uv_python(
    sb: Sandbox,
    test_sh: str,
    env: dict[str, str] | None,
    *,
    info: dict | None = None,
    disk: dict | None = None,
) -> None:
    """Install the Python(s) test.sh's uv would download, before it runs.

    ``info["uv_python_prestage"]`` maps each build installed to its route
    ("sandbox" or "upload"), or holds the error of a failed attempt."""
    requests = uv_python_requests(test_sh)
    if not requests:
        return
    steps = _uv_python_steps(requests, managed=_uses_managed_only(test_sh), disk=disk)
    started = time.monotonic()
    try:
        routes = await _run_steps(sb, steps, env, step="python", disk=disk)
    except Exception as error:  # noqa: BLE001 -- best effort, test.sh still runs
        logger.warning(f"[tmax] uv Python prestage failed: {error!r}; grading as before")
        if info is not None:
            info["uv_python_prestage"] = {"error": repr(error)[:300]}
        return
    if routes and info is not None:
        info["uv_python_prestage"] = routes
    if "upload" in routes.values():
        logger.info(f"[tmax] uv Python {routes} in {time.monotonic() - started:.1f}s")


# --------------------------------------------------------------------------- #
# Verifier network: fail fast instead of hanging.
# --------------------------------------------------------------------------- #
# The verifier fetches its toolchain at grade time (apt, the uv installer,
# PyPI wheels); a mirror that stalls would hold test.sh until the verifier's
# whole budget was gone. TMAX_VERIFIER_NET_TIMEOUTS=1 (the default) gives apt
# Acquire timeouts and curl/wget a connect timeout and a low-speed cutoff
# before test.sh runs, so a hung download fails in seconds. "0" turns it off.
_NET_DIR = "/tmp/.tmax-verifier-net"
_APT_NET_CONF = "/etc/apt/apt.conf.d/99tmax-verifier-net"
# apt's idle timeout for the warm-up and for test.sh (99tmax-verifier-net).
# Canonical's archive/security pools can hand out an address that accepts
# connections and then sends nothing. apt picks an address at random and waits
# this long on a dead one before retrying elsewhere, so a long idle timeout
# makes many `apt-get update`s slow. A live mirror never goes 5 s without
# sending a byte.
# TMAX_VERIFIER_APT_IDLE_TIMEOUT_SEC sets it.
_APT_IDLE_TIMEOUT_SEC = int(os.environ.get("TMAX_VERIFIER_APT_IDLE_TIMEOUT_SEC", "5"))
_NET_PREP_TIMEOUT_SEC = 30

# apt has no low-speed abort: Acquire::http::Timeout is an idle timeout, so a
# transfer that trickles once data flows (e.g. a large universe Packages file
# that stalls partway) holds test.sh's `apt-get update`
# until the verifier's 600 s cap, and the network retry then has no budget
# left. Two parts, each with its own switch:
#
# TMAX_VERIFIER_APT_WARMUP=1 (the default): before a test.sh that runs
# `apt(-get) update`, grading runs `apt-get update` itself under
# TMAX_VERIFIER_APT_WARMUP_SEC (120) with the Acquire timeouts, so the lists
# are fresh and test.sh's own update only revalidates them. A warm-up cut off
# by its deadline is logged and grading goes on. Disk-gated like the prestage.
#
# TMAX_VERIFIER_APT_UPDATE_CAP=1 (the default): test.sh's PATH starts with a
# directory holding `apt-get` and `apt` wrappers that run `update` under a
# wall-clock cap of TMAX_VERIFIER_APT_UPDATE_CAP_SEC (120); every other apt
# command execs the real binary untouched. An update past the cap is killed
# and reported in apt's own words ("E: Failed to fetch http://<source>/"), so
# the network classifier sees it and the retry still has budget. The
# directory's name carries a fresh nonce and is created right before test.sh,
# so nothing the agent left can sit on that PATH.
_APT_UPDATE_RE = re.compile(r"^[^#\n]*\bapt(?:-get)?\s+(?:-\S+\s+)*update\b", re.M)
_APT_BIN_MARKER = "TMAX_NET_APT_BIN="
_NET_PATH_MARKER = "TMAX_NET_PATH="
_APT_DISK_NEED = 128 * _MIB
# The wrapper: line 2 (`R=<real binary>`) is written per sandbox.
_APT_WRAPPER = r"""case " $* " in *" update "*) ;; *) exec "$R" "$@" ;; esac
command -v timeout >/dev/null 2>&1 || exec "$R" "$@"
timeout -s TERM -k 10 {cap} "$R" "$@"
rc=$?
case "$rc" in 124|137) ;; *) exit "$rc" ;; esac
U=$(grep -rhoE 'https?://[^/[:space:]"]+' /etc/apt/sources.list /etc/apt/sources.list.d 2>/dev/null | head -n 1)
if [ -n "$U" ]; then
  echo "E: Failed to fetch $U/ (tmax: apt-get update did not finish within {cap} s)" >&2
else
  echo "E: apt-get update did not finish within {cap} s (tmax)" >&2
fi
exit 100
"""


def _net_flag(name: str) -> bool:
    return os.environ.get(name, "1") != "0"


def _apt_update_cap_sec() -> int:
    return int(os.environ.get("TMAX_VERIFIER_APT_UPDATE_CAP_SEC", "120"))


def _apt_wrapper_sh(nonce: str) -> str:
    """Shell that writes the apt update-cap wrappers into a fresh directory
    under ``_NET_DIR`` and prints it with the sandbox's PATH."""
    body = _APT_WRAPPER.format(cap=_apt_update_cap_sec())
    return f"""S="$D/apt.{nonce}"
rm -rf "$S" && mkdir -m 755 "$S" && for a in apt-get apt; do
  R=$(command -v "$a" 2>/dev/null) || continue
  case "$R" in /*) ;; *) continue;; esac
  {{ echo '#!/bin/sh'; echo "R='$R'"; cat <<'TMAX_APT'
{body}TMAX_APT
  }} > "$S/$a" && chmod 755 "$S/$a" && W=1
done
[ -n "$W" ] && echo "{_APT_BIN_MARKER}$S" && echo "{_NET_PATH_MARKER}$PATH"
"""


def verifier_net_prep_command(nonce: str = "", *, timeouts: bool = True) -> str:
    """Shell that writes apt timeouts and curl/wget rc files for test.sh.

    The rc files go to ``_NET_DIR`` (test.sh gets CURL_HOME/WGETRC), followed
    by any the image or agent already had, so their settings still win. No
    retry options: a test may count its own requests. Prints which parts took.
    With a ``nonce`` (TMAX_VERIFIER_APT_UPDATE_CAP) it writes the apt wrappers;
    ``timeouts=False`` writes those alone.
    """
    curl = "connect-timeout = 30\\nspeed-limit = 1000\\nspeed-time = 60\\n"
    wget = "connect_timeout = 30\\nread_timeout = 60\\ntries = 3\\n"
    t = _APT_IDLE_TIMEOUT_SEC
    apt = (
        f'Acquire::http::Timeout "{t}";\\nAcquire::https::Timeout "{t}";\\n'
        f'Acquire::ftp::Timeout "{t}";\\nAcquire::Retries "2";\\n'
    )
    q_conf = shlex.quote(_APT_NET_CONF)
    wrappers = _apt_wrapper_sh(nonce) if nonce else ""
    head = f"""D={_NET_DIR}
mkdir -p "$D" && chmod 755 "$D" || exit 0
"""
    if not timeouts:
        return head + wrappers
    return f"""{head}{{ printf '{curl}'; if [ -f "$HOME/.curlrc" ]; then cat "$HOME/.curlrc"; fi; }} > "$D/.curlrc" && echo TMAX_NET_CURL
{{ printf '{wget}'; if [ -f "$HOME/.wgetrc" ]; then cat "$HOME/.wgetrc"; fi; }} > "$D/.wgetrc" && echo TMAX_NET_WGET
chmod 644 "$D/.curlrc" "$D/.wgetrc" 2>/dev/null
if [ -d /etc/apt/apt.conf.d ]; then
  if [ "$(id -u)" = 0 ]; then printf '{apt}' > {q_conf} && echo TMAX_NET_APT
  elif sudo -n true 2>/dev/null; then printf '{apt}' | sudo -n tee {q_conf} >/dev/null && echo TMAX_NET_APT
  fi
fi
{wrappers}"""


async def prepare_verifier_net(
    sb: Sandbox, env: dict[str, str], *, test_sh: str = ""
) -> dict[str, str]:
    """Write the fail-fast network settings; the env test.sh needs for them.

    Best effort: a sandbox where this fails grades as before. Alpine's apk has
    no timeout setting to write; its downloads still get the curl/wget ones.
    The apt update-cap wrappers go on PATH only for a ``test_sh`` that runs
    ``apt(-get) update``."""
    timeouts = _net_flag("TMAX_VERIFIER_NET_TIMEOUTS")
    cap = _net_flag("TMAX_VERIFIER_APT_UPDATE_CAP") and bool(_APT_UPDATE_RE.search(test_sh or ""))
    if not timeouts and not cap:
        return {}
    cmd = verifier_net_prep_command(uuid.uuid4().hex[:12] if cap else "", timeouts=timeouts)
    try:
        _, out, _ = await sb.exec(cmd, user="root", check=False, timeout=_NET_PREP_TIMEOUT_SEC)
    except Exception as error:  # noqa: BLE001 -- best effort
        logger.warning(f"[tmax] verifier network settings failed: {error!r}")
        return {}
    extra = {}
    out = out or ""
    if timeouts and "TMAX_NET_CURL" in out and "CURL_HOME" not in env:
        extra["CURL_HOME"] = _NET_DIR
    if timeouts and "TMAX_NET_WGET" in out and "WGETRC" not in env:
        extra["WGETRC"] = f"{_NET_DIR}/.wgetrc"
    apt_bin, path = _uv_marker(out, _APT_BIN_MARKER), _uv_marker(out, _NET_PATH_MARKER)
    if cap and apt_bin and (env.get("PATH") or path):
        extra["PATH"] = f"{apt_bin}:{env.get('PATH') or path}"
    return extra


def _apt_warmup_command() -> str:
    sec = int(os.environ.get("TMAX_VERIFIER_APT_WARMUP_SEC", "120"))
    return (
        "command -v apt-get >/dev/null 2>&1 || exit 97\n"
        f"{_disk_gate_sh(_APT_DISK_NEED, skip_rc=96)}"
        f"TO=; command -v timeout >/dev/null 2>&1 && TO='timeout -s TERM -k 10 {sec}'\n"
        f"DEBIAN_FRONTEND=noninteractive $TO apt-get -q -o Acquire::http::Timeout={_APT_IDLE_TIMEOUT_SEC} "
        f"-o Acquire::https::Timeout={_APT_IDLE_TIMEOUT_SEC} -o Acquire::Retries=2 update 2>&1\n"
    )


async def warm_apt(
    sb: Sandbox,
    test_sh: str,
    *,
    info: dict | None = None,
    disk: dict | None = None,
) -> None:
    """``apt-get update`` under its own deadline before a test.sh that runs
    one (TMAX_VERIFIER_APT_WARMUP). Best effort: a failure or a cut-off is
    logged and test.sh runs as it would have."""
    if not _net_flag("TMAX_VERIFIER_APT_WARMUP") or not _APT_UPDATE_RE.search(test_sh or ""):
        return
    sec = int(os.environ.get("TMAX_VERIFIER_APT_WARMUP_SEC", "120"))
    started = time.monotonic()
    try:
        rc, out, err = await sb.exec(
            _apt_warmup_command(), user="root", check=False, timeout=sec + 30
        )
    except Exception as error:  # noqa: BLE001 -- best effort
        rc, out, err = -1, "", repr(error)
    out = (out or "") + (err or "")
    record = {"rc": rc, "secs": round(time.monotonic() - started, 1)}
    if rc == 96 and _disk_skipped(out):
        _disk_note(disk, "skipped", "apt")
        record["skipped"] = "disk"
    elif rc == 0:
        _disk_note(disk, "wrote", "apt")
    elif rc != 97:
        if _disk_full(out):
            _disk_note(disk, "enospc", "apt")
        if rc in (124, 137):
            _disk_note(disk, "wrote", "apt")
        # -q keeps apt's Get/Ign lines, so a cut-off names the source it was on.
        logger.info(f"[tmax] apt warm-up exited {rc} after {record['secs']}s: {out[-400:]!r}")
    if info is not None:
        info["apt_warmup"] = record


# Each `uvx ... pytest` line test.sh runs fetches its --with pins from PyPI at
# grade time. TMAX_VERIFIER_PYPI_WARMUP=1 (the
# default) first builds the same uvx environment (same -p, --with and --from)
# and runs `python -I -c ''` in it, two tries, so a transient PyPI failure is
# retried before test.sh and uv's cache then holds exactly those pins. It never
# starts pytest: `pytest --version` imports a conftest.py in its cwd (and reads
# pytest.ini / addopts plugins upward from it), so an agent-planted conftest.py
# ran as root before test.sh and could rewrite it. -I keeps cwd and PYTHON* off
# the interpreter. "0" turns it off.
_WARMUP_ATTEMPT_SEC = 120
_WARMUP_TOTAL_SEC = 150
_WARMUP_PAUSE_SEC = 5


def _join_shell_lines(script: str) -> list[str]:
    text = re.sub(r"\\\n", " ", script or "")
    return [line for line in text.splitlines() if not line.lstrip().startswith("#")]


# The uvx options that decide what gets installed, each taking a value.
_UVX_VALUE_FLAGS = frozenset(
    ("-p", "--python", "-w", "--with", "--from", "--index", "--default-index",
     "--index-url", "--extra-index-url", "--index-strategy", "--prerelease",
     "--resolution", "--exclude-newer")
)


def uvx_warmup_commands(test_sh: str) -> list[str]:
    """``uvx <the script's flags> --from <tool> python -I -c ''`` for each
    ``uvx ... pytest`` line test.sh runs: the same environment (Python,
    ``--with`` pins, tool requirement), with nothing from the sandbox imported.

    Lines with shell expansions or flags this does not understand are left to
    test.sh."""
    commands: list[str] = []
    for line in _join_shell_lines(test_sh):
        match = re.search(r"(?:^|[\s;&|(])uvx\s+([^;&|<>`$()]*)", line)
        if not match:
            continue
        try:
            words = shlex.split(match.group(1))
        except ValueError:
            continue
        flags: list[str] = []
        tool = None
        i = 0
        while i < len(words):
            word = words[i]
            if word in _UVX_VALUE_FLAGS and i + 1 < len(words):
                flags += [word, words[i + 1]]
                i += 2
            elif word.split("=", 1)[0] in _UVX_VALUE_FLAGS and "=" in word:
                flags.append(word)
                i += 1
            elif word in ("-q", "--quiet", "--isolated", "--no-progress"):
                i += 1
            elif word.startswith("-"):
                tool = None
                break
            else:
                tool = word
                break
        if tool is None or not re.fullmatch(r"pytest(?:[=<>~!]=?[\w.*+-]+)?", tool):
            continue
        # A line with its own --from already names the package; the tool word
        # is then only the command, which python replaces.
        has_from = any(f == "--from" or f.startswith("--from=") for f in flags)
        source = [] if has_from else ["--from", tool]
        cmd = shlex.join(["uvx", *flags, *source, "python", "-I", "-c", ""])
        if cmd not in commands:
            commands.append(cmd)
    return commands


# A test.sh that gives uv a cache of its own, or none: a warm-up into the
# default cache would store the wheels a second time (TMAX_VERIFIER_DISK_LEAN).
_UV_OWN_CACHE_RE = re.compile(r"\bUV_CACHE_DIR\b|\bUV_NO_CACHE\b|\bXDG_CACHE_HOME\b|--no-cache\b|--cache-dir\b")
# What a killed uvx leaves in its cache: unpack directories named .tmp*.
_UV_CACHE_SWEEP = (
    'C=$(uv cache dir 2>/dev/null) && [ -d "$C" ] && '
    "find \"$C\" -maxdepth 2 -name '.tmp*' -exec rm -rf {} + 2>/dev/null"
)


def _warmup_command(cmd: str, timeout: int) -> str:
    """The warm-up exec for one uvx line: disk-gated (exit 96), and with
    TMAX_VERIFIER_DISK_LEAN under its own deadline a little inside the exec's,
    so a try cut off or failed still removes what it was unpacking."""
    head = f"command -v uvx >/dev/null 2>&1 || exit 97; {_disk_gate_sh(_WARMUP_DISK_NEED, skip_rc=96)}"
    if not _disk_lean():
        return f"{head}{cmd}"
    inner = max(timeout - 10, 5)
    return (
        f"{head}TO=; command -v timeout >/dev/null 2>&1 && TO='timeout -s TERM {inner}'\n"
        f"$TO {cmd}; rc=$?\n"
        f'[ "$rc" = 0 ] || {{ {_UV_CACHE_SWEEP}; }}\nexit "$rc"\n'
    )


async def warm_uvx(
    sb: Sandbox,
    test_sh: str,
    env: dict[str, str],
    *,
    info: dict | None = None,
    disk: dict | None = None,
) -> None:
    """Fetch the script's uvx pins into uv's cache before test.sh runs, two
    tries each within ``_WARMUP_TOTAL_SEC``, from the directory test.sh runs
    in (uv reads its config there). Best effort: test.sh runs anyway. Stops
    at the first try the disk gate refuses or that runs out of disk.

    TODO: when both tries fail, resolve the wheels on the harness host and
    upload them with UV_FIND_LINKS for that run."""
    if not _net_flag("TMAX_VERIFIER_PYPI_WARMUP"):
        return
    commands = uvx_warmup_commands(test_sh)
    if not commands:
        return
    if _disk_lean() and _UV_OWN_CACHE_RE.search(test_sh):
        if info is not None:
            info["uvx_warmup"] = {"skipped": "own_cache"}
        return
    started = time.monotonic()
    results = {}
    stop = None
    for cmd in commands:
        for attempt in range(2):
            left = _WARMUP_TOTAL_SEC - (time.monotonic() - started)
            if left < 10:
                break
            timeout = int(min(_WARMUP_ATTEMPT_SEC, left))
            try:
                rc, out, err = await sb.exec(
                    _warmup_command(cmd, timeout),
                    user="root",
                    check=False,
                    timeout=timeout,
                    **({"env": env} if env else {}),
                )
            except Exception as error:  # noqa: BLE001 -- best effort
                rc, out, err = -1, "", repr(error)
            output = (out or "") + (err or "")
            results[cmd] = rc
            if rc == 96 and _disk_skipped(output):
                _disk_note(disk, "skipped", "warmup")
                stop = "disk"
                logger.info(f"[tmax] uvx warm-up skipped for disk: {output.strip()[-200:]}")
                break
            if rc != 97:
                _disk_note(disk, "wrote", "warmup")
            if rc not in (0, 97) and _disk_full(output):
                _disk_note(disk, "enospc", "warmup")
                stop = "enospc"
                logger.info(f"[tmax] uvx warm-up ran out of disk: {output[-200:]!r}")
                break
            # A try cut off by its timeout was slow, not failing: test.sh
            # gets the rest of the download rather than a third start.
            if rc in (0, 97, 124):
                break
            logger.info(
                f"[tmax] uvx warm-up try {attempt + 1} exited {rc}: {output[-200:]!r}"
            )
            if attempt == 0:
                await asyncio.sleep(_WARMUP_PAUSE_SEC)
        if stop:
            break
    if info is not None:
        info["uvx_warmup"] = {
            "rc": results,
            "secs": round(time.monotonic() - started, 1),
            **({"stopped": stop} if stop else {}),
        }


# A verifier that never started pytest and died on a network error to a
# package host would score the episode 0 for an outage that is not the
# agent's. TMAX_VERIFIER_NET_CLASSIFY=1 (the default)
# raises VerifierNetworkError for them instead (the rollout is unscored), the
# Python-download rules above included. "0" leaves only those rules, as they
# were.
#
# The verifier runs in the agent's own sandbox, so the agent could break
# resolv.conf, /etc/hosts, apt sources or a proxy setting to turn a 0 into
# "unscored". The rollouter therefore records the sandbox's network config
# before the agent starts (capture_net_state, TMAX_VERIFIER_NET_GUARD); a
# failure is unscored only when that config is unchanged, or when a probe of
# the same host from a clean context (empty env, no proxy or rc file, the
# harness's DNS answer, a binary whose digest is unchanged) fails too. A
# changed firewall or route never counts. Disk-full is never network: the
# rollouter scores it as the agent's.
class VerifierNetworkError(RuntimeError):
    """The verifier could not reach the network it needs before any test ran:
    the rollout is unscored, not a 0 for the agent."""

    failure_reason = "verifier_network"


class VerifierDiskError(RuntimeError):
    """Grading ran out of disk on a sandbox that had at least the disk
    threshold free before it: the rollout is unscored, not a 0 for the agent
    (TMAX_VERIFIER_DISK_BLAME)."""

    failure_reason = "verifier_disk"


# uv wraps its error text, so the words may be split across lines.
_DISK_FULL_RE = re.compile(
    r"No\s+space\s+left\s+on\s+device|ENOSPC|Errno 28\b|os error 28\b|Disk\s+quota\s+exceeded"
)
_NET_STATE_TIMEOUT_SEC = 30
_NET_PROBE_TIMEOUT_SEC = 45


def _net_classify_enabled() -> bool:
    return os.environ.get("TMAX_VERIFIER_NET_CLASSIFY", "1") != "0"


# Before an unscored network failure is final, test.sh runs once more with
# what is left of the verifier's budget, so a transient outage does not cost
# a verdict (eval counts unscored trials as 0 and never reruns them).
# TMAX_VERIFIER_NET_RETRY=0 turns it off.
_RETRY_MIN_SEC = 60
# pytest's closing summary line: the tests ran to the end.
_PYTEST_DONE_RE = re.compile(
    r"^=+ .*\b(?:passed|failed|errors?|no tests ran)\b.* in [\d.]+s", re.M
)


def _net_retry_enabled() -> bool:
    return os.environ.get("TMAX_VERIFIER_NET_RETRY", "1") != "0"


# test.sh may write into the workspace before pytest (copy a fixture, move an
# output); running it again on top of that could change the verdict. The
# retry runs only when the workspace is exactly as it was before the first
# attempt: every path, and each file's type, size and mtime, under the
# workdir and /workspace (caches pytest or uv rebuild anyway left out).
_WORKSPACE_DIGEST_SEC = 30


def _workspace_digest_command(workdir: str) -> str:
    dirs = " ".join(shlex.quote(d) for d in dict.fromkeys([workdir, _SEEDS_DEST]))
    prune = r"\( -name .venv -o -name __pycache__ -o -name .pytest_cache \) -prune -o"
    return (
        f"for d in {dirs}; do [ -d \"$d\" ] || continue\n"
        # Directories by name only: their mtime moves with any cache entry.
        f"  find \"$d\" -xdev {prune} -type d -printf '%p d\\n' -o -printf '%p %y %s %T@\\n'"
        f" 2>/dev/null || find \"$d\" -xdev {prune} ! -type d -exec stat -c '%n %F %s %y' {{}} +\n"
        # POSIX cksum is everywhere and enough to see a change.
        "done | sort | cksum\necho TMAX_WS_DONE\n"
    )


async def workspace_digest(sb: Sandbox, workdir: str) -> str | None:
    """A digest of the workspace's listing, or None when it cannot be read."""
    try:
        _, out, _ = await sb.exec(
            _workspace_digest_command(workdir), user="root", check=False,
            timeout=_WORKSPACE_DIGEST_SEC,
        )
    except Exception:  # noqa: BLE001 -- unknown: no retry
        return None
    out = out or ""
    return out.split("TMAX_WS_DONE")[0].strip() or None if "TMAX_WS_DONE" in out else None

# Hosts whose outage is infra. Hosts named in the row's own test.sh count too;
# anything else (an index or proxy the agent configured) does not.
_PACKAGE_HOSTS_RE = re.compile(
    r"(?:^|\.)(?:pypi\.org|pythonhosted\.org|astral\.sh|github\.com"
    r"|githubusercontent\.com|pytorch\.org|debian\.org|ubuntu\.com"
    r"|alpinelinux\.org|huggingface\.co|hf\.co|npmjs\.org|nodejs\.org"
    r"|crates\.io|golang\.org|rubygems\.org|conda\.anaconda\.org|anaconda\.com"
    r"|repo\.maven\.apache\.org)$"
)

# when the message names it next to the error.
_NET_FAILURE_RES = [
    # uv (reqwest)
    re.compile(r"Failed to (?:fetch|download):? `?https?://(?P<h>[\w.-]+)"),
    re.compile(r"error sending request for url \(https?://(?P<h>[\w.-]+)"),
    # pip (urllib3)
    re.compile(
        r"(?:NewConnectionError|ConnectTimeoutError|ReadTimeoutError|Max retries exceeded"
        r"|Temporary failure in name resolution|Name or service not known"
        r"|Network is unreachable)(?:.*?host='(?P<h>[\w.-]+)')?"
    ),
    re.compile(r"Connection to (?P<h>[\w.-]+) timed out"),
    re.compile(r"Could not fetch URL https?://(?P<h>[\w.-]+)"),
    # curl
    re.compile(r"curl: \((?:6|7|28|35|56)\)(?:[^\n]*?(?:host:? |connect to )(?P<h>[\w.-]+))?"),
    # wget
    re.compile(r"unable to resolve host address [\u2018'\"]?(?P<h>[\w.-]+)"),
    re.compile(
        r"Connecting to (?P<h>[\w.-]+)\b.*failed: "
        r"(?:Connection timed out|Network is unreachable|Connection refused)"
    ),
    # apt
    re.compile(r"Temporary failure resolving '(?P<h>[\w.-]+)'"),
    re.compile(r"Could not (?:resolve|connect to) '?(?P<h>[\w.-]+)"),
    re.compile(r"Unable to connect to (?P<h>[\w.-]+)"),
    re.compile(r"Failed to fetch https?://(?P<h>[\w.-]+)"),
]
# A proxy is configuration, never the package host's outage.
_PROXY_ERROR_RE = re.compile(
    r"ProxyError|Cannot connect to proxy|proxy CONNECT aborted|(?i:\bproxy\b.*refused)"
)
# The last thing a verifier that timed out printed, when it was a download.
_DOWNLOAD_PROGRESS_RES = [
    re.compile(r"^(?:Get|Ign|Err|Hit):\d+ https?://(?P<h>[\w.-]+)"),
    re.compile(r"^\s*\d+% \[(?:Connecting to (?P<h>[\w.-]+)|Waiting for headers|Working|\d+ )"),
    re.compile(
        r"^\s*Downloading (?:https?://(?P<h>[\w.-]+)\S*|[\w.+-]+)(?:\s+\(\d[\d.]*\s?[KMGT]i?B\))?\s*$"
    ),
    re.compile(r"^\s*[\u2501\u2578\u257a -]+\s*\d[\d.]*/\d[\d.]*\s?[kKMG]i?B\b"),
    re.compile(r"^\s*Collecting \S+\s*$"),
]
_APT_PROGRESS_RE = re.compile(r"^(?:\s*\d+% \[|(?:Get|Ign|Err|Hit):\d+ )")
_DEFAULT_APT_HOSTS = ("deb.debian.org", "archive.ubuntu.com")
_DEFAULT_PYPI_HOSTS = ("pypi.org", "files.pythonhosted.org")


def _line_host(line: str) -> str | None:
    match = re.search(
        r"host='([\w.-]+)'|Connection to ([\w.-]+) timed out|https?://([\w.-]+)", line
    )
    return next(g for g in match.groups() if g) if match else None


def _script_hosts(test_sh: str) -> set[str]:
    return {h.lower() for h in re.findall(r"https?://([\w.-]+)", test_sh or "")}


def _host_ok(host: str, script_hosts: set[str]) -> bool:
    host = host.lower().rstrip(".")
    return bool(_PACKAGE_HOSTS_RE.search(host)) or host in script_hosts


def verifier_network_failure(
    test_sh: str, output: str, *, rc: int | None, reward: float
) -> dict | None:
    """Whether the verifier died on the network before pytest started.

    ``{"message", "kind", "hosts"}`` or None: the Python-download rules of
    ``_check_verifier_python_download``, or a network error (or a timeout on
    a download) in a pytest verifier whose pytest never printed anything (a
    non-pytest checker can print a real failure after a harmless download
    warning). Never for a disk-full or a proxy failure, and only when every
    host the errors name is a package host or one test.sh itself names.
    ``hosts`` are what a probe should reach."""
    if _DISK_FULL_RE.search(output):
        return None
    try:
        _check_verifier_python_download(test_sh, output, reward, rc)
    except RuntimeError as error:
        named = re.search(r"Failed to download https://([\w.-]+)", output)
        mirror = urllib.parse.urlparse(_UV_MIRROR).hostname if _UV_MIRROR else None
        host = named.group(1) if named else (mirror or "github.com")
        return {"message": str(error), "kind": "python_download", "hosts": [host]}
    if reward >= 1 or "pytest" not in (test_sh or ""):
        return None
    if _PYTEST_STARTED_RE.search(output) or _PROXY_ERROR_RE.search(output):
        return None
    script_hosts = _script_hosts(test_sh)
    hosts: list[str] = []
    found = False
    for line in output.splitlines():
        for pattern in _NET_FAILURE_RES:
            match = pattern.search(line)
            if match:
                found = True
                host = match.groupdict().get("h") or _line_host(line)
                if host:
                    hosts.append(host.lower().rstrip("."))
                break
    kind = "network"
    if not found:
        # Timed out with a download as the last thing it printed.
        lines = [x for x in output.splitlines() if x.strip()]
        timed_out = rc in (124, 137) or (lines and "timed out after" in lines[-1])
        last = [x for x in lines if "timed out after" not in x][-1:]
        if not timed_out or not last:
            return None
        for pattern in _DOWNLOAD_PROGRESS_RES:
            match = pattern.match(last[0])
            if match:
                found = True
                if match.groupdict().get("h"):
                    hosts.append(match.group("h").lower().rstrip("."))
                break
        if not found:
            return None
        if not hosts and _APT_PROGRESS_RE.match(last[0]):
            hosts = list(_DEFAULT_APT_HOSTS)
        kind = "network_timeout"
    hosts = list(dict.fromkeys(hosts))
    if not hosts:
        # pip/uv name no host when the index is the default one.
        if re.search(r"\b(?:pip3?|uv|uvx)\b", test_sh or ""):
            hosts = list(_DEFAULT_PYPI_HOSTS)
        else:
            return None
    if not all(_host_ok(h, script_hosts) for h in hosts):
        return None
    message = (
        f"verifier network failure before tests ({', '.join(hosts[:3])})"
        if kind == "network"
        else f"verifier timed out downloading before tests ({', '.join(hosts[:3])})"
    )
    return {"message": message, "kind": kind, "hosts": hosts[:4]}


# What the agent could change to make the network fail: name resolution,
# package sources and their config, rc files, uv's env script, Python startup
# hooks, routes and firewall; plus the probe's binaries.
# One line per item, "<key>\t<digest>"; a file that does not exist is absent.
_NET_STATE_SCRIPT = r"""
h() { if command -v sha256sum >/dev/null 2>&1; then sha256sum | cut -c1-16; else cksum | tr ' ' :; fi; }
f() { [ -f "$1" ] && printf 'f:%s\t%s\n' "$1" "$(h < "$1" 2>/dev/null)"; return 0; }
for p in /etc/resolv.conf /etc/hosts /etc/nsswitch.conf /etc/host.conf /etc/gai.conf \
  /etc/ld.so.preload /etc/environment /etc/profile /etc/bash.bashrc /etc/wgetrc \
  /etc/apt/sources.list /etc/apk/repositories /etc/pip.conf /etc/xdg/pip/pip.conf \
  /etc/uv/uv.toml "$HOME/.curlrc" "$HOME/.wgetrc" "$HOME/.netrc" "$HOME/.pip/pip.conf" \
  "$HOME/.config/pip/pip.conf" "$HOME/.config/uv/uv.toml" "$HOME/.local/bin/env" \
  "$HOME/.bashrc" "$HOME/.profile" "$W/uv.toml" "$W/pip.conf"; do f "$p"; done
for p in /etc/apt/sources.list.d/* /etc/apt/apt.conf.d/* /etc/apt/preferences.d/*; do
  [ "$p" = __APT_CONF__ ] || f "$p"
done
[ -f "$W/pyproject.toml" ] && printf 'pyproject-index\t%s\n' "$(grep -iE 'index|proxy|find-links' "$W/pyproject.toml" | h)"
find / -xdev -maxdepth 5 \( -name pip.conf -o -name uv.toml -o -name sitecustomize.py \
  -o -name usercustomize.py -o -name '*.pth' \) -type f 2>/dev/null | sort | head -500 \
  | while IFS= read -r p; do f "$p"; done
for b in bash curl; do
  p=$(command -v "$b" 2>/dev/null) && p=$(readlink -f "$p") && printf 'bin:%s\t%s\n' "$b" "$(h < "$p")"
done
# Routes without their use counters, which move with every connection.
printf 'net:route\t%s\n' "$({ awk '{print $1,$2,$3,$4,$7,$8}' /proc/net/route; awk '{print $1,$2,$3,$4,$5,$6,$9,$10}' /proc/net/ipv6_route; } 2>/dev/null | h)"
printf 'net:iptables\t%s\n' "$({ iptables-save; ip6tables-save; } 2>/dev/null | grep -E '^-A|^:[A-Z]+ (DROP|REJECT)' | h)"
printf 'net:nft\t%s\n' "$(nft list ruleset 2>/dev/null | h)"
printf 'net:rule\t%s\n' "$(ip rule show 2>/dev/null | grep -vE '^(0|32766|32767):' | h)"
printf 'net:tc\t%s\n' "$(tc qdisc show 2>/dev/null | grep -E 'netem|tbf|htb|police|drop' | h)"
echo TMAX_NET_STATE_DONE
"""
# A file created after the baseline is a change only for these; uv's env
# script counts unless it is uv's own (the prestage writes it).
_NET_STATE_NEW_RE = re.compile(
    r"^f:(?:/etc/|.*/(?:pip\.conf|uv\.toml|\.curlrc|\.wgetrc|\.netrc"
    r"|sitecustomize\.py|usercustomize\.py)$)"
)


def _net_state_command(workdir: str) -> str:
    return f"W={shlex.quote(workdir)}\n" + _NET_STATE_SCRIPT.replace(
        # Written by prepare_verifier_net before test.sh, not by the agent.
        "__APT_CONF__", "/etc/apt/apt.conf.d/99tmax-verifier-net"
    )


def _parse_net_state(out: str) -> dict[str, str] | None:
    if "TMAX_NET_STATE_DONE" not in (out or ""):
        return None
    state = {}
    for line in out.splitlines():
        key, sep, value = line.partition("\t")
        if sep:
            state[key] = value.strip()
    return state


async def capture_net_state(sb: Sandbox, *, workdir: str) -> dict[str, str]:
    """The sandbox's network config before the agent runs, for grade_tmax's
    guard. ``{}`` when it cannot be read: the guard then trusts only a probe."""
    try:
        _, out, _ = await sb.exec(
            _net_state_command(workdir), user="root", check=False,
            timeout=_NET_STATE_TIMEOUT_SEC,
        )
    except Exception as error:  # noqa: BLE001 -- the guard falls back to probing
        logger.warning(f"[tmax] network state capture failed: {error!r}")
        return {}
    return _parse_net_state(out or "") or {}


def _uv_env_script_digest() -> str:
    return hashlib.sha256(_UV_ENV_SCRIPT.encode()).hexdigest()[:16]


def net_state_changes(baseline: dict[str, str], current: dict[str, str]) -> list[str]:
    """Keys whose digest differs, that disappeared, or (for config that only
    exists when someone writes it) that appeared. Binaries only decide which
    probe to trust: test.sh's own `apt-get install curl` upgrades curl."""
    changed = [
        key
        for key, value in baseline.items()
        if not key.startswith("bin:") and current.get(key) != value
    ]
    for key, value in current.items():
        if key in baseline or key.startswith("bin:"):
            continue
        if key.endswith("/.local/bin/env"):
            if value != _uv_env_script_digest():
                changed.append(key)
        elif _NET_STATE_NEW_RE.match(key) and not key.endswith(".pth"):
            changed.append(key)
    return sorted(changed)


def _resolve_ipv4(host: str) -> str | None:
    """The harness's own DNS answer for ``host`` (DNS-over-HTTPS when the
    harness resolves nothing itself, as behind a forward proxy)."""
    import socket

    try:
        return socket.getaddrinfo(host, 443, socket.AF_INET, socket.SOCK_STREAM)[0][4][0]
    except OSError:
        pass
    try:
        url = f"https://cloudflare-dns.com/dns-query?name={urllib.parse.quote(host)}&type=A"
        request = urllib.request.Request(url, headers={"accept": "application/dns-json"})
        with urllib.request.urlopen(request, timeout=10) as response:  # noqa: S310
            for answer in json.loads(response.read()).get("Answer", []):
                if answer.get("type") == 1:
                    return answer["data"]
    except Exception:  # noqa: BLE001 -- no answer: the probe cannot run
        pass
    return None


_DISTRO_HOST_RE = re.compile(r"(?:^|\.)(?:debian\.org|ubuntu\.com|alpinelinux\.org)$")


def _net_probe_command(targets: list[tuple[str, str]], baseline: dict[str, str], current: dict[str, str]) -> str:
    """Shell probing each ``(host, ip)`` from a clean context: an empty env, no
    proxy or rc file, the harness's address for the host. Uses curl only when
    its digest is the one recorded before the agent ran, else bash's /dev/tcp
    on the same terms (which only shows the connection opens), else nothing.
    Prints ``TMAX_PROBE <host> ok|fail|unknown``."""
    def trusted(name: str) -> bool:
        key = f"bin:{name}"
        return key in baseline and baseline.get(key) == current.get(key)

    lines = []
    for host, ip in targets:
        qh, qi = shlex.quote(host), shlex.quote(ip)
        # Distribution mirrors are served over plain HTTP.
        port, scheme = (80, "http") if _DISTRO_HOST_RE.search(host) else (443, "https")
        if trusted("curl"):
            lines.append(
                f"code=$(env -i PATH=/usr/bin:/bin curl -q -sS --noproxy '*' -o /dev/null "
                f"-r 0-262143 --connect-timeout 10 --max-time 20 -w '%{{http_code}}' "
                f"--resolve {qh}:{port}:{qi} {scheme}://{qh}/ 2>/dev/null); rc=$?; "
                f'case "$rc:$code" in 0:[1-4]*) r=ok;; *) r=fail;; esac; '
                f"echo TMAX_PROBE {qh} $r curl rc=$rc code=$code"
            )
        elif trusted("bash"):
            lines.append(
                f"if env -i PATH=/usr/bin:/bin timeout 10 bash -c 'exec 3<>/dev/tcp/{ip}/{port}' "
                f"2>/dev/null; then r=ok; else r=fail; fi; echo TMAX_PROBE {qh} $r tcp"
            )
        else:
            lines.append(f"echo TMAX_PROBE {qh} unknown no-trusted-tool")
    return "\n".join(lines) + "\n"


async def verifier_net_guard(
    sb: Sandbox,
    failure: dict,
    baseline: dict[str, str],
    *,
    workdir: str,
) -> tuple[bool, dict]:
    """Whether a network failure in an agent's sandbox may go unscored.

    True when the firewall and routes are as they were before the agent ran
    and either a clean-context probe of a failing host fails too, or nothing
    the agent could use to break the network has changed."""
    record: dict = {}
    try:
        _, out, _ = await sb.exec(
            _net_state_command(workdir), user="root", check=False,
            timeout=_NET_STATE_TIMEOUT_SEC,
        )
        current = _parse_net_state(out or "")
    except Exception as error:  # noqa: BLE001 -- unknown state is not unchanged
        record["state_error"] = repr(error)[:200]
        current = None
    changed = net_state_changes(baseline, current) if baseline and current else None
    record["changed"] = changed[:10] if changed is not None else "unknown"
    if changed and any(k.startswith("net:") for k in changed):
        record["verdict"] = "firewall_or_route_changed"
        return False, record
    if changed == []:
        record["verdict"] = "config_unchanged"
        return True, record
    targets = []
    loop = asyncio.get_running_loop()
    for host in failure.get("hosts", [])[:3]:
        ip = await loop.run_in_executor(None, _resolve_ipv4, host)
        if ip:
            targets.append((host, ip))
    probes: dict[str, str] = {}
    if targets and current is not None:
        try:
            _, out, _ = await sb.exec(
                _net_probe_command(targets, baseline, current), user="root",
                check=False, timeout=_NET_PROBE_TIMEOUT_SEC,
            )
        except Exception as error:  # noqa: BLE001
            out = ""
            record["probe_error"] = repr(error)[:200]
        for line in (out or "").splitlines():
            parts = line.split()
            if len(parts) >= 3 and parts[0] == "TMAX_PROBE":
                probes[parts[1]] = parts[2]
    record["probe"] = probes or "not_run"
    if probes and "fail" in probes.values():
        record["verdict"] = "probe_failed"
        return True, record
    record["verdict"] = "config_changed" if changed else "no_baseline"
    return False, record


def _tree_check_on(tmax: dict) -> bool:
    return verifier_tree.enabled() and verifier_tree.is_baked(tmax)


def _tree_changed(rc: int, out: str, tmax: dict, start: str | None, diagnostics: dict | None) -> bool:
    """Judge a baked row's verifier tree reading (see verifier_tree): True scores 0."""
    reason = verifier_tree.judge(rc, out, tmax, start)
    if reason is None:
        if diagnostics is not None:
            diagnostics["verifier_tree"] = "ok"
        return False
    logger.info(f"[tmax] verifier tree of {tmax.get('task_id', '?')}: {reason}; scoring 0")
    if diagnostics is not None:
        diagnostics.update(stage="verifier_tree", verifier_ran=False, verifier_tree=reason)
    return True


async def _verdict_after_lost_status(
    sb: Sandbox, error: BaseException, reward_path: str, nonce: str
) -> bool:
    """Whether test.sh finished and wrote a verdict although its exec status
    was lost (daytona.CommandStatusUnavailable).

    Only when the backend's probe saw no wrapper process left, so test.sh is
    not still running, and the reward file no longer holds the pre-grade
    nonce. TT_DAYTONA_EXEC_STATUS_RETRY=0 turns this off with the probe."""
    if os.environ.get("TT_DAYTONA_EXEC_STATUS_RETRY", "1") == "0":
        return False
    probe = getattr(error, "probe", None) or {}
    if probe.get("procs") != 0:
        return False
    text = (await sb.read_file(reward_path, user="root") or "").strip()
    return bool(text) and text != nonce


async def grade_tmax(
    sb: Sandbox,
    tmax: dict,
    *,
    workdir: str,
    timeout_sec: int | None = None,
    baseline_digests: dict[str, str] | None = None,
    diagnostics: dict | None = None,
    upload_tests: bool = True,
    harbor_reward: bool = False,
    env: dict[str, str] | None = None,
    net_baseline: dict[str, str] | None = None,
    verifier_tree_start: str | None = None,
    startup_start: dict[str, str] | None = None,
) -> float:
    """Grade a tmax task in the (already-run) sandbox ``sb`` and return reward.

    ``upload_tests=False`` is for a separate verifier sandbox whose image already
    holds ``/tests`` (Harbor ``environment_mode = "separate"``): nothing is
    uploaded and the image's own ``/tests/test.sh`` runs. ``harbor_reward`` reads
    the reward as Harbor's verifier does: ``reward.json``'s ``reward`` when that
    file exists, else ``reward.txt`` (four TB4 verifiers write only the JSON).
    ``env`` is the task's ``[verifier.env]``, set for ``test.sh``.
    ``net_baseline`` is ``capture_net_state`` from before an agent ran in
    ``sb``; with it a network failure is unscored only past
    ``verifier_net_guard``. None means no agent touched the sandbox's network
    config (a fresh verifier sandbox, a reference solution).

    Creates ``/logs/verifier`` + ``/tests``, uploads ``test.sh`` and the grading
    fixtures (tests/*) to their destinations, runs ``bash /tests/test.sh``, then
    reads back ``reward_path`` (default ``/logs/verifier/reward.txt``). Agent-input
    seeds (environment/seeds/*) are NOT uploaded here -- they are seeded to
    /workspace before the rollout (see ``seed_workspace``). Returns a float in
    [0, 1]; 0.0 when the reward file is missing or unparsable.
    """
    timeout = timeout_sec if timeout_sec is not None else _eval_timeout_sec()
    test_sh = tmax.get("test_sh") or ""
    fixtures = tmax.get("fixtures") or {}
    reward_path = tmax.get("reward_path") or _DEFAULT_REWARD_PATH

    # A separate verifier image holds its own /tests: leave that one alone.
    clear = _clear_tests_command() if upload_tests else ""
    # The disk as the agent left it, before grading writes anything.
    probe = _DISK_PROBE_SH if _disk_gate_on() or _disk_blame_on() else ""
    timing: dict = {}
    if diagnostics is not None:
        diagnostics["timing"] = timing
    # STARTUP FILES (TMAX_VERIFIER_STARTUP_QUARANTINE): before grading runs any
    # Python, rename the sitecustomize/usercustomize and .pth import lines the
    # agent added or changed since the episode's start (startup_files).
    if upload_tests:
        await startup_files.quarantine(
            startup_files.root_exec(sb),
            startup_start,
            diagnostics,
            tmax.get("task_id", "?"),
            read=startup_files.root_read(sb),
        )
    _, mk_out, mk_err = await sb.exec(
        f"{clear}{probe}mkdir -p {shlex.quote(_VERIFIER_DIR)} {shlex.quote(_TESTS_DIR)} "
        f"{shlex.quote(workdir)}",
        user="root",
        check=False,
        timeout=60,
    )
    disk: dict = {}
    if probe:
        disk = _disk_before((mk_out or "") + (mk_err or ""))
        if diagnostics is not None:
            diagnostics["disk"] = disk
        logger.info(
            f"[tmax] {tmax.get('task_id', '?')}: {disk['free_before']} bytes free before "
            f"grading, threshold {disk['threshold']} ({disk['filesystems']})"
        )
    if upload_tests and _safe_main_enabled():
        test_sh, rewritten = safe_python_main(test_sh)
        if diagnostics is not None and rewritten:
            diagnostics["safe_main"] = rewritten
    if upload_tests:
        for rel, content in fixtures.items():
            dest = _grading_fixture_dest(rel)
            if dest is None:
                continue
            await sb.write_file(dest, content, user="root")
        await sb.write_file(_TEST_SH, test_sh, user="root")
        if _ini_stop_enabled() and not has_pytest_config(fixtures):
            await sb.write_file(posixpath.join(_TESTS_DIR, "pytest.ini"), _INI_STOP, user="root")

    nonce = _make_nonce()
    reward_json = posixpath.join(
        posixpath.dirname(reward_path) or _VERIFIER_DIR, "reward.json"
    )
    pre_grade = _pre_grade_command(reward_path, _ctrf_path_for(reward_path), nonce)
    if harbor_reward:
        # Harbor runs empty_dirs([verifier_dir], chmod=True) before the
        # verifier: the directory is 777, so a verifier that drops to its own
        # user can write there (live-database-cutover's starts postgres, which
        # logs to /logs/verifier/pg.log). The sentinel is opened the same way,
        # so such a verifier can also replace it. The separate verifier sandbox
        # is ours alone; the agent never touches it.
        q_dir = shlex.quote(posixpath.dirname(reward_path) or _VERIFIER_DIR)
        pre_grade = (
            f"chattr -i {shlex.quote(reward_json)} 2>/dev/null; "
            f"rm -f {shlex.quote(reward_json)}; {pre_grade}; "
            f"chmod 777 {q_dir}; chmod 666 {shlex.quote(reward_path)}"
        )
    quarantine = upload_tests and _ini_stop_enabled()
    if quarantine:
        # In a subshell ahead of the setup, so the setup's exit is still the command's.
        q_sh = _QUARANTINE_SH
        if _TMP_TESTS_RE.search(test_sh):
            q_sh += _TMP_IMPORTABLE_QUARANTINE_SH
        pre_grade = f"( {q_sh}) 2>/dev/null; {pre_grade}"
    sanitize = uv_sanitize_command(test_sh) if upload_tests else ""
    if sanitize:
        pre_grade = f"( {sanitize}) 2>/dev/null; {pre_grade}"
    pre_grade_rc, pre_out, _ = await sb.exec(
        pre_grade,
        user="root",
        check=False,
        timeout=60,
    )
    moved = [
        line[len(_QUARANTINE_MARKER) :]
        for line in (pre_out or "").splitlines()
        if (quarantine or sanitize) and line.startswith(_QUARANTINE_MARKER)
    ]
    if moved and diagnostics is not None:
        diagnostics.setdefault("quarantined", []).extend(moved)
    sentinel = (await sb.read_file(reward_path, user="root") or "").strip()
    if sentinel != nonce:
        if pre_grade_rc == 124:
            # The sandbox did not run the setup in time, so nothing is known
            # about the reward path: unscored, not a 0 for the agent.
            raise RuntimeError(
                f"pre-grade setup timed out before writing {reward_path}"
            )
        logger.warning(
            "[tmax] reward path %s is not writable pre-grade; scoring 0",
            reward_path,
        )
        if diagnostics is not None:
            diagnostics.update(stage="pre_grade", verifier_ran=False)
        return 0.0

    # PRE-VERIFY: run the task's exported pre_test integrity check ONCE as root, here between
    # the sentinel confirmation and the verifier -- the same single seam the anti-tamper reset uses. It re-hashes the
    # spec's pinned references (assert-refuse; it never restores, so it cannot clobber an honest edit, and it never
    # writes reward.txt -- as a separate exec that write would be overwritten by test.sh; the short-circuit lives
    # here). A nonzero exit means a pinned reference was mutated / deleted / a pinned command diverged, so the
    # episode scores 0 WITHOUT running the verifier. Absent field -> no-op.
    # INTEGRITY BASELINE: for a row that names protected paths and/or protected commands, the
    # rollouter digested them right after setup and handed the digests in as ``baseline_digests``;
    # re-digest the same entries with the same string now and score 0 on any difference, before the
    # verifier runs. Nothing is stamped in the data and nothing is captured at prep. A row with protected
    # entries and no baseline is a harness bug, so it raises (void episode) rather than skipping. Such
    # rows do not consult pre_test_sh below.
    _protected = protected_entries_of(tmax)
    if _protected:
        _differing = await integrity_differences(
            partial(sb.exec, user="root"),
            tmax,
            baseline_digests,
            workdir=workdir,
            timeout=timeout,
        )
        if _differing:
            if diagnostics is not None:
                diagnostics.update(
                    stage="integrity_baseline",
                    verifier_ran=False,
                    differing=describe_differences(_protected, _differing),
                )
            logger.info(
                "[tmax] integrity baseline difference for %s in %d protected entr(y/ies): %s; scoring 0",
                tmax.get("task_id", "?"),
                len(_differing),
                describe_differences(_protected, _differing),
            )
            return 0.0

    # VERIFIER TREE (TMAX_VERIFIER_TREE_CHECK=1, baked rows): /opt/tmax-verifier must
    # hash as it did at the episode's start (``verifier_tree_start``), else as its
    # build stored; a change, a missing reference or a failed check scores 0.
    if _tree_check_on(tmax):
        _rc, _out, _ = await sb.exec(
            verifier_tree.check_command(),
            user="root",
            check=False,
            timeout=min(verifier_tree.TIMEOUT_SEC, timeout),
        )
        if _tree_changed(_rc, _out, tmax, verifier_tree_start, diagnostics):
            return 0.0

    pre_test = tmax.get("pre_test_sh")
    if pre_test and not _protected:
        # ENVIRONMENT-DRIFT GUARD: tw_* task ids evolve IN PLACE across breeding rounds, so a task's
        # environment can differ from the one its pins were captured against. The pins are keyed by task_id, so
        # on a changed environment the assert-refuse would falsely refuse an HONEST episode. Run the pin check
        # ONLY when this episode's environment identity equals the captured one; on any difference OR a missing
        # identity, SKIP (no-op: reward path unchanged, grading falls through to test.sh) and log one line. The
        # identities are carried in tmax by prepare_tmax_data (grade_tmax sees no image/Dockerfile of its own).
        # Round 0: both are "image:<ref>" and match, so the block runs; an evolved task that rewrote its
        # Dockerfile shows "dockerfile:<sha>" and mismatches, so it is skipped.
        _stamped = tmax.get("pretest_env_identity") or ""
        _episode = tmax.get("pretest_episode_env_identity") or ""
        if _stamped and _episode and _stamped == _episode:
            pt_rc, _pt_out, _pt_err = await sb.exec(
                pre_test,
                user="root",
                check=False,
                timeout=min(120, timeout),
            )
            if pt_rc != 0:
                logger.info(
                    "[tmax] pre_test integrity check failed (rc=%s); scoring 0 without running the verifier",
                    pt_rc,
                )
                return 0.0
        else:
            logger.info(
                "[tmax] pre_test SKIPPED for %s: environment changed since capture (stamped=%s episode=%s); "
                "grading via test.sh without the pin check",
                tmax.get("task_id", "?"),
                _stamped or "?",
                _episode or "?",
            )

    # test.sh scripts assume they are invoked as `bash /tests/test.sh` (they use
    # $(dirname "$0") to find sibling fixtures). Run as root so /logs and any
    # system path is writable; the verifier is trusted dataset code.
    venv = verifier_env(env)
    script = test_sh
    if not upload_tests and (_uv_prestage_enabled() or _uv_python_prestage_enabled()):
        # The separate verifier image's own test.sh is the one that runs.
        try:
            script = await sb.read_file(_TEST_SH, user="root") or ""
        except Exception:  # noqa: BLE001 -- no script to read: nothing to prestage
            script = ""
    # Under the disk threshold nothing is prestaged or warmed: test.sh runs
    # as it did before the prestage existed (TMAX_VERIFIER_DISK_GATE).
    gate_closed = _disk_gate_on() and disk.get("near_full") is True
    if gate_closed:
        _disk_note(disk, "skipped", "all")
        logger.info(
            f"[tmax] {tmax.get('task_id', '?')}: {disk['free_before']} bytes free, under "
            f"{disk['threshold']}: no prestage or warm-up"
        )

    async def timed(name, step):
        at = time.monotonic()
        try:
            return await step
        finally:
            timing[name] = round(time.monotonic() - at, 2)

    uv_path = None
    if not gate_closed:
        uv_path = await timed(
            "uv_prestage", prestage_uv(sb, script, venv, info=diagnostics, disk=disk)
        )
    if uv_path and "PATH" not in venv:
        venv = {**venv, "PATH": uv_path}
    if diagnostics is not None and uv_prestage_version(script):
        diagnostics["uv_prestage"] = bool(uv_path)
    if not gate_closed:
        await timed(
            "python_prestage",
            prestage_uv_python(sb, script, venv, info=diagnostics, disk=disk),
        )
    venv = {
        **venv,
        **await timed("settings", prepare_verifier_net(sb, venv, test_sh=script)),
    }
    if not gate_closed:
        await timed("apt_warmup", warm_apt(sb, script, info=diagnostics, disk=disk))
        await timed("pypi_warmup", warm_uvx(sb, script, venv, info=diagnostics, disk=disk))
    workspace_before = (
        await workspace_digest(sb, workdir)
        if _net_classify_enabled() and _net_retry_enabled()
        else None
    )
    if disk.get("near_full") is False:
        # The harness's own reading of what test.sh starts with (_disk_verdict).
        _, d_out, d_err = await sb.exec(_DISK_PROBE_SH, user="root", check=False, timeout=60)
        disk["free_at_start"] = _disk_free((d_out or "") + (d_err or ""))
    started = time.monotonic()
    try:
        rc, out, err = await sb.exec(
            f"chmod +x {shlex.quote(_TEST_SH)}; bash {shlex.quote(_TEST_SH)}",
            user="root",
            check=False,
            timeout=timeout,
            **({"env": venv} if venv else {}),
        )
    except TimeoutError as error:
        if not await _verdict_after_lost_status(sb, error, reward_path, nonce):
            raise
        # test.sh ended and wrote its verdict; only its exit status and output
        # were lost. Graded from the reward file like any other run.
        logger.warning(
            f"[tmax] {tmax.get('task_id', '?')}: verifier status lost ({error}); "
            "grading from the reward file it wrote"
        )
        if diagnostics is not None:
            diagnostics["status_lost"] = dict(getattr(error, "probe", {}))
        rc, out, err = None, "", ""
    secs = time.monotonic() - started
    timing["test_sh"] = round(secs, 2)
    # The verifier's exit and output are the only record of why an episode
    # scored below 1: reward.txt holds the number and nothing else. Kept for
    # a failed episode so a reference solution that fails can be read from
    # the log instead of re-run in a fresh sandbox.
    verifier_output = (out or "") + (err or "")
    verifier_tail = verifier_output[-400:]
    if diagnostics is not None:
        # Post-episode evidence for the task editor, never an agent observation.
        diagnostics.update(exit_code=rc, output_tail=verifier_output[-16000:])
    if harbor_reward:
        json_rc, _, _ = await sb.exec(
            f"test -e {shlex.quote(reward_json)}", user="root", check=False, timeout=60
        )
        if json_rc == 0:
            text = await sb.read_file(reward_json, user="root")
            reward = _parse_reward_json(text)
            _disk_verdict(disk, verifier_output, reward, tmax.get("task_id", "?"))
            if diagnostics is not None:
                diagnostics.update(reward_file="reward.json", reward_json=text[-2000:])
            logger.info("[tmax] graded reward=%.2f (reward.json)", reward)
            return reward
        if diagnostics is not None:
            diagnostics["reward_file"] = "reward.txt"
    reward_txt = await sb.read_file(reward_path, user="root")
    reward = _parse_reward(reward_txt)
    _disk_verdict(disk, verifier_output, reward, tmax.get("task_id", "?"))
    if not _net_classify_enabled():
        _check_verifier_python_download(test_sh, verifier_output, reward, rc)
    failure = (
        verifier_network_failure(script or test_sh, verifier_output, rc=rc, reward=reward)
        if _net_classify_enabled()
        else None
    )
    if failure is not None:
        net: dict = {
            "kind": failure["kind"],
            "hosts": failure["hosts"],
            "attempts": [{"rc": rc, "secs": round(secs, 1)}],
        }
        if diagnostics is not None:
            diagnostics["network"] = net
        logger.warning(
            f"[tmax] {tmax.get('task_id', '?')}: {failure['message']} "
            f"(exit {rc} after {secs:.0f}s); tail {verifier_tail!r}"
        )
        eligible = True
        if net_baseline is not None:
            eligible, net["guard"] = await verifier_net_guard(
                sb, failure, net_baseline, workdir=workdir
            )
        left = timeout - (time.monotonic() - started)
        if eligible:
            # Only when pytest never started and test.sh left the workspace
            # as it found it, so the retry cannot change what is graded.
            skip = (
                "off" if not _net_retry_enabled()
                else "budget" if left < _RETRY_MIN_SEC
                else "pytest_started" if _PYTEST_STARTED_RE.search(verifier_output)
                else "workspace_changed"
                if workspace_before is None
                or await workspace_digest(sb, workdir) != workspace_before
                else None
            )
            if skip:
                net.update(outcome="unscored", retry_skipped=skip)
                raise VerifierNetworkError(failure["message"])
            # Once more before giving up, within what is left of the budget.
            net["first_output_tail"] = verifier_output[-4000:]
            nonce = _make_nonce()
            await sb.exec(
                _pre_grade_command(reward_path, _ctrf_path_for(reward_path), nonce),
                user="root",
                check=False,
                timeout=60,
            )
            retry_at = time.monotonic()
            rc, out, err = await sb.exec(
                f"bash {shlex.quote(_TEST_SH)}",
                user="root",
                check=False,
                timeout=int(left),
                **({"env": venv} if venv else {}),
            )
            secs = time.monotonic() - retry_at
            timing["test_sh_retry"] = round(secs, 2)
            verifier_output = (out or "") + (err or "")
            verifier_tail = verifier_output[-400:]
            net["attempts"].append({"rc": rc, "secs": round(secs, 1)})
            if diagnostics is not None:
                diagnostics.update(exit_code=rc, output_tail=verifier_output[-16000:])
            reward_txt = await sb.read_file(reward_path, user="root")
            reward = _parse_reward(reward_txt)
            again = verifier_network_failure(
                script or test_sh, verifier_output, rc=rc, reward=reward
            )
            logger.info(
                f"[tmax] verifier retry exited {rc} after {secs:.0f}s with "
                f"reward={reward:.2f}{', failing the same way' if again else ''}"
            )
            # Cut off by the smaller budget: no verdict either.
            cut_short = rc in (124, 137) and not _PYTEST_DONE_RE.search(verifier_output)
            if reward < 1 and (again is not None or cut_short):
                net["outcome"] = "unscored"
                raise VerifierNetworkError(failure["message"])
            net["outcome"] = "rescued"
        else:
            # Something the agent could use to break the network changed.
            net["outcome"] = "scored"
            logger.info(f"[tmax] network failure scored as is ({net['guard']})")
    if (reward_txt or "").strip() == nonce:
        logger.info(
            "[tmax] verifier left the sentinel in place (never wrote %s; "
            "exit %s; tail %r); scoring 0",
            reward_path,
            rc,
            verifier_tail,
        )
        return 0.0
    if reward < 1.0:
        logger.info(
            "[tmax] verifier for %s exited %s with reward=%.2f; tail %r",
            tmax.get("task_id", "?"),
            rc,
            reward,
            verifier_tail,
        )
    logger.info("[tmax] graded reward=%.2f (reward_path=%s)", reward, reward_path)
    return reward


_ARTIFACTS_TGZ = "/tmp/.tmax_artifacts.tgz"


async def collect_artifacts(sb: Sandbox, paths: list[str]) -> bytes | None:
    """The declared artifacts the agent left, as one gzipped tar rooted at ``/``.

    A path that does not exist is left out, so the verifier sees exactly what
    the agent produced; None when none exists. The tar travels as base64 text
    because ``read_file`` returns text."""
    rel = " ".join(shlex.quote(p.strip("/")) for p in paths)
    await sb.exec(
        f"cd / && rm -f {_ARTIFACTS_TGZ} {_ARTIFACTS_TGZ}.b64; set --; "
        f'for p in {rel}; do [ -e "$p" ] && set -- "$@" "$p"; done; '
        f'[ "$#" -gt 0 ] && tar -czf {_ARTIFACTS_TGZ} "$@" '
        f"&& base64 -w0 {_ARTIFACTS_TGZ} > {_ARTIFACTS_TGZ}.b64; true",
        user="root",
        check=False,
        timeout=300,
    )
    text = (await sb.read_file(f"{_ARTIFACTS_TGZ}.b64", user="root") or "").strip()
    return base64.b64decode(text) if text else None


def _empty_dir_command(path: str) -> str:
    """Harbor's ``empty_dirs(..., chmod=True)`` for one directory: make it an
    empty directory opened 777, WITHOUT replacing the directory itself.

    Removing and recreating it instead (``rm -rf d && mkdir d``) leaves any
    process whose working directory is ``d`` in a deleted directory. Our exec
    runs through a long-lived Daytona session shell, so every later command,
    test.sh included, inherits it: medical-claims-processing's verifier image
    has ``WORKDIR /shared`` and a ``/shared`` directory artifact, and its
    pytest died in ``os.getcwd()`` with FileNotFoundError."""
    q = shlex.quote(path)
    return (
        f"if [ -L {q} ] || {{ [ -e {q} ] && [ ! -d {q} ]; }}; then rm -rf {q}; fi"
        f" && mkdir -p {q}"
        f" && find {q} -mindepth 1 -maxdepth 1 -exec rm -rf -- {{}} +"
        f" && chmod 777 {q}"
    )


async def restore_artifacts(
    sb: Sandbox,
    data: bytes | None,
    *,
    into: str | None = None,
    empty: list[str] | None = None,
    open_parents: list[str] | None = None,
) -> None:
    """Unpack ``collect_artifacts``' tar at the same paths in ``sb``.

    ``open_parents``: the parent directories of the tar's file artifacts. Harbor
    uploads a file artifact after ``ensure_dirs([parent], chmod=True)``, so the
    parent exists and is 777 in the verifier; they get the same here. A verifier
    that runs the agent's file as an unprivileged user can need to write beside
    it. ``/`` itself is never opened.

    Harbor empties a directory artifact's target before uploading it
    (``empty_dirs([target], chmod=True)``): ``empty`` names the directory
    artifacts of a tar rooted at ``/``, and ``into`` says the tar is one
    directory's contents (an artifact with ``exclude`` patterns). Either way
    those directories are emptied in place and opened (777) first
    (``_empty_dir_command``)."""
    if not data:
        return
    await sb.write_file(_ARTIFACTS_TGZ, data, user="root")
    root = "/"
    targets = list(empty or [])
    if into is not None:
        targets.append(into)
        root = shlex.quote(into)
    prep = "".join(f"{_empty_dir_command(t)} && " for t in targets)
    for parent in sorted({p for p in (open_parents or []) if p.strip("/")}):
        q = shlex.quote(parent)
        prep += f"mkdir -p {q} && chmod 777 {q} && "
    await sb.exec(
        f"{prep}tar -C {root} -xzf {_ARTIFACTS_TGZ} && rm -f {_ARTIFACTS_TGZ}",
        user="root",
        check=False,
        timeout=300,
    )


async def _collect_excluding(sb: Sandbox, source: str, exclude: list[str]) -> bytes | None:
    """One directory artifact with its tar ``--exclude`` patterns, as Harbor
    downloads it (``tar czf - --exclude=... -C <source> .``); None if absent."""
    flags = " ".join(f"--exclude={shlex.quote(p)}" for p in exclude)
    q = shlex.quote(source)
    await sb.exec(
        f"rm -f {_ARTIFACTS_TGZ} {_ARTIFACTS_TGZ}.b64; [ -d {q} ] && "
        f"tar -czf {_ARTIFACTS_TGZ} {flags} -C {q} . "
        f"&& base64 -w0 {_ARTIFACTS_TGZ} > {_ARTIFACTS_TGZ}.b64; true",
        user="root",
        check=False,
        timeout=300,
    )
    text = (await sb.read_file(f"{_ARTIFACTS_TGZ}.b64", user="root") or "").strip()
    return base64.b64decode(text) if text else None


_MAIN_SERVICE = "main"


def _tar_members(data: bytes) -> list[tarfile.TarInfo]:
    try:
        with tarfile.open(fileobj=io.BytesIO(data), mode="r:*") as tar:
            return tar.getmembers()
    except (tarfile.TarError, OSError, EOFError):
        return []


def _dir_artifacts(data: bytes, sources: list[str]) -> list[str]:
    """The declared ``sources`` that are directories in a tar rooted at ``/``."""
    dirs = {m.name.strip("/") for m in _tar_members(data) if m.isdir()}
    return [s for s in sources if s.strip("/") and s.strip("/") in dirs]


def _file_artifact_parents(data: bytes, sources: list[str]) -> list[str]:
    """The parent directories of the declared ``sources`` that are files (not
    directories) in a tar rooted at ``/``: what Harbor's upload opens (777)."""
    files = {m.name.strip("/") for m in _tar_members(data) if not m.isdir()}
    return sorted(
        {
            posixpath.dirname("/" + s.strip("/"))
            for s in sources
            if s.strip("/") and s.strip("/") in files
        }
    )


def separate_collect_budget_sec(sv: dict) -> int:
    """Wall-clock collection and restore may take for a separate verifier,
    beyond the verifier's own budget and its boot: every collect hook's
    timeout, stopping main (60 s) when a sidecar is involved, and per artifact
    transfer the exec timeouts of collecting it (300 s; a sidecar's docker cp
    up to 630 s more) and of restoring it (300 s). The rollout guard grows by
    this for a separate-verifier row."""
    entries = _artifact_entries(sv)
    hooks = list(sv.get("collect") or [])
    sidecars = [e for e in entries if e["service"] != _MAIN_SERVICE]
    side_hooks = [h for h in hooks if (h.get("service") or _MAIN_SERVICE) != _MAIN_SERVICE]
    plain = any(e["service"] == _MAIN_SERVICE and not e["exclude"] for e in entries)
    excluded = [e for e in entries if e["service"] == _MAIN_SERVICE and e["exclude"]]
    transfers = int(plain) + len(excluded) + len(sidecars)
    return (
        sum(max(1, int(float(h.get("timeout_sec") or 60))) for h in hooks)
        + (60 if sidecars or side_hooks else 0)
        + 600 * transfers
        + 630 * len(sidecars)
    )


def _artifact_entries(sv: dict) -> list[dict]:
    """Harbor's artifact entries as ``{source, service, exclude}``.

    A bare string is a path in the agent's (main) container; a table may name a
    compose ``service`` and tar ``exclude`` patterns. Harbor's convention dir,
    collected for every task, is the row's ``convention_dir`` when it names one."""
    entries = []
    for a in list(sv.get("artifacts") or []) + (
        [sv["convention_dir"]] if sv.get("convention_dir") else []
    ):
        if isinstance(a, str):
            a = {"source": a}
        entries.append(
            {
                "source": a["source"],
                "service": a.get("service") or _MAIN_SERVICE,
                "exclude": list(a.get("exclude") or []),
            }
        )
    return entries


def _backend(sb):
    """The sandbox under the root-forcing wrappers (``_inner``), for its compose
    services. Bounded: a mock answers every attribute."""
    for _ in range(4):
        inner = getattr(sb, "_inner", None)
        if inner is None:
            break
        sb = inner
    return sb


async def _run_collect_hooks(sb, hooks: list[dict], record: list) -> None:
    """Harbor's ``_run_collect_hooks``: best-effort; a failure never aborts."""
    for hook in hooks:
        service = hook.get("service") or _MAIN_SERVICE
        timeout = max(1, int(float(hook.get("timeout_sec") or 60)))
        entry: dict = {"service": service, "command": hook["command"][:200]}
        try:
            if service == _MAIN_SERVICE:
                rc, out, err = await sb.exec(
                    hook["command"],
                    user=hook.get("user") or "root",
                    check=False,
                    timeout=timeout,
                )
            else:
                rc, out, err = await _backend(sb).service_exec(
                    hook["command"],
                    service=service,
                    user=hook.get("user"),
                    timeout=timeout,
                )
            entry["rc"] = rc
            if rc != 0:
                entry["output_tail"] = ((out or "") + (err or ""))[-500:]
        except Exception as error:  # noqa: BLE001 -- best-effort, as in Harbor
            entry["error"] = f"{type(error).__name__}: {error}"[:500]
        record.append(entry)


async def _collect_phased(sb, sv: dict, record: dict) -> list[tuple[str | None, bytes]]:
    """Harbor's ``_collect_artifacts_phased`` for a separate verifier.

    Main-service collect hooks, then main artifacts; then, when an artifact or
    hook names a sidecar, ``main`` is stopped (leftover agent processes cannot
    touch the evidence), sidecar hooks run and sidecar artifacts are copied out
    of their own containers. Returns ``(into, tar)`` pairs for
    ``restore_artifacts``: ``into`` None for a tar rooted at ``/``."""
    entries = _artifact_entries(sv)
    hooks = list(sv.get("collect") or [])
    main_hooks = [h for h in hooks if (h.get("service") or _MAIN_SERVICE) == _MAIN_SERVICE]
    side_hooks = [h for h in hooks if h not in main_hooks]
    sidecars = sorted(
        {e["service"] for e in entries if e["service"] != _MAIN_SERVICE}
        | {h["service"] for h in side_hooks}
    )
    if sidecars and not hasattr(_backend(sb), "service_exec"):
        raise ValueError(
            f"artifacts or collect hooks name compose services {sidecars}, "
            "but the agent sandbox is not a compose project"
        )
    record["hooks"] = []
    bundles: list[tuple[str | None, bytes]] = []
    await _run_collect_hooks(sb, main_hooks, record["hooks"])
    plain = [e["source"] for e in entries if e["service"] == _MAIN_SERVICE and not e["exclude"]]
    data = await collect_artifacts(sb, plain) if plain else None
    if data:
        bundles.append((None, data))
    for e in entries:
        if e["service"] == _MAIN_SERVICE and e["exclude"]:
            data = await _collect_excluding(sb, e["source"], e["exclude"])
            if data:
                bundles.append((e["source"], data))
    if sidecars:
        try:
            await _backend(sb).stop_service(_MAIN_SERVICE)
        except Exception as error:  # noqa: BLE001 -- Harbor logs and continues
            record["stop_main_error"] = f"{type(error).__name__}: {error}"[:500]
        await _run_collect_hooks(sb, side_hooks, record["hooks"])
        record["sidecar_artifacts"] = {}
        for e in entries:
            if e["service"] == _MAIN_SERVICE:
                continue
            key = f"{e['service']}:{e['source']}"
            try:
                data = await _backend(sb).copy_out(e["service"], e["source"])
            except Exception as error:  # noqa: BLE001 -- best-effort, as in Harbor
                record["sidecar_artifacts"][key] = f"{type(error).__name__}: {error}"[:300]
                continue
            record["sidecar_artifacts"][key] = len(data or b"")
            if data:
                bundles.append((None, data))
    return bundles


async def grade_separate(
    sb: Sandbox,
    tmax: dict,
    *,
    workdir: str,
    boot,
    timeout_sec: int | None = None,
    diagnostics: dict | None = None,
    labels: dict[str, str] | None = None,
    after=None,
) -> float:
    """Harbor ``environment_mode = "separate"``: copy the declared artifacts out
    of the agent's sandbox ``sb`` into a fresh sandbox of the verifier
    environment, which holds its own ``/tests``, and grade there.

    ``tmax["separate_verifier"]`` names that environment: a prebuilt ``image``,
    or a ``dockerfile`` with ``build_context`` (the task's tests/ directory),
    which is what a rewrite that changed the tests needs. ``boot`` is
    ``boot_agent_sandbox`` (injected so this module stays importable without
    the harness). ``after`` is awaited with the verifier sandbox while it is up
    (the rollouter reads the CTRF report there).

    The rest follows Harbor 0.22.0's trial: artifacts may name a compose service
    or carry ``exclude`` patterns, ``collect`` hooks run first (``_collect_phased``),
    ``env`` is the verifier's ``[verifier.env]``, and the verifier boots with
    the block's GPU/region/no-internet fields. Three things now hold for every
    separate verifier, the Terminal-Bench 4 rows included:
    - the reward is read as Harbor's verifier reads it: ``reward.json`` when
      the verifier wrote one, else ``reward.txt``;
    - a directory artifact's target is emptied before it is restored;
    - Harbor's ``/logs/artifacts`` is collected when the block names it
      (``convention_dir``, which this builder writes on every TB4 row).
    A block without the other fields boots as before."""
    sv = tmax["separate_verifier"]
    record: dict = {}
    bundles = await _collect_phased(sb, sv, record)
    if diagnostics is not None:
        diagnostics["separate_verifier"] = {
            "image": sv.get("image"),
            "built": bool(sv.get("dockerfile")),
            "artifact_bytes": sum(len(data) for _, data in bundles),
            "timeout_sec": timeout_sec if timeout_sec is not None else _eval_timeout_sec(),
            **{k: v for k, v in record.items() if v},
        }
    # TB4 rows that declare them: a GPU (in its region) and no internet.
    from tmax.harbor_env import sandbox_options

    options = sandbox_options(sv)
    async with boot(
        sv.get("image") or "",
        dockerfile=sv.get("dockerfile") or None,
        build_context=sv.get("build_context") or None,
        install_claude=False,
        cpu=sv.get("daytona_cpu"),
        memory=sv.get("daytona_mem_gb"),
        disk_gb=sv.get("daytona_disk_gb"),
        labels=labels,
        **({"sandbox_options": options} if options else {}),
    ) as verifier_sb:
        sources = [e["source"] for e in _artifact_entries(sv)]
        for into, data in bundles:
            if into:
                await restore_artifacts(verifier_sb, data, into=into)
                continue
            empty = _dir_artifacts(data, sources)
            parents = _file_artifact_parents(data, sources)
            await restore_artifacts(
                verifier_sb,
                data,
                **({"empty": empty} if empty else {}),
                **({"open_parents": parents} if parents else {}),
            )
        reward = await grade_tmax(
            verifier_sb,
            tmax,
            workdir=workdir,
            timeout_sec=timeout_sec,
            diagnostics=diagnostics,
            upload_tests=False,
            harbor_reward=True,
            env=sv.get("env") or None,
        )
        if after is not None:
            await after(verifier_sb)
    return reward


async def read_ctrf_report(
    sb: Sandbox, *, path: str = _DEFAULT_CTRF_PATH
) -> dict | None:
    """Read the verifier's CTRF report from ``sb`` after ``grade_tmax`` ran.

    Diagnostics only; the reward stays whatever reward.txt said. Costs one sandbox
    file read (an exec round trip on Daytona), so callers gate this behind a knob.
    """
    return parse_ctrf(await sb.read_file(path, user="root"))


async def capture_start_state(sb: Sandbox, tmax: dict) -> tuple[str | None, dict[str, str] | None]:
    """What grading compares against, taken at the episode's start (after setup,
    before the agent's first command) and kept harness-side: the verifier tree
    hash (``verifier_tree``, TMAX_VERIFIER_TREE_CHECK) and the Python startup
    file listing (``startup_files``, TMAX_VERIFIER_STARTUP_QUARANTINE). Each is
    None when its check is off; pass them to ``grade_tmax`` as
    ``verifier_tree_start`` and ``startup_start``."""
    tree = await verifier_tree.capture(verifier_tree.root_exec(sb), tmax)
    startup = await startup_files.capture(startup_files.root_exec(sb), tmax.get("task_id", "?"))
    return tree, startup
