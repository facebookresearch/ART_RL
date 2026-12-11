# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""A verifier that cannot reach the network is unscored, never a 0 -- unless
the agent broke the network; a genuine failure still scores 0."""

import asyncio
import os
import re
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from tmax import grading


UVX_SCRIPT = (
    "#!/bin/bash\napt-get update\napt-get install -y curl\n"
    "curl -LsSf https://astral.sh/uv/0.9.5/install.sh | sh\n"
    "source $HOME/.local/bin/env\n"
    "uvx \\\n  -p 3.13 \\\n  -w pytest==8.4.1 \\\n  -w pytest-json-ctrf==0.3.5 \\\n"
    "  pytest --ctrf /logs/verifier/ctrf.json /tests/test_outputs.py -rA\n"
    "if [ $? -eq 0 ]; then echo 1 > /logs/verifier/reward.txt; "
    "else echo 0 > /logs/verifier/reward.txt; fi\n"
)
MIRROR_CONNECT = (
    "error: Failed to install cpython-3.13.9-linux-x86_64-gnu\n"
    "  Caused by: Failed to download https://releases.astral.sh/github/"
    "python-build-standalone/releases/download/20251031/cpython-3.13.9.tar.gz\n"
    "  Caused by: Request failed after 3 retries\n"
    "  Caused by: error sending request for url (https://releases.astral.sh/github/"
    "python-build-standalone/releases/download/20251031/cpython-3.13.9.tar.gz)\n"
    "  Caused by: client error (Connect)\n"
    "  Caused by: tcp connect error: Connection timed out (os error 110)\n"
)
MIRROR_5XX = (
    "error: Failed to install cpython-3.13.9-linux-x86_64-gnu\n"
    "  Caused by: Failed to download https://releases.astral.sh/github/"
    "python-build-standalone/releases/download/20251031/cpython-3.13.9.tar.gz\n"
    "  Caused by: Request failed after 3 retries\n"
    "  Caused by: HTTP status server error (504 Gateway Timeout) for url\n"
)
WRONG_ANSWER = (
    "============================= test session starts ==============================\n"
    "collected 3 items\n\n/tests/test_outputs.py ..F\n"
    "=========================== short test summary info ============================\n"
    "FAILED /tests/test_outputs.py::test_value - AssertionError\n"
    "========================= 1 failed, 2 passed in 0.31s =========================\n"
)


# --------------------------------------------------------------------------- #
# The Python download rule sees the mirror's URL and downloads with no answer.
# --------------------------------------------------------------------------- #
def test_mirror_python_download_without_an_answer_is_infra():
    with pytest.raises(RuntimeError, match="network error before tests"):
        grading._check_verifier_python_download(UVX_SCRIPT, MIRROR_CONNECT, 0.0)


def test_mirror_python_download_5xx_is_infra():
    with pytest.raises(RuntimeError, match="HTTP 5xx"):
        grading._check_verifier_python_download(UVX_SCRIPT, MIRROR_5XX, 0.0)


def test_github_python_download_without_an_answer_is_infra():
    output = MIRROR_CONNECT.replace("releases.astral.sh/github", "github.com/astral-sh")
    with pytest.raises(RuntimeError, match="network error before tests"):
        grading._check_verifier_python_download(UVX_SCRIPT, output, 0.0)


def test_the_old_match_is_restorable(monkeypatch):
    monkeypatch.setenv("TMAX_VERIFIER_PY_DOWNLOAD_NET", "0")
    grading._check_verifier_python_download(UVX_SCRIPT, MIRROR_CONNECT, 0.0)
    grading._check_verifier_python_download(UVX_SCRIPT, MIRROR_5XX, 0.0)


@pytest.mark.parametrize(
    "output,reward",
    [
        # 404: the build does not exist, which the task's pin decides.
        (MIRROR_5XX.replace("server error (504 Gateway Timeout)", "client error (404 Not Found)"), 0.0),
        # pytest ran: the verdict is the tests'.
        (WRONG_ANSWER + MIRROR_CONNECT, 0.0),
        # A pass is never voided.
        (MIRROR_CONNECT, 1.0),
        # Not a python-build-standalone download.
        (MIRROR_CONNECT.replace("python-build-standalone", "other-project"), 0.0),
    ],
)
def test_other_outcomes_still_score(output, reward):
    grading._check_verifier_python_download(UVX_SCRIPT, output, reward)


# --------------------------------------------------------------------------- #
# Fail-fast network settings for test.sh.
# --------------------------------------------------------------------------- #
def _run_prep(tmp_path, home):
    script = grading.verifier_net_prep_command().replace(
        grading._NET_DIR, str(tmp_path / "net")
    ).replace(grading._APT_NET_CONF, str(tmp_path / "apt.conf"))
    return subprocess.run(
        ["sh", "-c", script], env={"HOME": str(home), "PATH": "/usr/bin:/bin"},
        capture_output=True, text=True, check=True,
    ).stdout


def test_net_prep_writes_rc_files_before_existing_ones(tmp_path):
    home = tmp_path / "home"
    home.mkdir()
    (home / ".curlrc").write_text("proxy = http://image-proxy:3128\n")
    out = _run_prep(tmp_path, home)
    assert "TMAX_NET_CURL" in out and "TMAX_NET_WGET" in out
    curlrc = (tmp_path / "net" / ".curlrc").read_text().splitlines()
    assert curlrc[:3] == ["connect-timeout = 30", "speed-limit = 1000", "speed-time = 60"]
    # The image's own setting comes last, so it wins.
    assert curlrc[-1] == "proxy = http://image-proxy:3128"
    assert not any("retry" in line for line in curlrc)
    wgetrc = (tmp_path / "net" / ".wgetrc").read_text()
    assert "read_timeout = 60" in wgetrc


def test_net_prep_without_existing_rc_files(tmp_path):
    out = _run_prep(tmp_path, tmp_path)
    assert "TMAX_NET_CURL" in out and "TMAX_NET_WGET" in out


def test_curl_accepts_the_rc_file(tmp_path):
    if subprocess.run(["sh", "-c", "command -v curl"], capture_output=True).returncode:
        pytest.skip("no curl")
    _run_prep(tmp_path, tmp_path)
    rc = tmp_path / "net" / ".curlrc"
    rc.write_text(rc.read_text() + 'write-out = "rc-read"\n')
    done = subprocess.run(
        ["curl", "-sS", "-o", "/dev/null", f"file://{rc}"],
        env={"CURL_HOME": str(tmp_path / "net"), "PATH": "/usr/bin:/bin"},
        capture_output=True, text=True, timeout=30,
    )
    # curl took every option in the file (an unknown one is an error).
    assert done.returncode == 0 and done.stdout == "rc-read", done.stderr


class _PrepSandbox:
    def __init__(self, out):
        self.out = out

    async def exec(self, cmd, **kw):
        return 0, self.out, ""


@pytest.mark.parametrize(
    "out,env,expected",
    [
        ("TMAX_NET_CURL\nTMAX_NET_WGET\nTMAX_NET_APT\n", {},
         {"CURL_HOME": "/tmp/.tmax-verifier-net", "WGETRC": "/tmp/.tmax-verifier-net/.wgetrc"}),
        ("TMAX_NET_CURL\n", {"CURL_HOME": "/task"}, {}),
        ("", {}, {}),
    ],
)
def test_prepare_verifier_net_env(out, env, expected):
    assert asyncio.run(grading.prepare_verifier_net(_PrepSandbox(out), env)) == expected


def test_prepare_verifier_net_can_be_turned_off(monkeypatch):
    monkeypatch.setenv("TMAX_VERIFIER_NET_TIMEOUTS", "0")
    assert asyncio.run(grading.prepare_verifier_net(_PrepSandbox("TMAX_NET_CURL\n"), {})) == {}


# --------------------------------------------------------------------------- #
# The uvx warm-up runs exactly the script's pins.
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "script,expected",
    [
        (UVX_SCRIPT, ["uvx -p 3.13 -w pytest==8.4.1 -w pytest-json-ctrf==0.3.5 --from pytest python -I -c ''"]),
        ("uvx --with=numpy==2.3.2 --with scipy pytest -q /tests\n",
         ["uvx --with=numpy==2.3.2 --with scipy --from pytest python -I -c ''"]),
        ("uvx -w numpy pytest $ARGS\n", ["uvx -w numpy --from pytest python -I -c ''"]),
        ("cd /app && uvx -p 3.12 pytest==8.3.0 /tests\n", ["uvx -p 3.12 --from pytest==8.3.0 python -I -c ''"]),
        ("uvx --index https://download.pytorch.org/whl/cpu -w torch==2.7.1 pytest /t\n",
         ["uvx --index https://download.pytorch.org/whl/cpu -w torch==2.7.1 --from pytest python -I -c ''"]),
        ("uvx --extra-index-url=https://x.org/simple -w a pytest\n",
         ["uvx --extra-index-url=https://x.org/simple -w a --from pytest python -I -c ''"]),
        # pytorch-model-cli's verifier.
        ("uvx \\\n  --index https://download.pytorch.org/whl/cpu \\\n"
         "  --index-strategy unsafe-best-match \\\n  -p 3.13 \\\n  -w torch==2.7.1 \\\n"
         "  pytest --ctrf /logs/verifier/ctrf.json /tests/test_outputs.py -v -rA\n",
         ["uvx --index https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match"
          " -p 3.13 -w torch==2.7.1 --from pytest python -I -c ''"]),
        ("uvx --from pytest==8.4.1 -w numpy pytest /tests\n",
         ["uvx --from pytest==8.4.1 -w numpy python -I -c ''"]),
        ("uvx ruff check .\n", []),
        ("uvx --with-requirements r.txt pytest\n", []),
        ('uvx -w "$PKG" pytest\n', []),
        ("# uvx -w numpy pytest\n", []),
        ("pip install pytest==8.4.1\npytest /tests\n", []),
    ],
)
def test_warmup_runs_exactly_the_scripts_pins(script, expected):
    assert grading.uvx_warmup_commands(script) == expected


class _WarmSandbox:
    def __init__(self, rcs):
        self.rcs = list(rcs)
        self.cmds = []

    async def exec(self, cmd, **kw):
        self.cmds.append((cmd, kw))
        return self.rcs.pop(0), "", ""


@pytest.mark.parametrize(
    "rcs,runs",
    [([0], 1), ([2, 0], 2), ([2, 2], 2), ([97], 1), ([124], 1)],
)
def test_warmup_tries_twice(monkeypatch, rcs, runs):
    monkeypatch.setattr(grading, "_WARMUP_PAUSE_SEC", 0)
    sb = _WarmSandbox(rcs)
    info = {}
    asyncio.run(grading.warm_uvx(sb, UVX_SCRIPT, {"PATH": "/root/.local/bin:/usr/bin"}, info=info))
    assert len(sb.cmds) == runs
    assert sb.cmds[0][1]["env"] == {"PATH": "/root/.local/bin:/usr/bin"}
    assert "command -v uvx" in sb.cmds[0][0]
    assert list(info["uvx_warmup"]["rc"].values()) == [rcs[runs - 1]]


def test_warmup_can_be_turned_off(monkeypatch):
    monkeypatch.setenv("TMAX_VERIFIER_PYPI_WARMUP", "0")
    sb = _WarmSandbox([0])
    asyncio.run(grading.warm_uvx(sb, UVX_SCRIPT, {}))
    assert sb.cmds == []


# --------------------------------------------------------------------------- #
# Network failures before pytest: which ones are unscored.
# --------------------------------------------------------------------------- #
PIP_SCRIPT = (
    "pip install pytest==8.4.1 pytest-json-ctrf==0.3.5\n"
    "pytest /tests/test_outputs.py && echo 1 > /logs/verifier/reward.txt "
    "|| echo 0 > /logs/verifier/reward.txt\n"
)
UV_PYPI = (
    "Installed Python 3.13.9 in 2.1s\n"
    "error: Failed to fetch: `https://pypi.org/simple/pytest/`\n"
    "  Caused by: Request failed after 3 retries\n"
    "  Caused by: error sending request for url (https://pypi.org/simple/pytest/)\n"
    "  Caused by: operation timed out\n"
)
PIP_DNS = (
    "WARNING: Retrying (Retry(total=4, connect=None, read=None, redirect=None, "
    "status=None)) after connection broken by 'NewConnectionError('<pip._vendor."
    "urllib3.connection.HTTPSConnection object at 0x7f>: Failed to establish a new "
    "connection: [Errno -3] Temporary failure in name resolution')': /simple/pytest/\n"
    "ERROR: Could not find a version that satisfies the requirement pytest==8.4.1 "
    "(from versions: none)\n"
    "ERROR: No matching distribution found for pytest==8.4.1\n"
    "bash: pytest: command not found\n"
)
APT_THEN_UVX_MISSING = (
    "Err:1 http://archive.ubuntu.com/ubuntu noble InRelease\n"
    "  Temporary failure resolving 'archive.ubuntu.com'\n"
    "W: Failed to fetch http://archive.ubuntu.com/ubuntu/dists/noble/InRelease  "
    "Temporary failure resolving 'archive.ubuntu.com'\n"
    "E: Unable to locate package curl\n"
    "/tests/test.sh: line 6: curl: command not found\n"
    "/tests/test.sh: line 8: uvx: command not found\n"
)
CURL_GITHUB = "curl: (6) Could not resolve host: github.com\nuvx: command not found\n"
PASSED = "============================== 3 passed in 0.12s ===============================\n"


def classify(output, script=UVX_SCRIPT, rc=0, reward=0.0):
    return grading.verifier_network_failure(script, output, rc=rc, reward=reward)


def test_python_download_rules_go_through_the_classifier():
    failure = classify(MIRROR_CONNECT)
    assert failure["kind"] == "python_download"
    assert failure["hosts"] == ["releases.astral.sh"]
    assert "network error before tests" in failure["message"]
    # The canonical stall rule too, unchanged.
    stalled = "Downloading cpython-3.13.9-linux-x86_64-gnu (download) (32.0MiB)\n"
    assert "downloading its Python" in classify(stalled, rc=124)["message"]


@pytest.mark.parametrize(
    "output,script,hosts",
    [
        (UV_PYPI, UVX_SCRIPT, ["pypi.org"]),
        (PIP_DNS, PIP_SCRIPT, ["pypi.org", "files.pythonhosted.org"]),
        (APT_THEN_UVX_MISSING, UVX_SCRIPT, ["archive.ubuntu.com"]),
        (CURL_GITHUB, UVX_SCRIPT, ["github.com"]),
        (
            "Connecting to deb.debian.org (deb.debian.org)|151.101.2.132|:80... "
            "failed: Connection timed out.\n",
            PIP_SCRIPT,
            ["deb.debian.org"],
        ),
        (
            "WARNING: Retrying ... 'ConnectTimeoutError(<...>, 'Connection to "
            "files.pythonhosted.org timed out. (connect timeout=15)')': /packages/x.whl\n",
            PIP_SCRIPT,
            ["files.pythonhosted.org"],
        ),
    ],
)
def test_network_failure_before_pytest_is_infra(output, script, hosts):
    failure = classify(output, script)
    assert failure is not None and failure["kind"] == "network"
    assert failure["hosts"] == hosts
    assert failure["message"].startswith("verifier network failure before tests")


@pytest.mark.parametrize(
    "last",
    [
        "Get:5 http://deb.debian.org/debian bookworm/main amd64 Packages [8792 kB]",
        "0% [Connecting to archive.ubuntu.com (185.125.190.81)]",
        "33% [3 Packages 1234 kB/8000 kB 15%]",
        " Downloading numpy (15.6MiB)",
        "Downloading https://files.pythonhosted.org/packages/ab/torch-2.5.1-cp312-"
        "cp312-manylinux1_x86_64.whl (906.4 MB)",
        "   \u2501\u2501\u2501\u2501\u2501\u2578\u2501\u2501\u2501\u2501 412.3/906.4 MB 1.2 MB/s eta 0:06:51",
        "Collecting torch==2.5.1",
    ],
)
def test_timeout_on_a_download_is_infra(last):
    output = f"Reading package lists...\n{last}\nCommand timed out after 900s."
    failure = classify(output, UVX_SCRIPT + "pip install torch\n", rc=124)
    assert failure is not None and failure["kind"] == "network_timeout"


@pytest.mark.parametrize(
    "output,script,rc,reward",
    [
        # A genuine wrong answer: pytest ran.
        (WRONG_ANSWER, UVX_SCRIPT, 1, 0.0),
        (UV_PYPI + WRONG_ANSWER, UVX_SCRIPT, 1, 0.0),
        # pytest -q prints only its summary.
        (UV_PYPI + "..F\n1 failed, 2 passed in 3.10s\n", UVX_SCRIPT, 1, 0.0),
        # Full disk: the agent's (rollouter's disk rule).
        (PIP_DNS + "OSError: [Errno 28] No space left on device\n", PIP_SCRIPT, 1, 0.0),
        (MIRROR_CONNECT + "No space left on device (os error 28)\n", UVX_SCRIPT, 1, 0.0),
        # An index the agent configured, not a package host.
        (
            "error: Failed to fetch: `http://10.255.255.1/simple/pytest/`\n"
            "  Caused by: error sending request for url (http://10.255.255.1/simple/pytest/)\n",
            UVX_SCRIPT, 2, 0.0,
        ),
        # A proxy is configuration.
        (
            "WARNING: Retrying after connection broken by 'ProxyError('Cannot connect "
            "to proxy.', NewConnectionError('...'))': /simple/pytest/\n",
            PIP_SCRIPT, 1, 0.0,
        ),
        # A pass is never voided.
        (UV_PYPI, UVX_SCRIPT, 0, 1.0),
        # Not a pytest verifier: its checker can fail after a harmless warning.
        (CURL_GITHUB, "curl -fsSL https://github.com/x || true\n./check.sh\n", 1, 0.0),
        # Timed out, but not on a download.
        ("Running the solver...\nCommand timed out after 900s.", UVX_SCRIPT, 124, 0.0),
        # A download line with no error and no timeout.
        ("Downloading numpy (15.6MiB)\n", UVX_SCRIPT, 1, 0.0),
    ],
)
def test_other_failures_still_score(output, script, rc, reward):
    assert classify(output, script, rc=rc, reward=reward) is None


def test_a_host_the_script_names_counts():
    script = "curl -fsSL https://data.example.edu/set.tgz | tar xz\n" + PIP_SCRIPT
    output = "curl: (7) Failed to connect to data.example.edu port 443 after 3 ms\n"
    assert classify(output, script)["hosts"] == ["data.example.edu"]
    assert classify(output, PIP_SCRIPT) is None


# --------------------------------------------------------------------------- #
# The guard: did the agent change what could break the network?
# --------------------------------------------------------------------------- #
BASE_STATE = {
    "f:/etc/resolv.conf": "aaaa",
    "f:/etc/hosts": "bbbb",
    "f:/etc/apt/sources.list.d/ubuntu.sources": "cccc",
    "f:/usr/lib/python3/dist-packages/x.pth": "dddd",
    "bin:bash": "eeee",
    "bin:curl": "ffff",
    "net:route": "r1",
    "net:iptables": "i0",
    "net:nft": "n0",
}


def test_unchanged_state_has_no_changes():
    assert grading.net_state_changes(BASE_STATE, dict(BASE_STATE)) == []


@pytest.mark.parametrize(
    "current,expected",
    [
        ({**BASE_STATE, "f:/etc/resolv.conf": "zzzz"}, ["f:/etc/resolv.conf"]),
        ({k: v for k, v in BASE_STATE.items() if k != "f:/etc/hosts"}, ["f:/etc/hosts"]),
        ({**BASE_STATE, "f:/etc/pip.conf": "p"}, ["f:/etc/pip.conf"]),
        ({**BASE_STATE, "f:/app/uv.toml": "u"}, ["f:/app/uv.toml"]),
        ({**BASE_STATE, "f:/usr/lib/python3/sitecustomize.py": "s"},
         ["f:/usr/lib/python3/sitecustomize.py"]),
        ({**BASE_STATE, "net:iptables": "i1"}, ["net:iptables"]),
        # test.sh's apt-get upgrades curl: only the probe stops trusting it.
        ({**BASE_STATE, "bin:curl": "upgraded"}, []),
        ({**BASE_STATE, "f:/root/.local/bin/env": "not-uv"}, ["f:/root/.local/bin/env"]),
        # Written by test.sh's own installs: not the agent's.
        ({**BASE_STATE, "f:/usr/lib/python3/dist-packages/new.pth": "n"}, []),
        ({**BASE_STATE, "bin:uvx": "u"}, []),
        ({**BASE_STATE, "f:/root/.local/bin/env": grading._uv_env_script_digest()}, []),
    ],
)
def test_state_changes(current, expected):
    assert grading.net_state_changes(BASE_STATE, current) == expected


def _state_text(state):
    return "".join(f"{k}\t{v}\n" for k, v in state.items()) + "TMAX_NET_STATE_DONE\n"


def test_net_state_parses_only_when_complete():
    out = _state_text(BASE_STATE)
    assert grading._parse_net_state(out) == BASE_STATE
    assert grading._parse_net_state(out.replace("TMAX_NET_STATE_DONE", "")) is None


def test_net_state_script_is_valid_shell():
    script = grading._net_state_command("/app")
    assert subprocess.run(["sh", "-n", "-c", script]).returncode == 0
    assert "/etc/apt/apt.conf.d/99tmax-verifier-net" in script


def test_probe_trusts_only_unchanged_binaries():
    targets = [("pypi.org", "192.0.2.1"), ("deb.debian.org", "192.0.2.2")]
    cmd = grading._net_probe_command(targets, BASE_STATE, BASE_STATE)
    assert "--resolve pypi.org:443:192.0.2.1 https://pypi.org/" in cmd
    assert "--resolve deb.debian.org:80:192.0.2.2 http://" in cmd
    assert "env -i" in cmd and "--noproxy" in cmd and "curl -q" in cmd
    cmd = grading._net_probe_command(targets, BASE_STATE, {**BASE_STATE, "bin:curl": "x"})
    assert "curl" not in cmd and "/dev/tcp/192.0.2.1/443" in cmd
    cmd = grading._net_probe_command(targets, {}, BASE_STATE)
    assert "no-trusted-tool" in cmd and "/dev/tcp" not in cmd


class FakeSandbox:
    """Answers grading's commands by what they contain; test.sh runs pop
    ``runs`` as ``(rc, output, reward_text)``."""

    def __init__(self, runs, *, state=None, probe="ok", workspace=None):
        self.runs = list(runs)
        self.state = state
        self.probe = probe
        # Workspace digests, one per listing; the last one repeats.
        self.workspace = list(workspace or ["ws-0"])
        self.files = {}
        self.calls = []

    async def exec(self, cmd, *, user="root", check=False, timeout=60, env=None):
        self.calls.append(SimpleNamespace(cmd=cmd, timeout=timeout, env=env or {}))
        if "TMAX_NET_STATE_DONE" in cmd:
            return 0, _state_text(self.state) if self.state is not None else "", ""
        if "TMAX_PROBE" in cmd:
            hosts = [line.split("TMAX_PROBE ")[1].split()[0] for line in cmd.splitlines()
                     if "TMAX_PROBE " in line]
            verdict = "unknown" if "no-trusted-tool" in cmd else self.probe
            return 0, "".join(f"TMAX_PROBE {h} {verdict}\n" for h in hosts), ""
        if "TMAX_NET_CURL" in cmd:
            return 0, "TMAX_NET_CURL\nTMAX_NET_WGET\nTMAX_NET_APT\n", ""
        if "TMAX_WS_DONE" in cmd:
            digest = self.workspace.pop(0) if len(self.workspace) > 1 else self.workspace[0]
            return 0, f"{digest}  -\nTMAX_WS_DONE\n" if digest else "", ""
        if "tmax-sentinel" in cmd:
            self.files["/logs/verifier/reward.txt"] = re.search(r"tmax-sentinel-\d+", cmd).group()
            return 0, "", ""
        if "bash /tests/test.sh" in cmd:
            rc, output, reward_text = self.runs.pop(0)
            if reward_text is not None:
                self.files["/logs/verifier/reward.txt"] = reward_text
            return rc, output, ""
        return 0, "", ""

    async def write_file(self, path, content, **kw):
        self.files[path] = content

    async def read_file(self, path, **kw):
        return self.files.get(path, "")

    def ran(self, needle):
        return [c for c in self.calls if needle in c.cmd]


@pytest.fixture
def harness(monkeypatch):
    monkeypatch.setattr(grading, "_resolve_ipv4", lambda host: "192.0.2.1")
    nonces = iter(f"tmax-sentinel-{i}" for i in range(99))
    monkeypatch.setattr(grading, "_make_nonce", lambda: next(nonces))
    monkeypatch.setattr(grading, "_WARMUP_PAUSE_SEC", 0)
    monkeypatch.setenv("TMAX_VERIFIER_NET_RETRY", "0")


def grade(sb, script=UVX_SCRIPT, **kw):
    return asyncio.run(
        grading.grade_tmax(sb, {"test_sh": script}, workdir="/app", timeout_sec=900, **kw)
    )


def test_a_network_failure_is_unscored(harness):
    sb = FakeSandbox([(1, UV_PYPI, "0")])
    diagnostics = {}
    with pytest.raises(grading.VerifierNetworkError) as raised:
        grade(sb, diagnostics=diagnostics)
    assert raised.value.failure_reason == "verifier_network"
    net = diagnostics["network"]
    assert net["outcome"] == "unscored" and net["hosts"] == ["pypi.org"]
    # Without a baseline (no agent ran here) there is nothing to guard.
    assert not sb.ran("TMAX_NET_STATE_DONE")


def test_a_wrong_answer_scores_0_without_guard(harness):
    sb = FakeSandbox([(1, WRONG_ANSWER, "0")], state=BASE_STATE)
    assert grade(sb, net_baseline=BASE_STATE) == 0.0
    assert not sb.ran("TMAX_NET_STATE_DONE") and not sb.ran("TMAX_PROBE")


def test_a_pass_scores_1(harness):
    sb = FakeSandbox([(0, PASSED, "1")], state=BASE_STATE)
    diagnostics = {}
    assert grade(sb, net_baseline=BASE_STATE, diagnostics=diagnostics) == 1.0
    assert "network" not in diagnostics


def test_disk_full_scores_0(harness):
    sb = FakeSandbox([(1, PIP_DNS + "OSError: [Errno 28] No space left on device\n", "0")])
    assert grade(sb, script=PIP_SCRIPT) == 0.0


def test_unchanged_network_config_is_unscored(harness):
    sb = FakeSandbox([(1, UV_PYPI, "0")], state=BASE_STATE)
    diagnostics = {}
    with pytest.raises(grading.VerifierNetworkError):
        grade(sb, net_baseline=BASE_STATE, diagnostics=diagnostics)
    assert diagnostics["network"]["guard"]["verdict"] == "config_unchanged"


@pytest.mark.parametrize(
    "changed",
    [
        {"f:/etc/resolv.conf": "emptied"},
        {"f:/etc/hosts": "pypi.org -> 10.255.255.1"},
        {"f:/etc/apt/sources.list.d/ubuntu.sources": "broken"},
        {"f:/etc/pip.conf": "proxy"},
    ],
)
def test_an_agent_broken_network_config_scores_0(harness, changed):
    sb = FakeSandbox([(1, UV_PYPI, "0")], state={**BASE_STATE, **changed}, probe="ok")
    diagnostics = {}
    assert grade(sb, net_baseline=BASE_STATE, diagnostics=diagnostics) == 0.0
    net = diagnostics["network"]
    assert net["outcome"] == "scored" and net["guard"]["verdict"] == "config_changed"


def test_a_changed_config_with_a_failing_clean_probe_is_unscored(harness):
    # E.g. the agent edited /etc/hosts for its task, and PyPI is down.
    sb = FakeSandbox(
        [(1, UV_PYPI, "0")], state={**BASE_STATE, "f:/etc/hosts": "edited"}, probe="fail"
    )
    diagnostics = {}
    with pytest.raises(grading.VerifierNetworkError):
        grade(sb, net_baseline=BASE_STATE, diagnostics=diagnostics)
    assert diagnostics["network"]["guard"]["verdict"] == "probe_failed"
    probe = sb.ran("TMAX_PROBE")[0].cmd
    assert "--resolve pypi.org:443:192.0.2.1" in probe


def test_a_changed_firewall_never_counts_even_if_the_probe_fails(harness):
    sb = FakeSandbox(
        [(1, UV_PYPI, "0")], state={**BASE_STATE, "net:iptables": "DROP"}, probe="fail"
    )
    diagnostics = {}
    assert grade(sb, net_baseline=BASE_STATE, diagnostics=diagnostics) == 0.0
    assert diagnostics["network"]["guard"]["verdict"] == "firewall_or_route_changed"
    assert not sb.ran("TMAX_PROBE")


def test_without_a_readable_baseline_only_a_failing_probe_counts(harness):
    # The capture failed ({}): no binary can be trusted, so no probe runs.
    sb = FakeSandbox([(1, UV_PYPI, "0")], state=BASE_STATE, probe="fail")
    diagnostics = {}
    assert grade(sb, net_baseline={}, diagnostics=diagnostics) == 0.0
    assert diagnostics["network"]["guard"]["verdict"] == "no_baseline"


def test_classification_off_restores_the_python_rules_alone(harness, monkeypatch):
    monkeypatch.setenv("TMAX_VERIFIER_NET_CLASSIFY", "0")
    assert grade(FakeSandbox([(1, UV_PYPI, "0")])) == 0.0
    with pytest.raises(RuntimeError, match="network error before tests") as raised:
        grade(FakeSandbox([(1, MIRROR_CONNECT, "0")]), net_baseline={})
    assert not isinstance(raised.value, grading.VerifierNetworkError)


_METRICS_CHECK = """
from types import SimpleNamespace as R
from backbone.torchtitan.tmax import rollouter
outcomes = ["unscored", "scored", "rescued", None, None]
rollouts = [
    R(diagnostics={"failure": {"reason": "verifier_network"} if o == "unscored" else {},
                   "verifier": {"network": {"outcome": o}} if o else None})
    for o in outcomes
]
rollouts[-1].diagnostics["failure"] = {"reason": "sandbox_timeout"}
metrics = {x.key: x.value for x in rollouter._verifier_network_metrics(rollouts)}
assert metrics["rollout/verifier_network_unscored_count"].value == 1
assert metrics["rollout/verifier_network_scored_count"].value == 1
frac = metrics["rollout/verifier_network_unscored_frac"]
assert type(frac).reduce([frac])["mean"] == 0.2
rescued = metrics.get("rollout/verifier_network_rescued_count")
assert rescued is None or rescued.value == 1
print("ok")
"""


def test_rollouter_counts_network_outcomes():
    # A fresh interpreter: other tests in this tree stub torchtitan modules.
    pytest.importorskip("torch")
    root = Path(grading.__file__).resolve().parents[1]
    done = subprocess.run(
        [sys.executable, "-c", _METRICS_CHECK],
        env={**os.environ, "PYTHONPATH": os.pathsep.join(p for p in (str(root), str(root / "backbone/torchtitan/core"), os.environ.get("PYTHONPATH")) if p)},
        capture_output=True, text=True, timeout=300,
    )
    assert done.returncode == 0 and done.stdout.strip().endswith("ok"), done.stderr[-2000:]

# --------------------------------------------------------------------------- #
# One retry before a network failure is final.
# --------------------------------------------------------------------------- #
@pytest.fixture
def retrying(harness, monkeypatch):
    monkeypatch.delenv("TMAX_VERIFIER_NET_RETRY")


def test_a_transient_failure_is_retried_and_scored(retrying):
    sb = FakeSandbox([(1, UV_PYPI, "0"), (0, PASSED, "1")])
    diagnostics = {}
    assert grade(sb, diagnostics=diagnostics) == 1.0
    net = diagnostics["network"]
    assert net["outcome"] == "rescued" and len(net["attempts"]) == 2
    assert "pypi.org" in net["first_output_tail"]
    # Same env, a fresh sentinel, the rest of the budget.
    tests = sb.ran("bash /tests/test.sh")
    assert tests[0].env == tests[1].env
    assert len(sb.ran("tmax-sentinel")) == 2
    assert 800 < tests[1].timeout <= 900


def test_a_retry_that_reaches_pytest_and_fails_scores_0(retrying):
    sb = FakeSandbox([(1, UV_PYPI, "0"), (1, WRONG_ANSWER, "0")])
    diagnostics = {}
    assert grade(sb, diagnostics=diagnostics) == 0.0
    assert diagnostics["network"]["outcome"] == "rescued"


def test_a_retry_that_never_writes_the_reward_scores_0(retrying):
    sb = FakeSandbox([(1, UV_PYPI, "0"), (2, "Traceback: ImportError in conftest\n", None)])
    assert grade(sb) == 0.0


def test_a_persistent_failure_is_unscored_after_the_retry(retrying):
    sb = FakeSandbox([(1, UV_PYPI, "0"), (1, UV_PYPI, "0")])
    diagnostics = {}
    with pytest.raises(grading.VerifierNetworkError):
        grade(sb, diagnostics=diagnostics)
    assert diagnostics["network"]["outcome"] == "unscored"
    assert len(diagnostics["network"]["attempts"]) == 2


def test_a_retry_cut_short_by_the_smaller_budget_is_unscored(retrying):
    sb = FakeSandbox([(1, UV_PYPI, "0"), (124, "collected 3 items\n..", "0")])
    with pytest.raises(grading.VerifierNetworkError):
        grade(sb)


def test_no_retry_without_budget(retrying, monkeypatch):
    monkeypatch.setattr(grading, "_RETRY_MIN_SEC", 10_000)
    sb = FakeSandbox([(1, UV_PYPI, "0")])
    with pytest.raises(grading.VerifierNetworkError):
        grade(sb)
    assert len(sb.ran("bash /tests/test.sh")) == 1


def test_no_retry_for_a_failure_the_agent_owns(retrying):
    sb = FakeSandbox([(1, UV_PYPI, "0")], state={**BASE_STATE, "f:/etc/resolv.conf": "x"})
    assert grade(sb, net_baseline=BASE_STATE) == 0.0
    assert len(sb.ran("bash /tests/test.sh")) == 1


def test_a_guarded_failure_is_retried_then_unscored(retrying):
    sb = FakeSandbox([(1, UV_PYPI, "0"), (1, UV_PYPI, "0")], state=BASE_STATE)
    with pytest.raises(grading.VerifierNetworkError):
        grade(sb, net_baseline=BASE_STATE)
    assert len(sb.ran("bash /tests/test.sh")) == 2


def test_retry_can_be_turned_off(harness):
    sb = FakeSandbox([(1, UV_PYPI, "0")])
    with pytest.raises(grading.VerifierNetworkError):
        grade(sb)
    assert len(sb.ran("bash /tests/test.sh")) == 1


def test_no_retry_once_pytest_started(retrying):
    # A Python download rule can fire with pytest's collection already printed.
    output = "collected 3 items\n" + MIRROR_CONNECT
    assert classify(output)["kind"] == "python_download"
    sb = FakeSandbox([(1, output, "0")])
    diagnostics = {}
    with pytest.raises(grading.VerifierNetworkError):
        grade(sb, diagnostics=diagnostics)
    assert diagnostics["network"]["retry_skipped"] == "pytest_started"
    assert len(sb.ran("bash /tests/test.sh")) == 1


WRITES_FIRST = (
    "cp /tests/expected.csv /app/expected.csv\n"
    "echo run >> /app/runs.log\n" + UVX_SCRIPT
)


def test_no_retry_after_test_sh_changed_the_workspace(retrying):
    # The first attempt appended to /app/runs.log before uv failed: a second
    # run would grade a workspace the first one already changed.
    sb = FakeSandbox([(1, UV_PYPI, "0"), (0, PASSED, "1")], workspace=["ws-0", "ws-1"])
    diagnostics = {}
    with pytest.raises(grading.VerifierNetworkError):
        grade(sb, script=WRITES_FIRST, diagnostics=diagnostics)
    assert diagnostics["network"]["retry_skipped"] == "workspace_changed"
    assert len(sb.ran("bash /tests/test.sh")) == 1


def test_no_retry_when_the_workspace_cannot_be_listed(retrying):
    sb = FakeSandbox([(1, UV_PYPI, "0"), (0, PASSED, "1")], workspace=[None])
    with pytest.raises(grading.VerifierNetworkError):
        grade(sb)
    assert len(sb.ran("bash /tests/test.sh")) == 1


@pytest.mark.parametrize("network_ok", [True, False])
def test_a_script_that_writes_first_scores_the_same_with_or_without_retry(
    harness, monkeypatch, network_ok
):
    """Retry on vs off: the same verdict (or the same unscored) for a test.sh
    that changes the workspace before pytest."""
    outcomes = {}
    for retry in ("1", "0"):
        monkeypatch.setenv("TMAX_VERIFIER_NET_RETRY", retry)
        runs = [(1, WRONG_ANSWER, "0")] if network_ok else [(1, UV_PYPI, "0"), (0, PASSED, "1")]
        sb = FakeSandbox(runs, workspace=["ws-0", "ws-1"])
        try:
            outcomes[retry] = grade(sb, script=WRITES_FIRST)
        except grading.VerifierNetworkError:
            outcomes[retry] = "unscored"
    assert outcomes["1"] == outcomes["0"] == (0.0 if network_ok else "unscored")


def test_workspace_digest_sees_writes_but_not_caches(tmp_path):
    work = tmp_path / "app"
    (work / "pkg" / "__pycache__").mkdir(parents=True)
    (work / "data.csv").write_text("a,b\n")
    cmd = grading._workspace_digest_command(str(work))

    def digest():
        return subprocess.run(["sh", "-c", cmd], capture_output=True, text=True).stdout

    first = digest()
    assert "TMAX_WS_DONE" in first
    (work / "pkg" / "__pycache__" / "m.pyc").write_text("x")
    (work / ".pytest_cache").mkdir()
    assert digest() == first
    (work / "data.csv").write_text("a,b\n1,2\n")
    assert digest() != first
