# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""grade_separate for TB4: Harbor's artifact entries, collect hooks and reward rule."""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import re
import shlex

import pytest

from tmax import grading


class _Verifier:
    """A verifier sandbox whose test.sh writes the files a case asks for."""

    def __init__(self, writes: dict[str, str]):
        self.writes = writes
        self.files: dict[str, str] = {}
        self.cmds: list[tuple[str, dict]] = []

    async def exec(self, cmd, *, user="root", check=False, timeout=60, env=None):
        self.cmds.append((cmd, {"env": env, "timeout": timeout}))
        nonce = re.search(r"tmax-sentinel-[0-9a-f]+", cmd)
        if nonce:
            if "rm -f /logs/verifier/reward.json" in cmd:
                self.files.pop("/logs/verifier/reward.json", None)
            self.files["/logs/verifier/reward.txt"] = nonce.group(0)
        if "bash /tests/test.sh" in cmd:
            self.files.update(self.writes)
            return 0, "tests ran", ""
        if cmd.startswith("test -e "):
            return (0 if cmd.split()[-1] in self.files else 1), "", ""
        return 0, "", ""

    async def read_file(self, path, *, user="root"):
        return self.files.get(path, "")

    async def write_file(self, path, content, *, user="root"):
        self.files[path] = content


def _grade(writes, *, harbor_reward=True, env=None, stale_json=False):
    sb = _Verifier(writes)
    if stale_json:
        sb.files["/logs/verifier/reward.json"] = '{"reward": 1.0}'
    diagnostics: dict = {}
    reward = asyncio.run(
        grading.grade_tmax(
            sb,
            {"test_sh": ""},
            workdir="/app",
            timeout_sec=60,
            diagnostics=diagnostics,
            upload_tests=False,
            harbor_reward=harbor_reward,
            env=env,
        )
    )
    return reward, diagnostics, sb


J, T = "/logs/verifier/reward.json", "/logs/verifier/reward.txt"


@pytest.mark.parametrize(
    "writes, reward, source",
    [
        ({J: '{"reward": 0.25, "partial": 0.5}'}, 0.25, "reward.json"),
        ({J: '{"score": 1.0}'}, 1.0, "reward.json"),  # one value, any key
        ({J: '{"reward": 1.0}', T: "0"}, 1.0, "reward.json"),  # Harbor: json wins
        ({T: "0.5\n"}, 0.5, "reward.txt"),
        ({J: "not json"}, 0.0, "reward.json"),
        ({J: '{"a": 1, "b": 0}'}, 0.0, "reward.json"),
        ({}, 0.0, "reward.txt"),  # neither: the sentinel is left, 0
    ],
)
def test_harbor_reward_rule(writes, reward, source):
    got, diagnostics, _sb = _grade(writes)
    assert got == reward
    assert diagnostics["reward_file"] == source
    assert diagnostics["exit_code"] == 0 and diagnostics["output_tail"] == "tests ran"


@pytest.mark.parametrize(
    "text, reward",
    [
        # rewardkit with a [[reward]] named "reward" beside its dimension
        ('{"checks": 0.0, "reward": 1.0}', 1.0),
        ('{"checks": 1.0, "reward": 0.0}', 0.0),
        # rewardkit with no named reward: its one dimension is "reward"
        ('{"reward": 1.0}', 1.0),
        # several dimensions and no "reward": no single reward, as Harbor has none
        ('{"checks": 1.0, "style": 1.0}', 0.0),
        # an empty layout writes {}
        ("{}", 0.0),
    ],
)
def test_rewardkit_reward_json_scores_its_reward_key(text, reward):
    """Verifiers on Harbor's rewardkit (most of TB4.1's) write ``reward.json``
    with the named ``reward`` beside each scoring dimension."""
    assert grading._parse_reward_json(text) == reward


def test_a_stale_reward_json_is_removed_before_the_verifier_runs():
    got, _d, _sb = _grade({}, stale_json=True)
    assert got == 0.0


def test_the_separate_verifier_can_write_its_outputs_as_its_own_user():
    """Harbor opens /logs/verifier (777) before the verifier runs; a verifier
    that drops privileges (live-database-cutover's postgres) writes there. The
    sentinel is opened too, so such a verifier can also replace it."""
    _reward, _diag, sb = _grade({T: "1"})
    pre = next(cmd for cmd, _ in sb.cmds if "tmax-sentinel-" in cmd)
    assert pre.endswith("; chmod 777 /logs/verifier; chmod 666 /logs/verifier/reward.txt")
    _reward, _diag, plain = _grade({T: "1"}, harbor_reward=False)
    assert not any("chmod 777 /logs/verifier" in cmd for cmd, _ in plain.cmds)


def test_without_harbor_reward_json_is_ignored_and_only_the_uv_mirror_is_passed():
    got, diagnostics, sb = _grade({J: '{"reward": 1.0}'}, harbor_reward=False)
    assert got == 0.0 and "reward_file" not in diagnostics
    test_sh = next(kw for cmd, kw in sb.cmds if "bash /tests/test.sh" in cmd)
    assert test_sh["env"] == grading.verifier_env(None)


def test_verifier_env_reaches_test_sh():
    _got, _d, sb = _grade({T: "1"}, env={"PORT": "8000"})
    test_sh = next(kw for cmd, kw in sb.cmds if "bash /tests/test.sh" in cmd)
    assert test_sh["env"] == grading.verifier_env({"PORT": "8000"})
    assert test_sh["env"]["PORT"] == "8000"


# --------------------------------------------------------------------------- #
# grade_separate orchestration
# --------------------------------------------------------------------------- #
class _ComposeAgent:
    def __init__(self, log, *, fail_hook=False):
        self.log = log
        self.fail_hook = fail_hook

    async def exec(self, cmd, *, user="root", check=False, timeout=60, env=None):
        self.log.append(("exec", cmd[:40], user, timeout))
        return 0, "", ""

    async def service_exec(self, cmd, *, service, user=None, timeout=60, env=None):
        self.log.append(("service_exec", service, cmd, timeout))
        if self.fail_hook:
            raise RuntimeError("hook boom")
        return 0, "", ""

    async def stop_service(self, service):
        self.log.append(("stop", service))

    async def copy_out(self, service, path):
        self.log.append(("copy_out", service, path))
        if path == "/gone":
            raise RuntimeError("no running container for service")
        return f"{service}:{path}".encode()


def _install(monkeypatch, log):
    async def collect(sb, paths):
        log.append(("collect", list(paths)))
        return b"main-tar"

    async def excluding(sb, source, exclude):
        log.append(("excluding", source, list(exclude)))
        return b"dir-tar"

    async def restore(sb, data, into=None):
        log.append(("restore", data, into))

    async def grade(sb, tmax, **kw):
        log.append(("grade", kw["harbor_reward"], kw["env"], kw["upload_tests"]))
        return 1.0

    monkeypatch.setattr(grading, "collect_artifacts", collect)
    monkeypatch.setattr(grading, "_collect_excluding", excluding)
    monkeypatch.setattr(grading, "restore_artifacts", restore)
    monkeypatch.setattr(grading, "grade_tmax", grade)
    booted: list = []

    @contextlib.asynccontextmanager
    async def boot(image, **kwargs):
        booted.append((image, kwargs))
        yield object()

    return boot, booted


_SV = {
    "image": "verifier/image",
    "artifacts": [
        "/app/out.json",
        {"source": "/audit/decisions.json", "service": "portal"},
        {"source": "/workspace/gen", "exclude": ["node_modules", "*.pyc"]},
    ],
    "convention_dir": "/logs/artifacts",
    "collect": [
        {"service": "portal", "command": "dump-db", "timeout_sec": 10.0},
        {"service": "main", "command": "git diff", "timeout_sec": 60.0},
    ],
    "env": {"PORT": "8000"},
    "daytona_cpu": 2,
    "daytona_gpu": 1,
    "daytona_gpu_type": ["H100"],
    "daytona_target": "earth",
    "network_block_all": True,
}


def test_collection_follows_harbors_phases(monkeypatch):
    log: list = []
    boot, booted = _install(monkeypatch, log)
    diagnostics: dict = {}
    reward = asyncio.run(
        grading.grade_separate(
            _ComposeAgent(log),
            {"separate_verifier": _SV},
            workdir="/app",
            boot=boot,
            timeout_sec=7200,
            diagnostics=diagnostics,
        )
    )
    assert reward == 1.0
    assert log == [
        ("exec", "git diff", "root", 60),  # main hooks first
        ("collect", ["/app/out.json", "/logs/artifacts"]),  # then main artifacts
        ("excluding", "/workspace/gen", ["node_modules", "*.pyc"]),
        ("stop", "main"),  # main stops before any sidecar is touched
        ("service_exec", "portal", "dump-db", 10),
        ("copy_out", "portal", "/audit/decisions.json"),
        ("restore", b"main-tar", None),
        ("restore", b"dir-tar", "/workspace/gen"),
        ("restore", b"portal:/audit/decisions.json", None),
        ("grade", True, {"PORT": "8000"}, False),
    ]
    image, kwargs = booted[0]
    assert image == "verifier/image" and kwargs["cpu"] == 2
    assert kwargs["sandbox_options"] == {
        "gpu": 1,
        "gpu_type": ["H100"],
        "target": "earth",
        "network_block_all": True,
    }
    record = diagnostics["separate_verifier"]
    assert record["timeout_sec"] == 7200
    assert record["sidecar_artifacts"] == {"portal:/audit/decisions.json": 28}
    assert [h["service"] for h in record["hooks"]] == ["main", "portal"]


def test_a_failing_hook_is_recorded_not_fatal(monkeypatch):
    log: list = []
    boot, _booted = _install(monkeypatch, log)
    diagnostics: dict = {}
    sv = {
        **_SV,
        "artifacts": [
            {"source": "/gone", "service": "portal"},
            {"source": "/audit/x", "service": "portal"},
        ],
    }
    asyncio.run(
        grading.grade_separate(
            _ComposeAgent(log, fail_hook=True),
            {"separate_verifier": sv},
            workdir="/app",
            boot=boot,
            diagnostics=diagnostics,
        )
    )
    record = diagnostics["separate_verifier"]
    assert "hook boom" in record["hooks"][1]["error"]
    # A sidecar artifact that cannot be copied is recorded; the next one still is.
    assert "no running container" in record["sidecar_artifacts"]["portal:/gone"]
    assert record["sidecar_artifacts"]["portal:/audit/x"] == len(b"portal:/audit/x")
    assert ("restore", b"portal:/audit/x", None) in log


def test_a_plain_row_boots_and_collects_exactly_as_before(monkeypatch):
    log: list = []
    boot, booted = _install(monkeypatch, log)
    asyncio.run(
        grading.grade_separate(
            _ComposeAgent(log),
            {"separate_verifier": {"image": "v", "artifacts": ["/app/out.step"]}},
            workdir="/app",
            boot=boot,
        )
    )
    assert log[0] == ("collect", ["/app/out.step"])
    assert "sandbox_options" not in booted[0][1]
    assert not any(entry[0] in ("stop", "service_exec", "copy_out") for entry in log)


def test_sidecar_artifacts_need_a_compose_sandbox(monkeypatch):
    log: list = []
    boot, _booted = _install(monkeypatch, log)

    class _Plain:
        async def exec(self, *a, **k):
            return 0, "", ""

    sv = {"image": "v", "artifacts": [{"source": "/a", "service": "db"}]}
    with pytest.raises(ValueError, match="compose services"):
        asyncio.run(
            grading.grade_separate(
                _Plain(), {"separate_verifier": sv}, workdir="/app", boot=boot
            )
        )


def test_restore_into_empties_the_directory_first():
    class _Sb:
        def __init__(self):
            self.cmds = []

        async def write_file(self, path, content, *, user="root"):
            pass

        async def exec(self, cmd, **kw):
            self.cmds.append(cmd)
            return 0, "", ""

    sb = _Sb()
    asyncio.run(grading.restore_artifacts(sb, b"x", into="/workspace/gen"))
    assert sb.cmds[0].startswith(
        grading._empty_dir_command("/workspace/gen") + " && tar -C /workspace/gen -xzf "
    )
    sb = _Sb()
    asyncio.run(grading.restore_artifacts(sb, b"x"))
    assert sb.cmds[0].startswith("tar -C / -xzf ")


def _tgz(entries: dict[str, bytes | None]) -> bytes:
    import io
    import tarfile

    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for name, data in entries.items():
            info = tarfile.TarInfo(name)
            if data is None:
                info.type = tarfile.DIRTYPE
                tar.addfile(info)
            else:
                info.size = len(data)
                tar.addfile(info, io.BytesIO(data))
    return buf.getvalue()


def test_directory_artifacts_are_emptied_before_restore_as_harbor_does():
    data = _tgz({"app/output": None, "app/output/model.pt": b"x", "app/out.json": b"{}"})
    assert grading._dir_artifacts(data, ["/app/output", "/app/out.json", "/missing"]) == [
        "/app/output"
    ]
    assert grading._dir_artifacts(b"not a tar", ["/app/output"]) == []

    class _Sb:
        def __init__(self):
            self.cmds = []

        async def write_file(self, path, content, *, user="root"):
            pass

        async def exec(self, cmd, **kw):
            self.cmds.append(cmd)
            return 0, "", ""

    sb = _Sb()
    asyncio.run(grading.restore_artifacts(sb, data, empty=["/app/output"]))
    assert sb.cmds[0].startswith(
        grading._empty_dir_command("/app/output") + " && tar -C / -xzf "
    )


def test_emptying_keeps_the_directory_a_shell_is_standing_in(tmp_path):
    """Harbor's empty_dirs empties in place. Our exec runs in a long-lived
    session shell; if that shell stands in the directory (a verifier image's
    WORKDIR that is also a directory artifact, as medical-claims-processing's
    /shared is), replacing the directory leaves every later command in a
    deleted one. Emptying in place does not."""
    import os
    import subprocess

    d = tmp_path / "shared"
    (d / "sub").mkdir(parents=True)
    (d / "old.txt").write_text("x")
    (d / ".hidden").write_text("x")
    inode = d.stat().st_ino
    getcwd = 'python3 -c "import os; print(os.getcwd())"'

    def in_shell_standing_in_d(command):
        return subprocess.run(
            ["sh", "-c", f"{command} && {getcwd}"],
            cwd=d,
            capture_output=True,
            text=True,
        )

    ok = in_shell_standing_in_d(grading._empty_dir_command(str(d)))
    assert ok.returncode == 0, ok.stderr
    assert ok.stdout.strip() == str(d)
    assert list(d.iterdir()) == [] and d.stat().st_ino == inode
    assert oct(d.stat().st_mode & 0o777) == "0o777"

    # The replace-the-root form this replaces: the shell's cwd is gone.
    bad = in_shell_standing_in_d(f"rm -rf {d} && mkdir -p {d}")
    assert bad.returncode != 0 and "FileNotFoundError" in bad.stderr

    # A symlink or a file where the directory should be is replaced, as Harbor does.
    link = tmp_path / "link"
    link.symlink_to(tmp_path / "elsewhere")
    assert subprocess.run(["sh", "-c", grading._empty_dir_command(str(link))]).returncode == 0
    assert link.is_dir() and not link.is_symlink()
    assert not os.path.exists(tmp_path / "elsewhere")


def test_a_file_artifacts_parent_is_opened_before_restore_as_harbor_does():
    """Harbor uploads a file artifact after ensure_dirs([parent], chmod=True):
    the parent is 777, so a verifier that runs the agent's file as an
    unprivileged user can write beside it. Never "/"; directories are emptied."""
    data = _tgz({"app/solution.py": b"x", "app/output": None, "app/output/m.pt": b"y",
                 "top.txt": b"z"})
    sources = ["/app/solution.py", "/app/output", "/top.txt", "/missing.txt"]
    assert grading._file_artifact_parents(data, sources) == ["/", "/app"]
    assert grading._file_artifact_parents(b"not a tar", sources) == []

    class _Sb:
        def __init__(self):
            self.cmds = []

        async def write_file(self, path, content, *, user="root"):
            pass

        async def exec(self, cmd, **kw):
            self.cmds.append(cmd)
            return 0, "", ""

    sb = _Sb()
    asyncio.run(grading.restore_artifacts(
        sb, data, empty=["/app/output"], open_parents=["/", "/app", "/app"]))
    cmd = sb.cmds[0]
    assert cmd.startswith(grading._empty_dir_command("/app/output") + " && ")
    assert "mkdir -p /app && chmod 777 /app && tar -C / -xzf " in cmd
    assert cmd.count("chmod 777 /app &&") == 1 and "chmod 777 / " not in cmd


def test_grade_separate_opens_file_artifact_parents(monkeypatch):
    log: list = []
    boot, _booted = _install(monkeypatch, log)
    data = _tgz({"app/solution.py": b"x"})

    async def collect(sb, paths):
        return data

    async def restore(sb, data, **kw):
        log.append(("restore", kw))

    monkeypatch.setattr(grading, "collect_artifacts", collect)
    monkeypatch.setattr(grading, "restore_artifacts", restore)
    sv = {"image": "v", "artifacts": ["/app/solution.py"]}
    asyncio.run(grading.grade_separate(
        _ComposeAgent(log), {"separate_verifier": sv}, workdir="/app", boot=boot))
    assert ("restore", {"open_parents": ["/app"]}) in log


def test_grade_separate_empties_the_directory_artifacts_it_restores(monkeypatch):
    log: list = []
    boot, _booted = _install(monkeypatch, log)
    data = _tgz({"app/output": None, "app/output/model.pt": b"x"})

    async def collect(sb, paths):
        return data

    monkeypatch.setattr(grading, "collect_artifacts", collect)

    async def restore(sb, data, **kw):
        log.append(("restore", kw))

    monkeypatch.setattr(grading, "restore_artifacts", restore)
    sv = {"image": "v", "artifacts": ["/app/output", "/app/out.json"]}
    asyncio.run(
        grading.grade_separate(
            _ComposeAgent(log), {"separate_verifier": sv}, workdir="/app", boot=boot
        )
    )
    assert ("restore", {"empty": ["/app/output"]}) in log


def test_collection_budget_covers_hooks_stop_and_every_transfer():
    # hooks 10 + 60, stop main 60, 3 transfers x 600 (plain, excluded, sidecar),
    # and the sidecar's docker cp 630.
    assert grading.separate_collect_budget_sec(_SV) == 70 + 60 + 3 * 600 + 630
    assert grading.separate_collect_budget_sec({"artifacts": ["/app/x"]}) == 600


def test_verifier_env_adds_the_uv_python_mirror_unless_the_task_sets_one():
    mirror = grading.verifier_env(None)["UV_PYTHON_INSTALL_MIRROR"]
    assert mirror.endswith("/python-build-standalone/releases/download")
    own = {"UV_PYTHON_INSTALL_MIRROR": "https://example.test/pbs", "X": "1"}
    assert grading.verifier_env(own) == own


# --------------------------------------------------------------------------- #
# uv prestage: a pinned astral installer must not depend on GitHub
# --------------------------------------------------------------------------- #
_INSTALLER_SH = (
    "apt-get update\napt-get install -y curl\n"
    "curl -LsSf https://astral.sh/uv/0.9.7/install.sh | sh\n"
    "source $HOME/.local/bin/env\nuvx -p 3.13 -w pytest pytest /tests/test_outputs.py\n"
)
_STAGED_PATH = "/root/.local/bin:/usr/local/bin:/usr/bin:/bin"


_TARGET = "x86_64-unknown-linux-gnu"
_REAL_RELEASE_TARBALL = grading._uv_release_tarball
_TGZ = f"/tmp/.tmax-uv-{_TARGET}.tar.gz"


class _UvVerifier(_Verifier):
    """``prestage_rc`` is the in-sandbox fetch's exit; ``target`` whether it got
    as far as printing the sandbox's uv target (so the harness may upload)."""

    def __init__(
        self,
        writes,
        *,
        prestage_rc=0,
        prestage_raises=False,
        target=False,
        upload_raises=False,
        no_tar=False,
    ):
        super().__init__(writes)
        self.prestage_rc = prestage_rc
        self.prestage_raises = prestage_raises
        self.target = target
        self.upload_raises = upload_raises
        self.no_tar = no_tar
        self.uploads: list[tuple[str, bytes]] = []

    async def exec(self, cmd, *, user="root", check=False, timeout=60, env=None):
        if "TMAX_UV_PRESTAGE_PATH=" not in cmd:
            return await super().exec(cmd, user=user, check=check, timeout=timeout, env=env)
        self.cmds.append((cmd, {"env": env, "timeout": timeout}))
        head = f"TMAX_UV_PRESTAGE_TARGET={_TARGET}\n" if self.target else ""
        done = f"TMAX_UV_PRESTAGE_PATH={_STAGED_PATH}\n"
        if "fetch()" in cmd:  # the in-sandbox download
            if self.prestage_raises:
                raise RuntimeError("sandbox exec failed")
            if self.prestage_rc == 0:
                return 0, f"{head}uv from mirror\n{done}", ""
            return self.prestage_rc, f"{head}uv download failed\n", ""
        if "-raw-" not in cmd and self.no_tar:
            return 7, f"{head}TMAX_UV_PRESTAGE_NO_TAR\n", ""
        return 0, head + done, ""

    async def write_file(self, path, content, *, user="root"):
        if path.startswith("/tmp/.tmax-uv"):
            if self.upload_raises:
                raise RuntimeError("upload failed")
            self.uploads.append((path, content))
            return
        await super().write_file(path, content, user=user)


def _grade_uv(test_sh, *, upload_tests=True, env=None, sandbox=None, **kw):
    sb = sandbox or _UvVerifier({T: "1"}, **kw)
    if not upload_tests:
        sb.files["/tests/test.sh"] = test_sh
    diagnostics: dict = {}
    reward = asyncio.run(
        grading.grade_tmax(
            sb,
            {"test_sh": test_sh if upload_tests else ""},
            workdir="/app",
            timeout_sec=60,
            diagnostics=diagnostics,
            upload_tests=upload_tests,
            env=env,
        )
    )
    prestage = [(c, k) for c, k in sb.cmds if "TMAX_UV_PRESTAGE_PATH=" in c]
    test_sh_kw = next(k for c, k in sb.cmds if "bash /tests/test.sh" in c)
    return reward, diagnostics, prestage, test_sh_kw["env"]


def test_uv_prestage_runs_before_a_pinned_installer_and_puts_uv_on_path():
    reward, diagnostics, prestage, env = _grade_uv(_INSTALLER_SH)
    assert reward == 1.0 and diagnostics["uv_prestage"] is True
    [(cmd, kw)] = prestage
    assert cmd.startswith("V=0.9.7\n") and "/uv/releases/download/$V/" in cmd
    assert "install -y -qq curl" in cmd and "timeout 40" in cmd  # bounded apt
    assert kw["timeout"] == grading._UV_PRESTAGE_TIMEOUT_SEC
    assert env == {**grading.verifier_env(None), "PATH": _STAGED_PATH}


def test_uv_prestage_skips_scripts_without_the_installer():
    script = "uvx -p 3.13 -w pytest pytest /tests/test_outputs.py\n"  # image has uv
    reward, diagnostics, prestage, env = _grade_uv(script)
    assert reward == 1.0 and prestage == [] and "uv_prestage" not in diagnostics
    assert env == grading.verifier_env(None)


def test_uv_prestage_switch_off(monkeypatch):
    monkeypatch.setenv("TMAX_VERIFIER_UV_PRESTAGE", "0")
    reward, diagnostics, prestage, env = _grade_uv(_INSTALLER_SH)
    assert reward == 1.0 and prestage == [] and "uv_prestage" not in diagnostics
    assert env == grading.verifier_env(None)


@pytest.mark.parametrize("kw", [{"prestage_rc": 5}, {"prestage_rc": 124}, {"prestage_raises": True}])
def test_a_failed_uv_prestage_leaves_grading_as_before(kw):
    reward, diagnostics, prestage, env = _grade_uv(_INSTALLER_SH, **kw)
    assert reward == 1.0 and len(prestage) == 1
    assert diagnostics["uv_prestage"] is False
    assert env == grading.verifier_env(None)  # no PATH change


def test_uv_prestage_reads_the_separate_verifier_images_own_test_sh():
    script = _INSTALLER_SH.replace("0.9.7", "0.9.5")
    reward, _d, prestage, env = _grade_uv(script, upload_tests=False)
    assert reward == 1.0 and prestage[0][0].startswith("V=0.9.5\n")
    assert env["PATH"] == _STAGED_PATH


def test_a_task_path_in_verifier_env_wins_over_the_prestage_path():
    _r, _d, prestage, env = _grade_uv(_INSTALLER_SH, env={"PATH": "/opt/task/bin"})
    assert len(prestage) == 1 and env["PATH"] == "/opt/task/bin"


def test_uv_prestage_version_only_matches_a_pinned_installer():
    assert grading.uv_prestage_version(_INSTALLER_SH) == "0.9.7"
    assert grading.uv_prestage_version("curl -LsSf https://astral.sh/uv/install.sh | sh") is None
    assert grading.uv_prestage_version("") is None


# --------------------------------------------------------------------------- #
# uv prestage fallback: the harness uploads uv when the sandbox cannot fetch it
# --------------------------------------------------------------------------- #
@pytest.fixture
def harness_uv(monkeypatch, tmp_path):
    """Mocked harness-side download of a real-layout tarball, cached in tmp_path."""
    import io
    import tarfile

    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for name in ("uv", "uvx"):
            info = tarfile.TarInfo(f"uv-{_TARGET}/{name}")
            info.size = len(name)
            tar.addfile(info, io.BytesIO(name.encode()))
    calls = []

    def release(version, target):
        calls.append((version, target))
        return buf.getvalue()

    monkeypatch.setattr(grading, "_UV_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(grading, "_uv_release_tarball", release)
    monkeypatch.setattr(grading, "_uv_fetch_failed", {})
    return calls, buf.getvalue()


def test_a_fetching_sandbox_gets_no_upload(harness_uv):
    calls, _ = harness_uv
    sb = _UvVerifier({T: "1"}, target=True)
    reward, diagnostics, prestage, env = _grade_uv(_INSTALLER_SH, sandbox=sb)
    assert reward == 1.0 and len(prestage) == 1 and sb.uploads == [] and calls == []
    assert diagnostics["uv_prestage_route"] == "sandbox"
    assert env["PATH"] == _STAGED_PATH


def test_a_failed_fetch_installs_the_harness_tarball(harness_uv, tmp_path):
    calls, tarball = harness_uv
    sb = _UvVerifier({T: "1"}, prestage_rc=5, target=True)
    reward, diagnostics, prestage, env = _grade_uv(_INSTALLER_SH, sandbox=sb)
    assert reward == 1.0 and diagnostics["uv_prestage"] is True
    assert diagnostics["uv_prestage_route"] == "upload"
    assert sb.uploads == [(_TGZ, tarball)]
    install = prestage[1][0]
    # Streamed from the upload into a scratch directory beside uv's home.
    assert f"for p in {_TGZ}; do cat" in install and 'tar xzf - -C "$T"' in install
    assert '"$B/.tmax-uv.XXXXXX"' in install and "uv-x86_64-unknown-linux-gnu" in install
    assert prestage[1][1]["timeout"] == grading._UV_INSTALL_TIMEOUT_SEC
    assert env["PATH"] == _STAGED_PATH
    # Cached on disk: the second grading does not download again.
    assert (tmp_path / "0.9.7" / f"uv-{_TARGET}.tar.gz").read_bytes() == tarball
    sb2 = _UvVerifier({T: "1"}, prestage_rc=5, target=True)
    _grade_uv(_INSTALLER_SH, sandbox=sb2)
    assert calls == [("0.9.7", _TARGET)] and sb2.uploads == [(_TGZ, tarball)]


def test_an_image_without_tar_gets_uv_and_uvx_raw(harness_uv):
    sb = _UvVerifier({T: "1"}, prestage_rc=5, target=True, no_tar=True)
    reward, diagnostics, prestage, env = _grade_uv(_INSTALLER_SH, sandbox=sb)
    assert reward == 1.0 and diagnostics["uv_prestage_route"] == "upload_raw"
    assert [p for p, _ in sb.uploads] == [
        _TGZ,
        "/tmp/.tmax-uv-raw-uv",
        "/tmp/.tmax-uv-raw-uvx",
    ]
    assert sb.uploads[1][1] == b"uv" and sb.uploads[2][1] == b"uvx"
    assert env["PATH"] == _STAGED_PATH


@pytest.mark.parametrize("failure", ["upload", "download"])
def test_a_failed_upload_leaves_test_sh_as_before(harness_uv, monkeypatch, failure):
    if failure == "download":

        def offline(version, target):
            raise OSError("no network")

        monkeypatch.setattr(grading, "_uv_release_tarball", offline)
        monkeypatch.setattr(grading, "_uv_pypi_tarball", offline)
    sb = _UvVerifier(
        {T: "1"}, prestage_rc=5, target=True, upload_raises=failure == "upload"
    )
    reward, diagnostics, prestage, env = _grade_uv(_INSTALLER_SH, sandbox=sb)
    assert reward == 1.0 and diagnostics["uv_prestage"] is False
    assert len(prestage) == 1 and sb.uploads == []
    assert env == grading.verifier_env(None)
    assert next(c for c, _ in sb.cmds if "bash /tests/test.sh" in c).endswith(
        "bash /tests/test.sh"
    )


def test_the_switch_off_skips_the_upload_too(harness_uv, monkeypatch):
    monkeypatch.setenv("TMAX_VERIFIER_UV_PRESTAGE", "0")
    calls, _ = harness_uv
    sb = _UvVerifier({T: "1"}, prestage_rc=5, target=True)
    reward, diagnostics, prestage, env = _grade_uv(_INSTALLER_SH, sandbox=sb)
    assert reward == 1.0 and prestage == [] and sb.uploads == [] and calls == []
    assert env == grading.verifier_env(None)


def test_the_pypi_wheel_backs_up_the_release_tarball(harness_uv, monkeypatch):
    calls, tarball = harness_uv

    def release_down(version, target):
        raise OSError("504")

    monkeypatch.setattr(grading, "_uv_release_tarball", release_down)
    monkeypatch.setattr(grading, "_uv_pypi_tarball", lambda v, t: tarball)
    assert grading.harness_uv_tarball("0.9.5", _TARGET) == tarball


def test_the_pypi_wheel_is_repacked_in_the_release_layout(monkeypatch):
    import hashlib
    import io
    import json
    import zipfile

    whl = io.BytesIO()
    with zipfile.ZipFile(whl, "w") as z:
        for name in ("uv", "uvx"):
            z.writestr(f"uv-0.9.5.data/scripts/{name}", name)
    data = whl.getvalue()
    meta = {
        "urls": [
            {
                "filename": "uv-0.9.5-py3-none-manylinux_2_17_x86_64.manylinux2014_x86_64.whl",
                "url": "https://files.example/uv.whl",
                "digests": {"sha256": hashlib.sha256(data).hexdigest()},
            }
        ]
    }
    pages = {"https://pypi.org/pypi/uv/0.9.5/json": json.dumps(meta).encode()}
    pages["https://files.example/uv.whl"] = data
    monkeypatch.setattr(grading, "_http_get", lambda url, timeout=120: pages[url])
    tarball = grading._uv_pypi_tarball("0.9.5", _TARGET)
    assert grading._uv_binaries(tarball, _TARGET) == {"uv": b"uv", "uvx": b"uvx"}


@pytest.mark.parametrize("published", ["match", "mismatch", "missing"])
def test_the_release_tarball_is_checked_against_its_published_sha256(
    harness_uv, monkeypatch, published
):
    import hashlib

    _, tarball = harness_uv
    digest = {"match": hashlib.sha256(tarball).hexdigest(), "mismatch": "0" * 64}

    def get(url, timeout=120):
        if url.endswith(".sha256"):
            if published == "missing":
                raise OSError("404")
            return f"{digest[published]}  uv.tar.gz\n".encode()
        return tarball

    monkeypatch.setattr(grading, "_http_get", get)
    if published == "mismatch":
        with pytest.raises(RuntimeError, match="sha256 mismatch"):
            _REAL_RELEASE_TARBALL("0.9.5", _TARGET)
    else:
        assert _REAL_RELEASE_TARBALL("0.9.5", _TARGET) == tarball


# --------------------------------------------------------------------------- #
# uv Python prestage: the interpreter uvx downloads comes from the harness
# --------------------------------------------------------------------------- #
_PY_KEY = "cpython-3.13.9-linux-x86_64-gnu"
_PY_NAME = "cpython-3.13.9+20251014-x86_64-unknown-linux-gnu-install_only_stripped.tar.gz"
_PY_URL = (
    "https://github.com/astral-sh/python-build-standalone/releases/download/"
    "20251014/cpython-3.13.9%2B20251014-x86_64-unknown-linux-gnu-install_only_stripped.tar.gz"
)
_PY_LIST = json.dumps([{"key": _PY_KEY, "url": _PY_URL, "path": None}])
_TB2_SH = (
    "curl -LsSf https://astral.sh/uv/0.9.5/install.sh | sh\n"
    "source $HOME/.local/bin/env\n"
    "uvx \\\n  -p 3.13 \\\n  -w pytest==8.4.1 \\\n"
    "  pytest --ctrf /logs/verifier/ctrf.json /tests/test_outputs.py -rA\n"
)


class _PyVerifier(_UvVerifier):
    """``have``: uv already finds the Python; ``sandbox_rc``: the sandbox's own
    ``uv python install``; ``uploaded_rc``: the install from the upload."""

    def __init__(self, writes, *, have=False, sandbox_rc=0, uploaded_rc=0):
        super().__init__(writes)
        self.have, self.sandbox_rc, self.uploaded_rc = have, sandbox_rc, uploaded_rc

    async def exec(self, cmd, *, user="root", check=False, timeout=60, env=None):
        if "TMAX_PY_UV=" in cmd:
            self.cmds.append((cmd, {"env": env, "timeout": timeout}))
            listed = "" if self.have else f"TMAX_PY_LIST={_PY_LIST}\n"
            return 0, f"TMAX_PY_UV=/root/.local/bin/uv\n{listed}", ""
        if " python install " in cmd:
            self.cmds.append((cmd, {"env": env, "timeout": timeout}))
            rc = self.uploaded_rc if "file://" in cmd else self.sandbox_rc
            return rc, (f"TMAX_PY_OK={_PY_KEY}\n" if rc == 0 else "stalled\n"), ""
        return await super().exec(cmd, user=user, check=check, timeout=timeout, env=env)

    async def write_file(self, path, content, *, user="root"):
        if path.startswith("/tmp/.tmax-pbs"):
            self.uploads.append((path, content))
            return
        await super().write_file(path, content, user=user)


@pytest.fixture
def harness_python(monkeypatch, tmp_path):
    fetched = []

    def get(url, timeout=120):
        fetched.append(url)
        return b"archive"

    monkeypatch.setattr(grading, "_UV_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(grading, "_http_get", get)
    monkeypatch.setattr(grading, "_uv_fetch_failed", {})
    return fetched


def _py_cmds(sb):
    return [c for c, _ in sb.cmds if "TMAX_PY_UV=" in c or " python install " in c]


@pytest.mark.parametrize(
    "script,requests",
    [
        (_TB2_SH, ["3.13"]),
        ("uv venv --python=3.12 && uv run pytest", ["3.12"]),
        ("uv python install 3.11 3.10\nuv run pytest", ["3.11", "3.10"]),
        ("export UV_PYTHON=3.12\nuv run pytest", ["3.12"]),
        ("mkdir -p /out && uvx pytest /tests", [""]),  # mkdir's -p is no request
        ("# uvx -p 3.12\npython -m pytest /tests", []),
        ("pytest /tests", []),
    ],
)
def test_uv_python_requests(script, requests):
    assert grading.uv_python_requests(script) == requests


def test_uv_picks_the_newest_stable_cpython_like_uv_does():
    entries = [
        {"key": "cpython-3.14.0rc2-linux-x86_64-gnu", "url": _PY_URL},
        {"key": "cpython-3.13.9+freethreaded-linux-x86_64-gnu", "url": _PY_URL},
        {"key": _PY_KEY, "url": _PY_URL},
        {"key": "cpython-3.12.12-linux-x86_64-gnu", "url": _PY_URL},
    ]
    out = f"TMAX_PY_UV=/u\nTMAX_PY_LIST={json.dumps(entries)}\nTMAX_PY_LIST=not json\n"
    assert grading._uv_python_downloads(out) == [(_PY_KEY, _PY_URL)]


def test_a_python_already_there_needs_nothing(harness_python):
    sb = _PyVerifier({T: "1"}, have=True)
    reward, diagnostics, _p, env = _grade_uv(_TB2_SH, sandbox=sb)
    assert reward == 1.0 and len(_py_cmds(sb)) == 1 and harness_python == []
    assert "uv_python_prestage" not in diagnostics


def test_the_sandbox_installs_the_python_itself_when_it_can(harness_python):
    sb = _PyVerifier({T: "1"})
    reward, diagnostics, _p, env = _grade_uv(_TB2_SH, sandbox=sb)
    assert reward == 1.0 and diagnostics["uv_python_prestage"] == {_PY_KEY: "sandbox"}
    resolve, install = _py_cmds(sb)
    assert "for R in 3.13; do" in resolve and "--only-downloads" in resolve
    assert f"UV_PYTHON_INSTALL_BIN=0 $TO /root/.local/bin/uv python install {_PY_KEY}" in install
    assert "timeout 30" in install and sb.uploads == [] and harness_python == []
    # It runs before test.sh, with test.sh's env (uv's PATH, the mirror).
    order = [c for c, _ in sb.cmds]
    assert order.index(install) < next(i for i, c in enumerate(order) if "bash /tests/test.sh" in c)
    assert sb.cmds[order.index(install)][1]["env"] == env


def test_a_stalled_sandbox_download_gets_the_harness_archive(harness_python, tmp_path):
    sb = _PyVerifier({T: "1"}, sandbox_rc=124)
    reward, diagnostics, _p, _env = _grade_uv(_TB2_SH, sandbox=sb)
    assert reward == 1.0 and diagnostics["uv_python_prestage"] == {_PY_KEY: "upload"}
    assert sb.uploads == [(f"/tmp/.tmax-pbs-{_PY_NAME}", b"archive")]
    uploaded = _py_cmds(sb)[2]
    assert f"/tmp/.tmax-pbs/20251014/{_PY_NAME}" in uploaded.replace("'", "")
    assert "UV_PYTHON_INSTALL_MIRROR=file:///tmp/.tmax-pbs " in uploaded
    # astral's mirror first, and cached: the next grading downloads nothing.
    assert harness_python == [
        "https://releases.astral.sh/github/python-build-standalone/releases/download/"
        "20251014/cpython-3.13.9%2B20251014-x86_64-unknown-linux-gnu-install_only_stripped.tar.gz"
    ]
    assert (tmp_path / "python" / "20251014" / _PY_NAME).read_bytes() == b"archive"
    sb2 = _PyVerifier({T: "1"}, sandbox_rc=124)
    _grade_uv(_TB2_SH, sandbox=sb2)
    assert len(harness_python) == 1 and sb2.uploads == sb.uploads


class _JoiningPyVerifier(_PyVerifier):
    """Joins uploaded parts the way the sandbox's ``cat`` would."""

    def __init__(self, writes, *, join_rc=0, **kw):
        super().__init__(writes, **kw)
        self.join_rc = join_rc

    async def exec(self, cmd, *, user="root", check=False, timeout=60, env=None):
        if cmd.startswith("cat /tmp/.tmax-pbs-"):
            self.cmds.append((cmd, {"env": env, "timeout": timeout}))
            if self.join_rc:
                return self.join_rc, "No space left on device", ""
            names, dest = cmd[4:].split(" > ", 1)
            parts = dict(self.uploads)
            self.uploads.append(
                (dest.split(" && ")[0], b"".join(parts[n] for n in names.split()))
            )
            return 0, "TMAX_UPLOAD_JOINED\n", ""
        return await super().exec(cmd, user=user, check=check, timeout=timeout, env=env)


def test_a_large_archive_goes_up_in_parts_the_install_reads(harness_python, monkeypatch):
    """One upload RPC has a 60 s deadline; a 32 MiB archive in one piece timed
    out on every attempt at Daytona's loaded upload rate (2026-11-09). The
    install streams the parts into uv's mirror layout, deleting each as it is
    read, so the archive is never on disk twice."""
    monkeypatch.setattr(grading, "_UPLOAD_PART_BYTES", 3)
    sb = _PyVerifier({T: "1"}, sandbox_rc=124)
    reward, diagnostics, _p, _env = _grade_uv(_TB2_SH, sandbox=sb)
    assert reward == 1.0 and diagnostics["uv_python_prestage"] == {_PY_KEY: "upload"}
    dest = f"/tmp/.tmax-pbs-{_PY_NAME}"
    parts = [f"{dest}.part000", f"{dest}.part001", f"{dest}.part002"]
    assert sb.uploads == list(zip(parts, [b"arc", b"hiv", b"e"]))
    install = next(c for c, _ in sb.cmds if "file://" in c)
    assert f"for p in {' '.join(parts)}; do cat" in install.replace("'", "")
    assert f"> /tmp/.tmax-pbs/20251014/{_PY_NAME}" in install.replace("'", "")
    assert install.startswith(f"trap 'rm -rf /tmp/.tmax-pbs {' '.join(parts)}' EXIT")
    assert not any(c.startswith("cat ") for c, _ in sb.cmds)


def test_without_lean_the_sandbox_joins_the_parts(harness_python, monkeypatch):
    monkeypatch.setenv("TMAX_VERIFIER_DISK_LEAN", "0")
    monkeypatch.setattr(grading, "_UPLOAD_PART_BYTES", 3)
    sb = _JoiningPyVerifier({T: "1"}, sandbox_rc=124)
    reward, diagnostics, _p, _env = _grade_uv(_TB2_SH, sandbox=sb)
    assert reward == 1.0 and diagnostics["uv_python_prestage"] == {_PY_KEY: "upload"}
    dest = f"/tmp/.tmax-pbs-{_PY_NAME}"
    assert sb.uploads == [
        (f"{dest}.part000", b"arc"),
        (f"{dest}.part001", b"hiv"),
        (f"{dest}.part002", b"e"),
        (dest, b"archive"),
    ]
    order = [c for c, _ in sb.cmds]
    join = next(i for i, c in enumerate(order) if c.startswith("cat "))
    install = next(i for i, c in enumerate(order) if "file://" in c)
    assert join < install


def test_a_failed_streamed_install_leaves_test_sh_as_before(harness_python, monkeypatch):
    monkeypatch.setattr(grading, "_UPLOAD_PART_BYTES", 3)
    sb = _PyVerifier({T: "1"}, sandbox_rc=124, uploaded_rc=6)
    reward, diagnostics, _p, _env = _grade_uv(_TB2_SH, sandbox=sb)
    assert reward == 1.0 and "uploaded" in diagnostics["uv_python_prestage"]["error"]
    # The harness swept whatever the failed install left.
    sweep = [c for c, _ in sb.cmds if c == grading._SWEEP_SH]
    assert len(sweep) == 1
    assert any("bash /tests/test.sh" in c for c, _ in sb.cmds)


def test_a_failed_join_leaves_test_sh_as_before(harness_python, monkeypatch):
    monkeypatch.setenv("TMAX_VERIFIER_DISK_LEAN", "0")
    monkeypatch.setattr(grading, "_UPLOAD_PART_BYTES", 3)
    sb = _JoiningPyVerifier({T: "1"}, sandbox_rc=124, join_rc=1)
    reward, diagnostics, _p, _env = _grade_uv(_TB2_SH, sandbox=sb)
    assert reward == 1.0 and "joining" in diagnostics["uv_python_prestage"]["error"]
    assert not any("file://" in c for c, _ in sb.cmds)
    assert any("bash /tests/test.sh" in c for c, _ in sb.cmds)


def test_a_trickling_source_times_out_as_a_whole(monkeypatch):
    """urlopen's timeout is per socket read: a source sending a few bytes at a
    time held the download (and its cache lock) for good, so the next source
    was never tried."""
    import http.server
    import threading
    import time

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            body = b"x" * 100
            self.send_response(200)
            self.send_header("Content-Length", str(len(body) * (1 if "/whole" in self.path else 1000)))
            self.end_headers()
            try:
                for _ in range(1 if "/whole" in self.path else 1000):
                    self.wfile.write(body)
                    self.wfile.flush()
                    if "/whole" not in self.path:
                        time.sleep(0.2)
            except OSError:
                pass

        def log_message(self, *args):
            pass

    for var in ("http_proxy", "HTTP_PROXY", "https_proxy", "HTTPS_PROXY"):
        monkeypatch.delenv(var, raising=False)
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        assert grading._http_get(f"{base}/whole", timeout=5) == b"x" * 100
        started = time.monotonic()
        with pytest.raises(TimeoutError):
            grading._http_get(f"{base}/trickle", timeout=1)
        assert time.monotonic() - started < 5
    finally:
        server.shutdown()


def test_github_backs_up_the_mirror(harness_python, monkeypatch):
    def get(url, timeout=120):
        harness_python.append(url)
        if "releases.astral.sh" in url:
            raise OSError("timed out")
        return b"archive"

    monkeypatch.setattr(grading, "_http_get", get)
    assert grading.harness_python_archive(_PY_URL) == b"archive"
    assert harness_python[-1] == _PY_URL


@pytest.mark.parametrize("failure", ["download", "install"])
def test_a_failed_python_prestage_leaves_test_sh_as_before(harness_python, monkeypatch, failure):
    if failure == "download":

        def offline(url, timeout=120):
            raise OSError("no network")

        monkeypatch.setattr(grading, "_http_get", offline)
    sb = _PyVerifier({T: "1"}, sandbox_rc=124, uploaded_rc=1)
    reward, diagnostics, _p, _env = _grade_uv(_TB2_SH, sandbox=sb)
    assert reward == 1.0 and "error" in diagnostics["uv_python_prestage"]
    assert any("bash /tests/test.sh" in c for c, _ in sb.cmds)


def test_the_python_prestage_switch_off(harness_python, monkeypatch):
    monkeypatch.setenv("TMAX_VERIFIER_UV_PYTHON_PRESTAGE", "0")
    sb = _PyVerifier({T: "1"}, sandbox_rc=124)
    reward, diagnostics, _p, _env = _grade_uv(_TB2_SH, sandbox=sb)
    assert reward == 1.0 and _py_cmds(sb) == [] and sb.uploads == []


def test_the_prestage_shell_runs(tmp_path, monkeypatch):
    """The resolve and both install commands, run by a real shell against a
    stand-in uv that records what it was asked and with which mirror."""
    import subprocess

    home, log = tmp_path / "home", tmp_path / "uv.log"
    (home / ".local" / "bin").mkdir(parents=True)
    uv = home / ".local" / "bin" / "uv"
    uv.write_text(
        "#!/bin/sh\n"
        f'echo "$* | ${{UV_PYTHON_INSTALL_MIRROR:-}} | ${{UV_PYTHON_INSTALL_BIN:-}}" >> {log}\n'
        'case "$1 $2" in\n'
        '  "python find") [ "$3" = 3.12 ];;\n'
        f"  \"python list\") printf '%s\\n' {shlex.quote(_PY_LIST)};;\n"
        '  "python install") case "${UV_PYTHON_INSTALL_MIRROR:-}" in file://*) '
        f'test -f "${{UV_PYTHON_INSTALL_MIRROR#file://}}/20251014/{_PY_NAME}";; *) exit 1;; esac;;\n'
        "esac\n"
    )
    uv.chmod(0o755)
    run_env = {"HOME": str(home), "PATH": "/usr/bin:/bin"}

    def sh(cmd):
        p = subprocess.run(["sh", "-c", cmd], env=run_env, capture_output=True, text=True)
        return p.returncode, p.stdout + p.stderr

    rc, out = sh(grading.uv_python_resolve_command(["3.13", "3.12", ""]))
    assert rc == 0 and grading._uv_marker(out, "TMAX_PY_UV=") == str(uv)
    assert out.count("TMAX_PY_LIST=") == 2  # 3.12 is found, the rest listed
    assert grading._uv_python_downloads(out) == [(_PY_KEY, _PY_URL)]

    rc, out = sh(grading._uv_python_install_command(str(uv), _PY_KEY))
    assert rc == 1 and "TMAX_PY_OK=" not in out

    monkeypatch.setattr(grading, "_PY_UPLOAD_DIR", str(tmp_path / "pbs"))
    flat = grading._uv_python_upload_path(_PY_NAME)
    with open(flat, "wb") as f:
        f.write(b"archive")
    rc, out = sh(grading._uv_python_install_command(str(uv), _PY_KEY, tag="20251014", name=_PY_NAME))
    assert rc == 0 and f"TMAX_PY_OK={_PY_KEY}" in out
    assert not (tmp_path / "pbs").exists() and not os.path.exists(flat)
    assert log.read_text().splitlines()[-1] == (
        f"python install {_PY_KEY} | file://{tmp_path}/pbs | 0"
    )
