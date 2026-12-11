# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Unit tests for root packaging (pyproject.toml), art-rl CLI, and evolve/run_loop.py."""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
import tomllib
import types
from pathlib import Path

import art_rl

import pytest
from art_rl import cli

REPO_ROOT = Path(__file__).resolve().parents[2]


def _dep_names(specs: list[str]) -> set[str]:
    names: set[str] = set()
    for spec in specs:
        head = (
            spec.split("@", 1)[0].split("==", 1)[0].split(">=", 1)[0].split("<=", 1)[0]
        )
        names.add(head.strip().lower().replace("_", "-"))
    return names


class TestPyprojectPackaging:
    def test_project_metadata_extras_and_scripts(self) -> None:
        data = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
        project = data["project"]

        assert project["name"] == "art-rl"
        assert project["requires-python"] == ">=3.12"
        assert project["dependencies"] == []
        assert project["scripts"]["art-rl"] == "art_rl.cli:main"

        extras = project["optional-dependencies"]
        assert {"evolve", "tinker", "dev"} <= set(extras)

        assert {
            "pyyaml",
            "requests",
            "tqdm",
            "datasets",
            "huggingface-hub",
            "openai",
            "anthropic",
            "daytona",
            "numpy",
        } <= _dep_names(extras["evolve"])

        assert {
            "tinker",
            "torch",
            "transformers",
            "datasets",
            "numpy",
            "einops",
            "spmd-types",
            "tyro",
            "pyyaml",
            "tensorboard",
            "aiohttp",
            "renderers",
        } <= _dep_names(extras["tinker"])
        assert any(
            "PrimeIntellect-ai/renderers.git@2a7e77eb14dd2a1b26bafce580d17934d374faa2"
            in dep
            for dep in extras["tinker"]
        )

        assert {
            "pre-commit",
            "pytest",
            "pytest-cov",
            "expecttest",
            "flake8",
            "pyrefly",
        } <= _dep_names(extras["dev"])
        assert "pyrefly==0.45.1" in extras["dev"]

    def test_setuptools_exposes_root_packages_and_vendored_torchtitan(self) -> None:
        data = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
        setuptools_cfg = data["tool"]["setuptools"]

        assert setuptools_cfg["package-dir"][""] == "."
        assert (
            setuptools_cfg["package-dir"]["torchtitan"]
            == "backbone/torchtitan/core/torchtitan"
        )

        find_cfg = setuptools_cfg["packages"]["find"]
        assert "." in find_cfg["where"]
        assert "backbone/torchtitan/core" in find_cfg["where"]
        for pattern in ("art_rl*", "backbone*", "harness*", "tmax*", "torchtitan*"):
            assert pattern in find_cfg["include"]
        assert "backbone.torchtitan.core*" in find_cfg["exclude"]


class TestCliBasicsAndInfo:
    def test_cli_import_is_torch_free(self) -> None:
        proc = subprocess.run(
            [
                sys.executable,
                "-c",
                "import sys, art_rl, art_rl.cli; "
                "bad = [m for m in ('torch', 'vllm', 'monarch', 'tinker') if m in sys.modules]; "
                "assert not bad, bad",
            ],
            cwd=REPO_ROOT,
            env={**os.environ, "PYTHONPATH": str(REPO_ROOT)},
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr

    def test_help_and_version(self, capsys: pytest.CaptureFixture[str]) -> None:
        with pytest.raises(SystemExit) as exc:
            cli.main(["--help"])
        assert exc.value.code == 0
        out = capsys.readouterr().out
        for subcmd in (
            "info",
            "test",
            "evolve",
            "tinker",
            "eval",
            "train",
            "prepare-tb2",
        ):
            assert subcmd in out

        with pytest.raises(SystemExit) as exc:
            cli.main(["--version"])
        assert exc.value.code == 0
        assert f"art-rl {art_rl.__version__}" in capsys.readouterr().out

        rc = cli.main([])
        assert rc == 0
        assert "usage: art-rl" in capsys.readouterr().out

    def test_info_human_and_json_never_leak_api_keys(
        self,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        secret_tinker = "sk-tinker-secret-value-987654321"
        secret_daytona = "dtn-daytona-secret-value-123456789"
        secret_anthropic = "sk-ant-secret-value-555555555"
        monkeypatch.setenv("TINKER_API_KEY", secret_tinker)
        monkeypatch.setenv("DAYTONA_API_KEY", secret_daytona)
        monkeypatch.setenv("ANTHROPIC_API_KEY", secret_anthropic)

        rc = cli.main(["info"])
        assert rc == 0
        captured = capsys.readouterr()
        assert secret_tinker not in captured.out
        assert secret_tinker not in captured.err
        assert secret_daytona not in captured.out
        assert secret_daytona not in captured.err
        assert secret_anthropic not in captured.out
        assert secret_anthropic not in captured.err
        assert f"art-rl {art_rl.__version__}" in captured.out
        assert "backbone/torchtitan/core/torchtitan" in captured.out
        for extra in ("evolve", "tinker", "math", "dev", "torchtitan-gpu"):
            assert extra in captured.out
        assert "TINKER_API_KEY" in captured.out
        assert "DAYTONA_API_KEY" in captured.out
        assert "ANTHROPIC_API_KEY" in captured.out
        assert "set" in captured.out

        rc_json = cli.main(["info", "--json"])
        assert rc_json == 0
        json_out = capsys.readouterr().out
        assert secret_tinker not in json_out
        assert secret_daytona not in json_out
        assert secret_anthropic not in json_out
        payload = json.loads(json_out)
        assert payload["version"] == art_rl.__version__
        assert payload["env"] == {
            "TINKER_API_KEY": True,
            "DAYTONA_API_KEY": True,
            "ANTHROPIC_API_KEY": True,
        }
        assert set(payload["extras"]) == {
            "evolve",
            "tinker",
            "math",
            "dev",
            "torchtitan-gpu",
        }

    def test_info_unset_keys(
        self,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        monkeypatch.delenv("TINKER_API_KEY", raising=False)
        monkeypatch.delenv("DAYTONA_API_KEY", raising=False)
        monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
        rc = cli.main(["info", "--json"])
        assert rc == 0
        payload = json.loads(capsys.readouterr().out)
        assert payload["env"] == {
            "TINKER_API_KEY": False,
            "DAYTONA_API_KEY": False,
            "ANTHROPIC_API_KEY": False,
        }

    def test_info_rejects_unknown_flags(self) -> None:
        with pytest.raises(SystemExit) as exc:
            cli.main(["info", "--bogus-flag"])
        assert exc.value.code == 2


class TestCliDispatchAndMissingExtras:
    def test_test_subcommand_dispatch_and_forwarding(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        calls: list[tuple[list[str], Path | None, dict[str, str] | None]] = []

        def fake_run(
            cmd: list[str],
            *,
            cwd: Path | None = None,
            env: dict[str, str] | None = None,
        ) -> int:
            calls.append((cmd, cwd, env))
            return 0

        monkeypatch.setattr(cli, "_has_package", lambda dist, mod: True)
        monkeypatch.setattr(cli, "_run_subprocess", fake_run)

        assert cli.main(["test"]) == 0
        assert calls[-1][0] == [sys.executable, "-m", "pytest", "tests/rl"]
        assert calls[-1][1] == cli.find_repo_root()
        assert (
            str(cli.find_repo_root() / "backbone" / "torchtitan" / "core")
            in (calls[-1][2] or {})["PYTHONPATH"]
        )

        assert cli.main(["test", "-k", "test_cli"]) == 0
        assert calls[-1][0] == [
            sys.executable,
            "-m",
            "pytest",
            "tests/rl",
            "-k",
            "test_cli",
        ]

        assert cli.main(["test", "smoke", "-q"]) == 0
        assert calls[-1][0] == [
            sys.executable,
            "-m",
            "pytest",
            *cli.SMOKE_TEST_TARGETS,
            "-q",
        ]
        assert calls[-1][1] == cli.find_repo_root()

        assert cli.main(["test", "evolve", "-q"]) == 0
        assert calls[-1][0] == [
            sys.executable,
            "-m",
            "pytest",
            "evolve/tests",
            "evolve/test_rebench_test_sh_patch.py",
            "-q",
        ]

        assert cli.main(["test", "core", "-x"]) == 0
        assert calls[-1][0] == [
            sys.executable,
            "-m",
            "pytest",
            "tests/unit_tests",
            "-x",
        ]
        assert calls[-1][1] == cli.find_repo_root() / "backbone" / "torchtitan" / "core"

        assert cli.main(["test", "examples", "-q"]) == 0
        assert calls[-1][0] == [
            sys.executable,
            "-m",
            "pytest",
            "examples/math_tinker_free",
            "-q",
        ]

        calls.clear()
        assert cli.main(["test", "all", "-q"]) == 0
        assert len(calls) == 5

        assert cli.main(["test", "tests/rl/test_cli_and_packaging.py", "-q"]) == 0
        assert calls[-1][0] == [
            sys.executable,
            "-m",
            "pytest",
            "tests/rl/test_cli_and_packaging.py",
            "-q",
        ]

    def test_test_missing_pytest_hint(
        self,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        monkeypatch.setattr(cli, "_has_package", lambda dist, mod: False)
        rc = cli.main(["test", "rl"])
        assert rc == 1
        err = capsys.readouterr().err
        assert 'uv pip install -e ".[dev]"' in err

    def test_test_unknown_suite_errors(self) -> None:
        with pytest.raises(SystemExit) as exc:
            cli.main(["test", "nonexistent_suite"])
        assert exc.value.code == 2

    def test_evolve_dispatch(self, monkeypatch: pytest.MonkeyPatch) -> None:
        calls: list[list[str]] = []

        def fake_run(
            cmd: list[str],
            *,
            cwd: Path | None = None,
            env: dict[str, str] | None = None,
        ) -> int:
            calls.append(cmd)
            return 0

        monkeypatch.setattr(cli, "_run_subprocess", fake_run)
        rc = cli.main(["evolve", "--once", "--dry", "--limit", "1"])
        assert rc == 0
        assert calls == [
            [
                sys.executable,
                str(cli.find_repo_root() / "evolve" / "run_loop.py"),
                "--once",
                "--dry",
                "--limit",
                "1",
            ]
        ]

    @pytest.mark.parametrize(
        ("subcmd", "expected_module", "extra"),
        [
            ("check", "backbone.tinker.check_env", ["--tinker"]),
            (
                "smoke",
                "backbone.tinker.smoke_alphabet_sort",
                ["--steps", "6", "--budget-usd", "5"],
            ),
            ("train", "backbone.tinker.train", ["--lora-rank", "32"]),
            ("billing", "backbone.tinker.billing", ["2026-11-17T00:00:00Z"]),
        ],
    )
    def test_tinker_dispatch(
        self,
        monkeypatch: pytest.MonkeyPatch,
        subcmd: str,
        expected_module: str,
        extra: list[str],
    ) -> None:
        calls: list[list[str]] = []

        def fake_run(
            cmd: list[str],
            *,
            cwd: Path | None = None,
            env: dict[str, str] | None = None,
        ) -> int:
            calls.append(cmd)
            return 0

        monkeypatch.setattr(cli, "_has_package", lambda dist, mod: True)
        monkeypatch.setattr(cli, "_run_subprocess", fake_run)

        rc = cli.main(["tinker", subcmd, *extra])
        assert rc == 0
        assert calls == [[sys.executable, "-m", expected_module, *extra]]

    def test_tinker_missing_extra_hint(
        self,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        monkeypatch.setattr(cli, "_has_package", lambda dist, mod: False)
        rc = cli.main(["tinker", "smoke", "--dry-run"])
        assert rc == 1
        err = capsys.readouterr().err
        assert 'uv pip install -e ".[tinker]"' in err

    def test_tinker_no_action_prints_help(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        rc = cli.main(["tinker"])
        assert rc == 0
        out = capsys.readouterr().out
        for action in ("check", "smoke", "train", "billing"):
            assert action in out

    def test_eval_dispatch(self, monkeypatch: pytest.MonkeyPatch) -> None:
        calls: list[list[str]] = []

        def fake_run(
            cmd: list[str],
            *,
            cwd: Path | None = None,
            env: dict[str, str] | None = None,
        ) -> int:
            calls.append(cmd)
            return 0

        monkeypatch.setattr(cli, "_run_subprocess", fake_run)
        rc = cli.main(["eval", "--out", "/tmp/eval-out", "--dry-run"])
        assert rc == 0
        assert calls == [
            [
                "bash",
                str(cli.find_repo_root() / "tmax" / "runbook" / "eval.sh"),
                "--out",
                "/tmp/eval-out",
                "--dry-run",
            ]
        ]

    def test_train_missing_gpu_stack_hint(
        self,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        monkeypatch.setattr(cli, "_has_package", lambda dist, mod: False)
        rc = cli.main(
            ["train", "--module", "backbone.torchtitan.rl.examples.alphabet_sort"]
        )
        assert rc == 1
        err = capsys.readouterr().err
        assert "monarch" in err
        assert "vllm" in err
        assert "tmax/runbook/" in err

    def test_train_dispatch_when_gpu_stack_present(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        calls: list[list[str]] = []

        def fake_run(
            cmd: list[str],
            *,
            cwd: Path | None = None,
            env: dict[str, str] | None = None,
        ) -> int:
            calls.append(cmd)
            return 0

        monkeypatch.setattr(cli, "_has_package", lambda dist, mod: True)
        monkeypatch.setattr(cli, "_run_subprocess", fake_run)
        rc = cli.main(["train", "--module", "foo", "--config", "bar"])
        assert rc == 0
        assert calls == [
            [
                sys.executable,
                "-m",
                "backbone.torchtitan.rl.train",
                "--module",
                "foo",
                "--config",
                "bar",
            ]
        ]

    def test_prepare_tb2_dispatch(self, monkeypatch: pytest.MonkeyPatch) -> None:
        calls: list[list[str]] = []

        def fake_run(
            cmd: list[str],
            *,
            cwd: Path | None = None,
            env: dict[str, str] | None = None,
        ) -> int:
            calls.append(cmd)
            return 0

        monkeypatch.setattr(cli, "_run_subprocess", fake_run)
        rc = cli.main(["prepare-tb2", "--out", "/tmp/tb2.jsonl"])
        assert rc == 0
        assert calls == [
            [sys.executable, "-m", "tmax.prepare_tb2_1_data", "--out", "/tmp/tb2.jsonl"]
        ]


class TestEvolveRunLoopAlias:
    def test_run_loop_delegates_to_evolve_ondella_main(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        run_loop_path = REPO_ROOT / "evolve" / "run_loop.py"
        spec = importlib.util.spec_from_file_location(
            "art_rl_test_run_loop", run_loop_path
        )
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)

        called: list[str] = []
        fake_ondella = types.ModuleType("evolve_ondella")
        fake_ondella.main = lambda: called.append("called")  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "evolve_ondella", fake_ondella)

        evolve_dir = str((REPO_ROOT / "evolve").resolve())
        cleaned_path = [p for p in sys.path if Path(p).resolve() != Path(evolve_dir)]
        monkeypatch.setattr(sys, "path", cleaned_path)

        module.main()
        assert called == ["called"]
        assert evolve_dir in sys.path
