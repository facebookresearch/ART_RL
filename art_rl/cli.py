# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Unified, torch-free CLI for ART-RL (``art-rl``)."""

from __future__ import annotations

import argparse
import importlib.metadata
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

from art_rl import __version__

# Extra name -> tuple of (distribution_name, top_level_module_or_None).
# Using find_spec / distribution metadata keeps `art-rl info` completely
# torch-free and avoids importing heavy dependencies.
EXTRA_CHECKS: dict[str, tuple[tuple[str, str | None], ...]] = {
    "evolve": (
        ("pyyaml", "yaml"),
        ("requests", "requests"),
        ("tqdm", "tqdm"),
        ("datasets", "datasets"),
        ("huggingface-hub", "huggingface_hub"),
        ("openai", "openai"),
        ("anthropic", "anthropic"),
        ("daytona", "daytona"),
        ("numpy", "numpy"),
    ),
    "tinker": (
        ("tinker", "tinker"),
        ("torch", "torch"),
        ("transformers", "transformers"),
        ("datasets", "datasets"),
        ("numpy", "numpy"),
        ("einops", "einops"),
        ("spmd-types", "spmd_types"),
        ("tyro", "tyro"),
        ("pyyaml", "yaml"),
        ("tensorboard", "tensorboard"),
        ("aiohttp", "aiohttp"),
        ("renderers", "renderers"),
    ),
    "math": (
        ("tinker", "tinker"),
        ("torch", "torch"),
        ("transformers", "transformers"),
        ("datasets", "datasets"),
        ("tml-renderers", "tml_renderers"),
        ("math-verify", "math_verify"),
    ),
    "dev": (
        ("pre-commit", "pre_commit"),
        ("pytest", "pytest"),
        ("pytest-cov", "pytest_cov"),
        ("expecttest", "expecttest"),
        ("flake8", "flake8"),
        ("pyrefly", None),
    ),
    "torchtitan-gpu": (
        ("torch", "torch"),
        ("vllm", "vllm"),
        ("monarch", "monarch"),
        ("torchstore", "torchstore"),
    ),
}

TINKER_SUBCOMMANDS: dict[str, tuple[str, str]] = {
    "check": (
        "backbone.tinker.check_env",
        "Pre-flight Tinker SDK, recipe, and DPPO loss check",
    ),
    "smoke": (
        "backbone.tinker.smoke_alphabet_sort",
        "Run closed-loop Qwen3.5-9B LoRA RL smoke on alphabet_sort",
    ),
    "train": ("backbone.tinker.train", "Run full Tinker LoRA RL training loop"),
    "billing": ("backbone.tinker.billing", "Query Tinker organization billing usage"),
}

TEST_SUITES: tuple[str, ...] = (
    "smoke",
    "rl",
    "evolve",
    "tmax",
    "examples",
    "core",
    "all",
)

SMOKE_TEST_TARGETS: tuple[str, ...] = (
    "tests/rl/test_cli_and_packaging.py",
    "tests/rl/test_sdk.py",
    "tests/rl/test_layering.py",
    "tests/rl/test_seam_contracts.py",
    "tests/rl/test_tinker_cpu_imports.py",
)

ENV_KEYS_TO_CHECK: tuple[str, ...] = (
    "TINKER_API_KEY",
    "DAYTONA_API_KEY",
    "ANTHROPIC_API_KEY",
)


def find_repo_root() -> Path:
    """Locate the ART-RL checkout root directory."""
    candidate = Path(__file__).resolve().parent.parent
    if (candidate / "pyproject.toml").is_file() or (candidate / "backbone").is_dir():
        return candidate
    cwd = Path.cwd()
    if (cwd / "pyproject.toml").is_file() and (cwd / "backbone").is_dir():
        return cwd
    return candidate


def _has_package(dist_name: str, module_name: str | None) -> bool:
    if module_name is None:
        try:
            importlib.metadata.distribution(dist_name)
            return True
        except importlib.metadata.PackageNotFoundError:
            return False
    if module_name == "tinker":
        tinker_site = os.environ.get("TINKER_SITE")
        if tinker_site and (Path(tinker_site) / "tinker").exists():
            return True
    return importlib.util.find_spec(module_name) is not None


def _check_extra(extra_name: str) -> tuple[bool, list[str]]:
    checks = EXTRA_CHECKS[extra_name]
    missing = [dist for dist, mod in checks if not _has_package(dist, mod)]
    return (len(missing) == 0, missing)


def _resolve_torchtitan_info(repo_root: Path) -> dict[str, str | bool | None]:
    vendored = repo_root / "backbone" / "torchtitan" / "core" / "torchtitan"
    spec = importlib.util.find_spec("torchtitan")
    resolved_path: str | None = None
    if spec is not None:
        if spec.origin:
            resolved_path = str(Path(spec.origin).resolve().parent)
        elif spec.submodule_search_locations:
            resolved_path = str(
                Path(next(iter(spec.submodule_search_locations))).resolve()
            )
    return {
        "vendored_path": str(vendored),
        "vendored_exists": vendored.is_dir(),
        "importable": spec is not None,
        "resolved_path": resolved_path,
    }


def _collect_info(repo_root: Path) -> dict[str, object]:
    extras_status: dict[str, dict[str, object]] = {}
    for name in EXTRA_CHECKS:
        installed, missing = _check_extra(name)
        extras_status[name] = {
            "installed": installed,
            "missing": missing,
        }
    # Never capture or return secret values — presence booleans only.
    env_status = {key: bool(os.environ.get(key)) for key in ENV_KEYS_TO_CHECK}
    return {
        "version": __version__,
        "python": sys.version.split()[0],
        "python_executable": sys.executable,
        "checkout_root": str(repo_root),
        "torchtitan": _resolve_torchtitan_info(repo_root),
        "extras": extras_status,
        "env": env_status,
    }


def _build_env(
    repo_root: Path,
    *,
    core_first: bool = False,
    cpu_test_defaults: bool = False,
) -> dict[str, str]:
    env = os.environ.copy()
    core_dir = repo_root / "backbone" / "torchtitan" / "core"
    desired = [str(core_dir)] if core_first else [str(repo_root), str(core_dir)]
    existing = [p for p in env.get("PYTHONPATH", "").split(os.pathsep) if p]
    merged: list[str] = []
    for entry in [*desired, *existing]:
        if entry not in merged:
            merged.append(entry)
    env["PYTHONPATH"] = os.pathsep.join(merged)
    if cpu_test_defaults:
        env.setdefault("CUDA_VISIBLE_DEVICES", "")
        env.setdefault("HF_HUB_OFFLINE", "1")
        env.setdefault("TRANSFORMERS_OFFLINE", "1")
        env.setdefault("WANDB_MODE", "disabled")
    return env


def _strip_leading_double_dash(args: list[str]) -> list[str]:
    if args and args[0] == "--":
        return args[1:]
    return args


def _run_subprocess(
    cmd: list[str],
    *,
    cwd: Path | None = None,
    env: dict[str, str] | None = None,
) -> int:
    try:
        completed = subprocess.run(cmd, cwd=cwd, env=env, check=False)
        return int(completed.returncode)
    except KeyboardInterrupt:
        return 130


def _cmd_info(repo_root: Path, *, as_json: bool = False) -> int:
    info = _collect_info(repo_root)
    if as_json:
        print(json.dumps(info, indent=2))
        return 0

    tt = info["torchtitan"]
    assert isinstance(tt, dict)
    tt_status = (
        "importable"
        if tt["importable"]
        else "not on sys.path (run: uv pip install -e .)"
    )
    print(f"art-rl {info['version']}")
    print(f"  python:        {info['python']} ({info['python_executable']})")
    print(f"  checkout_root: {info['checkout_root']}")
    print(f"  torchtitan:    {tt['vendored_path']} ({tt_status})")
    vendored_resolved = str(Path(str(tt["vendored_path"])).resolve())
    if (
        tt["importable"]
        and tt["resolved_path"]
        and tt["resolved_path"] != vendored_resolved
    ):
        print(f"    resolved:    {tt['resolved_path']}")
    print("  extras:")
    extras = info["extras"]
    assert isinstance(extras, dict)
    for name, status in extras.items():
        assert isinstance(status, dict)
        if status["installed"]:
            detail = "installed"
        else:
            missing = status["missing"]
            assert isinstance(missing, list)
            detail = f"not installed (missing: {', '.join(missing)})"
        print(f"    {name:<15} {detail}")
    print("  env:")
    env_flags = info["env"]
    assert isinstance(env_flags, dict)
    for key, is_set in env_flags.items():
        print(f"    {key:<18} {'set' if is_set else 'unset'}")
    return 0


def _suite_invocation(repo_root: Path, suite: str) -> tuple[list[str], Path, bool]:
    """Return ``(pytest_targets, cwd, core_first)`` for a single CPU test suite."""
    if suite == "smoke":
        return (list(SMOKE_TEST_TARGETS), repo_root, False)
    if suite == "rl":
        return (["tests/rl"], repo_root, False)
    if suite == "evolve":
        return (
            ["evolve/tests", "evolve/test_rebench_test_sh_patch.py"],
            repo_root,
            False,
        )
    if suite == "tmax":
        targets = [
            *(
                str(p.relative_to(repo_root))
                for p in sorted((repo_root / "tmax").glob("test_*.py"))
            ),
            *(
                str(p.relative_to(repo_root))
                for p in sorted(
                    (repo_root / "backbone" / "torchtitan" / "tmax").glob("test_*.py")
                )
            ),
        ]
        return (targets, repo_root, False)
    if suite == "examples":
        return (["examples/math_tinker_free"], repo_root, False)
    if suite == "core":
        return (
            ["tests/unit_tests"],
            repo_root / "backbone" / "torchtitan" / "core",
            True,
        )
    raise ValueError(f"unknown test suite: {suite}")


def _is_explicit_pytest_target(repo_root: Path, arg: str) -> bool:
    if "::" in arg or arg.endswith(".py"):
        return True
    return (repo_root / arg).exists()


def _cmd_test(
    repo_root: Path, extra_args: list[str], parser: argparse.ArgumentParser
) -> int:
    args = list(extra_args)
    explicit_targets: list[str] | None = None
    suite = "rl"
    pytest_args: list[str] = []
    if not args:
        pass
    elif args[0] in TEST_SUITES:
        suite = args[0]
        pytest_args = _strip_leading_double_dash(args[1:])
    elif args[0] == "--":
        suite = "rl"
        pytest_args = args[1:]
    elif args[0].startswith("-"):
        suite = "rl"
        pytest_args = args
    elif _is_explicit_pytest_target(repo_root, args[0]):
        suite = ""
        explicit_targets = args
        pytest_args = []
    else:
        parser.error(
            f"unknown test suite {args[0]!r} (choose from: {', '.join(TEST_SUITES)})"
        )

    if not _has_package("pytest", "pytest"):
        print(
            "Error: 'pytest' is not installed.\n"
            "Install the dev extra to run CPU test suites:\n"
            '    uv pip install -e ".[dev]"',
            file=sys.stderr,
        )
        return 1

    if explicit_targets is not None:
        cmd = [sys.executable, "-m", "pytest", *explicit_targets]
        env = _build_env(repo_root, cpu_test_defaults=True)
        return _run_subprocess(cmd, cwd=repo_root, env=env)

    suites_to_run = (
        ("rl", "evolve", "tmax", "examples", "core") if suite == "all" else (suite,)
    )
    overall_rc = 0
    for name in suites_to_run:
        targets, cwd, core_first = _suite_invocation(repo_root, name)
        if not targets:
            print(
                f"[art-rl test] warning: no test targets found for suite {name!r}",
                file=sys.stderr,
            )
            continue
        if len(suites_to_run) > 1:
            print(f"\n=== art-rl test: {name} ===", flush=True)
        cmd = [sys.executable, "-m", "pytest", *targets, *pytest_args]
        env = _build_env(repo_root, core_first=core_first, cpu_test_defaults=True)
        rc = _run_subprocess(cmd, cwd=cwd, env=env)
        if rc != 0 and overall_rc == 0:
            overall_rc = rc
    return overall_rc


def _extract_root_arg(args: list[str]) -> tuple[Path | None, list[str]]:
    """Strip optional ``--root <dir>`` / ``--root=<dir>`` and return ``(root, rest)``."""
    root: Path | None = None
    rest: list[str] = []
    i = 0
    while i < len(args):
        arg = args[i]
        if arg == "--root" and i + 1 < len(args):
            root = Path(args[i + 1]).expanduser().resolve()
            i += 2
            continue
        if arg.startswith("--root="):
            value = arg.split("=", 1)[1]
            if value:
                root = Path(value).expanduser().resolve()
            i += 1
            continue
        rest.append(arg)
        i += 1
    return root, rest


def _cmd_evolve(repo_root: Path, extra_args: list[str]) -> int:
    script = repo_root / "evolve" / "run_loop.py"
    if not script.is_file():
        print(
            f"Error: evolve loop entry point not found at {script}.\n"
            "Run from a ART-RL checkout or install editable (`uv pip install -e .`).",
            file=sys.stderr,
        )
        return 1
    root_dir, forwarded = _extract_root_arg(_strip_leading_double_dash(extra_args))
    cmd = [sys.executable, str(script), *forwarded]
    env = _build_env(repo_root)
    if root_dir is not None:
        env["TRL_BASE"] = str(root_dir)
    if "--dry" in forwarded:
        env.setdefault("EVOLVE_REWRITE_BUDGET_SEC", "3600")
    return _run_subprocess(cmd, env=env)


def _cmd_tinker(
    repo_root: Path,
    subcommand: str | None,
    extra_args: list[str],
    parser: argparse.ArgumentParser,
) -> int:
    if subcommand is None:
        parser.print_help()
        return 0
    if not _has_package("tinker", "tinker"):
        print(
            "Error: the 'tinker' package is not installed.\n"
            "Install the Tinker extra (CPU / macOS compatible; no GPU wheels needed):\n"
            '    uv pip install -e ".[tinker]"',
            file=sys.stderr,
        )
        return 1
    module_name, _ = TINKER_SUBCOMMANDS[subcommand]
    cmd = [sys.executable, "-m", module_name, *_strip_leading_double_dash(extra_args)]
    env = _build_env(repo_root)
    return _run_subprocess(cmd, env=env)


def _cmd_eval(repo_root: Path, extra_args: list[str]) -> int:
    script = repo_root / "tmax" / "runbook" / "eval.sh"
    if not script.is_file():
        print(
            f"Error: evaluation script not found at {script}.\n"
            "Run from a ART-RL checkout or install editable (`uv pip install -e .`).",
            file=sys.stderr,
        )
        return 1
    cmd = ["bash", str(script), *_strip_leading_double_dash(extra_args)]
    return _run_subprocess(cmd)


def _cmd_train(repo_root: Path, extra_args: list[str]) -> int:
    missing_gpu = [name for name in ("monarch", "vllm") if not _has_package(name, name)]
    if missing_gpu:
        verb = "is" if len(missing_gpu) == 1 else "are"
        print(
            f"Error: full TorchTitan RL training requires {', '.join(missing_gpu)}, "
            f"which {verb} not installed in this environment.\n"
            "The Linux/CUDA GPU training environment is isolated under tmax/runbook/:\n"
            "  - Environment & lockfile: tmax/runbook/pyproject.toml, tmax/runbook/uv.lock\n"
            "  - Setup & launch guide:   tmax/runbook/README.md, tmax/runbook/repro_9b.sh\n"
            "For CPU / macOS cloud RL without local GPUs, try:\n"
            '    uv pip install -e ".[tinker]" && art-rl tinker smoke --dry-run',
            file=sys.stderr,
        )
        return 1
    cmd = [
        sys.executable,
        "-m",
        "backbone.torchtitan.rl.train",
        *_strip_leading_double_dash(extra_args),
    ]
    env = _build_env(repo_root)
    return _run_subprocess(cmd, env=env)


def _cmd_prepare_tb2(repo_root: Path, extra_args: list[str]) -> int:
    cmd = [
        sys.executable,
        "-m",
        "tmax.prepare_tb2_1_data",
        *_strip_leading_double_dash(extra_args),
    ]
    env = _build_env(repo_root)
    return _run_subprocess(cmd, env=env)


def _build_parser() -> tuple[
    argparse.ArgumentParser,
    argparse.ArgumentParser,
    argparse.ArgumentParser,
    argparse.ArgumentParser,
]:
    parser = argparse.ArgumentParser(
        prog="art-rl",
        description="ART-RL command-line interface (terminal-agent RL with an evolving task set).",
    )
    parser.add_argument(
        "-V", "--version", action="version", version=f"art-rl {__version__}"
    )

    subparsers = parser.add_subparsers(dest="command", metavar="<command>")

    info_parser = subparsers.add_parser(
        "info",
        help="Show version, checkout paths, installed extras, and API key status",
    )
    info_parser.add_argument(
        "--json", action="store_true", help="Emit machine-readable JSON"
    )

    test_parser = subparsers.add_parser(
        "test",
        usage="art-rl test [smoke|rl|evolve|tmax|examples|core|all] [pytest-args ...]",
        help="Run CPU pytest suites (use 'smoke' for bare .[dev]; default: rl)",
        description=(
            "Run ART-RL CPU pytest suites with PYTHONPATH auto-configured.\n"
            "Suites: smoke (zero-torch .[dev] sanity), rl (default), evolve, tmax, examples, core, all."
        ),
    )

    subparsers.add_parser(
        "evolve",
        add_help=False,
        help="Run the asynchronous task-evolution loop (supports --root <dir>)",
    )

    tinker_parser = subparsers.add_parser(
        "tinker",
        help="Run Tinker cloud LoRA RL commands (check, smoke, train, billing)",
    )
    tinker_sub = tinker_parser.add_subparsers(dest="tinker_cmd", metavar="<action>")
    for name, (_, help_text) in TINKER_SUBCOMMANDS.items():
        tinker_sub.add_parser(name, add_help=False, help=help_text)

    subparsers.add_parser(
        "eval",
        add_help=False,
        help="Evaluate a checkpoint on Terminal-Bench 2.1 (tmax/runbook/eval.sh)",
    )
    subparsers.add_parser(
        "train",
        add_help=False,
        help="Run full TorchTitan RL training (backbone.torchtitan.rl.train)",
    )
    subparsers.add_parser(
        "prepare-tb2",
        add_help=False,
        help="Build Terminal-Bench 2.x/4.x eval JSONL (tmax.prepare_tb2_1_data)",
    )

    return parser, info_parser, test_parser, tinker_parser


def main(argv: list[str] | None = None) -> int:
    """Entry point for the ``art-rl`` console script."""
    parser, info_parser, test_parser, tinker_parser = _build_parser()
    ns, extra = parser.parse_known_args(argv)

    if ns.command is None:
        parser.print_help()
        return 0

    repo_root = find_repo_root()

    if ns.command == "info":
        if extra:
            info_parser.error(f"unrecognized arguments: {' '.join(extra)}")
        return _cmd_info(repo_root, as_json=bool(ns.json))

    if ns.command == "test":
        return _cmd_test(repo_root, extra, test_parser)

    if ns.command == "evolve":
        return _cmd_evolve(repo_root, extra)

    if ns.command == "tinker":
        return _cmd_tinker(repo_root, ns.tinker_cmd, extra, tinker_parser)

    if ns.command == "eval":
        return _cmd_eval(repo_root, extra)

    if ns.command == "train":
        return _cmd_train(repo_root, extra)

    if ns.command == "prepare-tb2":
        return _cmd_prepare_tb2(repo_root, extra)

    parser.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
