# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""What importing a package pulls in, checked in a fresh interpreter (the test process itself has
the training stack loaded already).

- No module of evolve, tmax or harness loads the GPU training stack. Every non-test module is
  imported. A module whose import needs a third-party package that is not installed here is
  skipped, unless that package is one the test guards against: then the import itself is the
  violation, so the check holds where the GPU stack is not installed, as in the CPU CI job.
  One evolve script that already fails on its own flat import is left out.
- No tmax module and none of the evolve loop's entry modules load the sandbox SDK. Evolve
  tools that drive Daytona directly, such as daytona_revalidate.py, do by design.
- ``harness.generation`` imports nothing else from this repository and nothing heavy
  (``harness/__init__.py`` loads its subpackages lazily).
- Importing the backbone's types does not load the harness runtime (``harness.agents``,
  ``harness.sandbox``, or the sandbox SDK), which would otherwise run in every trainer and
  generator process.
"""

import importlib.util
import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]

GPU_STACK = (
    "torch",
    "vllm",
    "monarch",
    "torchstore",
    "transformers",
    "flashinfer",
    "triton",
    "tinker",
)
SANDBOX_SDK = ("daytona", "daytona_api_client", "aiohttp", "openai", "anthropic")
OURS = ("backbone", "harness", "tmax", "evolve")
# Pre-existing: this evolve script fails on its own flat import (layout).
KNOWN_BROKEN = {"evolve.observe_lineage"}
# The evolve loop's entry modules (the loop runs evolve/*.py with evolve/ on sys.path).
LOOP_ENTRY = (
    "evolve.evolve_ondella",
    "evolve.evolve_codex",
    "evolve.agent_sandbox",
    "evolve.task_package",
    "evolve.pack_to_dataset",
)


def _modules(package: str) -> list[str]:
    names = []
    for path in sorted((REPO / package).rglob("*.py")):
        rel = path.relative_to(REPO)
        if (
            "tests" in rel.parts
            or rel.name.startswith("test_")
            or rel.name == "conftest.py"
        ):
            continue
        name = ".".join(rel.with_suffix("").parts).removesuffix(".__init__")
        if name not in KNOWN_BROKEN:
            names.append(name)
    return names


def _import(modules, guarded=()) -> dict:
    """Import ``modules`` in a fresh interpreter; report what got loaded, what was skipped for a
    missing third-party package, and any other import error. A missing package in ``guarded``
    counts as an error: importing it at all is what the caller checks for."""
    code = textwrap.dedent(
        f"""
        import importlib, json, sys
        skipped, errors = [], {{}}
        for name in {list(modules)!r}:
            try:
                importlib.import_module(name)
            except ModuleNotFoundError as e:
                missing = (e.name or "").split(".")[0]
                if missing in {list(guarded)!r}:
                    errors[name] = repr(e)
                elif missing and missing not in {list(OURS)!r}:
                    skipped.append(name)
                else:
                    errors[name] = repr(e)
            except Exception as e:
                errors[name] = repr(e)
        print(json.dumps({{"loaded": sorted(sys.modules), "skipped": skipped, "errors": errors}}))
        """
    )
    env = dict(os.environ)
    # The repo and evolve/ first; keep the rest (e.g. core TorchTitan for the backbone).
    inherited = [p for p in env.get("PYTHONPATH", "").split(os.pathsep) if p]
    env["PYTHONPATH"] = os.pathsep.join([str(REPO), str(REPO / "evolve"), *inherited])
    env["CUDA_VISIBLE_DEVICES"] = ""
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env=env,
        timeout=600,
        cwd=REPO,
    )
    assert result.returncode == 0, result.stderr[-2000:]
    return json.loads(result.stdout.strip().splitlines()[-1])


def _roots(loaded, roots) -> list[str]:
    return sorted({name.split(".")[0] for name in loaded} & set(roots))


@pytest.mark.parametrize("package", ["harness", "tmax", "evolve"])
def test_no_module_loads_the_gpu_stack(package):
    report = _import(_modules(package), guarded=GPU_STACK)
    assert report["errors"] == {}
    assert _roots(report["loaded"], GPU_STACK) == []


def test_tmax_and_the_loop_entry_modules_load_no_sandbox_sdk():
    report = _import(
        _modules("tmax") + list(LOOP_ENTRY), guarded=GPU_STACK + SANDBOX_SDK
    )
    assert report["errors"] == {}
    assert _roots(report["loaded"], GPU_STACK + SANDBOX_SDK) == []


def test_harness_generation_imports_nothing_else():
    report = _import(["harness.generation"], guarded=GPU_STACK + SANDBOX_SDK)
    assert report["errors"] == {}
    assert report["skipped"] == []
    assert _roots(report["loaded"], OURS) == ["harness"]
    harness_modules = [
        name
        for name in report["loaded"]
        if name == "harness" or name.startswith("harness.")
    ]
    assert harness_modules == ["harness", "harness.generation"]
    assert _roots(report["loaded"], GPU_STACK + SANDBOX_SDK) == []


def test_backbone_types_do_not_load_harness_runtime():
    pytest.importorskip("torch")
    modules = ["backbone.torchtitan.rl.types"]
    if importlib.util.find_spec("renderers") is not None:
        modules.append("backbone.torchtitan.rl.rollout.types")
    report = _import(modules)
    assert report["errors"] == {}
    assert report["skipped"] == []
    # harness/__init__.py is lazy, so importing backbone types loads only harness +
    # harness.generation, never the harness runtime or sandbox SDK (openai comes from renderers,
    # and newer openai opportunistically imports aiohttp via httpx_aiohttp when present).
    harness_modules = [
        name
        for name in report["loaded"]
        if name == "harness" or name.startswith("harness.")
    ]
    assert harness_modules == ["harness", "harness.generation"]
    assert _roots(report["loaded"], ("daytona", "daytona_api_client")) == []
