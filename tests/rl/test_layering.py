# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Which package imports which, read from the source, so an import inside a function counts too.

A flat import counts as well: a script that puts a sibling package on ``sys.path`` imports its
modules by their bare names (``import pack_to_dataset``), and 41 evolve scripts import their own
siblings that way. A bare name that is not in the standard library and names a file or directory
in another package's tree is an import of that package.

The layering runs evolve -> tmax -> harness, and none of the three packages imports the backbone
at run time. Every exception is pinned below, with the reason it is still there:

- ``tmax`` imports ``evolve`` in three places. ``prepare_rts_data.py`` is hashed into the sandbox
  reuse digest (``_HARNESS_FILES`` in ``evolve/agent_sandbox.py``), and ``new_root.py`` imports
  ``pack_to_dataset``, which is hashed too and imports its own siblings flat, so it has to be
  imported with ``evolve/`` on ``sys.path``. Editing a hashed file invalidates every reuse cache;
  these move the next time that digest changes for a reason of its own.
- Two offline runbook tools convert a checkpoint with core TorchTitan's own script, which
  lives under ``backbone/torchtitan/core/scripts``. Neither runs in a trainer or a rollout.
  That bare name is listed explicitly because the tools put ``backbone/torchtitan/core`` on
  ``sys.path`` and import ``scripts.*`` flat.
"""

import ast
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
# Our packages, and the tree a flat import of one of their modules resolves in.
TREES = {
    "harness": REPO / "harness",
    "tmax": REPO / "tmax",
    "evolve": REPO / "evolve",
}
# Bare names that belong to core TorchTitan (backbone/torchtitan/core).
CORE_FLAT = {"scripts"}
# tmax -> evolve, with why each is still here. "digest:<path>" means that file is hashed into
# the sandbox reuse digest, so editing it would invalidate every reuse cache.
TMAX_TO_EVOLVE = {
    (
        "tmax/prepare_rts_data.py",
        "evolve.derive_sizing",
    ): "digest:tmax/prepare_rts_data.py",
    ("tmax/new_root.py", "evolve.pack_to_dataset"): "digest:evolve/pack_to_dataset.py",
    ("tmax/new_root.py", "evolve.preprocessing"): (
        "new_root.py drives evolve's preprocessing packaging, beside pack_to_dataset"
    ),
}
TMAX_TO_BACKBONE = {
    ("tmax/hf_upload.py", "backbone.scripts.checkpoint_conversion.convert_to_hf"),
    (
        "tmax/runbook/ckpt_export.py",
        "backbone.scripts.checkpoint_conversion.convert_to_hf",
    ),
}


def _is_type_checking(test: ast.expr) -> bool:
    return (isinstance(test, ast.Name) and test.id == "TYPE_CHECKING") or (
        isinstance(test, ast.Attribute)
        and test.attr == "TYPE_CHECKING"
        and isinstance(test.value, ast.Name)
        and test.value.id == "typing"
    )


def _owner(package: str, module: str) -> str:
    """The package ``module`` belongs to, as written or as a flat name, else ""."""
    head = module.split(".")[0]
    if head in TREES or head == "backbone":
        return head
    if head in CORE_FLAT:
        return "backbone"
    if head in sys.stdlib_module_names:
        return ""
    # A flat name is the package's own module where it has one; only then a sibling's.
    for owner in [package, *TREES]:
        tree = TREES.get(owner)
        if tree is not None and (
            (tree / f"{head}.py").is_file() or (tree / head).is_dir()
        ):
            return owner
    return ""


def _string_import(node: ast.Call) -> str | None:
    """The module named by ``importlib.import_module("x")`` or ``__import__("x")``."""
    func = node.func
    name = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", "")
    if name not in ("import_module", "__import__") or not node.args:
        return None
    first = node.args[0]
    return (
        first.value
        if isinstance(first, ast.Constant) and isinstance(first.value, str)
        else None
    )


def _imports(package: str) -> set[tuple[str, str, str, bool]]:
    """(file, owning package, module as written, type_only) for the package's non-test files."""
    paths = [
        path
        for path in sorted(TREES[package].rglob("*.py"))
        if not {"tests"} & set(path.relative_to(REPO).parts)
        and not path.name.startswith("test_")
        and path.name != "conftest.py"
    ]
    assert paths, package
    found = set()
    for path in paths:
        rel = path.relative_to(REPO).as_posix()
        tree = ast.parse(path.read_text(encoding="utf-8"))
        type_only = {
            id(sub)
            for node in ast.walk(tree)
            if isinstance(node, ast.If) and _is_type_checking(node.test)
            for child in node.body
            for sub in ast.walk(child)
        }
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                modules = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                modules = [node.module]
            elif isinstance(node, ast.Call) and (named := _string_import(node)):
                modules = [named]
            else:
                continue
            for module in modules:
                owner = _owner(package, module)
                if owner and owner != package:
                    head = module.split(".")[0]
                    dotted = (
                        module
                        if head in TREES or head == "backbone"
                        else f"{owner}.{module}"
                    )
                    found.add((rel, owner, dotted, id(node) in type_only))
    return found


def _into(
    package: str, target: str, *, type_only: bool | None = None
) -> set[tuple[str, str]]:
    return {
        (path, dotted)
        for path, owner, dotted, is_type_only in _imports(package)
        if owner == target and (type_only is None or is_type_only == type_only)
    }


def test_tmax_imports_evolve_only_where_it_is_pinned():
    assert _into("tmax", "evolve") == set(TMAX_TO_EVOLVE)


def test_every_digest_reason_names_a_hashed_file():
    tree = ast.parse((REPO / "evolve/agent_sandbox.py").read_text(encoding="utf-8"))
    hashed = next(
        ast.literal_eval(node.value)
        for node in tree.body
        if isinstance(node, ast.Assign)
        and any(
            isinstance(t, ast.Name) and t.id == "_HARNESS_FILES" for t in node.targets
        )
    )
    # The digest names each file relative to evolve/, so tmax's are ../tmax/<name>.
    reasons = [
        r.removeprefix("digest:")
        for r in TMAX_TO_EVOLVE.values()
        if r.startswith("digest:")
    ]
    assert reasons
    for path in reasons:
        assert path.removeprefix("evolve/") in hashed or f"../{path}" in hashed, path


def test_harness_imports_neither_tmax_nor_evolve():
    assert _into("harness", "tmax") | _into("harness", "evolve") == set()


def test_harness_generation_imports_nothing_of_ours_at_run_time():
    path = REPO / "harness/generation.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    type_only = {
        id(sub)
        for node in ast.walk(tree)
        if isinstance(node, ast.If) and _is_type_checking(node.test)
        for child in node.body
        for sub in ast.walk(child)
    }
    ours = set(TREES) | {"backbone"} | CORE_FLAT
    found = set()
    for node in ast.walk(tree):
        if id(node) in type_only:
            continue
        if isinstance(node, ast.Import):
            modules = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            if node.level > 0:
                found.add(f".{node.module or ''}")
                continue
            modules = [node.module] if node.module else []
        elif isinstance(node, ast.Call) and (named := _string_import(node)):
            modules = [named]
        else:
            continue
        for module in modules:
            if module.split(".")[0] in ours or _owner("harness", module):
                found.add(module)
    assert found == set()


def test_only_the_runbook_tools_reach_the_backbone_at_run_time():
    for package in ("harness", "evolve"):
        assert _into(package, "backbone", type_only=False) == set(), package
    assert _into("tmax", "backbone", type_only=False) == TMAX_TO_BACKBONE
