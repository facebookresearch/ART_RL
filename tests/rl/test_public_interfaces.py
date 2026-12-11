# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""The seam modules (docs/INTERFACES.md) declare their public surface: every name in ``__all__``
exists, and every public name a module defines at top level is in its ``__all__``."""

import ast
import importlib

import pytest

# module -> third-party packages it needs (skipped, not failed, where they are missing)
SEAMS = {
    "harness.generation": (),
    "harness.sandbox.base": (),
    "harness.agents.spec": (),
    "tmax.harnesses": (),
    "tmax.layout": (),
    "tmax.evolution_metrics": (),
    "evolve.rewriter_agent": (),
    "backbone.torchtitan.rl.rollout.rollouter": ("renderers", "torchtitan"),
}
# A module's logger is not part of its interface.
NOT_INTERFACE = {"logger"}


def _import(module):
    for package in SEAMS[module]:
        pytest.importorskip(package)
    return importlib.import_module(module)


def _defined_public_names(mod) -> set[str]:
    tree = ast.parse(open(mod.__file__, encoding="utf-8").read())
    names = set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            names |= {t.id for t in targets if isinstance(t, ast.Name)}
    return {n for n in names if not n.startswith("_")} - NOT_INTERFACE


@pytest.mark.parametrize("module", sorted(SEAMS))
def test_declared_public_names_exist(module):
    mod = _import(module)
    assert mod.__all__, module
    assert [name for name in mod.__all__ if not hasattr(mod, name)] == []
    assert len(set(mod.__all__)) == len(mod.__all__)


@pytest.mark.parametrize("module", sorted(SEAMS))
def test_every_public_name_defined_is_declared(module):
    mod = _import(module)
    assert sorted(_defined_public_names(mod) - set(mod.__all__)) == []
