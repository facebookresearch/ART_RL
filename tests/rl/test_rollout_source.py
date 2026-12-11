# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""``RolloutSource`` is the seam between a trainer and a rollouter: every rollouter in the tree
satisfies it with compatible signatures, and a plain object with those methods does too.

The module imports ``renderers`` (through the rollouter), so these tests skip where it is not
installed, as in the CPU CI job."""

import ast
import importlib
import inspect
from pathlib import Path

import pytest

pytest.importorskip("renderers")
pytest.importorskip("torchtitan")

from backbone.torchtitan.rl.rollout.rollouter import Rollouter, RolloutSource  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
MEMBERS = [
    name
    for name, fn in inspect.getmembers(RolloutSource, inspect.isfunction)
    if not name.startswith("_")
]


def _rollouter_modules() -> dict[str, set[str]]:
    """Module -> names of the classes in it whose bases include a ``...Rollouter``, read from
    the source, so a rollouter in a module nothing imports yet is found too."""
    found = {}
    for path in sorted((REPO / "backbone").rglob("*.py")):
        rel = path.relative_to(REPO)
        if "upstream" in rel.parts or "tests" in rel.parts or rel.name.startswith("test_"):
            continue
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.ClassDef) and any(
                ast.unparse(base).split(".")[-1].endswith("Rollouter") for base in node.bases
            ):
                found.setdefault(".".join(rel.with_suffix("").parts), set()).add(node.name)
    return found


def _rollouters() -> list[type]:
    for module in _rollouter_modules():
        importlib.import_module(module)
    found, todo = [], [Rollouter]
    while todo:
        cls = todo.pop()
        found.append(cls)
        todo.extend(cls.__subclasses__())
    return sorted(set(found), key=lambda c: c.__qualname__)


def _check_compatible(proto_fn, impl_fn) -> None:
    assert inspect.iscoroutinefunction(proto_fn) == inspect.iscoroutinefunction(impl_fn)
    proto = [p for p in inspect.signature(proto_fn).parameters.values() if p.name != "self"]
    impl = {p.name: p for p in inspect.signature(impl_fn).parameters.values() if p.name != "self"}
    # Positional arguments arrive by position: the implementation's come first and in the same order.
    positional = (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    proto_positional = [p.name for p in proto if p.kind in positional]
    impl_positional = [name for name, q in impl.items() if q.kind in positional]
    assert impl_positional[: len(proto_positional)] == proto_positional
    for p in proto:
        q = impl.get(p.name)
        assert q is not None, p.name
        assert q.kind == p.kind, p.name
        assert (p.default is inspect.Parameter.empty) or (q.default is not inspect.Parameter.empty), p.name
    for name, q in impl.items():
        if name not in {p.name for p in proto}:
            # Extra parameters must be optional, so a trainer can keep calling with the protocol's.
            assert q.default is not inspect.Parameter.empty or q.kind in (
                inspect.Parameter.VAR_POSITIONAL,
                inspect.Parameter.VAR_KEYWORD,
            ), name


def test_the_protocol_names_the_methods_the_trainers_call():
    assert sorted(MEMBERS) == sorted(
        [
            "run_group_rollouts",
            "get_training_sample",
            "drain_training_data_events",
            "training_data_state_dict",
            "load_training_data_state_dict",
            "get_validation_sample",
            "validation_sample_from_row",
        ]
    )


def test_every_rollouter_satisfies_the_protocol():
    rollouters = _rollouters()
    names = {c.__name__ for c in rollouters}
    assert names >= {"Rollouter", "TMaxRollouter", "AlphabetSortRollouter"}
    assert names >= set().union(*_rollouter_modules().values())
    for cls in rollouters:
        assert issubclass(cls, RolloutSource), cls.__qualname__
        for name in MEMBERS:
            _check_compatible(getattr(RolloutSource, name), getattr(cls, name))


def test_a_plain_object_with_the_methods_is_a_rollout_source():
    class Fake:
        async def run_group_rollouts(self, *, generate_fn, sample, group_id, group_size, sampling, renderer):
            return None

        def get_training_sample(self):
            return {}

        def drain_training_data_events(self):
            return []

        def training_data_state_dict(self):
            return {}

        def load_training_data_state_dict(self, state):
            return None

        def get_validation_sample(self):
            return {}

        def validation_sample_from_row(self, row, *, source=""):
            return row

    class Partial:
        def get_training_sample(self):
            return {}

    assert isinstance(Fake(), RolloutSource)
    assert not isinstance(Partial(), RolloutSource)
