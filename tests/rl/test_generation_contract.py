# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""The generation contract lives in ``harness.generation``. The backbone modules that used to
define it re-export the same objects. ``Completion``, ``SamplerTopK`` and ``GenerateFn`` keep
their pre-move module path, so pickles name them exactly as before and ``typing.get_type_hints``
resolves as before. ``SamplingConfig``, a config class, keeps its source findable for
``--help``; old pickles of it still load."""

import inspect
import pickle
import typing

import pytest

import harness.generation as g

PRE_MOVE_MODULES = {
    "Completion": "backbone.torchtitan.rl.types",
    "SamplerTopK": "backbone.torchtitan.rl.types",
    "GenerateFn": "backbone.torchtitan.rl.rollout.types",
}
SAMPLING_FIELD_HELP = (
    "Sampling temperature",
    "Nucleus sampling threshold",
    "Maximum number of tokens to generate per completion",
    "Per-request RNG seed",
    "Renderer role-boundary stop tokens",
    "top-k logprobs at every generated position",
)


def test_public_exports():
    assert g.__all__ == ["Completion", "GenerateFn", "SamplerTopK", "SamplingConfig"]
    assert all(hasattr(g, name) for name in g.__all__)


@pytest.mark.parametrize("name", sorted(PRE_MOVE_MODULES))
def test_classes_keep_their_pre_move_module_paths(name):
    assert getattr(g, name).__module__ == PRE_MOVE_MODULES[name]


def test_rl_types_reexports_the_same_objects():
    pytest.importorskip("torch")
    from backbone.torchtitan.rl import types as rl_types

    assert rl_types.Completion is g.Completion
    assert rl_types.SamplerTopK is g.SamplerTopK


def test_rollout_types_reexports_the_same_objects():
    pytest.importorskip("renderers")
    from backbone.torchtitan.rl.rollout import types as rollout_types

    assert rollout_types.GenerateFn is g.GenerateFn
    assert rollout_types.Completion is g.Completion


def test_pickles_name_the_pre_move_module():
    torch = pytest.importorskip("torch")
    from backbone.torchtitan.rl import legacy_pickle

    topk = g.SamplerTopK.empty_rows(2, 3)
    completion = g.Completion(
        min_policy_version=1,
        max_policy_version=2,
        request_id="r0",
        token_ids=[12, 9],
        token_logprobs=[-0.2, -1.1],
        finish_reason="stop",
        topk=topk,
    )
    data = pickle.dumps(completion, protocol=2)
    assert b"cbackbone.torchtitan.rl.types\nCompletion\n" in data
    assert b"cbackbone.torchtitan.rl.types\nSamplerTopK\n" in data
    assert b"harness" not in data
    loaded = legacy_pickle.loads(data)
    assert type(loaded) is g.Completion
    assert (loaded.request_id, loaded.token_ids, loaded.token_logprobs) == ("r0", [12, 9], [-0.2, -1.1])
    assert torch.equal(loaded.topk.token_ids, topk.token_ids)


def test_sampling_config_help_keeps_its_field_descriptions(capsys, monkeypatch):
    """tyro reads a config field's description from the class source, which ``inspect`` finds
    through ``__module__``: a pinned path would leave ``--generator.sampling.*`` undescribed."""
    assert g.SamplingConfig.__module__ == "harness.generation"
    assert "Sampling temperature. 0.0 = greedy" in inspect.getsource(g.SamplingConfig)
    tyro = pytest.importorskip("tyro")
    monkeypatch.setenv("COLUMNS", "200")
    with pytest.raises(SystemExit):
        tyro.cli(g.SamplingConfig, args=["--help"])
    captured = capsys.readouterr()
    for text in SAMPLING_FIELD_HELP:
        assert text in captured.out + captured.err, text


def test_old_sampling_config_pickles_still_load():
    pytest.importorskip("vllm")
    from backbone.torchtitan.rl import legacy_pickle
    from backbone.torchtitan.rl.actors import generator

    assert generator.SamplingConfig is g.SamplingConfig
    sampling = g.SamplingConfig(temperature=0.5, stop_token_ids=[7])
    data = pickle.dumps(sampling, protocol=2)
    assert b"charness.generation\nSamplingConfig\n" in data
    # A pickle written before the move names the generator module.
    old = data.replace(
        b"charness.generation\nSamplingConfig\n",
        b"cbackbone.torchtitan.rl.actors.generator\nSamplingConfig\n",
    )
    for payload in (data, old):
        loaded = legacy_pickle.loads(payload)
        assert type(loaded) is g.SamplingConfig and loaded == sampling


def test_type_hints_resolve_in_the_pre_move_module():
    torch = pytest.importorskip("torch")
    import backbone.torchtitan.rl.types  # noqa: F401  (the module the hints resolve in)
    from backbone.torchtitan.rl.observability.metrics import Metric

    assert typing.get_type_hints(g.SamplerTopK)["token_ids"] is torch.Tensor
    assert typing.get_type_hints(g.Completion)["metrics"] == list[Metric]
