# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from importlib import import_module

import pytest


@pytest.mark.parametrize(
    "package,source,names",
    [
        (
            "backbone.torchtitan.rl",
            "backbone.torchtitan.rl.models.vllm_registry",
            ["register_to_vllm"],
        ),
        (
            "backbone.torchtitan.rl",
            "backbone.torchtitan.rl.models.vllm_wrapper",
            ["VLLMModelWrapper"],
        ),
        ("harness", "harness.adapters", ["AnthropicAdapter", "CapturedTurn"]),
        (
            "backbone.torchtitan.tmax",
            "backbone.torchtitan.tmax.data",
            ["TMaxDataset", "TMaxSample"],
        ),
        ("backbone.torchtitan.tmax", "backbone.torchtitan.tmax.env", ["TMaxEnv"]),
        (
            "backbone.torchtitan.tmax",
            "backbone.torchtitan.tmax.rollouter",
            ["TMaxRollouter"],
        ),
        ("backbone.torchtitan.tmax", "backbone.torchtitan.tmax.rubric", ["RewardTMax"]),
    ],
)
def test_public_exports_keep_the_original_objects(package, source, names):
    if source == "backbone.torchtitan.rl.models.vllm_wrapper":
        pytest.importorskip("vllm")
    exported = import_module(package)
    original = import_module(source)
    for name in names:
        assert getattr(exported, name) is getattr(original, name)
        assert exported.__dict__[name] is getattr(original, name)
    with pytest.raises(AttributeError):
        exported.unknown_public_export
