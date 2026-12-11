# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Checkpointed training data and resume journals from before the release layout name
their classes under torchtitan.experiments.rl, which is now upstream's own RL engine;
loading them must fail clearly instead of binding to upstream's classes."""

import dataclasses
import pickle

import pytest

from backbone.torchtitan.rl import legacy_pickle

# A protocol-2 pickle of an instance of torchtitan.experiments.rl.rollout.types.RolloutTurnID,
# written opcode by opcode so the test needs no such module: GLOBAL, EMPTY_TUPLE, NEWOBJ, STOP.
_LEGACY = b"\x80\x02ctorchtitan.experiments.rl.rollout.types\nRolloutTurnID\n)\x81."


@dataclasses.dataclass
class _Current:
    step: int


def test_current_objects_round_trip():
    data = pickle.dumps({"pending_inputs": [(1, _Current(step=4))], "schema_version": 1})
    assert legacy_pickle.loads(data)["pending_inputs"][0][1] == _Current(step=4)


def test_a_pre_layout_pickle_is_refused_by_name():
    with pytest.raises(pickle.UnpicklingError, match="torchtitan.experiments.rl.rollout.types"):
        legacy_pickle.loads(_LEGACY)


def test_torch_load_uses_the_same_guard(tmp_path):
    torch = pytest.importorskip("torch")
    ok = tmp_path / "ok.pt"
    torch.save({"batch": _Current(step=2)}, ok)
    assert torch.load(ok, weights_only=False, pickle_module=legacy_pickle)["batch"] == _Current(step=2)

    class _LegacyWriter:
        """A pickle_module for torch.save whose Pickler writes the legacy stream."""

        class Pickler:
            def __init__(self, file, protocol=None, **kwargs):
                self.file = file

            def dump(self, obj):
                self.file.write(_LEGACY)

    old = tmp_path / "old.pt"
    torch.save({}, old, pickle_module=_LegacyWriter)
    with pytest.raises(pickle.UnpicklingError, match="before the release layout"):
        torch.load(old, weights_only=False, pickle_module=legacy_pickle)
