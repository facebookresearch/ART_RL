# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import copy
import dataclasses
import pickle

from backbone.torchtitan.rl.examples.swe_r2e.data import SWER2ESample


def _pickled_sample() -> SWER2ESample:
    return SWER2ESample(
        instance_id="repo-1",
        image="example/image",
        workdir="/testbed",
        problem_statement="fix it",
        r2e={"test_file_names": ["t.py"]},
        pre_commands=["pip install -e ."],
    )


def _all_fields(sample: SWER2ESample) -> dict:
    return {f.name: getattr(sample, f.name) for f in dataclasses.fields(sample)}


def _unpickle_state(state) -> SWER2ESample:
    """A SWER2ESample restored from ``state`` the way unpickling hands it over."""
    restored = SWER2ESample.__new__(SWER2ESample)
    restored.__setstate__(state)
    return restored


def test_sample_pickles_by_field_name_and_round_trips() -> None:
    sample = _pickled_sample()
    assert sample.__getstate__() == _all_fields(sample)
    for restored in (
        pickle.loads(pickle.dumps(sample)),
        copy.copy(sample),
        copy.deepcopy(sample),
    ):
        assert _all_fields(restored) == _all_fields(sample)


def test_sample_restores_a_legacy_positional_pickle() -> None:
    sample = _pickled_sample()
    values = list(_all_fields(sample).values())
    assert _all_fields(_unpickle_state(values)) == _all_fields(sample)
    # A shorter legacy list leaves the trailing fields at their defaults.
    restored = _unpickle_state(values[:-1])
    assert restored.pre_commands is None
    assert restored.r2e == {"test_file_names": ["t.py"]}


def test_sample_restores_a_dict_pickle_missing_newer_fields() -> None:
    state = _all_fields(_pickled_sample())
    del state["r2e"], state["pre_commands"]
    restored = _unpickle_state(state)
    assert (restored.r2e, restored.pre_commands) == ({}, None)
    assert restored.workdir == "/testbed"


def test_sample_ignores_an_unknown_field_in_a_dict_pickle() -> None:
    sample = _pickled_sample()
    restored = _unpickle_state({**_all_fields(sample), "retired_field": 7})
    assert _all_fields(restored) == _all_fields(sample)
    assert not hasattr(restored, "retired_field")


def test_sample_restores_by_name_from_a_pickle_in_another_field_order(
    monkeypatch,
) -> None:
    sample = _pickled_sample()
    reordered = dict(reversed(list(_all_fields(sample).items())))
    monkeypatch.setattr(SWER2ESample, "__getstate__", lambda self: reordered)
    blob = pickle.dumps(sample)
    monkeypatch.undo()
    assert _all_fields(pickle.loads(blob)) == _all_fields(sample)
