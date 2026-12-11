# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""SWE_COMPACT_FINISHED_ROLLOUTS: a finished rollout waits for its group with
tuple token ids, and the group gets back exactly the lists it would have had."""

import asyncio
import copy
import gc

import pytest

from backbone.torchtitan.tmax import rollouter as tr
from backbone.torchtitan.rl.rollout.types import (
    Rollout,
    RolloutStatus,
    RolloutTurn,
    RolloutTurnID,
)


def _rollout() -> Rollout:
    turns = [
        RolloutTurn(
            rollout_id=RolloutTurnID(group_id=-1, rollout_id=0, turn_id=i),
            prompt_token_ids=list(range(1000, 1000 + 50 * (i + 1))),
            completion_token_ids=[5, 6, 7],
            completion_logprobs=[-0.5, -0.25, -0.125],
        )
        for i in range(3)
    ]
    return Rollout(group_id=-1, rollout_id=0, turns=turns, status=RolloutStatus.COMPLETED)


@pytest.mark.parametrize("compact", [False, True])
def test_group_gets_back_identical_turns(monkeypatch, compact):
    monkeypatch.setattr(tr, "_COMPACT_FINISHED", compact)
    original = _rollout()
    expected = copy.deepcopy(original)

    async def rollout():
        return original, True, 0, "submit", None

    result = asyncio.run(tr._compact_when_done(rollout()))
    kind = tuple if compact else list
    assert all(type(t.prompt_token_ids) is kind for t in result[0].turns)
    if compact:
        gc.collect()
        assert not gc.is_tracked(result[0].turns[0].prompt_token_ids)
    tr._expand_turns(result[0])
    assert result[0] == expected
    for turn in result[0].turns:
        assert type(turn.prompt_token_ids) is list
        assert type(turn.completion_token_ids) is list
        assert type(turn.completion_logprobs) is list
