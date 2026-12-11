# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""SWE_ADAPTER_COMPACT_TURNS: an open session keeps captured ids as tuples, and
finish_session hands back exactly the turns it would have without the switch."""

import asyncio
import gc

import pytest

pytest.importorskip("renderers")

from harness.adapters import anthropic  # noqa: E402


def _turn(n: int) -> anthropic.CapturedTurn:
    return anthropic.CapturedTurn(
        prompt_token_ids=list(range(1000, 1000 + n)),
        completion_token_ids=[7, 8, 9],
        completion_logprobs=[-0.1, -0.2, -0.3],
        min_policy_version=0,
        max_policy_version=0,
        finish_reason="stop",
        extends_previous=n > 5,
    )


def _finish(turns) -> list:
    adapter = anthropic.AnthropicAdapter(renderer=None)
    adapter.open_session("s", generate_fn=None, sampling=None)
    for turn in turns:
        adapter.store["s"].turns.append(anthropic._store_turn(turn))
    stored = list(adapter.store["s"].turns)
    return stored, asyncio.run(adapter.finish_session("s"))


@pytest.mark.parametrize("compact", [False, True])
def test_finish_session_returns_the_same_turns(monkeypatch, compact):
    monkeypatch.setattr(anthropic, "_COMPACT_TURNS", compact)
    turns = [_turn(5), _turn(10)]
    stored, finished = _finish(turns)
    assert finished == turns
    for turn in finished:
        assert type(turn.prompt_token_ids) is list
        assert type(turn.completion_token_ids) is list
        assert type(turn.completion_logprobs) is list
    kind = tuple if compact else list
    assert all(type(t.prompt_token_ids) is kind for t in stored)


def test_compact_ids_are_not_walked_by_the_collector(monkeypatch):
    monkeypatch.setattr(anthropic, "_COMPACT_TURNS", True)
    stored = anthropic._store_turn(_turn(5000))
    gc.collect()
    assert not gc.is_tracked(stored.prompt_token_ids)
    assert gc.is_tracked(_turn(5).prompt_token_ids)
