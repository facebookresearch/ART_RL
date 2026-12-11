# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""A ``GenerateFn`` backed by a Tinker ``SamplingClient``, and the spend meter.

The tmax rollouter drives every agent turn through ``AnthropicAdapter.complete``,
which renders the conversation to token ids (TITO) and calls a ``GenerateFn``
with them. Pointing that seam at Tinker is all the harness needs: the agent
loop, the Daytona sandbox, grading, rollout records and evolution signals run
unchanged, and the captured turns carry the token ids and sampler logprobs the
Tinker loss takes.
"""

from __future__ import annotations

import asyncio
import dataclasses
import json
import threading
import time
from pathlib import Path

import tinker

from backbone.torchtitan.rl.types import Completion


@dataclasses.dataclass(frozen=True)
class Prices:
    """USD per 1M tokens for one Tinker base model."""

    prefill: float
    cached_prefill: float
    sample: float
    train: float
    source: str


# https://thinkingmachines.ai/tinker/pricing/ , read 2026-11-16 (rate card dated
# 2026-10-19): Qwen3.5-9B, 64K context.
QWEN35_9B = Prices(
    prefill=0.30,
    cached_prefill=0.06,
    sample=0.807,
    train=1.463,
    source="thinkingmachines.ai/tinker/pricing, rate card 2026-10-19, Qwen3.5-9B 64K",
)


class SpendMeter:
    """Running USD count of what this run makes Tinker bill, with a hard ceiling.

    Sampling is charged before each call at its worst case (the prompt, and
    ``max_tokens`` sampled), and the unused sample tokens are returned after,
    so concurrent calls cannot jointly overshoot. A prompt token is charged at
    the cached-prefill rate only when it repeats the same session's previous
    prompt + completion (the prefix the sampler can serve from its cache) and
    at the full rate otherwise; ``reconcile`` raises the count to Tinker's own
    billed figure whenever that is higher, so a cache miss cannot leave the
    meter low for longer than one billing poll. Every change is appended to
    ``path`` at most once a minute, and every refusal at once.
    """

    def __init__(self, prices: Prices, budget_usd: float, path: Path) -> None:
        self.prices = prices
        self.budget_usd = budget_usd
        self.path = path
        self.tokens = {"prefill": 0, "cached_prefill": 0, "sample": 0, "train": 0}
        self.billed_usd: float | None = None
        self.exhausted = asyncio.Event()
        self._lock = threading.Lock()
        self._last_write = 0.0

    def _usd(self, tokens: dict[str, int]) -> float:
        p = self.prices
        return (
            tokens.get("prefill", 0) * p.prefill
            + tokens.get("cached_prefill", 0) * p.cached_prefill
            + tokens.get("sample", 0) * p.sample
            + tokens.get("train", 0) * p.train
        ) / 1e6

    @property
    def spent_usd(self) -> float:
        own = self._usd(self.tokens)
        return own if self.billed_usd is None else max(own, self.billed_usd)

    def state(self) -> dict:
        return {
            "stamp": time.strftime("%Y%m%d-%H%M%SZ", time.gmtime()),
            **{f"{k}_tokens": v for k, v in self.tokens.items()},
            "meter_usd": round(self._usd(self.tokens), 4),
            "billed_usd": None if self.billed_usd is None else round(self.billed_usd, 4),
            "spent_usd": round(self.spent_usd, 4),
            "budget_usd": self.budget_usd,
            "exhausted": self.exhausted.is_set(),
        }

    def _write(self, force: bool = False) -> None:
        now = time.monotonic()
        if not force and now - self._last_write < 60:
            return
        self._last_write = now
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(self.state()) + "\n")

    def reserve(self, **tokens: int) -> bool:
        """Count ``tokens``; False (and nothing counted) when that would cross the budget."""
        with self._lock:
            if self.exhausted.is_set() or self.spent_usd + self._usd(tokens) > self.budget_usd:
                self.exhausted.set()
                self._write(force=True)
                return False
            for k, v in tokens.items():
                self.tokens[k] += v
            self._write()
            return True

    def refund(self, **tokens: int) -> None:
        with self._lock:
            for k, v in tokens.items():
                self.tokens[k] -= v

    def reconcile(self, billed_usd: float) -> None:
        with self._lock:
            self.billed_usd = billed_usd
            if self.spent_usd >= self.budget_usd:
                self.exhausted.set()
            self._write(force=True)

    def flush(self) -> None:
        with self._lock:
            self._write(force=True)


class TinkerGenerateFn:
    """``GenerateFn`` over the current Tinker sampling client.

    ``set_policy`` swaps in the client for new weights after each optimizer
    step; a turn already in flight finishes on the client it started with,
    and its ``Completion`` carries that client's policy version.

    When the meter refuses a call the run is over: this call never returns
    (the driver cancels every group, so no group ends on a truncated turn and
    neither trains nor emits an evolution signal from one).
    """

    def __init__(self, meter: SpendMeter) -> None:
        self.meter = meter
        self._client: tinker.SamplingClient | None = None
        self._version = 0
        self._prefix: dict[str, int] = {}
        self.calls = 0

    def set_policy(self, client: tinker.SamplingClient, version: int) -> None:
        self._client = client
        self._version = version

    async def __call__(
        self,
        prompt_token_ids: list[int],
        *,
        request_id: str,
        routing_session_id: str | None = None,
        sampling_config=None,
    ) -> Completion | None:
        if self._client is None:
            raise RuntimeError("TinkerGenerateFn has no sampling client")
        client, version = self._client, self._version
        max_tokens = sampling_config.max_tokens
        session = routing_session_id or request_id
        cached = min(self._prefix.get(session, 0), len(prompt_token_ids))
        if not self.meter.reserve(
            prefill=len(prompt_token_ids) - cached, cached_prefill=cached, sample=max_tokens
        ):
            await asyncio.Event().wait()  # cancelled by the driver
        params = tinker.SamplingParams(
            max_tokens=max_tokens,
            temperature=sampling_config.temperature,
            top_p=sampling_config.top_p,
            seed=sampling_config.seed,
            stop=list(sampling_config.stop_token_ids or []) or None,
        )
        self.calls += 1
        try:
            response = await client.sample(
                prompt=tinker.ModelInput.from_ints(list(prompt_token_ids)),
                num_samples=1,
                sampling_params=params,
            )
        except BaseException:
            self.meter.refund(sample=max_tokens)
            raise
        seq = response.sequences[0]
        tokens = list(seq.tokens)
        self.meter.refund(sample=max_tokens - len(tokens))
        self._prefix[session] = len(prompt_token_ids) + len(tokens)
        return Completion(
            min_policy_version=version,
            max_policy_version=version,
            request_id=request_id,
            token_ids=tokens,
            token_logprobs=[float(x) for x in seq.logprobs],
            finish_reason="length" if seq.stop_reason == "length" else "stop",
        )

    def forget(self, session: str) -> None:
        self._prefix.pop(session, None)


async def wait(future):
    """Await a Tinker ``APIFuture`` (or anything with ``.result()``) off the loop."""
    if hasattr(future, "__await__"):
        return await future
    return await asyncio.to_thread(future.result)
