# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""The policy model: Inkling 2 Mini on Tinker's free tier, its chat format, and sampling.

Every Tinker call in this example goes through ``require_free`` first, so a typo in a
model ID fails before it can reach a paid model. The chat format is ``tml_renderers``'
``Inkling2`` renderer: a prompt is one user message, and a completion parses into the
model's thinking and its visible answer; the answer text is what gets graded.
"""

from __future__ import annotations

import asyncio
import dataclasses

FREE_MODEL = "thinkingmachines/Inkling-2-Mini:peft:65536:free"
FREE_CONTEXT = 65536


def require_free(model: str) -> str:
    """``model`` when it is a free-tier Tinker ID; anything else is refused."""
    if not model.endswith(":free"):
        raise SystemExit(
            f"refusing model {model!r}: this example runs only on Tinker's free tier "
            f"(a model ID ending in ':free', such as {FREE_MODEL})"
        )
    return model


@dataclasses.dataclass
class Attempt:
    """One sampled completion: its tokens, the sampler's logprobs, and the parsed answer text."""

    tokens: list[int]
    logprobs: list[float]
    answer_text: str
    thinking_chars: int
    stop_reason: str
    parse_error: str | None = None


class Chat:
    """Renders a problem to prompt tokens and parses a completion back to text."""

    def __init__(self, effort: float | None = None) -> None:
        from tml_renderers import renderers

        self.renderer = renderers.Inkling2(effort=effort)
        self.tokenizer = self.renderer.tokenizer

    def render(self, user_text: str):
        """(prompt token ids, parser) for a single user message."""
        from tml_renderers import chat

        msgs = chat.OpenAIMessage.from_openai_chat_dicts(
            [{"role": "user", "content": user_text}]
        )
        spans, parser = self.renderer.render_for_completion(msgs)
        return [t for s in spans for t in s.span.tokens], parser

    def stop(self) -> list[int]:
        return list(self.renderer.stop())

    @staticmethod
    def parse(parser, tokens: list[int]) -> tuple[str, int, str | None]:
        """(visible answer text, thinking length in chars, parse error or None)."""
        from tml_renderers import chat

        try:
            msgs = list(parser.parse_tokens(list(tokens)))
            err = None
        except ValueError as e:  # a truncated or malformed completion
            msgs = list(getattr(e, "completed_messages", []) or [])
            err = type(e).__name__
        text, thinking = [], 0
        for m in msgs:
            c = m.content
            if isinstance(c, chat.Text):
                text.append(c.text)
            elif isinstance(c, chat.Thinking):
                thinking += len(c.text)
        return "\n".join(text), thinking, err


class Sampler:
    """Samples ``n`` completions of one prompt, at most ``concurrency`` requests in flight.

    ``meter`` is the Tinker backbone's ``SpendMeter``; on the free tier its prices are zero,
    so it serves as the run's token counter.
    """

    def __init__(self, chat_: Chat, concurrency: int, meter=None) -> None:
        self.chat = chat_
        self.sem = asyncio.Semaphore(concurrency)
        self.meter = meter
        self.client = None
        self.version = 0

    def set_client(self, client, version: int) -> None:
        self.client, self.version = client, version

    async def sample(
        self,
        user_text: str,
        n: int,
        *,
        max_tokens: int,
        temperature: float = 1.0,
        client=None,
    ) -> list[Attempt]:
        import tinker

        client = client or self.client
        ids, parser = self.chat.render(user_text)
        max_tokens = min(max_tokens, FREE_CONTEXT - len(ids) - 1)
        params = tinker.SamplingParams(
            max_tokens=max_tokens, temperature=temperature, stop=self.chat.stop()
        )
        async with self.sem:
            resp = await client.sample(
                prompt=tinker.ModelInput.from_ints(ids),
                num_samples=n,
                sampling_params=params,
            )
        out = []
        for seq in resp.sequences:
            toks = list(seq.tokens)
            text, thinking, err = self.chat.parse(parser, toks)
            out.append(
                Attempt(
                    tokens=toks,
                    logprobs=[float(x) for x in (seq.logprobs or [0.0] * len(toks))],
                    answer_text=text,
                    thinking_chars=thinking,
                    stop_reason=str(seq.stop_reason),
                    parse_error=err,
                )
            )
        if self.meter is not None:
            self.meter.reserve(
                prefill=len(ids) * n, sample=sum(len(a.tokens) for a in out)
            )
        return out
