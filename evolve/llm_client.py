# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""The OpenAI-compatible chat client the rewrite loop and its tools share.

The rewrite loop reads the API key (_api_key, for the remote-API refusal route)
and the reasoning effort from here, and prices a rewrite with USAGE and
usage_since. The SYNTH_* names are the environment variables profiles already
set (SYNTH_ENV_FILE, SYNTH_EFFORT, ...).
"""
from __future__ import annotations

import os
import pathlib
import re
import time

# The key is regional: api.openai.com answers 401 with "incorrect regional
# hostname" and names this one.
API_BASE = os.environ.get("SYNTH_API_BASE", "https://us.api.openai.com/v1")
MODEL = os.environ.get("SYNTH_MODEL", "gpt-5.6-sol")
# Reasoning effort for every call. Default medium.
#
# This was high, chosen when the tradeoff was quality against latency. It is
# now quality against cost, and the cost is not linear: an agent session pays
# to re-read its whole context every turn, so the thinking a turn emits is
# billed once as output and again on every turn after it. Measured on one
# rewrite (agent session, 360 turns): thinking was 54k of the 152k context it
# ended with, the largest single component. Lower effort also consolidates
# tool calls, and turns are what the quadratic is in.
#
# Raise it back per-run with SYNTH_EFFORT=high for work where a rejected
# result costs more than the tokens saved.
EFFORT = os.environ.get("SYNTH_EFFORT", "medium")
ENV_FILE = pathlib.Path(
    os.environ.get(
        "SYNTH_ENV_FILE", str(pathlib.Path.home() / ".config/art-rl/synth.env")
    )
)


def _api_key() -> str:
    key = os.environ.get("OPENAI_API_KEY")
    if key:
        return key.strip()
    if ENV_FILE.exists():
        m = re.search(r"^OPENAI_API_KEY=(.+)$", ENV_FILE.read_text(), re.M)
        if m:
            return m.group(1).strip()
    raise SystemExit("no OPENAI_API_KEY in environment or env file")


# What every call so far has cost, in tokens; a caller prices one task with
# usage_since(mark) around it.
USAGE = {
    "calls": 0,
    "prompt_tokens": 0,
    "completion_tokens": 0,
    "reasoning_tokens": 0,
    "cached_tokens": 0,
}
# What actually billed, which is not what was asked for: `gpt-5.6` is an alias
# and resolves to `gpt-5.6-sol`, the most expensive tier of three that span 25x.
# A run priced against the name in the config would be pricing the wrong model,
# and an alias can be repointed without anything here changing.
BILLED_MODELS: set[str] = set()


def usage_since(mark: dict | None = None) -> dict:
    """Tokens spent since a mark, so a caller can price one task."""
    mark = mark or {}
    out = {k: USAGE[k] - mark.get(k, 0) for k in USAGE}
    out["models"] = sorted(BILLED_MODELS)
    return out


class _EmptyContent(Exception):
    pass


_CLIENT = None


def _client():
    # Use the OpenAI SDK rather than raw urllib: some OpenAI-compatible endpoints
    # answer a 307 that raw urllib will not re-POST, and the SDK follows it. Lazy
    # so importing this module stays cheap.
    global _CLIENT
    if _CLIENT is None:
        from openai import OpenAI

        # Bound the wait. The SDK defaults to read=600s with max_retries=2,
        # and chat() wraps that in its own retries=4, so one unlucky call can
        # block for 600 x 3 x 4 = 2 hours. run_round waits on as_completed over
        # every future, so a handful of those stall the whole round: measured
        # on 2026-09-01, the loop sat 4.5h at rounds=0 with 11 sockets
        # ESTAB and idle. A healthy effort=high call answers in ~7s, so 180s is
        # already 25x headroom; one SDK retry keeps a genuine blip recoverable
        # while capping the worst case at 180 x 2 x 4 = 24 min.
        _CLIENT = OpenAI(
            api_key=_api_key(),
            base_url=API_BASE,
            timeout=float(os.environ.get("SYNTH_TIMEOUT_SEC", "180")),
            max_retries=int(os.environ.get("SYNTH_MAX_RETRIES", "1")),
        )
    return _CLIENT


def chat_response(
    messages: list[dict],
    max_tokens: int = 12000,
    retries: int = 4,
    *,
    preserve_truncation: bool = True,
) -> dict:
    # max_completion_tokens is shared between reasoning and content; at high
    # effort the reasoning share can consume the whole budget and hand back an
    # EMPTY content string (seen live as "JSONDecodeError ... char 0" in every
    # retune the hour effort=high shipped). Give high effort enough headroom.
    if EFFORT == "high":
        max_tokens = max(max_tokens, 24000)
    payload = {
        "model": MODEL,
        "messages": messages,
        "max_completion_tokens": max_tokens,
        "reasoning_effort": EFFORT,
    }
    last = ""
    for attempt in range(retries):
        try:
            body = _client().chat.completions.create(**payload).model_dump()
            if body.get("model"):
                BILLED_MODELS.add(body["model"])
            u = body.get("usage") or {}
            USAGE["calls"] += 1
            USAGE["prompt_tokens"] += u.get("prompt_tokens", 0)
            USAGE["completion_tokens"] += u.get("completion_tokens", 0)
            # Reasoning tokens bill as completion tokens and are not listed
            # separately in the total, so they are tracked to show how much
            # of the bill is thinking rather than task text.
            USAGE["reasoning_tokens"] += (u.get("completion_tokens_details") or {}).get(
                "reasoning_tokens", 0
            )
            USAGE["cached_tokens"] += (u.get("prompt_tokens_details") or {}).get(
                "cached_tokens", 0
            )
            content = body["choices"][0]["message"]["content"] or ""
            if (
                preserve_truncation
                and body["choices"][0].get("finish_reason") == "length"
            ):
                return body
            if not content.strip():
                # Budget consumed by reasoning, no content produced -- retryable
                # (the retry rides the enlarged budget), not a valid empty answer.
                last = (
                    "empty content (finish_reason="
                    f"{body['choices'][0].get('finish_reason')})"
                )
                raise _EmptyContent(last)
            return body
        except _EmptyContent as e:
            last = str(e)
        except Exception as e:  # noqa: BLE001
            # The SDK raises APIStatusError with .status_code for HTTP errors.
            code = getattr(e, "status_code", None)
            if code is not None:
                last = f"HTTP {code}: {str(e)[:300]}"
                if code not in (408, 409, 429) and code < 500:
                    raise RuntimeError(last) from e
            else:
                last = f"{type(e).__name__}: {e}"
        time.sleep(min(60, 5 * 2**attempt))
    raise RuntimeError(f"chat failed after {retries} attempts: {last}")
