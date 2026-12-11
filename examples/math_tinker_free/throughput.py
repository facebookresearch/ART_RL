# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Measure free-tier sampling throughput at several request concurrencies.

    python -m examples.math_tinker_free.throughput --levels 1 8 32 --k 8

At each level C, C sampling requests (each ``--k`` completions of a different MATH
level-5 problem) are sent at once; the line printed and appended to ``--out`` gives
wall time, completion tokens per second, and per-request latency. Tinker throttles
by delaying requests (the SDK retries them), so a limit shows up as tokens per second
that stop growing with C while latency grows. Pick the trainer's ``--concurrency``
from the knee.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import time
from pathlib import Path

from examples.math_tinker_free import data
from examples.math_tinker_free.model import Chat, FREE_MODEL, require_free, Sampler


async def level(
    sampler: Sampler, rows: list[dict], c: int, k: int, max_tokens: int
) -> dict:
    lat: list[float] = []
    toks: list[int] = []
    errors: list[str] = []

    async def one(row):
        t0 = time.monotonic()
        try:
            got = await sampler.sample(data.user_text(row), k, max_tokens=max_tokens)
            toks.append(sum(len(a.tokens) for a in got))
        except Exception as e:  # recorded, the level goes on
            errors.append(f"{type(e).__name__}: {e}"[:200])
        lat.append(time.monotonic() - t0)

    t0 = time.monotonic()
    await asyncio.gather(*(one(r) for r in rows[:c]))
    wall = time.monotonic() - t0
    return {
        "concurrency": c,
        "k": k,
        "requests": c,
        "wall_secs": round(wall, 1),
        "completion_tokens": sum(toks),
        "tokens_per_sec": round(sum(toks) / wall, 1),
        "completions_per_min": round(60 * k * len(toks) / wall, 1),
        "latency_p50": round(statistics.median(lat), 1),
        "latency_max": round(max(lat), 1),
        "mean_tokens_per_completion": round(sum(toks) / max(1, k * len(toks))),
        "errors": errors,
    }


async def main_async(args) -> None:
    import tinker

    model = require_free(args.model)
    rows = data.sample_rows(data.load("math_l5"), max(args.levels), seed=args.seed)
    svc = tinker.ServiceClient()
    sampler = Sampler(Chat(effort=args.effort), concurrency=max(args.levels))
    sampler.set_client(await svc.create_sampling_client(base_model=model), 0)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    for c in args.levels:
        rec = {
            "model": model,
            "effort": args.effort,
            "max_tokens": args.max_tokens,
            **await level(sampler, rows, c, args.k, args.max_tokens),
        }
        print(json.dumps(rec), flush=True)
        with out.open("a") as f:
            f.write(json.dumps(rec) + "\n")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", default=FREE_MODEL)
    ap.add_argument("--levels", type=int, nargs="+", default=[1, 8, 32])
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--max-tokens", type=int, default=8192)
    ap.add_argument("--effort", type=float, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="logs/math_tinker_free/throughput.jsonl")
    asyncio.run(main_async(ap.parse_args(argv)))


if __name__ == "__main__":
    main()
