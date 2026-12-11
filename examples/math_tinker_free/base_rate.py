# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""How often the base model solves each problem of a candidate set, ``k`` samples each.

    python -m examples.math_tinker_free.base_rate --corpus math_l5 --n 64 --k 8

Writes one line per problem (``label``, ``solved`` out of ``k``, mean completion tokens,
how many completions hit ``--max-tokens``) to ``--out-dir/<corpus>[-d<min>-<max>].jsonl``
and prints the histogram of solved counts: the shares that would be all-failed, mixed and
all-solved groups at this ``k``. A training pool for ART-RL wants large shares at both
ends; a held-out set wants neither end saturated.
"""

from __future__ import annotations

import argparse
import asyncio
import json
from collections import Counter
from pathlib import Path

from examples.math_tinker_free import data, grader
from examples.math_tinker_free.model import Chat, FREE_MODEL, require_free, Sampler


def summarize(recs: list[dict], k: int) -> dict:
    hist = Counter(r["solved"] for r in recs)
    n = max(1, len(recs))
    toks = [r["mean_tokens"] for r in recs]
    return {
        "problems": len(recs),
        "k": k,
        "all_failed": round(hist[0] / n, 3),
        "mixed": round(sum(v for s, v in hist.items() if 0 < s < k) / n, 3),
        "all_solved": round(hist[k] / n, 3),
        "mean_accuracy": round(sum(r["solved"] for r in recs) / (k * n), 3),
        "histogram": {str(s): hist[s] for s in range(k + 1)},
        "mean_completion_tokens": round(sum(toks) / max(1, len(toks))),
        "truncated_share": round(sum(r["truncated"] for r in recs) / (k * n), 3),
    }


async def main_async(args) -> None:
    import tinker

    model = require_free(args.model)
    if args.pool:
        from examples.math_tinker_free.prepare import _rows

        rows = _rows(json.loads(Path(args.pool).read_text())[args.pool_part])
        tag = f"pool-{args.pool_part}"
    else:
        rows, tag = _corpus_rows(args)
    out = Path(args.out_dir) / f"{tag}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    done = (
        {json.loads(x)["label"] for x in out.read_text().splitlines()}
        if out.exists()
        else set()
    )
    svc = tinker.ServiceClient()
    sampler = Sampler(Chat(effort=args.effort), args.concurrency)
    sampler.set_client(await svc.create_sampling_client(base_model=model), 0)

    async def one(row):
        attempts = await sampler.sample(
            data.user_text(row), args.k, max_tokens=args.max_tokens
        )
        rec = {
            "label": row["label"],
            "corpus": row["metadata"]["corpus"],
            "solved": int(
                sum(grader.reward(a.answer_text, row["answer"]) for a in attempts)
            ),
            "k": args.k,
            "mean_tokens": round(sum(len(a.tokens) for a in attempts) / len(attempts)),
            "truncated": sum(a.stop_reason == "length" for a in attempts),
            "finals": [grader.last_boxed(a.answer_text) for a in attempts],
            "answer": row["answer"],
            "effort": args.effort,
            "max_tokens": args.max_tokens,
        }
        with out.open("a") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        return rec

    await asyncio.gather(*(one(r) for r in rows if r["label"] not in done))
    recs = [json.loads(x) for x in out.read_text().splitlines()]
    print(
        json.dumps(
            {
                "set": tag,
                "model": model,
                "effort": args.effort,
                "max_tokens": args.max_tokens,
                **summarize(recs, args.k),
            }
        ),
        flush=True,
    )


def _corpus_rows(args) -> tuple[list[dict], str]:
    rows = data.sample_rows(
        data.load(
            args.corpus,
            min_difficulty=args.min_difficulty,
            max_difficulty=args.max_difficulty,
        ),
        args.n,
        args.seed,
    )
    tag = args.corpus
    if args.min_difficulty is not None or args.max_difficulty is not None:
        tag += f"-d{args.min_difficulty or 0:g}-{args.max_difficulty or 10:g}"
    return rows, tag


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--corpus", choices=sorted(data.SOURCES))
    ap.add_argument(
        "--pool", help="measure exactly the problems of this pool.json part instead"
    )
    ap.add_argument(
        "--pool-part", default="train", choices=("train", "heldout", "reference")
    )
    ap.add_argument(
        "--min-difficulty",
        type=float,
        default=None,
        help="DeepMath difficulty band floor",
    )
    ap.add_argument("--max-difficulty", type=float, default=None)
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--max-tokens", type=int, default=8192)
    ap.add_argument("--effort", type=float, default=None)
    ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--model", default=FREE_MODEL)
    ap.add_argument("--out-dir", default="logs/math_tinker_free/base_rate")
    args = ap.parse_args(argv)
    if not (args.corpus or args.pool):
        ap.error("give --corpus or --pool")
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
