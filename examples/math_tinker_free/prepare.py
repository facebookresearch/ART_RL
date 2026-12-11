# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Build experiment roots for the math example from ``pool.json``.

    python -m examples.math_tinker_free.prepare roots exp/math-artrl exp/math-fixed

Each root is created by ``tmax/new_root.py`` (the repository's own root builder) from the
same seed mix, the training pool, with the held-out set at ``data/evalsets/heldout.jsonl``
and, when ``pool.json`` names one, a reference set at ``data/evalsets/reference.jsonl``.
ART-RL and Fixed-task RL get one root each, because a root holds one evolving mix.

``pool.json`` names the problems by label, so building roots downloads the public sets
but samples nothing. ``pool`` writes it: one shuffle of a corpus band, the first ``--train``
problems for training and the next ``--heldout`` held out, so the two are disjoint::

    python -m examples.math_tinker_free.prepare pool --corpus deepmath \\
        --min-difficulty 8 --max-difficulty 10 --train 128 --heldout 64 \\
        --reference aime_2024 aime_2025
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from tmax import layout

from examples.math_tinker_free import data

POOL = Path(__file__).with_name("pool.json")


def _rows_by_label(spec: dict) -> dict[str, dict]:
    rows = {}
    for corpus in spec["corpora"]:
        for r in data.load(corpus["name"]):  # labels are unique across a whole corpus
            rows[r["label"]] = r
    return rows


def _rows(spec: dict | None) -> list[dict]:
    if not spec:
        return []
    by_label = _rows_by_label(spec)
    return [by_label[x] for x in spec["labels"]]


def make_pool(
    corpus: str,
    min_difficulty: float | None,
    max_difficulty: float | None,
    n_train: int,
    n_heldout: int,
    reference: list[str],
    seed: int,
) -> dict:
    """Training and held-out problems from one shuffle of one band, plus a reference set."""
    rows = data.sample_rows(
        data.load(corpus, min_difficulty=min_difficulty, max_difficulty=max_difficulty),
        n_train + n_heldout,
        seed,
    )
    band = f"{corpus}" + (
        f" difficulty {min_difficulty:g}-{max_difficulty:g}"
        if min_difficulty is not None or max_difficulty is not None
        else ""
    )
    ref_rows = [r for c in reference for r in data.load(c)]
    return {
        "note": f"{band}: one shuffle (seed {seed}), first {n_train} train, next {n_heldout} held out; "
        f"reference: {', '.join(reference) or 'none'}",
        "train": {
            "corpora": [{"name": corpus}],
            "labels": [r["label"] for r in rows[:n_train]],
        },
        "heldout": {
            "corpora": [{"name": corpus}],
            "labels": [r["label"] for r in rows[n_train:]],
        },
        "reference": {
            "corpora": [{"name": c} for c in reference],
            "labels": [r["label"] for r in ref_rows],
        }
        if reference
        else None,
    }


def quick_pool(corpus: str, n: int, heldout: str, n_heldout: int, seed: int) -> dict:
    """A pool of ``n`` random problems of one corpus, for a smoke run; nothing measured."""
    train = data.sample_rows(data.load(corpus), n, seed)
    held = data.sample_rows(data.load(heldout), n_heldout, seed)
    return {
        "note": f"quick pool: {n} random {corpus}, {n_heldout} random {heldout}",
        "train": {"corpora": [{"name": corpus}], "labels": [r["label"] for r in train]},
        "heldout": {
            "corpora": [{"name": heldout}],
            "labels": [r["label"] for r in held],
        },
    }


def build_roots(pool: dict, bases: list[Path], pool_name: str) -> list[layout.Root]:
    from tmax.new_root import create

    train, held, ref = (
        _rows(pool["train"]),
        _rows(pool["heldout"]),
        _rows(pool.get("reference")),
    )
    train_prompts = {r["prompt"] for r in train}
    for name, rows in (("held-out", held), ("reference", ref)):
        overlap = train_prompts & {r["prompt"] for r in rows}
        if overlap:
            raise SystemExit(
                f"{len(overlap)} {name} problems are also in the training pool"
            )
    roots = []
    for base in bases:
        seed = base / "data" / "sources" / "math" / "seed.jsonl"
        seed.parent.mkdir(parents=True, exist_ok=True)
        seed.write_text("".join(data.dumps(r) + "\n" for r in train))
        root = create(
            base,
            mix=seed,
            sources=[],
            bin_dir=None,
            name=base.name,
            purpose=f"math on Tinker's free tier, pool {pool_name}",
            profile=None,
            fork_from=None,
        )
        evalsets = root.data / "evalsets"
        evalsets.mkdir(parents=True, exist_ok=True)
        (evalsets / "heldout.jsonl").write_text(
            "".join(data.dumps(r) + "\n" for r in held)
        )
        if ref:
            (evalsets / "reference.jsonl").write_text(
                "".join(data.dumps(r) + "\n" for r in ref)
            )
        print(
            f"[prepare] {base}: {len(train)} training problems, {len(held)} held-out, "
            f"{len(ref)} reference",
            flush=True,
        )
        roots.append(root)
    return roots


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="Experiment roots for the math example.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("roots", help="create one root per path from pool.json")
    r.add_argument("--pool", type=Path, default=POOL)
    r.add_argument(
        "--quick",
        metavar="CORPUS",
        help="instead of --pool: N random problems of CORPUS",
    )
    r.add_argument("--n", type=int, default=16)
    r.add_argument("--quick-heldout", default="aime_2024")
    r.add_argument("--n-heldout", type=int, default=8)
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("bases", type=Path, nargs="+")
    p = sub.add_parser(
        "pool", help="write pool.json: train and held-out from one corpus band"
    )
    p.add_argument("--corpus", choices=sorted(data.SOURCES), required=True)
    p.add_argument("--min-difficulty", type=float, default=None)
    p.add_argument("--max-difficulty", type=float, default=None)
    p.add_argument("--train", type=int, default=128)
    p.add_argument("--heldout", type=int, default=64)
    p.add_argument("--reference", nargs="*", default=[])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, default=POOL)
    args = ap.parse_args(argv)
    if args.cmd == "roots":
        if args.quick:
            pool = quick_pool(
                args.quick, args.n, args.quick_heldout, args.n_heldout, args.seed
            )
            name = "quick"
        else:
            pool, name = json.loads(args.pool.read_text()), args.pool.name
        build_roots(pool, args.bases, name)
    else:
        pool = make_pool(
            args.corpus,
            args.min_difficulty,
            args.max_difficulty,
            args.train,
            args.heldout,
            args.reference,
            args.seed,
        )
        args.out.write_text(json.dumps(pool, indent=1, ensure_ascii=False) + "\n")
        print(f"[prepare] wrote {args.out}: {pool['note']}", flush=True)


if __name__ == "__main__":
    main()
