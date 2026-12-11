# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Public math sets as task rows, and the seed experiment root built from them.

A task row is one JSON line of the mix (``tmax/LAYOUT.md``)::

    {"label": "deepmath-01234", "prompt": "<problem>", "answer": "<reference>",
     "metadata": {"rev": 0, "corpus": "deepmath", "source": {...}}}

``label`` is the task id the trainer's signals and the author's lineage use;
``metadata.rev`` is 0 for a seed problem and goes up by one with each accepted rewrite.
"""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

PROMPT_SUFFIX = "\n\nPut your final answer in \\boxed{}."

# Each source: HF dataset, config, split, and how a record becomes (problem, answer, extra).
SOURCES = {
    "math_l5": ("nlile/hendrycks-MATH-benchmark", None, "train"),
    "deepmath": ("zwhe99/DeepMath-103K", None, "train"),
    "olympiad": ("Hothan/OlympiadBench", "OE_TO_maths_en_COMP", "train"),
    "aime_hist": ("gneubig/aime-1983-2024", None, "train"),
    "aime_2024": ("HuggingFaceH4/aime_2024", None, "train"),
    "aime_2025": ("MathArena/aime_2025", None, "train"),
}


def _row(corpus: str, key: str, problem: str, answer: str, **source) -> dict:
    digest = hashlib.sha1(problem.encode()).hexdigest()[:8]
    return {
        "label": f"{corpus}-{key}-{digest}",
        "prompt": problem.strip(),
        "answer": str(answer).strip(),
        "metadata": {"rev": 0, "corpus": corpus, "source": source},
    }


def _short_numeric(answer: str) -> bool:
    """Answers the grader compares reliably: short, one value, no prose."""
    return 0 < len(answer) <= 40 and "\\text" not in answer and " or " not in answer


def load(
    corpus: str,
    *,
    min_difficulty: float | None = None,
    max_difficulty: float | None = None,
) -> list[dict]:
    """Every usable problem of ``corpus`` as task rows (needs the ``datasets`` package)."""
    from datasets import load_dataset

    name, config, split = SOURCES[corpus]
    ds = load_dataset(name, config, split=split)
    rows = []
    for i, r in enumerate(ds):
        if corpus == "math_l5":
            if str(r["level"]) != "5":
                continue
            row = _row(
                corpus,
                str(i),
                r["problem"],
                r["answer"],
                subject=r["subject"],
                id=r["unique_id"],
            )
        elif corpus == "deepmath":
            d = float(r["difficulty"])
            if (min_difficulty is not None and d < min_difficulty) or (
                max_difficulty is not None and d > max_difficulty
            ):
                continue
            row = _row(
                corpus,
                str(i),
                r["question"],
                r["final_answer"],
                difficulty=d,
                topic=r["topic"],
            )
        elif corpus == "olympiad":
            answers = r["final_answer"] or []
            if (
                r["is_multiple_answer"]
                or len(answers) != 1
                or r["unit"]
                or r["image_1"]
            ):
                continue
            row = _row(
                corpus,
                str(r["id"]),
                r["question"],
                answers[0].strip("$"),
                subfield=r["subfield"],
            )
        elif corpus == "aime_hist":
            if int(r["Year"]) > 2023:
                continue
            row = _row(corpus, r["ID"], r["Question"], r["Answer"], year=int(r["Year"]))
        elif corpus == "aime_2024":
            row = _row(corpus, str(r["id"]), r["problem"], r["answer"], year=2024)
        elif corpus == "aime_2025":
            row = _row(
                corpus, str(r["problem_idx"]), r["problem"], r["answer"], year=2025
            )
        else:
            raise KeyError(corpus)
        if _short_numeric(row["answer"]):
            rows.append(row)
    return rows


def sample_rows(rows: list[dict], n: int, seed: int) -> list[dict]:
    rows = sorted(rows, key=lambda r: r["label"])
    random.Random(seed).shuffle(rows)
    return rows[:n]


def user_text(row: dict) -> str:
    return row["prompt"] + PROMPT_SUFFIX


def dumps(row: dict) -> str:
    return json.dumps(row, ensure_ascii=False)


def read_rows(path: Path) -> list[dict]:
    return [
        json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()
    ]
