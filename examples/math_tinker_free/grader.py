# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Reward for one math attempt: 1 when its final answer matches the reference, else 0.

The final answer is the last ``\\boxed{...}`` in the attempt's visible answer (not its
thinking); an attempt with none scores 0. Two answers match when their normalized
strings are equal or when ``math_verify`` (Hugging Face's math-answer checker, a
pure-Python dependency on sympy) finds them equivalent, so ``1/2``, ``\\frac12`` and
``0.5`` all match. The same comparison decides whether blind solves of a rewritten
problem agree with its author's answer.
"""

from __future__ import annotations

import re

_BOX = re.compile(r"\\(?:boxed|fbox)\s*\{")


def last_boxed(text: str) -> str | None:
    """The contents of the last ``\\boxed{...}`` in ``text``, braces balanced, else None."""
    starts = [m.end() for m in _BOX.finditer(text or "")]
    for start in reversed(starts):
        depth, i = 1, start
        while i < len(text) and depth:
            if text[i] == "{":
                depth += 1
            elif text[i] == "}":
                depth -= 1
            i += 1
        if depth == 0:
            return text[start : i - 1].strip()
    return None


_STRIP = [
    (re.compile(r"\\(?:left|right|displaystyle|!|,|;|:)"), ""),
    (re.compile(r"\\(?:text|mathrm|textbf|mathbf)\{([^{}]*)\}"), r"\1"),
    (re.compile(r"\\[dt]frac"), r"\\frac"),
    (re.compile(r"\^\{?\\circ\}?|°"), ""),
    (re.compile(r"\s+"), ""),
]


def normalize(answer: str) -> str:
    s = answer.strip().strip("$").rstrip(".")
    for pat, rep in _STRIP:
        s = pat.sub(rep, s)
    if s.startswith("x=") or s.startswith("n="):
        s = s[2:]
    return s.lower()


def answers_match(a: str | None, b: str | None) -> bool:
    """Whether two final answers (no ``\\boxed``) name the same value."""
    if not a or not b:
        return False
    if normalize(a) == normalize(b):
        return True
    try:
        from math_verify import parse, verify

        pa, pb = parse(f"${a}$"), parse(f"${b}$")
        return bool(pa and pb and verify(pa, pb))
    except Exception:  # an unparsable answer matches nothing but its own string
        return False


def reward(answer_text: str, reference: str) -> float:
    """1.0 when the last boxed answer in ``answer_text`` matches ``reference``."""
    return 1.0 if answers_match(last_boxed(answer_text), reference) else 0.0
