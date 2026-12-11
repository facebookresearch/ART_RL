# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""EVOLVE_HARDER_HELP_CHECK (with EVOLVE_NO_HISTORY; default off): the lines earlier easier rewrites
added to a task, and which of them a harder rewrite still carries.

Under MRGN a harder author on a revision that easier rewrites made sees no history, so it cannot tell
the help those rewrites added from the task, and stacks its requirement on top of it. The check is
deterministic and adds no prompt text up front: evolve_ondella.harder_help_lines computes the added
lines from the revisions on disk, rewriter_v2new.evolve gives the author one revision turn when its
finished package still contains any of them."""

from __future__ import annotations

import re
from pathlib import Path

# Over instruction.md, environment/** and tests/**; solution/ is the reference, not help the student reads.
_ROOTS = ("environment", "tests")
_TRIVIAL = re.compile(r"[\W_]*")  # no letter or digit: punctuation, markdown, braces
_MAX_BYTES = 2_000_000
MAX_LISTED = 60
MESSAGE = (
    "HELP CHECK. These lines were added by earlier easier rewrites to make the task passable, and your "
    "harder revision still contains them. Remove each one, or, if it is needed to keep the task "
    "well-posed (a stated deliverable, format or path the grader checks), keep it and list it with the "
    "reason in run/retract.md. Then make sure `./sandbox check` passes again."
)


def nontrivial(line: str) -> bool:
    """At least 8 characters after strip, and not only punctuation/markdown/brace characters."""
    s = line.strip()
    return len(s) >= 8 and not _TRIVIAL.fullmatch(s)


def _files(pkg: Path) -> dict[str, str]:
    """The checked files of a package, by relative path; binary or oversized files are left out."""
    paths = [pkg / "instruction.md"] + [p for r in _ROOTS for p in sorted((pkg / r).rglob("*"))]
    out = {}
    for p in paths:
        try:
            if not p.is_file() or "__pycache__" in p.parts or p.stat().st_size > _MAX_BYTES:
                continue
            out[str(p.relative_to(pkg))] = p.read_bytes().decode()
        except (OSError, UnicodeDecodeError):
            continue
    return out


def added_lines(before: Path, after: Path) -> list[dict]:
    """Non-trivial stripped lines present in a file of ``after`` but in no line of the same path in
    ``before``, sorted by (path, line)."""
    old, new = _files(before), _files(after)
    out = set()
    for rel, text in new.items():
        had = {line.strip() for line in old.get(rel, "").splitlines()}
        out |= {(rel, s) for s in (line.strip() for line in text.splitlines()) if nontrivial(s) and s not in had}
    return [{"path": p, "line": s} for p, s in sorted(out)]


def kept_lines(help_lines: list[dict], pkg: Path) -> list[dict]:
    """The help lines still present verbatim (stripped) anywhere in the same file path of ``pkg``."""
    files = _files(pkg)
    return [h for h in help_lines if h["line"] in files.get(h["path"], "")]


def revision_message(kept: list[dict]) -> str:
    """The one revision turn: MESSAGE and the kept lines, at most MAX_LISTED of them listed."""
    listed = [f"- {h['path']}: {h['line']}" for h in kept[:MAX_LISTED]]
    if len(kept) > MAX_LISTED:
        listed.append(f"... {len(kept) - MAX_LISTED} more")
    return MESSAGE + "\n\n" + "\n".join(listed) + "\n"
