# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Text overlap between what a rewrite added and the memory its author was shown.

TMEM stages other tasks (traces/peers/: their instruction and the commands of a solved and a failed
attempt) and this task's earlier history (traces/horizon/) for the author, with "copy nothing from
another task" as a prompt rule only. With ``EVOLVE_PEER_OVERLAP=record`` an
accepted rewrite records, in rewrite.json ``peer_overlap``, how much of the text it added (lines new
against its parent, text files only) also appears in that material: the share of the added text's
8-word shingles found there and the longest shared run of words. Record only: it never rejects.
Offline on 86 TMEM pass-1 rewrites the overlap was 0 (longest shared run 7 words), so this is a
tripwire, not a filter.
"""

from __future__ import annotations

import difflib
import os
import re
from pathlib import Path

SHINGLE = 8
MAX_FILE_BYTES = 200_000
# The parts a published task consists of (= publish_weak_audit.PARTS). The workspace package also
# holds staged traces (traces/peers, the peer index) that publish leaves behind; counting them as
# "added" text matched the memory against itself.
PARTS = ("instruction.md", "tests", "solution", "environment")
_BINARY = {".bin", ".png", ".jpg", ".jpeg", ".gif", ".gz", ".zip", ".db", ".sqlite", ".pdf", ".pt", ".npy"}


def mode() -> str:
    """"" (default, nothing runs) or "record"."""
    value = os.environ.get("EVOLVE_PEER_OVERLAP", "").strip()
    return "" if value in ("", "0") else "record"


def _words(text: str) -> list[str]:
    return re.findall(r"\S+", text)


def _shingles(words: list[str]) -> set[tuple[str, ...]]:
    return {tuple(words[i:i + SHINGLE]) for i in range(max(0, len(words) - SHINGLE + 1))}


def _text_files(root: Path):
    for path in [root] if root.is_file() else sorted(root.rglob("*")):
        if path.is_file() and path.suffix.lower() not in _BINARY and path.stat().st_size <= MAX_FILE_BYTES:
            try:
                yield path, path.read_text(errors="strict")
            except (UnicodeDecodeError, OSError):
                continue


def _part_files(package: Path):
    for part in PARTS:
        if (package / part).exists():
            yield from _text_files(package / part)


def added_text(package: Path, parent: Path) -> str:
    """Lines of the package's text files (published PARTS only) that are not in the parent's same file."""
    out = []
    for path, text in _part_files(package):
        old = parent / path.relative_to(package)
        prev = old.read_text(errors="replace").splitlines() if old.is_file() else []
        out += [line[2:] for line in difflib.ndiff(prev, text.splitlines()) if line.startswith("+ ")]
    return "\n".join(out)


def memory_text(traces: Path) -> str:
    """Everything staged under traces/peers/ and traces/horizon/."""
    parts = []
    for sub in ("peers", "horizon"):
        d = traces / sub
        if d.is_dir():
            parts += [text for _, text in _text_files(d)]
    return "\n".join(parts)


def check(package: Path, parent: Path, traces: Path) -> dict:
    added, memory = _words(added_text(package, parent)), _words(memory_text(traces))
    if not memory:
        return {"ok": True, "skipped": "no_memory"}
    if len(added) < SHINGLE:
        return {"ok": True, "skipped": "too_little_added", "added_words": len(added)}
    shared = _shingles(added) & _shingles(memory)
    run = difflib.SequenceMatcher(None, added, memory, autojunk=False).find_longest_match(0, len(added), 0, len(memory))
    return {
        "ok": True,
        "added_words": len(added),
        "shingle_overlap": round(len(shared) / len(_shingles(added)), 4),
        "longest_run_words": run.size,
        "longest_run": " ".join(added[run.a:run.a + run.size])[:300] if run.size >= SHINGLE else "",
    }
