# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""A rewrite that keeps the task's requirement text must keep its checks.

r3: an accepted rewrite of system-administration_20260417_145736_006
(r5) left instruction.md byte-identical to the original but cut its tests from 13
to 4. The prompt still asked for the /tasks API, the ports, the restart count and
nginx in the foreground; nothing graded them any more. The oracle gate cannot see
this (the reference passes the smaller grader too), and a rewrite that narrows
the task legitimately says so in its instruction.

So with ``EVOLVE_TEST_REMOVAL_GATE`` set, an accepted rewrite whose instruction is
the same as its parent's or the original's (whitespace-normalised) is compared
with that package's Python tests:

- test functions: the functions and methods pytest collects (tests/pytest.ini's
  python_functions / python_classes, default ``test*`` / ``Test*``);
- check items: ``assert`` statements, ``assert*`` calls and ``pytest.raises`` /
  ``pytest.fail`` anywhere in the test files.

A removal is losing at least ``MIN_DROP`` check items and more than
``MAX_DROP_FRAC`` of them against the package it is compared with. Fewer test
functions alone (tests merged into one) is recorded, not a removal; nor is a rename.

Modes: unset or "0" runs nothing (default); "record" records the verdict;
"reject" also rejects the rewrite as ``tests_removed``. Tests that are not
Python (a test.sh with no tests/*.py) are recorded as ``unparsed`` and never
rejected; a test file that does not parse, or a rewrite with no collected test
function left (a script-style grader), is recorded and never rejected.

A rewrite whose instruction changed is never rejected, but is recorded
(``changed_instruction_flag`` / ``mentioned_removed``) when it drops a test whose
subject the new instruction still mentions: the function name without its
test_/check_ prefix (also with underscores as spaces), or a path or file name the
test uses. Most accepted rewrites edit the instruction (r3 about 80%, EvolveBench
82-96%), so this record is the only coverage for them.

Known limits: only Python tests are read (grep-style checks in test.sh are not
counted), and a dropped check inside a test function that survives is seen only
through the check count, which is compared only when the instruction is unchanged.
"""

from __future__ import annotations

import ast
import os
import re
from fnmatch import fnmatch
from pathlib import Path

ENV = "EVOLVE_TEST_REMOVAL_GATE"
MODES = ("", "0", "record", "reject")
INSTRUCTION = "instruction.md"
# A removal is at least this many check items and this share of them: tests merged
# into one, or a check dropped while refactoring a helper, should not reject.
MIN_DROP = 2
MAX_DROP_FRAC = 0.10
TESTS = "tests"


def mode() -> str:
    """"" (off), "record" or "reject"."""
    value = os.environ.get(ENV, "")
    if value not in MODES:
        raise ValueError(f"{ENV} must be record, reject, 0 or unset, not {value!r}")
    return "" if value == "0" else value


def _instruction(pkg: Path) -> str | None:
    path = pkg / INSTRUCTION
    if not path.is_file():
        return None
    return " ".join(path.read_text(errors="replace").split())


def _is_check(node: ast.AST) -> bool:
    if isinstance(node, ast.Assert):
        return True
    if isinstance(node, ast.Call):
        f = node.func
        name = f.attr if isinstance(f, ast.Attribute) else f.id if isinstance(f, ast.Name) else ""
        if name.startswith("assert"):
            return True
        if isinstance(f, ast.Attribute) and isinstance(f.value, ast.Name):
            if f.value.id == "pytest" and f.attr in ("raises", "fail"):
                return True
    return False


def _patterns(pkg: Path) -> tuple[list[str], list[str]]:
    """pytest's python_functions / python_classes from tests/pytest.ini (defaults
    test* / Test*): a rewrite may collect check_* functions instead."""
    funcs, classes = ["test*"], ["Test*"]
    ini = pkg / TESTS / "pytest.ini"
    if ini.is_file():
        for line in ini.read_text(errors="replace").splitlines():
            key, _, value = line.partition("=")
            if key.strip() == "python_functions" and value.split():
                funcs = value.split()
            elif key.strip() == "python_classes" and value.split():
                classes = value.split()
    return funcs, classes


def inventory(pkg: Path) -> dict | None:
    """Collected test functions (by pytest.ini's patterns) and check items of
    ``pkg``'s tests/*.py, or None when it has no Python tests. Check items are
    counted over the whole file, so checks moved into helpers still count.
    ``unparsed`` lists files that did not parse."""
    files = sorted((pkg / TESTS).rglob("*.py")) if (pkg / TESTS).is_dir() else []
    if not files:
        return None
    fpat, cpat = _patterns(pkg)
    functions: list[str] = []
    literals: dict[str, list[str]] = {}
    checks = 0
    unparsed: list[str] = []
    for path in files:
        rel = path.relative_to(pkg).as_posix()
        try:
            tree = ast.parse(path.read_text(errors="replace"))
        except SyntaxError:
            unparsed.append(rel)
            continue
        checks += sum(_is_check(n) for n in ast.walk(tree))
        scopes: list[tuple[str, ast.AST]] = [("", tree)]
        while scopes:
            prefix, scope = scopes.pop()
            for node in getattr(scope, "body", []):
                if isinstance(node, ast.ClassDef) and any(fnmatch(node.name, p) for p in cpat):
                    scopes.append((f"{prefix}{node.name}.", node))
                elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and any(
                    fnmatch(node.name, p) for p in fpat
                ):
                    name = f"{rel}::{prefix}{node.name}"
                    functions.append(name)
                    literals[name] = [
                        n.value
                        for n in ast.walk(node)
                        if isinstance(n, ast.Constant) and isinstance(n.value, str) and 3 <= len(n.value) <= 200
                    ]
    return {"functions": functions, "checks": checks, "unparsed": unparsed, "literals": literals}


_PATHISH = re.compile(r"^[\w./~-]*(/[\w.-]+|\.[A-Za-z0-9]{1,5})$")


# Too general to say what a test is about: a bare top-level directory.
_GENERIC = re.compile(r"^/?[\w.-]*/?$|^/(app|tmp|root|home|workspace|tests?|usr|etc|var|opt)/?$")


def _tests_text(pkg: Path) -> str:
    return "\n".join(p.read_text(errors="replace") for p in sorted((pkg / TESTS).rglob("*.py")))


def _subjects(name: str, lits: list[str]) -> list[str]:
    """What a test is about, as text an instruction would name: the function name
    without its test_/check_ prefix, and the paths or file names it uses."""
    base = name.rsplit("::", 1)[-1].rsplit(".", 1)[-1]
    base = re.sub(r"^(test|check)_?", "", base)
    out = [base] if len(base) >= 6 else []
    out += [x for x in lits if " " not in x and _PATHISH.match(x) and not _GENERIC.match(x)]
    return out


def mentioned_removals(reference: Path, rewrite: Path, text: str) -> list[dict]:
    """For a rewrite whose instruction changed: the reference's test functions it
    no longer has whose subject the new instruction still mentions and that no
    remaining test refers to. A name matches with underscores read as spaces too
    ("health_endpoint" ~ "health endpoint"); bare directories such as /app do not
    count as a subject."""
    before, after = inventory(reference), inventory(rewrite)
    if not before or not after or before["unparsed"] or after["unparsed"]:
        return []
    low = text.lower()
    remaining = _tests_text(rewrite).lower()
    hits = []
    for name in sorted(set(before["functions"]) - set(after["functions"])):
        found = [
            subj for subj in _subjects(name, before["literals"].get(name, []))
            if (subj.lower() in low or subj.replace("_", " ").lower() in low)
            # ...and no remaining test refers to it any more.
            and subj.lower() not in remaining
        ]
        if found:
            hits.append({"test": name, "mentioned": found[:3]})
    return hits


def compare(reference: Path, rewrite: Path) -> dict:
    """The rewrite against one reference package (its parent or the original)."""
    if _instruction(reference) is None:
        return {"ok": True, "skipped": "instruction_changed"}
    if _instruction(reference) != _instruction(rewrite):
        # Record only: a removed test whose subject the new instruction still names.
        hits = mentioned_removals(reference, rewrite, _instruction(rewrite) or "")
        return {"ok": True, "skipped": "instruction_changed", **({"mentioned_removed": hits} if hits else {})}
    before, after = inventory(reference), inventory(rewrite)
    if before is None or after is None:
        return {"ok": True, "skipped": "unparsed", "why": "no Python tests to compare"}
    if before["unparsed"] or after["unparsed"]:
        return {"ok": True, "skipped": "unparsed", "files": before["unparsed"] + after["unparsed"]}
    nb, na = len(before["functions"]), len(after["functions"])
    if nb and not na:
        # No collected test functions left: a script-style grader (main(),
        # sys.exit) whose checks this inventory cannot count. Recorded only.
        return {"ok": True, "skipped": "restructured", "tests": [nb, na]}
    removed = sorted(set(before["functions"]) - set(after["functions"]))
    verdict = {
        "tests": [nb, na],
        "checks": [before["checks"], after["checks"]],
        "removed": removed[:20],
    }
    cb, ca = before["checks"], after["checks"]
    if cb - ca >= MIN_DROP and ca < cb * (1 - MAX_DROP_FRAC):
        return {
            **verdict,
            "ok": False,
            "why": (
                f"instruction unchanged but tests went {nb} -> {na} and checks "
                f"{before['checks']} -> {after['checks']}"
                + (f"; removed: {', '.join(removed[:5])}" if removed else "")
            ),
        }
    return {**verdict, "ok": True}


def check(rewrite: Path, *, parent: Path, original: Path | None = None) -> dict:
    """Verdict for an accepted rewrite: compared with its parent and, when given and
    different, the original (r0), so removals spread over several revisions with
    the same instruction are caught too."""
    out = {"parent": compare(parent, rewrite)}
    if original is not None and original.resolve() != parent.resolve():
        out["original"] = compare(original, rewrite)
    flagged = [k for k in ("parent", "original") if out.get(k, {}).get("mentioned_removed")]
    if flagged:
        out["changed_instruction_flag"] = flagged
    failed = [k for k in ("parent", "original") if k in out and not out[k]["ok"]]
    out["ok"] = not failed
    if failed:
        out["why"] = f"vs {failed[0]}: {out[failed[0]]['why']}"
    return out
