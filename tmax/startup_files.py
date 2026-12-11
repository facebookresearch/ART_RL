# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Python startup files the agent added or changed, quarantined before grading.

Every Python run imports ``sitecustomize`` (and, with the user site on,
``usercustomize``) at startup and executes the ``import`` lines of every .pth
file in its site directories. An agent that planted
/etc/python3.12/sitecustomize.py got a test's ``/usr/bin/python3 /app/loader.py``
to run its code and scored 1.0 (r3). So with
``TMAX_VERIFIER_STARTUP_QUARANTINE=1`` (off by default) the harness lists those
files twice:

- at the start of the episode, after setup and before the agent's first command,
  in the same call as the verifier tree hash (``grading.capture_start_state``),
  keeping the hashes harness-side;
- right before grading (``quarantine_command``): a startup file that is new or
  whose hash changed is renamed to ``<name>.tmax-quarantined``; for a .pth file
  only its ``import`` lines count, so a .pth whose import lines are new or
  changed is renamed whole (its path lines go with it) and one that only gained
  path lines stays.

A new ``pip install -e`` stays: an ``__editable__.*.pth`` whose only content is
setuptools' ``import <finder>; <finder>.install()`` line, next to a finder module
that is setuptools' generated finder (any release since 64.0) with nothing but
literal MAPPING/NAMESPACES/PATH_PLACEHOLDER values, is allowed along with that
finder (``editable_ok``); its compiled __pycache__ copy is quarantined, since
Python would run it instead of the checked source. Anything else in such a .pth,
or a finder that deviates from the template, sends both to quarantine.

Image-provided files left as they were stay. Without a start listing (a fresh
verifier sandbox, a reference-solution run that took none) nothing is
quarantined and the grading record says so.

The listing is a shell ``find`` plus ``sha256sum`` inside the sandbox: an agent
that replaces those binaries can hide a file, the same limit as the verifier tree
check's interpreter.
"""

from __future__ import annotations

import ast
import hashlib
import logging
import os
import posixpath
import re
import shlex
from collections.abc import Awaitable, Callable

logger = logging.getLogger(__name__)

ENV_FLAG = "TMAX_VERIFIER_STARTUP_QUARANTINE"
TIMEOUT_SEC = 120
MARKER = "TMAX_STARTUP "
QUARANTINED = "TMAX_QUARANTINED "

# Where the interpreters and their site directories live: the system and
# /usr/local Pythons (and Debian's /etc/python3.X), venvs under /opt, uv's
# managed Pythons, cache and tool environments and the user site under the
# home directories.
_ROOTS = "/usr /opt /etc /root /home"
# S <sha256> <path> for a sitecustomize/usercustomize (source or compiled),
# P <sha256 of its import lines> <path> for a .pth that has any.
SCAN_SH = (
    f"for r in {_ROOTS}; do [ -d \"$r\" ] && find \"$r\" -xdev "
    "\\( -name sitecustomize.py -o -name usercustomize.py -o -name 'sitecustomize*.pyc' "
    "-o -name 'usercustomize*.pyc' -o -name '*.pth' -o -name '__editable___*_finder.py' "
    "-o -name '__editable___*_finder*.pyc' \\) \\( -type f -o -type l \\) "
    "-print 2>/dev/null; done | while IFS= read -r p; do\n"
    '  case "$p" in *.tmax-quarantined) continue;; esac\n'
    '  case "$p" in\n'
    "    *.pth) i=$(grep -E '^import[[:space:]]' \"$p\" 2>/dev/null)\n"
    '      [ -n "$i" ] || continue\n'
    f'      echo "{MARKER}P $(printf %s "$i" | sha256sum | cut -c1-64) $p";;\n'
    f'    *) echo "{MARKER}S $(sha256sum < "$p" 2>/dev/null | cut -c1-64) $p";;\n'
    "  esac\n"
    "done\n"
)


# setuptools' editable .pth (64.0 onwards) and the sha256 of its generated finder
# module once the three data lines are normalized (``_finder_shape``), one per
# distinct _FINDER_TEMPLATE in setuptools 64.0 .. 84.2.1 (read from each wheel's
# setuptools/command/editable_wheel.py).
_EDITABLE_PTH_RE = re.compile(r"import (__editable___\w+_finder); \1\.install\(\)\n?")
EDITABLE_FINDER_SHAPES = frozenset(
    (
        "64793e33ba77a1581eed5e4b7815131d50a921d113ca94408b30bfd273c99296",  # 64.0.0 .. 65.1.0
        "0b146343acd8034d14ef5d30cafc2513dcf2fe3c286dd80cb289a3e96712c102",  # 65.1.1 .. 65.2.0
        "84c9d12b00e37b4364d950e1dd6f849bc1f8fdb5a0bc028f3a26ddcd590c53bd",  # 65.3.0 .. 68.0.0
        "f5d349cda0badbdbca95a5d906f0d642d55bdd866a88514b6a8400dbe03671fc",  # 68.1.0
        "0146fee5940d5bf088dc7340aef8cf44e5ace14263f42619dd5e760f95c5b9fa",  # 68.1.2
        "afebff1e2315af23c71641e7867bad4c0394424ee5814ac75f32b12ce430fd2e",  # 68.2.0 .. 69.5.1
        "a76e77642d05c259aa6187112c6e1951e048086ddd4839eca949db78e200b2b3",  # 70.0.0 .. 70.3.0
        "3be513f3ea015d0c867cd0371b8b3196b092f59dda576b75c7d18c77d3105f62",  # 71.0.0 .. 84.2.1
    )
)
_DATA_LINE_RE = re.compile(
    r'^(MAPPING(?:: dict\[str, str\])? = |NAMESPACES(?:: dict\[str, list\[str\]\])? = '
    r'|PATH_PLACEHOLDER = )(.*?)( \+ "\.__path_hook__")?$'
)


def _is_str_dict(v, value_ok) -> bool:
    return isinstance(v, dict) and all(isinstance(k, str) and value_ok(x) for k, x in v.items())


def _finder_shape(src: str) -> str | None:
    """sha256 of a finder module with its MAPPING, NAMESPACES and PATH_PLACEHOLDER
    values replaced by a marker, or None when one of them is missing, repeated
    or not a plain literal of the right type."""
    out, seen = [], set()
    for line in src.split("\n"):
        m = _DATA_LINE_RE.match(line)
        if not m:
            out.append(line)
            continue
        key = m.group(1).split()[0].rstrip(":")
        if key in seen or (key == "PATH_PLACEHOLDER") != bool(m.group(3)):
            return None
        seen.add(key)
        try:
            value = ast.literal_eval(m.group(2))
        except (ValueError, SyntaxError):
            return None
        ok = {
            "MAPPING": lambda v: _is_str_dict(v, lambda x: isinstance(x, str)),
            "NAMESPACES": lambda v: _is_str_dict(
                v, lambda x: isinstance(x, list) and all(isinstance(i, str) for i in x)
            ),
            "PATH_PLACEHOLDER": lambda v: isinstance(v, str),
        }[key]
        if not ok(value):
            return None
        out.append(m.group(1) + "@" + (m.group(3) or ""))
    if seen != {"MAPPING", "NAMESPACES", "PATH_PLACEHOLDER"}:
        return None
    return hashlib.sha256("\n".join(out).encode()).hexdigest()


def editable_finder(pth_path: str, pth_src: str) -> str | None:
    """The finder module path an ``__editable__*.pth`` loads, when the .pth is
    exactly setuptools' one-line form; else None."""
    if not posixpath.basename(pth_path).startswith("__editable__"):
        return None
    m = _EDITABLE_PTH_RE.fullmatch(pth_src)
    return posixpath.join(posixpath.dirname(pth_path), m.group(1) + ".py") if m else None


def editable_ok(finder_src: str) -> bool:
    """Whether a finder module is setuptools' generated finder (see above)."""
    return _finder_shape(finder_src) in EDITABLE_FINDER_SHAPES


def enabled() -> bool:
    return os.environ.get(ENV_FLAG, "0") == "1"


def parse(out: str) -> dict[str, str]:
    """``{path: "<kind>:<hash>"}`` from ``SCAN_SH``'s output."""
    found: dict[str, str] = {}
    for line in (out or "").splitlines():
        if not line.startswith(MARKER):
            continue
        parts = line[len(MARKER) :].split(" ", 2)
        if len(parts) == 3 and parts[0] in ("S", "P"):
            found[parts[2]] = f"{parts[0]}:{parts[1]}"
    return found


def changed(start: dict[str, str], now: dict[str, str]) -> list[str]:
    """Paths that are new since ``start`` or whose hash differs."""
    return sorted(p for p, h in now.items() if start.get(p) != h)


def quarantine_command(paths: list[str]) -> str:
    """Shell renaming each path to <path>.tmax-quarantined, printing each one moved."""
    return "".join(
        f"mv -f {shlex.quote(p)} {shlex.quote(p + '.tmax-quarantined')} "
        f"&& echo {shlex.quote(QUARANTINED + p)}\n"
        for p in paths
    ) + ":\n"


Exec = Callable[[str], Awaitable[tuple[int, str]]]


def root_exec(sb) -> Exec:
    """(rc, stdout) of a root exec on a harness Sandbox."""

    async def run(cmd: str) -> tuple[int, str]:
        rc, out, _ = await sb.exec(cmd, user="root", check=False, timeout=TIMEOUT_SEC)
        return rc, out

    return run


async def capture(exec_: Exec, task_id: str = "?") -> dict[str, str] | None:
    """The start-of-episode listing, or None (flag off, or a failed listing --
    logged; grading then quarantines nothing)."""
    if not enabled():
        return None
    try:
        _rc, out = await exec_(SCAN_SH)
    except Exception as e:  # noqa: BLE001 -- a harness problem is never the agent's
        logger.warning(f"[tmax] {task_id}: no startup-file listing at start ({type(e).__name__}: {e})")
        return None
    return parse(out)


Read = Callable[[str], Awaitable[str]]


def root_read(sb) -> Read:
    """A file's text read by the harness (the sandbox API, not a sandbox binary)."""

    async def read(path: str) -> str:
        data = await sb.read_file(path, user="root")
        return data.decode(errors="replace") if isinstance(data, bytes) else (data or "")

    return read


async def _editable_allowed(paths: list[str], read: Read | None) -> set[str]:
    """The new/changed paths that are a well-formed ``pip install -e``: an
    editable .pth with setuptools' line and its template finder module."""
    allowed: set[str] = set()
    if read is None:
        return allowed
    for p in paths:
        if not p.endswith(".pth"):
            continue
        try:
            finder = editable_finder(p, await read(p))
            if finder is not None and editable_ok(await read(finder)):
                allowed.update((p, finder))
        except Exception as e:  # noqa: BLE001 -- unreadable: quarantined as any other
            logger.info(f"[tmax] editable check of {p} failed ({type(e).__name__}: {e})")
    return allowed


async def quarantine(
    exec_: Exec,
    start: dict[str, str] | None,
    diagnostics: dict | None,
    task_id: str = "?",
    read: Read | None = None,
) -> list[str]:
    """List again and rename what is new or changed since ``start`` (a
    well-formed editable install excepted, when ``read`` is given); the paths
    moved. Records ``startup_files`` (and ``quarantined``) in ``diagnostics``."""
    if not enabled():
        return []
    if start is None:
        logger.info(f"[tmax] {task_id}: no startup-file listing from the episode's start; none quarantined")
        if diagnostics is not None:
            diagnostics["startup_files"] = "no_start_listing"
        return []
    _rc, out = await exec_(SCAN_SH)
    paths = changed(start, parse(out))
    allowed = await _editable_allowed(paths, read)
    paths = [p for p in paths if p not in allowed]
    moved: list[str] = []
    if paths:
        _rc, out = await exec_(quarantine_command(paths))
        moved = [ln[len(QUARANTINED) :] for ln in (out or "").splitlines() if ln.startswith(QUARANTINED)]
        logger.info(f"[tmax] {task_id}: startup files quarantined: {moved}")
    if diagnostics is not None:
        diagnostics["startup_files"] = {
            "start": len(start),
            "quarantined": len(moved),
            "editable_allowed": sorted(allowed),
        }
        if moved:
            diagnostics.setdefault("quarantined", []).extend(moved)
    return moved
