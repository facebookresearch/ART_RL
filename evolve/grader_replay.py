# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""An easier rewrite must not make the grader stricter.

The oracle gate asks whether the rewrite's own reference solution passes the
rewrite's own grader. It cannot see a rewrite that, while adding help, also
tightens the tests -- for example, adding extra input dimensions, stricter
check conditions, or AST-level constraints so that student finals rebuilt from
training records pass the original grader but fail the rewritten one.

This check replays solutions an earlier grader passed under the rewrite's
grader, each on a fresh Daytona sandbox through the same probe as the oracle
(daytona_revalidate.py, the training harness and grading contract):

- the training finals of the parent version that scored 1: each rollout's
  recorded keystrokes, replayed turn by
  turn through Terminus as a recorded
  solution (recorded_solution.py's action format), so the workspace is rebuilt
  by the commands that built it when it was graded;
- the parent revision's reference solution and the original task's (r0), when
  they differ from the rewrite's own (which the oracle already ran).

A solution that fails under the rewrite is run once more in the package it
passed in (the parent, or r0 for the original reference). Only a solution that
passes there and fails here counts against the rewrite; one that fails in both
is a replay the harness could not reproduce (recorded as ``unreplayable``),
and a probe that did not complete is an ``error``. Neither rejects.

Not covered: what a rollout did outside its keystrokes (the records keep no
per-command duration, so every command waits Terminus's default 1 s and the
next turn starts once the terminal is idle, at most ``TURN_GAP_SEC`` later);
finals of versions other than the parent; anything when the parent has no
passing final and both reference solutions equal the rewrite's own. Readout
records (``validation_rollouts/``, negative groups) are never read.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import shutil
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from recorded_solution import ACTION_PATH
from tmax import layout, rollout_record

log = logging.getLogger("evolve")

# Off by default in the evolve loop; opt in via EVOLVE_EASIER_GRADER_REPLAY=1.
ENV = "EVOLVE_EASIER_GRADER_REPLAY"
# How many of the parent's passing finals to replay, newest first. Each costs
# one sandbox, and one more if it fails under the rewrite.
MAX_FINALS = int(os.environ.get("EVOLVE_GRADER_REPLAY_MAX_FINALS", "8"))
# The longest a replayed turn waits for the previous one's commands. Fast
# replay moves on as soon as the terminal is idle; this only bounds a command
# still running (or a recorded-timing rerun, which waits it in full).
TURN_GAP_SEC = 20.0
# EVOLVE_REPLAY_SPECULATE_RECORDED=1 (default off): under the rewrite's grader a recorded final starts its
# recorded-timing run together with the fast replay (daytona_revalidate --speculate-recorded); the verdict rule is
# unchanged (fast if it passed or fast replay was not used, else the recorded-timing run). Measured 11-25 on a
# rewrite-side final: fast replay 100-140 s, then the recorded-timing rerun 345-450 s; this pays only the longer.
# The home side, where the fast replay normally passes, is not speculated.
SPECULATE_ENV = "EVOLVE_REPLAY_SPECULATE_RECORDED"
# Probe stages that mean "did not complete", not "the solution failed".
_INFRA_STAGES = frozenset(
    {"daytona_error", "daytona_unavailable", "cancelled", "package_error", "no_solution"}
)
# EVOLVE_REPLAY_HOME_CONCURRENT=1 (default off): every item's home probe starts together with its rewrite
# probe instead of after the whole rewrite wave, so a replay takes one Daytona wave instead of two. On 11-25 the
# replay was the slowest step of a harder rewrite (median 23 min) and every replay ran both waves. Only the home
# results the sequential path asks for (items that failed here, not for infrastructure) are read, so the verdicts
# are the sequential path's; the other home probes are spent sandboxes (about one item in eight that day).
HOME_CONCURRENT_ENV = "EVOLVE_REPLAY_HOME_CONCURRENT"
# EVOLVE_REPLAY_HOME_CACHE=<dir> (default unset): a completed home probe is stored under a key over everything
# it reads -- the staged package's files, modes and links (the home package with the reference solution or the
# recorded actions), the resources, the pretest file and the replay code -- and a later home probe with the same key
# reads it instead of running (round 2 of every arm replays the same student finals on the same r0). Outcomes that
# mean "did not complete" are never stored. Arms that should share results point at the same directory.
HOME_CACHE_ENV = "EVOLVE_REPLAY_HOME_CACHE"
_CODE_FILES = ("grader_replay.py", "recorded_solution.py", "daytona_revalidate.py")


def enabled(default: str = "0") -> bool:
    return os.environ.get(ENV, default) == "1"


def speculate_recorded() -> bool:
    return os.environ.get(SPECULATE_ENV, "0") == "1"


def home_concurrent() -> bool:
    return os.environ.get(HOME_CONCURRENT_ENV, "0") == "1"


def home_cache() -> Path | None:
    value = os.environ.get(HOME_CACHE_ENV, "")
    return Path(value) if value else None


# The same replay for a harder rewrite, with the verdict turned round: a
# harder version should fail some of what the parent's grader passed. The
# parent of a harder rewrite was solved every attempt, so its passing finals
# are the student's own path; if every one replayed still passes under the
# rewrite, the change does not touch that path and the version's first
# training group comes back all-solve (about a third of 111e's harder
# rewrites did). Unset runs nothing; "record" replays and records the
# verdict; "reject" also rejects such a rewrite as ``not_harder``.
HARDER_ENV = "EVOLVE_HARDER_GRADER_REPLAY"
HARDER_MODES = ("", "record", "reject")


def harder_mode() -> str:
    mode = os.environ.get(HARDER_ENV, "")
    if mode not in HARDER_MODES:
        raise ValueError(f"{HARDER_ENV} must be record, reject or unset, not {mode!r}")
    return mode


def harder_verdict(replay: dict) -> dict:
    """``check``'s result read for a harder rewrite.

    A final whose verdict is ``stricter`` (fails here, still passes in the
    parent) is one the rewrite broke; ``pass`` is one it left standing;
    ``unreplayable`` and ``error`` say nothing either way. Only finals decide:
    a reference solution is the author's path, not the student's, and a
    rewrite that changes the environment can leave the old reference
    unrunnable for reasons unrelated to difficulty. ``ok`` is False only when
    at least one final replayed to a verdict and none of them broke."""
    results = replay.get("results", [])
    finals = [r for r in results if r["kind"] == "final"]
    broken = [r["name"] for r in finals if r["verdict"] == "stricter"]
    held = [r["name"] for r in finals if r["verdict"] == "pass"]
    out = {
        **{k: v for k, v in replay.items() if k not in ("ok", "why")},
        "finals_broken": len(broken),
        "finals_held": len(held),
        "references": {r["kind"]: r["verdict"] for r in results if r["kind"] != "final"},
        "ok": bool(broken) or not held,
    }
    if not out["ok"]:
        out["why"] = (
            f"all {len(held)} replayed passing final(s) of the parent still pass "
            f"under the rewrite: {', '.join(held)}"
        )[:300]
    return out


def passing_finals(root: layout.Root, task_id: str, rev: int) -> list[Path]:
    """Training records of ``task_id`` at ``rev`` that scored 1, oldest first.

    Only ``runs/*/rollouts/`` is read, and a record with a negative group (a
    readout attempt) is skipped even there."""
    found = []
    for run in root.run_dirs():
        for path in (run.rollouts / layout.safe(task_id)).glob("g*-r*.jsonl"):
            try:
                head = rollout_record.read_header(path)
            except (OSError, ValueError):
                continue  # still being written
            group = head.get("group")
            if (
                str(head.get("task")) != str(task_id)
                or head.get("rev") != rev
                or not isinstance(group, int)
                or group < 0
                or head.get("infra_failed")
                or (head.get("reward") or 0.0) < 1.0
            ):
                continue
            found.append(((run.path.name, group, head.get("rollout") or 0), path))
    return [path for _, path in sorted(found)]


def actions_from_record(path: Path) -> list[dict]:
    """A training rollout as a recorded solution: every turn's keystrokes in
    order, then the two completion markers Terminus's submit takes."""
    _head, turns = rollout_record.read_record(path)
    actions: list[dict] = []
    offset, step = 0.0, 0
    for turn in turns:
        keys = [k for k in turn.get("keystrokes") or () if k]
        if not keys:
            continue
        step = int(turn.get("turn") or step + 1)
        actions += [
            {
                "kind": "terminal_action",
                "step_id": step,
                "offset_sec": offset,
                "keystrokes": k,
                "duration": 1.0,
            }
            for k in keys
        ]
        offset += TURN_GAP_SEC
    for i in (1, 2):
        actions.append(
            {
                "kind": "completion_marker",
                "step_id": step + i,
                "offset_sec": offset + i - 1,
                "keystrokes": "",
                "duration": 0,
            }
        )
    return actions


def _solution_digest(solution: Path) -> str | None:
    if not solution.is_dir():
        return None
    h = hashlib.sha256()
    for path in sorted(p for p in solution.rglob("*") if p.is_file()):
        h.update(str(path.relative_to(solution)).encode() + b"\0" + path.read_bytes() + b"\0")
    return h.hexdigest()


def _link_or_copy(src: str, dst: str) -> None:
    # The probe only reads the package, so a hardlink is as good as a copy
    # where both sides share a filesystem.
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def stage_package(
    base: Path, dest: Path, *, solution_dir: Path | None = None, actions: list[dict] | None = None
) -> Path:
    """``base`` with its solution replaced: a reference solution's directory,
    or a recorded action list. The harness's run/ and traces/ stay out."""
    skip = {"run", "traces", "solution"}
    shutil.copytree(
        base,
        dest,
        symlinks=True,
        copy_function=_link_or_copy,
        ignore=lambda d, names: [n for n in names if Path(d) == base and n in skip],
    )
    if solution_dir is not None:
        shutil.copytree(solution_dir, dest / "solution", symlinks=True)
    else:
        (dest / ACTION_PATH).parent.mkdir(parents=True, exist_ok=True)
        (dest / ACTION_PATH).write_text(json.dumps(actions))
    return dest


@dataclass(frozen=True)
class _Item:
    name: str
    kind: str  # final | parent_reference | original_reference
    home: Path  # the package whose grader passed it
    solution_dir: Path | None = None
    actions: list[dict] | None = None


def _brief(verdict: dict | None) -> dict:
    v = verdict or {"ok": False, "stage": "daytona_unavailable"}
    out = {k: v.get(k) for k in ("ok", "stage", "reward", "solve_exit")}
    if not v.get("ok") and v.get("why"):
        out["why"] = str(v["why"])[:200]
    return out


def _infra(verdict: dict | None) -> bool:
    return verdict is None or verdict.get("stage") in _INFRA_STAGES


def _code_digest() -> bytes:
    here = Path(__file__).resolve().parent
    h = hashlib.sha256()
    for name in _CODE_FILES:
        path = here / name
        h.update(name.encode() + b"\0" + (path.read_bytes() if path.is_file() else b"") + b"\0")
    return h.digest()


def probe_key(work: Path, resources: dict | None, pretest_file: Path | None) -> str:
    """sha256 over what a probe of the staged package ``work`` reads: every entry's relative path, a file's mode
    and bytes, a link's target, the resources, the pretest file and the replay code (``_CODE_FILES``)."""
    h = hashlib.sha256(_code_digest())
    for path in sorted(work.rglob("*")):
        rel = str(path.relative_to(work)).encode()
        if path.is_symlink():
            h.update(b"L\0" + rel + b"\0" + os.readlink(path).encode() + b"\0")
        elif path.is_file():
            mode = oct(path.stat().st_mode & 0o7777).encode()
            h.update(b"F\0" + rel + b"\0" + mode + b"\0" + path.read_bytes() + b"\0")
        else:
            h.update(b"D\0" + rel + b"\0")
    h.update(json.dumps(resources or {}, sort_keys=True, default=str).encode() + b"\0")
    if pretest_file is not None and pretest_file.is_file():
        h.update(pretest_file.read_bytes())
    return h.hexdigest()


def _cache_read(cache: Path, key: str) -> dict | None:
    try:
        verdict = json.loads((cache / key[:2] / f"{key}.json").read_text())
    except (OSError, ValueError):
        return None
    return verdict if isinstance(verdict, dict) and not _infra(verdict) else None


def _cache_write(cache: Path, key: str, verdict: dict | None) -> None:
    if _infra(verdict):
        return
    path = cache / key[:2] / f"{key}.json"
    tmp = path.with_name(f"{path.name}.tmp{os.getpid()}-{threading.get_ident()}")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp.write_text(json.dumps(verdict, default=str))
        os.replace(tmp, path)
    except OSError as e:  # a cache that cannot be written costs the next replay a probe, nothing else
        log.warning("grader replay: home cache write %s failed: %s", key[:12], e)
        tmp.unlink(missing_ok=True)


def check(
    package: Path,
    *,
    parent: Path,
    original: Path | None,
    finals: list[Path],
    probe: Callable[..., dict | None],
    scratch: Path,
    resources: dict | None = None,
    pretest_file: Path | None = None,
    max_finals: int = MAX_FINALS,
) -> dict:
    """Replay what earlier graders passed under ``package``'s grader.

    ``probe(work, resources=..., pretest_file=...)`` is feedback_loop's
    daytona_probe. Returns ``ok`` False with ``why`` when some solution passes
    where it was graded before and fails here."""
    items: list[_Item] = []
    seen = {_solution_digest(package / "solution")}
    for kind, home in (("parent_reference", parent), ("original_reference", original)):
        digest = _solution_digest(home / "solution") if home is not None else None
        if digest is None or digest in seen:
            continue  # the oracle, or the other reference, already ran it
        seen.add(digest)
        items.append(_Item(kind, kind, home, solution_dir=home / "solution"))
    chosen = finals[-max_finals:] if max_finals > 0 else []
    for path in chosen:
        try:
            actions = actions_from_record(path)
        except (OSError, ValueError, KeyError) as e:
            log.warning("grader replay: unreadable record %s: %s", path, e)
            continue
        items.append(_Item(f"{path.parent.parent.parent.name}/{path.name}", "final", parent, actions=actions))
    summary = {
        "finals_available": len(finals),
        "finals_replayed": sum(1 for i in items if i.kind == "final"),
        "references_replayed": sorted(i.kind for i in items if i.kind != "final"),
    }
    if not items:
        return {"ok": True, **summary, "results": [], "note": "nothing to replay"}

    scratch.mkdir(parents=True, exist_ok=True)
    concurrent, cache, cache_hits = home_concurrent(), home_cache(), []
    speculate = speculate_recorded()

    def cache_key(work: Path) -> str | None:
        try:
            return probe_key(work, resources, pretest_file)
        except OSError as e:  # unreadable staged copy: run the probe uncached
            log.warning("grader replay: home cache key for %s failed: %s", work.name, e)
            return None

    def run(i: int, item: _Item, where: Path, label: str) -> dict | None:
        work = scratch / f"{i:02d}-{label}"
        try:
            stage_package(
                where, work, solution_dir=item.solution_dir, actions=item.actions
            )
            key = cache_key(work) if cache is not None and label == "home" else None
            if key is not None and (hit := _cache_read(cache, key)) is not None:
                cache_hits.append(i)
                return hit
            if speculate and label == "rewrite" and item.actions is not None:
                verdict = probe(work, resources=resources, pretest_file=pretest_file, speculate_recorded=True)
            else:
                verdict = probe(work, resources=resources, pretest_file=pretest_file)
            if key is not None:
                _cache_write(cache, key, verdict)
            return verdict
        except OSError as e:  # staging the copy: this host, not the rewrite
            return {"ok": False, "stage": "package_error", "why": f"{type(e).__name__}: {e}"}
        finally:
            shutil.rmtree(work, ignore_errors=True)

    try:
        if concurrent:
            # Both waves at once; the home results read are exactly the ones the sequential branch asks for.
            with ThreadPoolExecutor(max_workers=2 * len(items)) as pool:
                here_f = [pool.submit(run, i, item, package, "rewrite") for i, item in enumerate(items)]
                home_f = [pool.submit(run, i, item, item.home, "home") for i, item in enumerate(items)]
                here = [f.result() for f in here_f]
                redo = [
                    i for i, v in enumerate(here) if not (v or {}).get("ok") and not _infra(v)
                ]
                home = {i: home_f[i].result() for i in redo}
        else:
            with ThreadPoolExecutor(max_workers=len(items)) as pool:
                here = list(
                    pool.map(lambda a: run(a[0], a[1], package, "rewrite"), enumerate(items))
                )
                redo = [
                    i for i, v in enumerate(here) if not (v or {}).get("ok") and not _infra(v)
                ]
                home = dict(
                    zip(redo, pool.map(lambda i: run(i, items[i], items[i].home, "home"), redo))
                )
    finally:
        shutil.rmtree(scratch, ignore_errors=True)

    results = []
    for i, (item, v) in enumerate(zip(items, here)):
        if (v or {}).get("ok"):
            verdict = "pass"
        elif _infra(v):
            verdict = "error"
        elif (home.get(i) or {}).get("ok"):
            verdict = "stricter"
        elif _infra(home.get(i)):
            verdict = "error"
        else:
            verdict = "unreplayable"
        row = {"name": item.name, "kind": item.kind, "verdict": verdict, "rewrite": _brief(v)}
        if i in home:
            row["home"] = _brief(home[i])
        results.append(row)
    counts: dict[str, int] = {}
    for r in results:
        counts[r["verdict"]] = counts.get(r["verdict"], 0) + 1
    stricter = [r["name"] for r in results if r["verdict"] == "stricter"]
    out = {"ok": not stricter, **summary, "counts": counts, "results": results}
    if concurrent:
        out["home_wave"] = "concurrent"
    if cache is not None:
        out["home_cache_hits"] = len(cache_hits)
    if speculate:
        out["rewrite_speculated"] = True
    if stricter:
        out["why"] = (
            f"{len(stricter)} solution(s) the earlier grader passed fail the "
            f"rewrite's grader: {', '.join(stricter)}"
        )[:300]
    return out
