# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""The student's record across tasks now (vertical teacher memory, EVOLVE_HIER_MEMORY).

Under EVOLVE_HIER_MEMORY the loop stages traces/peers/ beside a harder or easier
rewrite's attempts: up to PEER_COUNT other tasks whose latest training group in
the signal's run came out inside the target band (EVOLVE_HARDER_TARGET, else
DEFAULT_BAND), each with its instruction and the commands of one solved and one
failed attempt, outputs left out. rewriter_v2new._memory_job names them in the
author's prompt. Under traces/ only, so the blind verifier never sees it.

Selection reads the run's rollouts/ listing once per run every CACHE_SEC and
opens only the header lines of the groups it considers. Any failure here is
logged and stages nothing: the rewrite goes on without the reference.

EVOLVE_PEER_RUN=<run dir> (default unset) takes the peers from that run instead of the
signal's. An EvolveBench root holds only the signal groups it staged (offline_stage.py),
every one of them all-pass or all-fail, so no group there is ever in band and the
signal's own run stages no peer. Pointed at the run the signals were cut from, the
peers are that run's groups at or before the signal's group, the same student at the
same time, and their instructions come from that run's root.
EVOLVE_PEER_MAX_GROUP=<N> (with EVOLVE_PEER_RUN; default unset) takes groups at or before N
instead, whatever the signal's group: a signal from a separate measurement (an easier signal
from a base k=12 measurement has a negative group number) still gets peers from the same
early point of that run. The peer run's file listing is read once per process
(_group_index): it is a finished run, and listing it on a results disk takes minutes.
A live run's listing is reused for LIVE_LISTING_TTL_SEC by every worker in the process
(_live_groups): on the FUSE mount one listing takes minutes, and every rewrite start needs one.
"""

from __future__ import annotations

import logging
import os
import re
import shutil
import threading
import time
from pathlib import Path

import simplify_operators as so

from tmax import layout, rollout_record

log = logging.getLogger(__name__)

PEER_COUNT = 4
# Solved-count band out of so.TARGET_GROUP when EVOLVE_HARDER_TARGET is unset.
DEFAULT_BAND = "3-8"
# Groups examined, newest first, before giving up on filling PEER_COUNT.
MAX_GROUPS_SCANNED = 80
CACHE_SEC = 600
# A live run's rollouts/ listing is reused this long before it is read again.
LIVE_LISTING_TTL_SEC = 300
INSTRUCTION_CHARS = 3000
COMMAND_CHARS = 300
COMMANDS_CHARS = 6000

_RECORD = re.compile(r"g(\d+)-r(\d+)\.jsonl")
_cache: dict[Path | tuple[Path, int], tuple[float, list[dict]]] = {}
_cache_lock = threading.Lock()
# EVOLVE_PEER_RUN: run path -> {task directory: its group numbers}, read once per process.
_index: dict[Path, dict[Path, list[int]]] = {}
# Live run path -> (monotonic time listed, listing). Shares _index_lock, held while listing,
# so concurrent workers wait for one listing instead of each reading the mount.
_live: dict[Path, tuple[float, dict[Path, list[int]]]] = {}
_index_lock = threading.Lock()


def _band(total: int) -> tuple[int, int]:
    if os.environ.get("EVOLVE_HARDER_TARGET", "").strip():
        band = so.target_band("EVOLVE_HARDER_TARGET", total)
    else:
        lo, hi = (int(x) * total / so.TARGET_GROUP for x in DEFAULT_BAND.split("-"))
        lo = min(max(1, int(lo + 0.5)), total - 1)
        band = lo, min(max(lo, int(hi + 0.5)), total - 1)
    assert band is not None
    return band


def _list_groups(run: layout.Run) -> dict[Path, list[int]]:
    """Each task directory's group numbers. File names only: no record is opened."""
    out: dict[Path, list[int]] = {}
    if not run.rollouts.is_dir():
        return out
    for task_dir in run.rollouts.iterdir():
        try:
            names = os.listdir(task_dir)
        except OSError:
            continue
        out[task_dir] = [int(m[1]) for p in names if (m := _RECORD.fullmatch(p))]
    return out


def _group_index(run: layout.Run) -> dict[Path, list[int]]:
    """_list_groups of a finished run (EVOLVE_PEER_RUN), read once per process."""
    with _index_lock:
        if run.path not in _index:
            _index[run.path] = _list_groups(run)
        return _index[run.path]


def _live_groups(run: layout.Run) -> dict[Path, list[int]]:
    """_list_groups of a live run, reused for LIVE_LISTING_TTL_SEC. Shared: read only."""
    with _index_lock:
        hit = _live.get(run.path)
        if hit is None or time.monotonic() - hit[0] >= LIVE_LISTING_TTL_SEC:
            hit = _live[run.path] = (time.monotonic(), _list_groups(run))
        return hit[1]


def _latest_groups(run: layout.Run, upto: int | None = None,
                   fixed: bool = False) -> list[tuple[int, Path]]:
    """(group, task directory) for each task's newest training group (at or
    before group ``upto`` when given), newest first. ``fixed``: the run is
    finished, so its listing comes from _group_index; else from _live_groups."""
    listing = _group_index(run) if fixed else _live_groups(run)
    out = []
    for task_dir, all_groups in listing.items():
        groups = [g for g in all_groups if upto is None or g <= upto]
        if groups:
            out.append((max(groups), task_dir))
    return sorted(out, key=lambda g: g[0], reverse=True)


def _peer(task_dir: Path, group: int) -> dict | None:
    """One group's tally and a solved and a failed record, or None when it is
    outside the band or has no usable attempt of either kind."""
    heads = []
    records = task_dir.glob(f"g{group}-r*.jsonl")
    for path in sorted(records, key=lambda p: int(_RECORD.fullmatch(p.name)[2])):
        try:
            head = rollout_record.read_header(path)
        except (OSError, ValueError):
            continue
        if head.get("infra_failed") or not isinstance(head.get("reward"), (int, float)):
            continue
        heads.append((head, path))
    if len(heads) < 2:
        return None
    solved = [p for h, p in heads if h["reward"] >= 1.0]
    failed = [p for h, p in heads if h["reward"] < 1.0]
    lo, hi = _band(len(heads))
    if not (lo <= len(solved) <= hi) or not failed:
        return None
    head = heads[0][0]
    return {
        "task": head.get("task") or task_dir.name,
        "rev": head.get("rev"),
        "run": head.get("run"),
        "group": group,
        "solved": len(solved),
        "total": len(heads),
        "solved_record": str(solved[0]),
        "failed_record": str(failed[0]),
    }


def select(run: layout.Run, upto: int | None = None, fixed: bool = False) -> list[dict]:
    """Up to PEER_COUNT + 1 in-band groups, newest first (one spare for when
    the task being rewritten is among them), at or before group ``upto`` when
    given. Cached per run and ``upto`` for CACHE_SEC."""
    key = run.path if upto is None else (run.path, upto)
    with _cache_lock:
        hit = _cache.get(key)
        if hit and time.monotonic() - hit[0] < CACHE_SEC:
            return hit[1]
    peers: list[dict] = []
    for group, task_dir in _latest_groups(run, upto, fixed)[:MAX_GROUPS_SCANNED]:
        if (peer := _peer(task_dir, group)) is not None:
            peers.append(peer)
            if len(peers) > PEER_COUNT:
                break
    with _cache_lock:
        _cache[key] = (time.monotonic(), peers)
    return peers


def commands(record: Path) -> str:
    """The commands an attempt ran, turn by turn, without their output."""
    _head, turns = rollout_record.read_record(record)
    lines = []
    for turn in turns:
        cmd = "".join(turn.get("keystrokes") or ()).strip()
        if len(cmd) > COMMAND_CHARS:
            cmd = cmd[:COMMAND_CHARS] + " [cut]"
        if cmd or turn.get("task_complete"):
            lines.append(f"## turn {turn.get('turn')}\n{cmd or '(submitted)'}\n")
    text = "\n".join(lines)
    if len(text) > COMMANDS_CHARS:
        text = text[:COMMANDS_CHARS] + f"\n[cut: {len(turns)} turns in all]\n"
    return text


def _instruction(root: layout.Root, task: str, rev) -> str:
    path = root.evolution.task(task).rev(int(rev or 0)) / "instruction.md"
    if not path.is_file() and not rev:
        sources = root.data / "sources"
        found = sorted(sources.glob(f"*/tasks/{task}/instruction.md")) if sources.is_dir() else []
        path = found[0] if found else path
    text = path.read_text(errors="replace") if path.is_file() else ""
    if len(text) > INSTRUCTION_CHARS:
        text = text[:INSTRUCTION_CHARS] + "\n[cut]\n"
    return text


def stage(root: layout.Root, task_id: str, traces: Path, signal: dict) -> int:
    """traces/peers/: index.json (the root's path and the peers) and, per
    peer, instruction.md, solved.md and failed.md. Returns how many peers were
    staged. index.json is written even with none; a failure stages nothing."""
    try:
        if peer_run := os.environ.get("EVOLVE_PEER_RUN", "").strip():
            # <root>/runs/<name>: the peers' instructions come from that run's root.
            run, root = layout.Run(Path(peer_run)), layout.Root(Path(peer_run).parent.parent)
            cap = os.environ.get("EVOLVE_PEER_MAX_GROUP", "").strip()
            peers = select(run, int(cap) if cap else int(signal["group"]), fixed=True)
        else:
            peers = select(root.run(str(signal["run"])))
        peers = [p for p in peers if p["task"] != task_id]
        out = traces / "peers"
        index = []
        for i, peer in enumerate(peers[:PEER_COUNT], 1):
            d = out / f"peer-{i}"
            d.mkdir(parents=True, exist_ok=True)
            (d / "instruction.md").write_text(_instruction(root, peer["task"], peer["rev"]))
            (d / "solved.md").write_text(commands(Path(peer["solved_record"])))
            (d / "failed.md").write_text(commands(Path(peer["failed_record"])))
            index.append({k: peer[k] for k in ("task", "rev", "run", "group", "solved", "total")}
                         | {"dir": f"traces/peers/peer-{i}"})
        out.mkdir(parents=True, exist_ok=True)
        layout.write_json_atomic(out / "index.json", {"root": str(root.path), "peers": index})
        return len(index)
    except Exception:  # noqa: BLE001 -- the reference must never stop a rewrite
        log.warning("%s peer context not staged", task_id, exc_info=True)
        shutil.rmtree(traces / "peers", ignore_errors=True)
        return 0

