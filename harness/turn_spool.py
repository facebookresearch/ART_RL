# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Per-turn spool for streaming validation (``validation.stream.turn_spool``, off by default).

A stream started with the spool on binds each group it starts to a directory
(``bind``); a terminus session inside that group writes one small JSON file per
event under it, so a reader on another host can follow an attempt turn by turn
while it runs::

    <stream output>/turns/<batch>/<row:05d>/<session>/e00000.json   {"seq", "t", "kind", ...}

Events: ``start``; ``commands`` (the turn's full reply as the policy wrote it,
the keystrokes the parser extracted from it, and whether it marked the task
complete);
``observation`` (the terminal output the next turn is shown); ``end`` (finish
reason and turns). Nothing is bound unless the stream binds it, so the batch
pass and a stream without the spool write nothing and behave as before.

Writes go through a pool of background threads: a slow shared filesystem must
not stall the event loop the rollouts run on, and one writer could not keep up
(an event's create + rename costs ~1 s on the shared filesystem from a job
host; at a dozen attempts the backlog reached minutes). Order within a session
is by file name (seq), which readers follow. A failed write is logged and
dropped, never raised into a rollout.

``TOOL_SPOOL_MODE=jsonl`` (env; default ``files`` = the above, unchanged) keeps
one append-only file per session instead::

    <stream output>/turns/<batch>/<row:05d>/<session>/events.jsonl   one event per line

Events are buffered per session and written every ``TOOL_SPOOL_FLUSH_SEC``
(1 s) in one write per session with new events, by a pool of threads: no file
create or rename per event, and a reader follows a byte offset instead of
listing a directory. Each batch is written at the session's committed byte
offset; a failed write keeps its events and is retried (backoff to 30 s) after
truncating back to that offset, so the file only ever holds whole events in
seq order, none dropped and none twice. A reader consumes complete lines only.
"""

from __future__ import annotations

import atexit
import contextvars
import errno
import json
import logging
import os
import queue
import re
import threading
import time
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)

SPOOL_DIRNAME = "turns"


@dataclass(frozen=True, slots=True)
class SpoolTarget:
    """The directory one stream group's sessions spool into.

    ``sessions`` (student tries, ``bind_sessions``) names each session's
    directory and forces jsonl; ``opened`` then holds every spool a session
    opened and ``versions`` the last generation's policy versions per session,
    stamped onto its ``commands`` events. All three are None for a stream."""

    root: Path
    sessions: dict[str, str] | None = None
    opened: dict | None = None
    versions: dict[str, tuple[int, int]] | None = None


_CURRENT: contextvars.ContextVar[SpoolTarget | None] = contextvars.ContextVar(
    "turn_spool_target", default=None
)


def group_dir(root: str | os.PathLike, batch: str, row_index: int) -> Path:
    return Path(root) / batch / f"{row_index:05d}"


def bind(root: str | os.PathLike, batch: str, row_index: int) -> contextvars.Token:
    """Bind tasks created until ``unbind`` to this group's spool directory."""
    return _CURRENT.set(SpoolTarget(root=group_dir(root, batch, row_index)))


def unbind(token: contextvars.Token) -> None:
    _CURRENT.reset(token)


def bind_sessions(
    directory: str | os.PathLike, sessions: dict[str, str]
) -> tuple[contextvars.Token, SpoolTarget]:
    """Bind tasks created until ``unbind`` to ``directory``, with session
    ``sid`` spooling (jsonl) into ``directory/sessions[sid]/events.jsonl``."""
    target = SpoolTarget(
        root=Path(directory), sessions=dict(sessions), opened={}, versions={}
    )
    return _CURRENT.set(target), target


NUM_WRITERS = 16
WRITE_TRIES = 3
_writes: queue.Queue[tuple[Path, dict] | None] = queue.Queue()
_writers: list[threading.Thread] = []
_writer_lock = threading.Lock()


def _write_loop() -> None:
    while True:
        job = _writes.get()
        if job is None:
            return
        path, value = job
        try:
            for attempt in range(WRITE_TRIES):
                try:
                    path.parent.mkdir(parents=True, exist_ok=True)
                    tmp = path.with_name(f".{path.name}.tmp")
                    tmp.write_text(json.dumps(value, ensure_ascii=False))
                    os.replace(tmp, path)
                    break
                except Exception as e:  # never let a spool write reach a rollout
                    if attempt + 1 == WRITE_TRIES:
                        # Dropped: the reader skips a gap it has waited out (student_tool_broker GAP_SKIP_SEC).
                        logger.warning(
                            f"[turn-spool] write {path} failed {WRITE_TRIES}x, dropped: "
                            f"{type(e).__name__}: {e}"
                        )
                    else:
                        time.sleep(0.5 * 2**attempt)
        finally:
            _writes.task_done()


def _ensure_writer() -> None:
    with _writer_lock:
        _writers[:] = [t for t in _writers if t.is_alive()]
        while len(_writers) < NUM_WRITERS:
            t = threading.Thread(
                target=_write_loop, name=f"turn-spool-writer-{len(_writers)}", daemon=True
            )
            t.start()
            _writers.append(t)


def flush(timeout: float = 10.0) -> bool:
    """Wait until queued writes are done (tests, shutdown). True if drained."""
    deadline = time.monotonic() + timeout
    while _writes.unfinished_tasks or not _jsonl_drained():
        if time.monotonic() > deadline:
            return False
        time.sleep(0.01)
    return True


_SAFE = re.compile(r"[^A-Za-z0-9_.-]+")


class SessionSpool:
    """One terminus session's events, numbered in the order they happen."""

    def __init__(self, directory: Path) -> None:
        self.directory = directory
        self._seq = 0

    def write(self, kind: str, **fields) -> None:
        value = {"seq": self._seq, "t": round(time.time(), 3), "kind": kind, **fields}
        path = self.directory / f"e{self._seq:05d}.json"
        self._seq += 1
        _ensure_writer()
        _writes.put((path, value))


# ---- TOOL_SPOOL_MODE=jsonl: one append-only events.jsonl per session ----

JSONL_NAME = "events.jsonl"
FLUSH_SEC = float(os.environ.get("TOOL_SPOOL_FLUSH_SEC", "1.0"))
MAX_BACKOFF_SEC = 30.0


def spool_mode() -> str:
    mode = os.environ.get("TOOL_SPOOL_MODE", "files").strip().lower() or "files"
    if mode not in ("files", "jsonl"):
        logger.warning(f"[turn-spool] TOOL_SPOOL_MODE={mode!r} unknown; using 'files'")
        return "files"
    return mode


# ftruncate is refused (EOPNOTSUPP) on some FUSE mounts; the cut only drops
# a partial tail of the same bytes the retry rewrites at the same offset.
_FTRUNCATE_UNSUPPORTED = {errno.EOPNOTSUPP, errno.ENOTSUP, errno.EINVAL, errno.ENOSYS}


def _cut_back(fd: int, offset: int) -> None:
    try:
        os.ftruncate(fd, offset)
    except OSError as e:
        if e.errno not in _FTRUNCATE_UNSUPPORTED:
            raise


def _backoff(failures: int) -> float:
    return min(MAX_BACKOFF_SEC, 0.5 * 2.0 ** min(max(failures - 1, 0), 16))


class JsonlSessionSpool:
    """One session's events as lines of ``<directory>/events.jsonl``.

    ``write`` only serializes the event into the session's pending buffer; the
    flusher writes the buffer at ``committed`` (bytes known written) and moves
    ``committed`` past it only once the write and close succeeded. A failure
    leaves the buffer as it was, so the retry writes the same bytes at the same
    offset (after cutting any partial write off), followed by later events."""

    def __init__(self, directory: Path) -> None:
        self.directory = directory
        self.path = directory / JSONL_NAME
        self._seq = 0
        self.lock = threading.Lock()
        self.pending: list[bytes] = []
        self.committed = 0
        self.torn = False  # the last write failed: cut back to committed first
        self.failures = 0
        self.next_try = 0.0
        self.in_flight = False
        self.closed = False
        self._dir_made = False

    def write(self, kind: str, **fields) -> None:
        value = {"seq": self._seq, "t": round(time.time(), 3), "kind": kind, **fields}
        line = (json.dumps(value, ensure_ascii=False) + "\n").encode("utf-8")
        with self.lock:
            self._seq += 1
            self.pending.append(line)
            if kind == "end":
                self.closed = True
        _ensure_flusher()
        with _sessions_lock:
            _sessions[id(self)] = self

    def flush_once(self) -> bool:
        """Write what is pending now; True if it is all written (or nothing was)."""
        with self.lock:
            n = len(self.pending)
            data = b"".join(self.pending)
            torn = self.torn
            offset = self.committed
        if not n:
            return True
        try:
            if not self._dir_made:
                self.directory.mkdir(parents=True, exist_ok=True)
                self._dir_made = True
            fd = os.open(self.path, os.O_WRONLY | os.O_CREAT, 0o644)
            try:
                if torn:
                    _cut_back(fd, offset)
                done = 0
                while done < len(data):
                    done += os.pwrite(fd, data[done:], offset + done)
            finally:
                os.close(fd)  # FUSE reports a failed flush here
        except Exception as e:  # never let a spool write reach a rollout
            with self.lock:
                self.torn = True
                self.failures += 1
                self.next_try = time.monotonic() + _backoff(self.failures)
                failures = self.failures
            if failures == 1 or failures % 10 == 0:
                logger.warning(
                    f"[turn-spool] write {self.path} failed ({failures}x, {n} events kept, "
                    f"retrying): {type(e).__name__}: {e}"
                )
            return False
        with self.lock:
            del self.pending[:n]
            self.committed = offset + len(data)
            self.torn = False
            self.failures = 0
            self.next_try = 0.0
        return True


_sessions: dict[int, JsonlSessionSpool] = {}
_sessions_lock = threading.Lock()
_flusher: list[threading.Thread] = []
_flush_pool: list = []
_flusher_lock = threading.Lock()


def _flush_one(s: JsonlSessionSpool) -> None:
    try:
        s.flush_once()
    finally:
        with s.lock:
            s.in_flight = False
            finished = s.closed and not s.pending
        if finished:
            with _sessions_lock:
                _sessions.pop(id(s), None)


def _flush_tick(pool) -> None:
    now = time.monotonic()
    with _sessions_lock:
        sessions = list(_sessions.values())
    for s in sessions:
        with s.lock:
            if s.in_flight or not s.pending or s.next_try > now:
                continue
            s.in_flight = True
        pool.submit(_flush_one, s)


def _flush_loop(pool) -> None:
    while True:
        time.sleep(FLUSH_SEC)
        try:
            _flush_tick(pool)
        except Exception as e:  # keep flushing
            logger.warning(f"[turn-spool] flush tick failed: {type(e).__name__}: {e}")


def _ensure_flusher() -> None:
    with _flusher_lock:
        if _flusher and _flusher[0].is_alive():
            return
        from concurrent.futures import ThreadPoolExecutor

        if not _flush_pool:
            _flush_pool.append(
                ThreadPoolExecutor(max_workers=NUM_WRITERS, thread_name_prefix="turn-spool-jsonl")
            )
        t = threading.Thread(
            target=_flush_loop, args=(_flush_pool[0],), name="turn-spool-flusher", daemon=True
        )
        t.start()
        _flusher[:] = [t]


def _jsonl_drained() -> bool:
    with _sessions_lock:
        sessions = list(_sessions.values())
    for s in sessions:
        with s.lock:
            if s.pending or s.in_flight:
                return False
    return True


def flush_jsonl_now(timeout: float = 10.0) -> bool:
    """Write every pending jsonl session in this thread (shutdown), ignoring backoff."""
    deadline = time.monotonic() + timeout
    with _sessions_lock:
        sessions = list(_sessions.values())
    ok = True
    for s in sessions:
        while time.monotonic() < deadline:
            with s.lock:
                busy = s.in_flight
                if not busy:
                    s.in_flight = True
            if not busy:
                break
            time.sleep(0.01)
        else:
            return False
        try:
            ok = s.flush_once() and ok
        finally:
            with s.lock:
                s.in_flight = False
    return ok


atexit.register(lambda: _sessions and flush_jsonl_now(timeout=10.0))


class _VersionedJsonlSessionSpool(JsonlSessionSpool):
    """A ``bind_sessions`` session: each ``commands`` event carries the policy
    versions of the generation it parsed."""

    def __init__(self, directory: Path, session_id: str, versions: dict) -> None:
        super().__init__(directory)
        self._session_id = session_id
        self._versions = versions
        # The session's number (its directory name), on every event.
        self._index = int(directory.name) if directory.name.isdigit() else None

    def write(self, kind: str, **fields) -> None:
        if kind == "commands" and "policy_version" not in fields:
            span = self._versions.get(self._session_id)
            if span is not None:
                fields["policy_version_min"], fields["policy_version"] = span
        if self._index is not None:
            fields["session"] = self._index
        super().write(kind, **fields)


def open_session(session_id: str) -> SessionSpool | JsonlSessionSpool | None:
    """The spool for a session in a bound group, or None (the default: no spool)."""
    target = _CURRENT.get()
    if target is None:
        return None
    if target.sessions is not None:
        sid = str(session_id)
        name = target.sessions.get(sid) or _SAFE.sub("_", sid or "session")[:120]
        spool = _VersionedJsonlSessionSpool(
            target.root / name, sid, target.versions if target.versions is not None else {}
        )
        if target.opened is not None:
            target.opened[sid] = spool
        return spool
    name = _SAFE.sub("_", str(session_id or "session"))[:120] or "session"
    if spool_mode() == "jsonl":
        return JsonlSessionSpool(target.root / name)
    return SessionSpool(target.root / name)


def commands_event(result, content: object = None) -> dict:
    """What a parsed turn said and did: the reply text as written, its keystrokes
    and durations, and whether it marked the task complete."""
    commands = []
    for command in getattr(result, "commands", None) or []:
        keys = getattr(command, "keystrokes", None)
        if keys is None:
            continue
        entry = {"keystrokes": str(keys)}
        duration = getattr(command, "duration", None)
        if isinstance(duration, (int, float)):
            entry["duration"] = duration
        commands.append(entry)
    return {
        "reply": content if isinstance(content, str) else "",
        "commands": commands,
        "task_complete": bool(getattr(result, "is_task_complete", False)),
        "parse_error": bool(getattr(result, "error", None)),
    }


def ensure_end(target: SpoolTarget, session_id: str, **fields) -> None:
    """Close a ``bind_sessions`` session whose harness wrote no ``end`` (a
    non-spooling harness, a boot failure, a cancel before it started)."""
    sid = str(session_id)
    opened = target.opened if target.opened is not None else {}
    spool = opened.get(sid)
    if spool is None:
        name = (target.sessions or {}).get(sid) or _SAFE.sub("_", sid or "session")[:120]
        spool = _VersionedJsonlSessionSpool(target.root / name, sid, {})
        opened[sid] = spool
        spool.write("start", session=sid)
    if isinstance(spool, JsonlSessionSpool) and not spool.closed:
        spool.write("end", **fields)
