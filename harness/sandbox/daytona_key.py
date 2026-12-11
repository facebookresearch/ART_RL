# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Hot reload of the Daytona API key from a file, once per training step.

``TT_DAYTONA_API_KEY_FILE`` names a file holding the key. Unset, nothing here
runs and every process keeps the ``DAYTONA_API_KEY`` it started with. Set, the
controller reads the file at each step boundary (bounded by a timeout, since
shared FUSE storage can hang a read forever) and, when the key changed, pushes
it to every process that creates sandboxes. No sandbox create reads the file.

``TT_DAYTONA_CACHE_BUST_FILE`` does the same for the Dockerfile cache bust
(``daytona.cache_bust_label``): first line a token, then the task ids it applies
to, one per line or comma-separated. An empty or missing file means no
file-driven cache bust, and the ``TT_DAYTONA_CACHE_BUST*`` env vars apply.
"""

from __future__ import annotations

import hashlib
import logging
import os
import re
import threading
from collections.abc import Awaitable, Callable

logger = logging.getLogger(__name__)

KEY_FILE_ENV = "TT_DAYTONA_API_KEY_FILE"
CACHE_BUST_FILE_ENV = "TT_DAYTONA_CACHE_BUST_FILE"
CACHE_BUST_TOKEN_RE = r"[A-Za-z0-9._-]+"
KEY_PREFIX = "dtn_"
READ_TIMEOUT_SEC = 10.0
_MAX_KEY_BYTES = 4096
_MAX_CACHE_BUST_BYTES = 1 << 20


def fingerprint(key: str | None) -> str:
    """Short, non-reversible id of a key, safe to log."""
    if not key:
        return "none"
    return hashlib.sha256(key.encode()).hexdigest()[:8]


def parse_key(raw: str) -> str | None:
    """The key in ``raw``, or None if it does not look like one."""
    key = raw.strip()
    if not key.startswith(KEY_PREFIX) or len(key) == len(KEY_PREFIX):
        return None
    if any(ch.isspace() for ch in key):
        return None
    return key


class BoundedFileReader:
    """Reads a small file on a daemon thread, waiting at most ``timeout_sec``.

    A read that hangs keeps its thread; no new read starts until it returns, so
    a hung mount costs one thread, not one per step. ``missing_ok`` reads a
    missing file as empty instead of as a failure.
    """

    def __init__(
        self,
        path: str,
        *,
        tag: str,
        max_bytes: int,
        missing_ok: bool = False,
        timeout_sec: float = READ_TIMEOUT_SEC,
    ) -> None:
        self.path = path
        self.tag = tag
        self.max_bytes = max_bytes
        self.missing_ok = missing_ok
        self.timeout_sec = timeout_sec
        self._hung: threading.Thread | None = None

    def _read_raw(self) -> str:
        try:
            with open(self.path, "rb") as f:
                return f.read(self.max_bytes).decode("utf-8", errors="replace")
        except FileNotFoundError:
            if self.missing_ok:
                return ""
            raise

    def read_raw(self) -> str | None:
        """The file's text, or None (with a warning) on any failure."""
        if self._hung is not None:
            if self._hung.is_alive():
                logger.warning(
                    f"[{self.tag}] previous read of {self.path} still hung; "
                    "keeping the current value"
                )
                return None
            self._hung = None
        result: dict[str, object] = {}

        def run() -> None:
            try:
                result["raw"] = self._read_raw()
            except Exception as e:  # noqa: BLE001 - reported below
                result["error"] = e

        thread = threading.Thread(target=run, name=f"{self.tag}-read", daemon=True)
        thread.start()
        thread.join(self.timeout_sec)
        if thread.is_alive():
            self._hung = thread
            logger.warning(
                f"[{self.tag}] read of {self.path} timed out after "
                f"{self.timeout_sec:.0f}s; keeping the current value"
            )
            return None
        if "error" in result:
            e = result["error"]
            logger.warning(
                f"[{self.tag}] read of {self.path} failed "
                f"({type(e).__name__}: {e}); keeping the current value"
            )
            return None
        return str(result.get("raw", ""))


class KeyFileReader(BoundedFileReader):
    """Bounded read of the key file; ``read`` returns the key or None."""

    def __init__(self, path: str, *, timeout_sec: float = READ_TIMEOUT_SEC) -> None:
        super().__init__(
            path, tag="daytona-key", max_bytes=_MAX_KEY_BYTES, timeout_sec=timeout_sec
        )

    def read(self) -> str | None:
        """The key in the file, or None (with a warning) on any failure."""
        raw = self.read_raw()
        if raw is None:
            return None
        key = parse_key(raw)
        if key is None:
            logger.warning(
                f"[daytona-key] {self.path} holds no valid key (empty, whitespace "
                f"or not starting with {KEY_PREFIX!r}); keeping the current key"
            )
        return key


PushFn = Callable[[str, int], Awaitable[bool]]


class KeyReloader:
    """Controller side: one file read per step; push a changed key until every
    process has it.

    ``push(key, step)`` returns True once every sandbox-creating process holds
    ``key``; on False the same key is pushed again at the next step.
    """

    def __init__(
        self,
        path: str,
        *,
        initial_key: str | None,
        timeout_sec: float = READ_TIMEOUT_SEC,
    ) -> None:
        self.reader = KeyFileReader(path, timeout_sec=timeout_sec)
        self.fp = fingerprint(initial_key)
        # Set once the file's key differs from the startup key.
        self.key: str | None = None
        self.step = 0
        self._unpushed = False

    @classmethod
    def from_env(cls) -> KeyReloader | None:
        path = os.environ.get(KEY_FILE_ENV, "").strip()
        if not path:
            return None
        logger.info(f"[daytona-key] reloading the key from {path} once per step")
        return cls(path, initial_key=os.environ.get("DAYTONA_API_KEY"))

    async def check(self, step: int, push: PushFn) -> None:
        import asyncio

        key = await asyncio.to_thread(self.reader.read)
        if key is not None and fingerprint(key) != self.fp:
            logger.info(
                f"[daytona-key] key file changed fp={self.fp} -> "
                f"fp={fingerprint(key)} at step {step}"
            )
            self.key, self.fp, self.step = key, fingerprint(key), step
            self._unpushed = True
        if self._unpushed and self.key is not None:
            self._unpushed = not await push(self.key, step)


CacheBust = tuple[str, tuple[str, ...]]
CacheBustPushFn = Callable[[str, list[str], int], Awaitable[bool]]


def parse_cache_bust(raw: str) -> CacheBust | None:
    """``(token, task ids)`` from the file text; ``("", ())`` when it is empty;
    None when the token is malformed.

    First line: the token, optionally followed by comma-separated task ids. Then
    task ids, one per line or comma-separated. No task ids = every Dockerfile,
    as with ``TT_DAYTONA_CACHE_BUST`` alone.
    """
    text = raw.strip()
    if not text:
        return "", ()
    first, _, rest = text.partition("\n")
    head = [t.strip() for t in first.split(",")]
    token = head[0]
    if not re.fullmatch(CACHE_BUST_TOKEN_RE, token):
        return None
    tasks = {t for t in re.split(r"[,\s]+", ",".join(head[1:]) + "," + rest) if t}
    return token, tuple(sorted(tasks))


class CacheBustReloader:
    """Controller side: one read of the cache-bust file per step; push a changed
    ``(token, task ids)`` until every sandbox-creating process has it.

    ``push(token, tasks, step)`` returns True once every process holds it; on
    False the same value is pushed again at the next step. ``token == ""`` clears
    the file-driven override.
    """

    def __init__(self, path: str, *, timeout_sec: float = READ_TIMEOUT_SEC) -> None:
        self.reader = BoundedFileReader(
            path,
            tag="daytona-cache-bust",
            max_bytes=_MAX_CACHE_BUST_BYTES,
            missing_ok=True,
            timeout_sec=timeout_sec,
        )
        # What every process should hold; ("", ()) = no override (startup state).
        self.value: CacheBust = ("", ())
        self.step = 0
        self._unpushed = False

    @classmethod
    def from_env(cls) -> CacheBustReloader | None:
        path = os.environ.get(CACHE_BUST_FILE_ENV, "").strip()
        if not path:
            return None
        logger.info(f"[daytona-cache-bust] reloading from {path} once per step")
        return cls(path)

    async def check(self, step: int, push: CacheBustPushFn) -> None:
        import asyncio

        raw = await asyncio.to_thread(self.reader.read_raw)
        if raw is not None:
            value = parse_cache_bust(raw)
            if value is None:
                logger.warning(
                    f"[daytona-cache-bust] {self.reader.path}: first line is not a "
                    f"token matching {CACHE_BUST_TOKEN_RE}; keeping the current value"
                )
            elif value != self.value:
                logger.info(
                    f"[daytona-cache-bust] file changed token={value[0] or 'none'} "
                    f"tasks={len(value[1])} at step {step}"
                )
                self.value, self.step = value, step
                self._unpushed = True
        if self._unpushed:
            token, tasks = self.value
            self._unpushed = not await push(token, list(tasks), step)
