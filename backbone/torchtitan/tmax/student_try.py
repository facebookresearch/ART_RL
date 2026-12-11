# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Student tries: a rewriting author's ``./student try`` run by the training controller.

The broker drops a request under ``<root>/evolution/student_tries/requests/``;
the controller claims it (rename into ``claimed/``), runs ``k`` sessions of the
row with the training rollouter, current weights, training sampling, budget,
turn cap and strict rules, and writes ``responses/<rid>.json``. A file
``stop/<rid>`` cancels the try. A positive integer in ``student_tries/max``,
re-read every poll, overrides ``SWE_STUDENT_TRY_MAX`` while the run is up. Turns stream to
``<dump>/student_tries/turns/<rid>/<session>/events.jsonl`` (turn_spool.py).

Nothing here is trained on or reported as validation: the groups carry
negative ids, run with ``non_training=True``, and their results go only to the
response file. ``SWE_STUDENT_TRY=1`` turns the service on (default off).
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path

from harness import turn_spool
from tmax import layout

logger = logging.getLogger(__name__)

MAX_K = 64


@dataclass(frozen=True, kw_only=True, slots=True)
class StudentTryConfig:
    enabled: bool = False
    max_concurrency: int = 16
    """Most requests (rids) running at once; the rest wait in ``requests/``.
    ``student_tries/max`` overrides it at runtime (StudentTryQueue.max_override)."""
    poll_sec: float = 2.0

    def __post_init__(self) -> None:
        if self.max_concurrency < 1 or self.poll_sec <= 0:
            raise ValueError("SWE_STUDENT_TRY_MAX and SWE_STUDENT_TRY_POLL_SEC must be positive")

    @classmethod
    def from_env(cls) -> StudentTryConfig:
        return cls(
            enabled=os.environ.get("SWE_STUDENT_TRY", "0") == "1",
            max_concurrency=int(os.environ.get("SWE_STUDENT_TRY_MAX", "16")),
            poll_sec=float(os.environ.get("SWE_STUDENT_TRY_POLL_SEC", "2")),
        )


class StudentTryQueue:
    def __init__(self, root: layout.Root) -> None:
        self.path = root.evolution.path / "student_tries"
        self.requests = self.path / "requests"
        self.claimed = self.path / "claimed"
        self.responses = self.path / "responses"
        self.stop = self.path / "stop"
        self.max_file = self.path / "max"

    def max_override(self) -> int | None | str:
        """The runtime cap in ``max``: an int, None when there is no file, or
        the file's raw text when it is not a positive integer."""
        try:
            text = self.max_file.read_text()
        except FileNotFoundError:
            return None
        try:
            value = int(text.strip())
        except ValueError:
            return text
        return value if value >= 1 else text

    def pending(self) -> list[Path]:
        if not self.requests.is_dir():
            return []
        paths = []
        for path in self.requests.glob("*.json"):
            try:
                paths.append((path.stat().st_mtime_ns, path.name, path))
            except FileNotFoundError:  # claimed or withdrawn meanwhile
                continue
        return [path for *_, path in sorted(paths)]

    def claim(self, path: Path) -> Path | None:
        """Rename the request into ``claimed/``; None if it is already gone."""
        self.claimed.mkdir(parents=True, exist_ok=True)
        target = self.claimed / path.name
        try:
            os.rename(path, target)
        except FileNotFoundError:
            return None
        return target

    def stopped(self, rid: str) -> bool:
        return (self.stop / rid).exists()

    def respond(self, rid: str, response: dict) -> None:
        """Write the response once every spooled event is on disk: the broker
        stops reading a rid's turns when its response appears."""
        try:
            turn_spool.flush_jsonl_now(timeout=10.0)
        except Exception:  # noqa: BLE001 -- the response matters more
            logger.exception(f"[student-try] {rid}: spool flush failed")
        layout.write_json_atomic(self.responses / f"{rid}.json", response)

    def orphaned_claims(self) -> list[str]:
        """Claimed rids with no response: a previous controller died running them."""
        if not self.claimed.is_dir():
            return []
        return sorted(
            path.stem
            for path in self.claimed.glob("*.json")
            if not (self.responses / path.name).exists()
        )


def response(
    rid: str, status: str, results: list[dict] | None = None, error: str | None = None
) -> dict:
    return {"rid": rid, "status": status, "results": list(results or []), "error": error}


def validate_request(request: dict, rid: str) -> None:
    if request.get("rid") != rid:
        raise ValueError(f"request rid {request.get('rid')!r} does not match its file {rid!r}")
    if not isinstance(request.get("task_row"), dict):
        raise ValueError("task_row must be an object")
    k = request.get("k")
    if not isinstance(k, int) or isinstance(k, bool) or not 1 <= k <= MAX_K:
        raise ValueError(f"k must be an integer in [1, {MAX_K}], got {k!r}")
    max_turns = request.get("max_turns")
    if max_turns is not None and (
        not isinstance(max_turns, int) or isinstance(max_turns, bool) or max_turns < 1
    ):
        raise ValueError(f"max_turns must be null or a positive integer, got {max_turns!r}")


class StudentTryService:
    """Claim, run (bounded) and answer requests; cancel on ``stop/<rid>``."""

    def __init__(
        self,
        queue: StudentTryQueue,
        *,
        config: StudentTryConfig,
        evaluate: Callable[[dict, str], Awaitable[list[dict]]],
    ) -> None:
        self.queue = queue
        self.config = config
        self.evaluate = evaluate
        self.active: dict[str, asyncio.Task] = {}
        self.waiting_count = 0
        self.max_effective = config.max_concurrency
        self._bad_max_text: str | None = None

    @property
    def active_count(self) -> int:
        return len(self.active)

    async def _run(self, rid: str, path: Path) -> None:
        try:
            try:
                request = await asyncio.to_thread(lambda: json.loads(path.read_text()))
                validate_request(request, rid)
                started = time.monotonic()
                results = await self.evaluate(request, rid)
            except asyncio.CancelledError:
                stopped = await asyncio.to_thread(self.queue.stopped, rid)
                await asyncio.to_thread(
                    self.queue.respond,
                    rid,
                    response(rid, "stopped")
                    if stopped
                    else response(rid, "infra_failed", error="controller stopped"),
                )
                raise
            except Exception as error:  # noqa: BLE001 -- answer the broker, keep training
                logger.exception(f"[student-try] {rid} failed")
                await asyncio.to_thread(
                    self.queue.respond,
                    rid,
                    response(
                        rid, "infra_failed", error=f"{type(error).__name__}: {error}"[:300]
                    ),
                )
                return
            all_infra = bool(results) and all(
                r.get("finish_reason") == "infra_failed" for r in results
            )
            error = None
            if all_infra:
                row = results[0].get("row") or {}
                reason = row.get("failure") or row.get("error") or "unknown"
                error = f"every session failed on infrastructure; session 0: {reason}"[:500]
            await asyncio.to_thread(
                self.queue.respond,
                rid,
                response(
                    rid,
                    "infra_failed" if all_infra else "done",
                    results,
                    error,
                ),
            )
            logger.info(
                f"[student-try] {rid} done: k={len(results)} "
                f"rewards={[r.get('reward') for r in results]} "
                f"secs={time.monotonic() - started:.0f}"
            )
        except asyncio.CancelledError:
            raise
        except Exception:  # noqa: BLE001 -- a lost response must not stop the service
            logger.exception(f"[student-try] {rid}: could not write the response")

    async def _refresh_max(self) -> None:
        """Re-read ``max``; a lower cap only stops new claims, running tries finish."""
        try:
            override = await asyncio.to_thread(self.queue.max_override)
        except OSError as error:
            logger.warning(f"[student-try] cannot read {self.queue.max_file}: {error}")
            override = ""
        if isinstance(override, str):
            if override != self._bad_max_text:
                logger.warning(
                    f"[student-try] {self.queue.max_file} holds {override[:40]!r}, not a "
                    f"positive integer; using SWE_STUDENT_TRY_MAX={self.config.max_concurrency}"
                )
            self._bad_max_text = override
            override = None
        else:
            self._bad_max_text = None
        new = self.config.max_concurrency if override is None else override
        if new != self.max_effective:
            logger.info(
                f"[student-try] concurrency cap {self.max_effective} -> {new} "
                f"({'from ' + str(self.queue.max_file) if override is not None else 'SWE_STUDENT_TRY_MAX'}; "
                f"{len(self.active)} running)"
            )
            self.max_effective = new

    async def _tick(self) -> None:
        await self._refresh_max()
        # Stop requests for running tries.
        for rid, task in list(self.active.items()):
            if not task.done() and await asyncio.to_thread(self.queue.stopped, rid):
                logger.info(f"[student-try] {rid}: stop requested; cancelling")
                task.cancel()
        for rid, task in list(self.active.items()):
            if task.done():
                del self.active[rid]
        paths = await asyncio.to_thread(self.queue.pending)
        free = self.max_effective - len(self.active)
        admitted = 0
        for path in paths:
            if admitted >= free:
                break
            rid = path.stem
            if rid in self.active:
                continue
            claimed = await asyncio.to_thread(self.queue.claim, path)
            if claimed is None:
                continue
            admitted += 1
            if await asyncio.to_thread(self.queue.stopped, rid):
                await asyncio.to_thread(self.queue.respond, rid, response(rid, "stopped"))
                continue
            self.active[rid] = asyncio.create_task(
                self._run(rid, claimed), name=f"student_try_{rid}"
            )
        self.waiting_count = max(0, len(paths) - admitted)

    async def run(self) -> None:
        for rid in await asyncio.to_thread(self.queue.orphaned_claims):
            await asyncio.to_thread(
                self.queue.respond,
                rid,
                response(rid, "infra_failed", error="controller restarted during the try"),
            )
        try:
            while True:
                try:
                    await self._tick()
                except asyncio.CancelledError:
                    raise
                except Exception:  # noqa: BLE001 -- a bad poll must not stop the service
                    logger.exception("[student-try] poll failed")
                await asyncio.sleep(self.config.poll_sec)
        finally:
            tasks = list(self.active.values())
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            self.active.clear()
