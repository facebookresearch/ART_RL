# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Streaming validation: a 0-step run that keeps scoring prompt groups from a queue.

The batch pass (``Controller.validate``) submits a fixed prompt list at once and
returns when its slowest attempt does, so the generators idle through the tail
of every pass and through each job's start-up. In streaming mode the controller
instead keeps the rollout gate supplied from a queue directory a scheduler
appends to, writes each group's result the moment it is graded, and writes a
batch's index once its last group is in. Attempts are run exactly as the batch
pass runs them (same group runner, sampling, group size and gate); only when an
attempt starts changes.

Queue layout (``queue_dir``)::

    batches/<name>.jsonl   one file per batch, rows in the validation dataset's
                           format; a scheduler writes it elsewhere and renames
                           it into place, so a file seen here is complete.
                           Batches are taken in name order, rows in file order.
    CLOSED                 no more batches will come: exit once all are scored.

Output layout (``<dump_dir>/validation_stream/``)::

    groups/<batch>/<row:05d>.json    one group: its task, group id and index rows
                                     (or the error that dropped it)
    batches/<batch>/index.json       every row's index rows in file order, the
    batches/<batch>/summary.json     trace recorder's shapes for one batch pass;
    batches/<batch>/INDEX.md         written once the batch's last group is in
    batches/<batch>/traces/...       per-attempt transcripts
"""

from __future__ import annotations

import json
import logging
import os
import re
from collections import deque
from dataclasses import dataclass
from pathlib import Path

from backbone.torchtitan.rl.eval_trace_recorder import (
    ValidationTraceRecorder,
)

logger = logging.getLogger(__name__)

CLOSED_MARKER = "CLOSED"

# The provider refusing a create over the account's resource quota, e.g. Daytona's
# "Total CPU limit exceeded. Maximum allowed: 20000", or throttling creates
# ("ThrottlerException: Too Many Requests") while a fleet recreates at once.
# Waiting is the only fix for either.
_CAPACITY_ERROR = re.compile(
    r"\b(cpu|memory|disk|storage) limit exceeded|too many requests|ThrottlerException",
    re.IGNORECASE,
)


def is_capacity_failure(result: object) -> bool:
    """True if every attempt of a group failed on a sandbox quota or throttle refusal."""
    rollouts = getattr(result, "rollouts", None)
    if not rollouts:
        return False
    for r in rollouts:
        failure = r.diagnostics.get("failure") or {}
        if not r.diagnostics.get("infra_failed") or not _CAPACITY_ERROR.search(
            str(failure.get("error", ""))
        ):
            return False
    return True
OUTPUT_DIRNAME = "validation_stream"


@dataclass(kw_only=True, slots=True)
class ValidationStreamConfig:
    """Streaming validation for a run with 0 optimizer steps (off by default)."""

    queue_dir: str = ""
    """Queue directory (see the module docstring). Empty (default) keeps the batch
    pass. Set, the run's pre-training pass becomes a stream over the queue instead
    of a pass over the validation dataset; requires ``num_training_steps == 0``
    and the trace recorder, whose index rows are the per-group output."""

    max_groups_in_flight: int = 512
    """Ceiling on groups running at once. With a rollouter that reports its gate
    backlog (``rollout_backlog``) the stream admits a group only while fewer than
    one group's attempts are waiting for a slot, so this is just a guard; without
    it, this is the number of groups kept in flight."""

    poll_interval_sec: float = 10.0
    """How often the queue directory is rescanned while groups run or it is empty."""

    idle_exit_sec: float = 3600.0
    """Exit after this long with nothing queued or running and no CLOSED marker,
    so a stream whose scheduler went away does not hold its hosts. 0 waits forever."""

    max_consecutive_failed_groups: int = 3
    """Abort the stream after this many groups in a row end with every attempt
    infra-failed (or the group raising): a dead generator otherwise fails each
    attempt routed to it at once, and refill keeps feeding it the queue. The
    unscored rows stay for salvage. 0 never aborts on this."""

    engine_check_interval_sec: float = 60.0
    """How often every generator engine is asked whether it is still running;
    one that has stopped aborts the stream. 0 skips the check."""

    capacity_retry_max_sec: float = 0.0
    """How long to wait out a sandbox provider at its resource limit. A group
    whose every attempt failed because the provider refused to create a sandbox
    over its quota (Daytona's "Total CPU limit exceeded") is put back at the
    front of the queue, not scored, and the stream pauses new groups with
    exponential backoff (60 s doubling to 900 s). Such groups do not count
    toward ``max_consecutive_failed_groups`` until this much time has passed
    since the first of an unbroken run of them. 0 (default) scores them as
    failed like any other infra failure."""

    resume: bool = True
    """Skip queued rows whose group record already exists under the output
    directory with the same policy version and group size, counting the record
    as this run's result. A job the scheduler preempts and restarts in the same
    output directory then continues where it stopped instead of rescoring every
    batch. A fresh output directory has no records, so nothing is skipped."""

    def __post_init__(self) -> None:
        if self.max_consecutive_failed_groups < 0:
            raise ValueError(
                "validation.stream.max_consecutive_failed_groups must be "
                f"non-negative, got {self.max_consecutive_failed_groups}"
            )
        if self.engine_check_interval_sec < 0:
            raise ValueError(
                "validation.stream.engine_check_interval_sec must be non-negative, "
                f"got {self.engine_check_interval_sec}"
            )
        if self.max_groups_in_flight < 1:
            raise ValueError(
                "validation.stream.max_groups_in_flight must be positive, got "
                f"{self.max_groups_in_flight}"
            )
        if self.poll_interval_sec <= 0:
            raise ValueError(
                "validation.stream.poll_interval_sec must be positive, got "
                f"{self.poll_interval_sec}"
            )
        if self.idle_exit_sec < 0:
            raise ValueError(
                "validation.stream.idle_exit_sec must be non-negative, got "
                f"{self.idle_exit_sec}"
            )
        if self.capacity_retry_max_sec < 0:
            raise ValueError(
                "validation.stream.capacity_retry_max_sec must be non-negative, "
                f"got {self.capacity_retry_max_sec}"
            )

    @property
    def enabled(self) -> bool:
        return bool(self.queue_dir)


@dataclass(frozen=True, kw_only=True, slots=True)
class StreamItem:
    """One queued prompt: a row of a batch file."""

    batch: str
    row_index: int
    row: dict


class StreamQueue:
    """The batches a scheduler has renamed into ``<queue_dir>/batches/``, as rows.

    Each batch file is read once, when first seen; a file that changes after
    that is not reread (the scheduler renames whole files into place)."""

    def __init__(self, queue_dir: str | os.PathLike) -> None:
        self.root = Path(queue_dir)
        self.batches_dir = self.root / "batches"
        self._batch_sizes: dict[str, int] = {}
        self._pending: deque[StreamItem] = deque()

    def poll(self) -> list[str]:
        """Read batch files not seen before; return their names in queue order."""
        if not self.batches_dir.is_dir():
            return []
        added = []
        for path in sorted(self.batches_dir.glob("*.jsonl")):
            name = path.stem
            if name in self._batch_sizes:
                continue
            rows = [
                json.loads(line) for line in path.read_text().splitlines() if line.strip()
            ]
            self._batch_sizes[name] = len(rows)
            self._pending.extend(
                StreamItem(batch=name, row_index=i, row=row) for i, row in enumerate(rows)
            )
            added.append(name)
            logger.info(f"[validation-stream] queued batch {name}: {len(rows)} group(s)")
        return added

    def pop(self) -> StreamItem | None:
        return self._pending.popleft() if self._pending else None

    def push_front(self, item: StreamItem) -> None:
        """Return a popped row to the head of the queue, to be run again."""
        self._pending.appendleft(item)

    def num_pending(self) -> int:
        return len(self._pending)

    def drop_pending(self, keep) -> int:
        """Remove pending rows for which ``keep(item)`` is false; return how many."""
        before = len(self._pending)
        self._pending = deque(item for item in self._pending if keep(item))
        return before - len(self._pending)

    def batch_size(self, batch: str) -> int:
        return self._batch_sizes[batch]

    def batches(self) -> list[str]:
        return list(self._batch_sizes)

    def closed(self) -> bool:
        return (self.root / CLOSED_MARKER).exists()


def _write_json_atomic(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True))
    os.replace(tmp, path)


class StreamOutput:
    """Per-group results as they are graded, and a batch's report once complete."""

    def __init__(
        self,
        *,
        root: str | os.PathLike,
        recorder: ValidationTraceRecorder,
        policy_version: int,
        group_size: int,
        decode,
    ) -> None:
        self.root = Path(root)
        self._recorder = recorder
        self._policy_version = policy_version
        self._group_size = group_size
        self._decode = decode
        self._done: dict[str, dict[int, dict]] = {}
        self.num_groups = 0
        self.num_failed_groups = 0
        self.num_resumed_groups = 0

    def group_path(self, item: StreamItem) -> Path:
        return self.root / "groups" / item.batch / f"{item.row_index:05d}.json"

    def batch_dir(self, batch: str) -> Path:
        return self.root / "batches" / batch

    def restore_group(self, item: StreamItem) -> bool:
        """Take ``item``'s existing group record as its result, if one was written
        for this row under the same policy version and group size (a restarted
        job in the same output directory). False leaves the row to be run."""
        path = self.group_path(item)
        if not path.is_file():
            return False
        try:
            entry = json.loads(path.read_text())
        except (OSError, ValueError):
            return False
        if (
            entry.get("batch") != item.batch
            or entry.get("row") != item.row_index
            or entry.get("policy_version") != self._policy_version
            or entry.get("group_size") != self._group_size
        ):
            return False
        self._done.setdefault(item.batch, {})[item.row_index] = entry
        self.num_resumed_groups += 1
        return True

    def write_group(
        self, *, item: StreamItem, task_id: str, group_id: int, result: object
    ) -> dict:
        """Write one group's record. ``result`` is its RolloutGroup, or the
        exception that dropped it (scored as ``group_size`` unscored trials in
        the batch summary, as the batch pass scores a failed group)."""
        entry: dict = {
            "batch": item.batch,
            "row": item.row_index,
            "task": task_id,
            "group_id": group_id,
            "group_size": self._group_size,
            "policy_version": self._policy_version,
        }
        if isinstance(result, BaseException):
            entry["failed"] = f"{type(result).__name__}: {result}"
            entry["rows"] = []
            self.num_failed_groups += 1
        else:
            entry["rows"] = self._recorder.record_group_traces(
                report_dir=self.batch_dir(item.batch),
                task_id=task_id,
                group=result,
                decode=self._decode,
            )
        _write_json_atomic(self.group_path(item), entry)
        self._done.setdefault(item.batch, {})[item.row_index] = entry
        self.num_groups += 1
        return entry

    def finish_batch_if_complete(self, batch: str, batch_size: int) -> bool:
        """Write ``batch``'s index, summary and INDEX.md once all its rows are in."""
        done = self._done.get(batch, {})
        if len(done) < batch_size:
            return False
        rows = [r for i in range(batch_size) for r in done[i]["rows"]]
        num_ok = sum(1 for i in range(batch_size) if "failed" not in done[i])
        self._recorder.write_report(
            report_dir=self.batch_dir(batch),
            policy_version=self._policy_version,
            # As the batch pass counts: the groups that survived, against the
            # requested number.
            num_tasks=num_ok,
            rows=rows,
            valid=num_ok == batch_size
            and all(len(done[i]["rows"]) == self._group_size for i in range(batch_size)),
            expected_num_tasks=batch_size,
            expected_num_trials=batch_size * self._group_size,
        )
        logger.info(
            f"[validation-stream] batch {batch} complete: {batch_size} group(s), "
            f"{batch_size - num_ok} failed -> {self.batch_dir(batch)}/index.json"
        )
        return True
