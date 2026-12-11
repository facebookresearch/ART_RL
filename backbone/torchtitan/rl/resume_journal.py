# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Durable record of the work done since the last full checkpoint.

A full checkpoint (weights + optimizer) is written every few steps; everything
between two of them used to be lost on a restart: the optimizer steps, every
finished rollout group not yet trained on, and the data cursor. The journal keeps
that work so a restart at any point resumes as if the run had never stopped:

* ``steps/step-<s>.batch.pt`` -- the exact batch step ``s`` trains on, with the
  trainer layout it was packed for, written in the background while the step's
  forward/backward runs.
* ``steps/step-<s>.pt`` -- the commit of step ``s``: the controller's
  training-data snapshot once the step's groups are trained, written after the
  optimizer step and before the new weights reach a generator. A step counts only
  with both files. A resume from checkpoint ``c`` re-runs the optimizer on steps
  ``c+1 .. k`` from these batches (no generation), which reproduces the policy at
  ``k``, then restores the data snapshot of ``k``. A batch packed for another
  trainer layout cannot be replayed; the resume then starts from the checkpoint.
* ``groups/g<id>-v<version>.pt`` -- every finalized rollout group, written when
  its generation finishes, named with the newest policy version that sampled it.
  After a restart a group whose prompt is admitted again under the same id and
  identity is taken from here instead of being generated again. A resume first
  drops every group sampled past the version it resumed at: those versions were
  rolled back, and the run will reach the same numbers with different weights.

``SWE_RESUME_JOURNAL_ARCHIVE`` keeps the dropped groups and step commits instead
of deleting them: ``1`` moves them into ``resume_journal/archive/{groups,steps}/``,
an absolute path moves them there instead. A group file is the only full copy of
its rollouts' token ids, sampler logprobs, per-turn policy versions and rubric
reward/advantage (the run's rollout records keep decoded text and the verifier
verdict). Step batches are still deleted: they are packed from those groups.
Unset or ``0`` (default) deletes everything as above.

The journal lives beside the checkpoints (``<checkpoint folder>/resume_journal``)
because a resumed run gets a new run directory but reuses the checkpoint folder.
Writes are atomic (temporary file + rename), so a kill at any moment leaves
either the previous or the new version of a file, never a torn one.
"""

from __future__ import annotations

import dataclasses
import logging
import os
import re
import shutil
import uuid
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from backbone.torchtitan.rl import legacy_pickle
import torch

logger = logging.getLogger(__name__)

_STEP_FILE = re.compile(r"^step-(\d+)\.pt$")
_BATCH_FILE = re.compile(r"^step-(\d+)\.batch\.pt$")
# g<group id>-v<newest sampling policy version, -1 if none>.pt
_GROUP_FILE = re.compile(r"^g(\d+)-v(-?\d+)\.pt$")
_CHECKPOINT_DIR = re.compile(r"^step-(\d+)$")
# The lineage fields that make a spooled group the same occurrence as a newly
# admitted one. group_id is the file key; occurrence_id is left out because the
# generic fallback lineage embeds the session id, which changes on every restart.
_IDENTITY_KEYS = ("task_id", "sample_revision", "stream_position", "dataset_epoch")


@dataclass(frozen=True, slots=True)
class JournalStep:
    step: int
    training_data_state: bytes
    layout: dict
    batch_path: Path
    metrics: dict

    def load_batch(self):
        return _load(self.batch_path)["batch"]


def _atomic_save(obj: object, path: Path) -> None:
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("xb") as output:
            torch.save(obj, output)
            output.flush()
            os.fsync(output.fileno())
        os.replace(temporary, path)
    finally:
        try:
            temporary.unlink()
        except FileNotFoundError:
            pass


def _load(path: Path) -> object:
    # Our own pickles of dataclasses (rollout groups, packed batches), written by
    # this run; weights_only would reject the dataclasses.
    return torch.load(
        path, map_location="cpu", weights_only=False, pickle_module=legacy_pickle
    )


@dataclass(frozen=True, slots=True)
class _PromptDelta:
    """A turn's prompt as the length it shares with the previous turn's prompt
    plus the tokens after that. Each turn stores its whole prompt, so a group
    written as-is grows with the square of its turns (12 rollouts x 150 turns at
    90K context is ~386 MB); stored as deltas it grows with its tokens."""

    shared: int
    rest: np.ndarray  # int32
    as_tuple: bool


def _compact(group):
    """A copy of ``group`` whose prompts are ``_PromptDelta``s; the group in use
    is left unchanged. A group not built from the rollout dataclasses is kept as is."""
    if not all(
        dataclasses.is_dataclass(turn) for rollout in group.rollouts for turn in rollout.turns
    ) or not dataclasses.is_dataclass(group):
        return group
    rollouts = []
    for rollout in group.rollouts:
        turns, previous = [], np.zeros(0, dtype=np.int32)
        for turn in rollout.turns:
            prompt = np.asarray(turn.prompt_token_ids, dtype=np.int32)
            n = min(len(prompt), len(previous))
            mismatch = np.flatnonzero(prompt[:n] != previous[:n])
            shared = int(mismatch[0]) if len(mismatch) else n
            turns.append(
                dataclasses.replace(
                    turn,
                    prompt_token_ids=_PromptDelta(
                        shared=shared,
                        rest=prompt[shared:].copy(),
                        as_tuple=isinstance(turn.prompt_token_ids, tuple),
                    ),
                )
            )
            previous = prompt
        rollouts.append(dataclasses.replace(rollout, turns=turns))
    return dataclasses.replace(group, rollouts=rollouts)


def _expand(group):
    for rollout in group.rollouts:
        previous: list[int] = []
        for turn in rollout.turns:
            delta = getattr(turn, "prompt_token_ids", None)
            if not isinstance(delta, _PromptDelta):
                previous = list(delta or [])
                continue
            prompt = previous[: delta.shared] + delta.rest.tolist()
            turn.prompt_token_ids = tuple(prompt) if delta.as_tuple else prompt
            previous = prompt
    return group


def lineage_identity(lineage: dict | None) -> tuple:
    lineage = lineage or {}
    return tuple(lineage.get(key) for key in _IDENTITY_KEYS)


def group_max_policy_version(group) -> int | None:
    return max(
        (
            turn.max_policy_version
            for rollout in group.rollouts
            for turn in rollout.turns
            if turn.max_policy_version is not None
        ),
        default=None,
    )


def _archive_dir(root: Path) -> Path | None:
    raw = os.environ.get("SWE_RESUME_JOURNAL_ARCHIVE", "").strip()
    if raw in ("", "0"):
        return None
    if raw == "1":
        return root / "archive"
    path = Path(raw)
    if not path.is_absolute():
        raise ValueError(f"SWE_RESUME_JOURNAL_ARCHIVE must be 1 or an absolute path: {raw}")
    return path


class ResumeJournal:
    def __init__(self, *, checkpoint_folder: str) -> None:
        self.checkpoint_folder = Path(checkpoint_folder)
        self.root = self.checkpoint_folder / "resume_journal"
        self.steps_dir = self.root / "steps"
        self.groups_dir = self.root / "groups"
        self.steps_dir.mkdir(parents=True, exist_ok=True)
        self.groups_dir.mkdir(parents=True, exist_ok=True)
        self.archive_dir = _archive_dir(self.root)
        # group id -> its spooled file, listed once: a claim then touches the disk
        # only for an id that has a file (the checkpoint disk can be network storage).
        self._groups: dict[int, Path] = {}
        for path in self.groups_dir.iterdir():
            match = _GROUP_FILE.match(path.name)
            if match is not None:
                self._groups[int(match.group(1))] = path

    # -- rollout groups -------------------------------------------------------

    def has_group(self, group_id: int) -> bool:
        return group_id in self._groups

    def spool_group(self, group) -> int:
        """Write the group; returns the bytes written."""
        if group.group_id < 0:
            raise ValueError(f"only training groups are spooled, got {group.group_id}")
        newest = group_max_policy_version(group)
        newest = -1 if newest is None else newest
        old = self._groups.get(group.group_id)
        path = self.groups_dir / f"g{group.group_id}-v{newest}.pt"
        _atomic_save(_compact(group), path)
        if old is not None and old != path:
            self._discard(old, "groups")
        self._groups[group.group_id] = path
        return path.stat().st_size

    def _drop_group(self, group_id: int) -> None:
        path = self._groups.pop(group_id, None)
        if path is not None:
            self._discard(path, "groups")

    def discard_groups_sampled_after(self, policy_version: int) -> None:
        """Drop groups sampled by a policy past ``policy_version``: a resume at that
        version rolled those weights back, and the versions after it will be
        trained again on other batches, so the same number names other weights."""
        for group_id, path in list(self._groups.items()):
            if int(_GROUP_FILE.match(path.name).group(2)) > policy_version:
                self._drop_group(group_id)

    def take_group(self, *, group_id: int, lineage: dict, max_policy_version: int):
        """The finished group spooled for this occurrence, or None.

        A group is reusable only if it is the same occurrence (same id and
        identity) and every turn was sampled by a policy at or below
        ``max_policy_version``, the newest one this session holds. Reads the
        disk; call it off the event loop.
        """
        path = self._groups.get(group_id)
        if path is None:
            return None
        try:
            group = _expand(_load(path))
        except Exception:
            logger.exception("resume journal: unreadable spooled group %s", path)
            self._drop_group(group_id)
            return None
        if lineage_identity(group.lineage) != lineage_identity(lineage):
            # An id issued again for a different prompt (the mix changed).
            self._drop_group(group_id)
            return None
        newest = group_max_policy_version(group)
        if newest is not None and newest > max_policy_version:
            self._drop_group(group_id)
            return None
        return group

    # -- steps ---------------------------------------------------------------

    def write_batch(self, *, step: int, batch: object, layout: dict) -> None:
        """The batch step ``step`` trains on; the step is not committed yet."""
        _atomic_save(
            {"step": step, "batch": batch, "layout": layout},
            self.steps_dir / f"step-{step}.batch.pt",
        )

    def commit_step(
        self,
        *,
        step: int,
        layout: dict,
        training_data_state: bytes,
        metrics: dict | None = None,
    ) -> None:
        """Record step ``step`` as trained. Its batch must already be written
        (``write_batch``). What the step makes unneeded goes in ``collect``, kept
        out of this call because the trainer waits on it before generators pull,
        and a delete per file on network storage adds up."""
        if not (self.steps_dir / f"step-{step}.batch.pt").exists():
            raise FileNotFoundError(f"step {step} has no journaled batch")
        _atomic_save(
            {
                "step": step,
                "layout": layout,
                "metrics": metrics or {},
                "training_data_state": training_data_state,
            },
            self.steps_dir / f"step-{step}.pt",
        )

    def collect(self, *, pending_group_ids: set[int], next_group_id: int) -> tuple[int, int]:
        """Drop what no resume can need after a commit; returns (groups, steps) dropped.

        A spooled group goes once it is below ``next_group_id`` (admitted before
        the commit's snapshot) and no longer pending (trained or dropped). A step
        record goes once the newest complete checkpoint is at or after it, the
        checkpoint a resume loads. Safe to run late or to skip: a later call
        drops whatever an earlier one left.
        """
        groups = 0
        for group_id in list(self._groups):
            if group_id < next_group_id and group_id not in pending_group_ids:
                self._drop_group(group_id)
                groups += 1
        steps = 0
        newest = self.newest_complete_checkpoint_step()
        if newest is not None:
            steps = self._drop_steps(lambda s: s <= newest)
        return groups, steps

    def newest_complete_checkpoint_step(self) -> int | None:
        steps = []
        if not self.checkpoint_folder.exists():
            return None
        for path in self.checkpoint_folder.iterdir():
            match = _CHECKPOINT_DIR.match(path.name)
            # DCP writes .metadata last; a folder without it is an unfinished save.
            if match is not None and (path / ".metadata").exists():
                steps.append(int(match.group(1)))
        return max(steps) if steps else None

    def _drop_steps(self, which) -> int:
        dropped = 0
        for path in self.steps_dir.iterdir():
            match = _STEP_FILE.match(path.name) or _BATCH_FILE.match(path.name)
            if match is not None and which(int(match.group(1))):
                if _STEP_FILE.match(path.name):
                    self._discard(path, "steps")
                else:
                    path.unlink(missing_ok=True)
                dropped += 1
        return dropped

    def _discard(self, path: Path, kind: str) -> None:
        """Delete a journal file, or move it into the archive when one is set. A
        failed move leaves the file where it is (a later collection retries it)."""
        if self.archive_dir is None:
            path.unlink(missing_ok=True)
            return
        if not path.exists():
            return
        dest_dir = self.archive_dir / kind
        dest = dest_dir / path.name
        if dest.exists():
            dest = dest_dir / f"{path.name}.{uuid.uuid4().hex[:8]}"
        try:
            dest_dir.mkdir(parents=True, exist_ok=True)
            shutil.move(str(path), str(dest))
        except OSError:
            logger.warning(f"resume journal: could not archive {path}", exc_info=True)

    def discard_steps_after(self, step: int) -> None:
        """Remove step records past ``step``: the run continues from ``step`` and
        will commit its own; a later resume must never replay the old ones."""
        self._drop_steps(lambda s: s > step)

    def steps_after(self, start_step: int, *, last_step: int) -> list[JournalStep]:
        """Committed steps ``start_step+1 ..`` up to the first gap or ``last_step``.

        Only the small commit records are read; each batch loads on demand.
        """
        commits, batches = {}, {}
        for path in self.steps_dir.iterdir():
            if match := _STEP_FILE.match(path.name):
                commits[int(match.group(1))] = path
            elif match := _BATCH_FILE.match(path.name):
                batches[int(match.group(1))] = path
        steps = []
        step = start_step + 1
        while step <= last_step and step in commits and step in batches:
            record = _load(commits[step])
            steps.append(
                JournalStep(
                    step=record["step"],
                    training_data_state=record["training_data_state"],
                    layout=record["layout"],
                    batch_path=batches[step],
                    metrics=record.get("metrics", {}),
                )
            )
            step += 1
        return steps
