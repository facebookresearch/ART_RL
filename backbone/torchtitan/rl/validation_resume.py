# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Which validation passes a run started and finished, kept beside its checkpoints.

A restart used to lose this: a background pass cut off by the restart left no
point, and the resumed run scored ``start_step`` instead, a version no other run
evaluates. ``validation_state.json`` in the checkpoint folder records every pass
when it starts (``in_flight``) and when it ends (``completed``, or ``abandoned``
when it raised). The trainer's checkpoint rotation never deletes the checkpoint
of a step still in ``in_flight``, so a resume can score that pass again on the
weights it was scoring (``plan_resume_validation``).

A pass that starts on a step with no full checkpoint (the checkpoint interval
does not divide the validation interval) gets a weights-only copy instead,
``validation_weights/step-<s>`` (``validation_weights_dir``), deleted once the pass
ends. A checkpoint counts only once DCP has written its ``.metadata``, which it
does last.

Writes are atomic (temporary file + rename). Neither name may match the
checkpoint purge's ``step-(\\d+)`` pattern at the top of the folder.
"""

from __future__ import annotations

import json
import logging
import os
import shutil
from collections.abc import Callable
from dataclasses import dataclass

logger = logging.getLogger(__name__)

VALIDATION_STATE_FILE = "validation_state.json"
VALIDATION_WEIGHTS_DIR = "validation_weights"


def full_checkpoint_dir(checkpoint_folder: str, step: int) -> str:
    """``CheckpointManager._create_checkpoint_id``."""
    return os.path.join(checkpoint_folder, f"step-{step}")


def validation_weights_dir(checkpoint_folder: str, step: int) -> str:
    """Weights-only copy of ``step`` kept for a validation pass."""
    return os.path.join(checkpoint_folder, VALIDATION_WEIGHTS_DIR, f"step-{step}")


VALIDATION_WEIGHTS_FAILED = ".failed"


def validation_weights_failed_marker(checkpoint_folder: str, step: int) -> str:
    """Written inside the copy's folder when a background copy of ``step`` failed,
    so a pass waiting for it starts without it."""
    return os.path.join(
        validation_weights_dir(checkpoint_folder, step), VALIDATION_WEIGHTS_FAILED
    )


def is_complete_checkpoint(path: str) -> bool:
    """DCP writes ``.metadata`` after every shard, so a folder without it is a
    save still running or one cut off."""
    return os.path.isfile(os.path.join(path, ".metadata"))


def checkpoint_weights_source(checkpoint_folder: str, step: int) -> str | None:
    """Where the model weights of ``step`` can be read: its full checkpoint, else
    its weights-only copy, else None."""
    for path in (
        full_checkpoint_dir(checkpoint_folder, step),
        validation_weights_dir(checkpoint_folder, step),
    ):
        if is_complete_checkpoint(path):
            return path
    return None


def remove_validation_weights(
    checkpoint_folder: str, keep: set[int] | frozenset[int] = frozenset()
) -> list[int]:
    """Delete weights-only copies whose step is not in ``keep``; return them."""
    root = os.path.join(checkpoint_folder, VALIDATION_WEIGHTS_DIR)
    try:
        names = os.listdir(root)
    except FileNotFoundError:
        return []
    removed = []
    for name in names:
        if not name.startswith("step-") or not name[5:].isdigit():
            continue
        step = int(name[5:])
        if step not in keep:
            shutil.rmtree(os.path.join(root, name), ignore_errors=True)
            removed.append(step)
    return sorted(removed)


def pinned_checkpoint_steps(checkpoint_folder: str) -> set[int]:
    """Steps whose checkpoint a validation pass is still scoring. An unreadable
    file pins nothing, so rotation behaves as if the feature were off."""
    path = os.path.join(checkpoint_folder, VALIDATION_STATE_FILE)
    try:
        with open(path) as f:
            return {int(step) for step in json.load(f).get("in_flight", [])}
    except FileNotFoundError:
        return set()
    except (OSError, ValueError, TypeError, AttributeError):
        logger.warning(f"unreadable {path}; pinning no checkpoint", exc_info=True)
        return set()


class ValidationState:
    """``validation_state.json`` in ``checkpoint_folder``: passes started, finished
    and abandoned, by policy version."""

    def __init__(self, checkpoint_folder: str) -> None:
        self.checkpoint_folder = checkpoint_folder
        self.path = os.path.join(checkpoint_folder, VALIDATION_STATE_FILE)
        self.existed = os.path.exists(self.path)
        self.in_flight: set[int] = set()
        self.completed: set[int] = set()
        self.abandoned: set[int] = set()
        if self.existed:
            try:
                with open(self.path) as f:
                    data = json.load(f)
                self.in_flight = {int(s) for s in data.get("in_flight", [])}
                self.completed = {int(s) for s in data.get("completed", [])}
                self.abandoned = {int(s) for s in data.get("abandoned", [])}
            except (OSError, ValueError, TypeError, AttributeError):
                logger.warning(f"unreadable {self.path}; starting it over", exc_info=True)
                self.existed = False

    def _write(self) -> None:
        data = {
            "in_flight": sorted(self.in_flight),
            "completed": sorted(self.completed),
            "abandoned": sorted(self.abandoned),
        }
        tmp = f"{self.path}.tmp.{os.getpid()}"
        try:
            os.makedirs(os.path.dirname(self.path), exist_ok=True)
            with open(tmp, "w") as f:
                json.dump(data, f)
            os.replace(tmp, self.path)
        except OSError:
            # Observability bookkeeping must not end a training run.
            logger.warning(f"could not write {self.path}", exc_info=True)

    def mark_started(self, step: int) -> None:
        self.in_flight.add(step)
        self._write()

    def mark_completed(self, step: int) -> None:
        self.in_flight.discard(step)
        self.abandoned.discard(step)
        self.completed.add(step)
        self._write()
        remove_validation_weights(self.checkpoint_folder, keep=self.in_flight)

    def mark_abandoned(self, step: int) -> None:
        """Stop pinning ``step`` without counting its pass as done."""
        self.in_flight.discard(step)
        if step not in self.completed:
            self.abandoned.add(step)
        self._write()
        remove_validation_weights(self.checkpoint_folder, keep=self.in_flight)


@dataclass(frozen=True, slots=True)
class ResumeValidationPlan:
    """What a run does for validation before its first training step."""

    run_start_step: bool
    """Score ``start_step`` (the pre-training pass)."""

    replay_step: int | None = None
    """Re-score this interrupted pass on its pinned checkpoint, before anything else."""

    abandon_steps: tuple[int, ...] = ()
    """Interrupted passes that cannot be re-scored; unpin them."""


def plan_resume_validation(
    *,
    start_step: int,
    initial_policy_version: int,
    num_training_steps: int,
    interval: int,
    num_samples: int,
    state: ValidationState | None,
    has_eval_generators: bool,
    checkpoint_exists: Callable[[int], bool],
) -> ResumeValidationPlan:
    """Decide the pre-training validation of a run.

    A fresh run, a warm start at ``initial_policy_version`` and a 0-step run score
    ``start_step`` as before. A resume (``start_step`` past the initial version)
    scores it only if it is a periodic validation point whose pass never finished
    (unknown without ``state``: then it runs), and not the final step, which the
    post-training pass scores. An interrupted pass at an earlier step is re-scored
    on its pinned checkpoint, which needs eval generators: the training generators
    cannot hold old weights while training. Without them, or without that
    checkpoint, the pass is abandoned.
    """
    resumed = start_step > initial_policy_version and num_training_steps > 0
    if num_samples == 0 or not resumed:
        return ResumeValidationPlan(run_start_step=True)

    completed = state.completed if state is not None else set()
    in_flight = sorted(state.in_flight) if state is not None else []
    run_start_step = (
        interval > 0
        and start_step % interval == 0
        and start_step < num_training_steps
        and start_step not in completed
    )
    replay_step: int | None = None
    abandon: list[int] = []
    for step in in_flight:
        if step == start_step:
            # Scored on the live weights by the pre-training pass, if it runs.
            if not run_start_step:
                abandon.append(step)
        elif step > start_step:
            # The resume rolled those weights back; that version is trained again.
            abandon.append(step)
        elif (
            replay_step is None
            and has_eval_generators
            and checkpoint_exists(step)
        ):
            replay_step = step
        else:
            abandon.append(step)
    return ResumeValidationPlan(
        run_start_step=run_start_step,
        replay_step=replay_step,
        abandon_steps=tuple(abandon),
    )
