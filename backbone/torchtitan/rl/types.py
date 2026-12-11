# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from dataclasses import dataclass, field

import torch

from backbone.torchtitan.rl.observability import metrics as m

# The generation contract lives in harness/generation.py; re-exported for existing imports
# and for pickles that name this module.
from harness.generation import Completion, SamplerTopK  # noqa: F401


@dataclass(frozen=True, kw_only=True, slots=True)
class SampleLineage:
    """Identity of one dataset occurrence and the exact input version it used."""

    occurrence_id: str
    task_id: str
    sample_revision: str
    mix_revision: str
    dataset_epoch: int
    dataset_position: int
    stream_position: int
    stream_id: str


@dataclass(frozen=True, slots=True)
class RolloutTurnID:
    """A turn's id: (group, sibling rollout, turn index); renders to the generator request_id.

    Example:

        RolloutTurnID(group_id=5, rollout_id=2, turn_id=0).to_string()
        # -> "group=5/rollout=2/turn=0"
        RolloutTurnID(group_id=5, rollout_id=2, turn_id=0).to_string(include_turn=False)
        # -> "group=5/rollout=2"
    """

    group_id: int
    """Globally-unique GRPO group id; siblings share it (the sticky-routing key, sans turn)."""
    rollout_id: int
    """Sibling index within the group (0..group_size-1)."""
    turn_id: int
    """Turn index within the rollout; for a TrainingSample, the turn where begins.
    This is not 0 when a single rollout is split into multiple training samples."""

    def to_string(self, *, include_turn: bool = True) -> str:
        base = f"group={self.group_id}/rollout={self.rollout_id}"
        return f"{base}/turn={self.turn_id}" if include_turn else base


@dataclass(kw_only=True, slots=True)
class TrainingSample:
    """A trainable token sequence from a rollout.

    Example:
        # Turn 0: prompt P0 -> assistant A0 -> env reply E0
        # Turn 1: prompt [P0, A0, E0] -> assistant A1
        TrainingSample(
            rollout_id=RolloutTurnID(group_id=3, rollout_id=1, turn_id=1),
            min_policy_version=7,
            max_policy_version=9,            # weights updated during rollout
            token_ids=P0 + A0 + E0 + A1,
            loss_mask=[False]*len(P0) + [True]*len(A0) + [False]*len(E0) + [True]*len(A1),
            logprobs=[0.0]*len(P0) + logprobs_A0 + [0.0]*len(E0) + logprobs_A1,
            advantage=[0.0]*len(P0) + [adv]*len(A0) + [0.0]*len(E0) + [adv]*len(A1),
        )
    """

    min_policy_version: int
    """Oldest policy version among this branch's trained turns."""
    max_policy_version: int
    """Newest policy version among this branch's trained turns."""
    rollout_id: RolloutTurnID
    """This sample identifier."""
    token_ids: list[int]
    """[L] packed prompt + completions + env replies."""
    loss_mask: list[bool]
    """[L] True on assistant tokens to train."""
    logprobs: list[float]
    """[L] generator logprobs; 0.0 where loss_mask is False."""
    advantage: list[float]
    """[L] advantage on assistant tokens, 0.0 elsewhere."""
    topk: SamplerTopK | None = None
    """[L, k] sampler top-k logprobs; empty rows off the completions."""


@dataclass(frozen=True, slots=True)
class TrainingSampleGroup:
    """The training samples + metrics built from one rollout group.

    Example:
        TrainingSampleGroup(group_id=3, training_samples=[], metrics=[failure_metric])
        # -> failed / filtered / zero-std group; metrics still reach the trainer logger
    """

    group_id: int
    training_samples: list[TrainingSample]
    metrics: list[m.Metric]
    lineage: dict[str, object] | None = None


@dataclass(kw_only=True, slots=True)
class TrainingMicrobatch:
    """Packed training batch for the RL trainer.

    Each training_sample's raw tokens (length N) are split into
    ``token_ids = raw[:-1]`` and ``labels = raw[1:]`` (both length
    N-1), matching the pre-training dataloader convention.
    """

    token_ids: torch.Tensor  # [B, L]
    labels: torch.Tensor  # [B, L]
    positions: torch.Tensor  # [B, L]
    generator_logprobs: torch.Tensor  # [B, L]
    loss_mask: torch.Tensor  # [B, L]
    advantages: torch.Tensor  # [B, L]
    topk_token_ids: torch.Tensor | None = None  # [B, L, k]
    topk_logprobs: torch.Tensor | None = None  # [B, L, k]


@dataclass(frozen=True, slots=True)
class TrainingBatch:
    """Packed microbatches for one optimizer step.

    Example:
        # 5 training samples, effective length 5 each; seq_len=10, local_batch_size=2, dp_degree=1
        # next-fit rows -> [[s5, s5], [s5, s5], [s5]] = 3 rows; rows_per_microbatch = 2 * 1 = 2
        # -> 2 microbatches (3 rows padded to 4 with one pad-only row):
        #    microbatches = [[TrainingMicrobatch(token_ids=[2, 10])],
        #                    [TrainingMicrobatch(token_ids=[2, 10])]]   # mb1 = 1 real row + 1 pad row
        # num_global_valid_tokens = count of loss_mask=True tokens across the 5 samples
    """

    microbatches: list[list[TrainingMicrobatch]]  # [num_microbatches][dp_degree]
    num_global_valid_tokens: int
    metrics: list[m.Metric]
    target_policy_version: int
    """Trainer policy version this batch is reserved for."""
    # one per packed training_sample; trainer computes policy_age at consume time
    min_policy_versions: list[int]
    # Loss scale denominator. num_global_valid_tokens by default; the valid tokens of
    # nonzero-advantage samples only under
    # Batcher.Config.zero_advantage_tokens_in_loss_denominator=False.
    num_loss_denominator_tokens: int
    # Count of valid tokens ACTUALLY packed (excludes zero-advantage samples the
    # batch shed under skip_zero_advantage_samples). num_global_valid_tokens keeps
    # counting those (the default loss scale); this is the denominator for per-trained-
    # token METRICS so they are not diluted by the skipped tokens. None = no skipping,
    # metrics fall back to num_global_valid_tokens.
    num_packed_valid_tokens: int | None = None
    # One entry per trainable rollout group represented in this optimizer step.
    group_lineages: list[dict[str, object]] = field(default_factory=list)


@dataclass(frozen=True, slots=True)
class OptimStepOutput:
    """Result returned by `PolicyTrainer.optim_step` to the controller."""

    policy_version: int
    metrics: dict[str, float]
