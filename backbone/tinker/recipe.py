# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""CPU-only recipe builder for the Qwen3.5-9B tmax Tinker backbone.

Mirrors ``backbone.torchtitan.tmax.config_registry.rl_grpo_qwen3_5_9b_tmax`` using
the exact same ``SWE_*`` / ``TMAX_*`` environment variables and defaults, WITHOUT
importing ``config_registry``, ``controller``, ``vllm``, ``monarch``, or
``torchstore``. That allows ``backbone.tinker`` to run on macOS and CPU-only Linux
hosts where GPU-only cluster wheels are unavailable.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field

from torchtitan.components.loss import ChunkedLossWrapper
from torchtitan.components.optimizer import default_adamw, OptimizersContainer
from torchtitan.config import DebugConfig, TrainingConfig

from backbone.torchtitan.rl.components.batcher import BatchConfig, Batcher
from backbone.torchtitan.rl.components.training_sample_builder import (
    TrainingSampleBuilder,
)
from backbone.torchtitan.rl.components.work_buffer import RolloutGroupWorkBuffer
from backbone.torchtitan.rl.losses import (
    DAPOLoss,
    DPPOLoss,
    GRPOLoss,
    ScoreCenteringLoss,
)
from backbone.torchtitan.rl.renderer import RendererConfig
from backbone.torchtitan.tmax.data import TMaxDataset
from backbone.torchtitan.tmax.rollouter import TMaxRollouter
from harness.generation import SamplingConfig

logger = logging.getLogger(__name__)

# Exact constants from backbone/torchtitan/tmax/config_registry.py.
_TMAX_9B_CONTEXT = 65536
_AGENT_CONTEXT_HEADROOM = 2048
_TMAX_9B_PER_TURN_TOKENS = 16384
_TMAX_9B_HOLDOUT_N = 0
_TMAX_9B_DEFAULT_LR = 1e-6


@dataclass(kw_only=True, slots=True)
class TinkerAdamWConfig:
    """AdamW hyperparameters matching open-instruct's TMax-9B recipe."""

    lr: float = _TMAX_9B_DEFAULT_LR
    betas: tuple[float, float] = (0.9, 0.999)
    eps: float = 1e-8
    weight_decay: float = 0.0
    grad_clip_norm: float = 1.0


@dataclass(kw_only=True, slots=True)
class TinkerAsyncLoopConfig:
    """Async-loop subset of ``Controller.Config.async_loop`` read by Tinker."""

    num_training_steps: int = 100
    num_groups_per_train_step: int = 8
    group_size: int = 32
    max_offpolicy_steps: int = 4
    max_active_rollout_groups: int | None = 40
    initial_active_rollout_groups: int | None = None
    group_buffer: RolloutGroupWorkBuffer.Config = field(
        default_factory=RolloutGroupWorkBuffer.Config
    )
    training_sample_builder: TrainingSampleBuilder.Config = field(
        default_factory=TrainingSampleBuilder.Config
    )
    batcher: Batcher.Config = field(default_factory=Batcher.Config)

    def resolved_max_active_rollout_groups(self) -> int:
        if self.max_active_rollout_groups is not None:
            return self.max_active_rollout_groups
        return (self.max_offpolicy_steps + 1) * self.num_groups_per_train_step

    def resolved_initial_active_rollout_groups(self) -> int:
        if self.num_groups_per_train_step < 1:
            raise ValueError(
                "num_groups_per_train_step must be positive, got "
                f"{self.num_groups_per_train_step}"
            )
        if self.group_size < 1:
            raise ValueError(f"group_size must be positive, got {self.group_size}")
        if self.max_offpolicy_steps < 0:
            raise ValueError(
                "max_offpolicy_steps must be non-negative, got "
                f"{self.max_offpolicy_steps}"
            )
        max_active = self.resolved_max_active_rollout_groups()
        if max_active < 1:
            raise ValueError(
                f"max_active_rollout_groups must be positive, got {max_active}"
            )
        if max_active < self.num_groups_per_train_step:
            raise ValueError(
                "max_active_rollout_groups must be at least "
                f"num_groups_per_train_step ({self.num_groups_per_train_step}), "
                f"got {max_active}"
            )
        window = self.group_buffer.resolved_num_groups_in_selection_window()
        if window is not None and window > max_active:
            raise ValueError(
                "num_groups_in_selection_window must not exceed "
                f"max_active_rollout_groups ({max_active}), got {window}"
            )
        if self.initial_active_rollout_groups is None:
            return max_active
        if not 1 <= self.initial_active_rollout_groups <= max_active:
            raise ValueError(
                "initial_active_rollout_groups must be between 1 and "
                f"max_active_rollout_groups ({max_active}), got "
                f"{self.initial_active_rollout_groups}"
            )
        return self.initial_active_rollout_groups


@dataclass(kw_only=True, slots=True)
class TinkerGeneratorConfig:
    """Generator subset of ``Controller.Config.generator`` read by Tinker."""

    sampling: SamplingConfig = field(default_factory=SamplingConfig)
    debug: DebugConfig = field(default_factory=DebugConfig)


@dataclass(kw_only=True, slots=True)
class TinkerTrainerConfig:
    """Trainer subset of ``Controller.Config.trainer`` read by Tinker."""

    loss: ChunkedLossWrapper.Config
    optimizer: OptimizersContainer.Config
    training: TrainingConfig = field(default_factory=TrainingConfig)


@dataclass(kw_only=True, slots=True)
class TinkerRecipeConfig:
    """Lightweight CPU-only counterpart to ``Controller.Config`` for Tinker."""

    rollouter: TMaxRollouter.Config
    renderer: RendererConfig
    async_loop: TinkerAsyncLoopConfig
    generator: TinkerGeneratorConfig
    trainer: TinkerTrainerConfig
    adamw: TinkerAdamWConfig = field(default_factory=TinkerAdamWConfig)

    @property
    def training_sample_builder(self) -> TrainingSampleBuilder.Config:
        return self.async_loop.training_sample_builder

    @property
    def batcher(self) -> Batcher.Config:
        return self.async_loop.batcher

    @property
    def sampling(self) -> SamplingConfig:
        return self.generator.sampling

    @property
    def loss(self) -> ChunkedLossWrapper.Config:
        return self.trainer.loss

    @property
    def grad_clip_norm(self) -> float:
        return float(self.trainer.training.max_norm)


def _split_rollout_concurrency(
    global_concurrency: int,
    num_workers: int,
    *,
    max_num_workers: int | None = None,
) -> list[int]:
    """Mirror ``controller._split_rollout_concurrency`` without importing Monarch."""
    if global_concurrency < 1:
        raise ValueError(
            f"rollout_concurrency must be positive, got {global_concurrency}"
        )
    if num_workers < 1:
        raise ValueError(f"num_rollout_workers must be positive, got {num_workers}")
    if max_num_workers is not None and max_num_workers < 1:
        raise ValueError(f"max_num_workers must be positive, got {max_num_workers}")

    num_active_workers = min(
        global_concurrency,
        num_workers,
        max_num_workers if max_num_workers is not None else num_workers,
    )
    base, remainder = divmod(global_concurrency, num_active_workers)
    return [base + (worker_id < remainder) for worker_id in range(num_active_workers)]


def _tmax_context() -> int:
    return int(os.environ.get("SWE_TMAX_CONTEXT", _TMAX_9B_CONTEXT))


def _num_groups_per_train_step() -> int:
    return int(os.environ.get("SWE_NUM_GROUPS_PER_TRAIN_STEP", "8"))


def _hotreload_reinsert_window_samples() -> int:
    if os.environ.get("SWE_HOTRELOAD_REINSERT", "0") != "1":
        return 0
    window_steps = int(os.environ.get("SWE_HOTRELOAD_REINSERT_WINDOW_STEPS", "5"))
    if window_steps < 1:
        raise ValueError("SWE_HOTRELOAD_REINSERT_WINDOW_STEPS must be >= 1")
    if os.environ.get("SWE_DATA_HOT_RELOAD", "0") != "1":
        logger.warning(
            "SWE_HOTRELOAD_REINSERT=1 has no effect without SWE_DATA_HOT_RELOAD=1"
        )
    return window_steps * _num_groups_per_train_step()


def _tmax_rollouter() -> TMaxRollouter.Config:
    """Build ``TMaxRollouter.Config`` with the exact env vars of ``_tmax_rollouter``."""
    data_path = os.environ.get("SWE_PROMPT_DATA", "")
    include_ids_path = os.environ.get("SWE_INCLUDE_PROMPTS", "")
    skip_ids_path = os.environ.get("SWE_SKIP_PROMPTS", "")
    tb2_val_data = os.environ.get("SWE_TB2_VAL_DATA", "")
    tb2_bake_tmux = os.environ.get("SWE_TB2_BAKE_TMUX", "1") == "1"

    holdout_n = int(os.environ.get("SWE_HOLDOUT_N", _TMAX_9B_HOLDOUT_N))
    if holdout_n < 0:
        raise ValueError("SWE_HOLDOUT_N must be nonnegative")

    return TMaxRollouter.Config(
        train_dataset=TMaxDataset.Config(
            data_path=data_path,
            seed=42,
            shuffle=(os.environ.get("SWE_DISABLE_SHUFFLE", "0") != "1"),
            reshuffle_each_epoch=(
                os.environ.get("SWE_RESHUFFLE_EACH_EPOCH", "1") != "0"
            ),
            holdout_n=holdout_n,
            split="train",
            include_ids_path=include_ids_path,
            skip_ids_path=skip_ids_path,
            initial_skip_samples=int(os.environ.get("SWE_INITIAL_SKIP_SAMPLES", "0")),
            reinsert_window_samples=_hotreload_reinsert_window_samples(),
        ),
        validation_dataset=(
            TMaxDataset.Config(
                data_path=tb2_val_data,
                seed=99,
                shuffle=False,
                holdout_n=0,
                bake_tmux=tb2_bake_tmux,
            )
            if tb2_val_data
            else TMaxDataset.Config(
                data_path=data_path,
                seed=99,
                shuffle=False,
                holdout_n=holdout_n,
                split="validation",
                skip_ids_path=skip_ids_path,
            )
        ),
        rollout_concurrency=int(os.environ.get("SWE_ROLLOUT_CONCURRENCY", "16")),
        time_budget_sec=int(os.environ.get("SWE_TIME_BUDGET_SEC", "1900")),
        eval_timeout_sec=int(os.environ.get("TMAX_EVAL_TIMEOUT_SEC", "600")),
        max_context_tokens=int(
            os.environ.get(
                "SWE_MAX_CONTEXT_LEN", _tmax_context() - _AGENT_CONTEXT_HEADROOM
            )
        ),
        eval_max_context_tokens=int(os.environ.get("SWE_EVAL_MAX_CONTEXT_LEN", "0")),
        eval_max_turns=int(os.environ.get("SWE_EVAL_MAX_TURNS", "0")),
        eval_agent_budget_cap_sec=int(
            os.environ.get("SWE_EVAL_AGENT_BUDGET_CAP_SEC", "0")
        ),
        eval_verifier_budget_cap_sec=int(
            os.environ.get("SWE_EVAL_VERIFIER_BUDGET_CAP_SEC", "0")
        ),
        eval_agent=os.environ.get("SWE_EVAL_AGENT", ""),
        adapter_bind_host=os.environ.get("TMAX_ADAPTER_BIND_HOST", "127.0.0.1"),
        strict_opening=os.environ.get("SWE_STRICT_OPENING", "1") == "1",
        format_streak_limit=int(os.environ.get("TMAX_FORMAT_STREAK_LIMIT", "5")),
        eval_strict_opening=os.environ.get("SWE_EVAL_STRICT_OPENING", "0") == "1",
        evolution_harder_ratio=float(
            os.environ.get("SWE_EVOLUTION_HARDER_RATIO", "1.0")
        ),
        evolution_min_scored=int(os.environ.get("SWE_EVOLUTION_MIN_SCORED", "2")),
        evolution_easier_ratio=float(
            os.environ.get("SWE_EVOLUTION_EASIER_RATIO", "0.0")
        ),
        reward_mode=(
            "dense" if os.environ.get("SWE_REWARD_DENSE", "0") == "1" else "sparse"
        ),
        shadow_grade_unsubmitted=(
            os.environ.get("TMAX_SHADOW_GRADE_UNSUBMITTED", "1") == "1"
        ),
        eval_shadow_grade_timeouts=(
            os.environ.get("SWE_EVAL_SHADOW_GRADE_TIMEOUTS", "0") == "1"
        ),
        grade_unsubmitted=(
            os.environ.get("TMAX_GRADE_UNSUBMITTED_TRAIN", "0") == "1"
        ),
        eval_context_notice=os.environ.get("SWE_EVAL_CONTEXT_NOTICE", "0") == "1",
        eval_grade_unsubmitted=(
            os.environ.get("SWE_EVAL_GRADE_UNSUBMITTED", "1") == "1"
        ),
        length_penalty=os.environ.get("SWE_LENGTH_PENALTY", "0") == "1",
        length_penalty_max=float(os.environ.get("SWE_LENGTH_PENALTY_MAX", "0.1")),
        length_penalty_deadzone=float(
            os.environ.get("SWE_LENGTH_PENALTY_DEADZONE", "0.3")
        ),
        length_penalty_saturate=float(
            os.environ.get("SWE_LENGTH_PENALTY_SATURATE", "1.0")
        ),
        length_penalty_exponent=float(
            os.environ.get("SWE_LENGTH_PENALTY_EXPONENT", "1.5")
        ),
        length_penalty_min_pass_rate=float(
            os.environ.get("SWE_LENGTH_PENALTY_MIN_PASS_RATE", "0.5")
        ),
    )


def _tmax_loss() -> ChunkedLossWrapper.Config:
    """Build the recipe's chunked loss config matching ``_tmax_recipe_loss``."""
    num_chunks = int(os.environ.get("SWE_LOSS_CHUNKS", "0")) or 32
    which = os.environ.get("SWE_LOSS", "dppo").lower()
    if which == "dapo":
        loss_fn = DAPOLoss.Config(ratio_clip_low=0.2, ratio_clip_high=0.28)
    elif which == "sc":
        loss_fn = ScoreCenteringLoss.Config(
            weight=os.environ.get("SWE_SC_WEIGHT", "tis"),
            tis_cap=float(os.environ.get("SWE_SC_TIS_CAP", "2.0")),
        )
    elif which == "grpo":
        loss_fn = GRPOLoss.Config()
    else:
        loss_fn = DPPOLoss.Config(
            divergence_threshold=float(
                os.environ.get("SWE_DPPO_DIVERGENCE_THRESHOLD", "0.1")
            ),
            divergence_type="tv",
            ratio_cap=float(os.environ.get("SWE_DPPO_RATIO_CAP", "0")),
        )
    return ChunkedLossWrapper.Config(num_chunks=num_chunks, loss_fn=loss_fn)


def _tmax_9b_adamw(lr: float = _TMAX_9B_DEFAULT_LR) -> OptimizersContainer.Config:
    optimizer = default_adamw(
        lr=lr,
        betas=(0.9, 0.999),
        eps=1e-8,
        weight_decay=0.0,
    )
    optimizer.implementation = "fused"
    return optimizer


def build_tmax_9b_tinker_recipe() -> TinkerRecipeConfig:
    """Build the Qwen3.5-9B tmax recipe for Tinker without importing GPU wheels.

    Reads the same ``SWE_*`` and ``TMAX_*`` environment variables as
    ``backbone.torchtitan.tmax.config_registry.rl_grpo_qwen3_5_9b_tmax`` and
    returns a ``TinkerRecipeConfig`` exposing every field read by
    ``backbone.tinker.train`` and ``backbone.tinker.check_env``.
    """
    context_len = _tmax_context()
    rollouter = _tmax_rollouter()
    renderer = RendererConfig(name="qwen3_5", thinking_retention="all")

    num_groups_per_train_step = _num_groups_per_train_step()
    group_size = int(os.environ.get("SWE_GROUP_SIZE", "32"))
    max_offpolicy_steps = int(os.environ.get("SWE_OFFPOLICY_STEPS", "4"))
    max_active_rollout_groups = int(os.environ.get("SWE_MAX_ACTIVE_GROUPS", "40"))
    drop_zero_std_reward_groups = os.environ.get("SWE_DROP_ZERO_STD", "1") == "1"

    selection_window_env = os.environ.get("SWE_SELECTION_WINDOW_GROUPS")
    num_groups_in_selection_window = (
        int(selection_window_env) if selection_window_env else None
    )
    max_bypass_env = os.environ.get("SWE_MAX_BYPASS_GROUPS")
    if not max_bypass_env or max_bypass_env.lower() == "off":
        max_bypass_groups = None
    else:
        max_bypass_groups = int(max_bypass_env)

    num_rollout_workers = int(os.environ.get("SWE_NUM_ROLLOUT_WORKERS", "8"))
    rollout_concurrency = rollouter.rollout_concurrency
    oi_initial_active_groups = max_offpolicy_steps * num_groups_per_train_step
    worker_concurrencies = (
        _split_rollout_concurrency(
            rollout_concurrency,
            num_rollout_workers,
            max_num_workers=max_active_rollout_groups,
        )
        if num_rollout_workers > 0
        else [rollout_concurrency]
    )
    min_work_conserving_groups = sum(
        worker_concurrency // group_size + 1
        for worker_concurrency in worker_concurrencies
    )
    if min_work_conserving_groups > max_active_rollout_groups:
        msg = (
            "The rollout-worker split cannot keep every trajectory gate supplied: "
            f"it needs at least {min_work_conserving_groups} active groups, but "
            f"SWE_MAX_ACTIVE_GROUPS={max_active_rollout_groups}. Reduce "
            "SWE_ROLLOUT_CONCURRENCY or SWE_NUM_ROLLOUT_WORKERS, or increase "
            "SWE_MAX_ACTIVE_GROUPS."
        )
        if os.environ.get("SWE_ALLOW_IDLE_ROLLOUT_SLOTS", "0") != "1":
            raise ValueError(msg)
        logger.warning("%s Continuing: SWE_ALLOW_IDLE_ROLLOUT_SLOTS=1.", msg)
    default_initial_active_groups = min(
        max_active_rollout_groups,
        max(oi_initial_active_groups, min_work_conserving_groups),
    )
    initial_active_rollout_groups = int(
        os.environ.get("SWE_INITIAL_ACTIVE_GROUPS", str(default_initial_active_groups))
    )

    local_batch_size = int(os.environ.get("SWE_LOCAL_BSZ", "0")) or 1
    async_loop = TinkerAsyncLoopConfig(
        num_training_steps=int(os.environ.get("SWE_TRAIN_STEPS", "100")),
        num_groups_per_train_step=num_groups_per_train_step,
        group_size=group_size,
        max_offpolicy_steps=max_offpolicy_steps,
        max_active_rollout_groups=max_active_rollout_groups,
        initial_active_rollout_groups=initial_active_rollout_groups,
        group_buffer=RolloutGroupWorkBuffer.Config(
            num_groups_in_selection_window=num_groups_in_selection_window,
            max_bypass_groups=max_bypass_groups,
            strict_fifo=os.environ.get("SWE_STRICT_FIFO", "0") == "1",
        ),
        training_sample_builder=TrainingSampleBuilder.Config(
            drop_zero_std_reward_groups=drop_zero_std_reward_groups,
            drop_groups_with_untrainable_rollouts=False,
        ),
        batcher=Batcher.Config(
            batch=BatchConfig(local_batch_size=local_batch_size, seq_len=context_len),
            skip_zero_advantage_samples=not drop_zero_std_reward_groups,
            zero_advantage_tokens_in_loss_denominator=(
                os.environ.get("SWE_LOSS_EXCLUDE_ZERO_ADV", "0") != "1"
            ),
            loss_aggregation=os.environ.get("SWE_LOSS_AGG", "prompt_mean"),
            packing=os.environ.get("SWE_PACKING", "first_fit_decreasing"),
        ),
    )

    num_topk_logprobs = (
        int(os.environ.get("SWE_SC_TOPK", "32"))
        if os.environ.get("SWE_LOSS", "dppo").lower() == "sc"
        else 0
    )
    debug = (
        DebugConfig(batch_invariant=True, deterministic=True)
        if os.environ.get("SWE_GDN_BI", "0") == "1"
        else DebugConfig()
    )
    generator = TinkerGeneratorConfig(
        sampling=SamplingConfig(
            temperature=1.0,
            top_p=1.0,
            max_tokens=int(
                os.environ.get("TMAX_TURN_MAX_TOKENS", _TMAX_9B_PER_TURN_TOKENS)
            ),
            num_topk_logprobs=num_topk_logprobs,
        ),
        debug=debug,
    )

    lr_env = float(os.environ.get("SWE_LR", "0") or "0")
    lr = lr_env if lr_env > 0 else _TMAX_9B_DEFAULT_LR
    training = TrainingConfig(
        dtype="float32",
        mixed_precision_param="bfloat16",
        mixed_precision_reduce="float32",
    )
    trainer = TinkerTrainerConfig(
        loss=_tmax_loss(),
        optimizer=_tmax_9b_adamw(lr=lr),
        training=training,
    )
    adamw = TinkerAdamWConfig(
        lr=lr,
        betas=(0.9, 0.999),
        eps=1e-8,
        weight_decay=0.0,
        grad_clip_norm=float(training.max_norm),
    )

    return TinkerRecipeConfig(
        rollouter=rollouter,
        renderer=renderer,
        async_loop=async_loop,
        generator=generator,
        trainer=trainer,
        adamw=adamw,
    )


__all__ = [
    "TinkerAdamWConfig",
    "TinkerAsyncLoopConfig",
    "TinkerGeneratorConfig",
    "TinkerRecipeConfig",
    "TinkerTrainerConfig",
    "build_tmax_9b_tinker_recipe",
]
