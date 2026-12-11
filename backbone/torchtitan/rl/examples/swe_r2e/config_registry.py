# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Config entry points for the SWE R2E coding-agent (Claude Code) example.

``ConfigManager`` discovers these directly from the example module::

    python -m backbone.torchtitan.rl.train \
        --module backbone.torchtitan.rl.examples.swe_r2e --config rl_grpo_qwen3_1_7b_swe_r2e \
        --hf_assets_path <path/to/Qwen3-1.7B>

Each function returns a complete ``Controller.Config`` for the async RL loop.
``hf_assets_path`` defaults to ``example_checkpoint/Qwen3-<size>`` (the same
convention as the other RL examples); point it at your downloaded HF weights via
the CLI flag above or the launcher's ``HF_ASSETS_PATH``. The R2E JSONL path comes
from ``SWE_PROMPT_DATA`` (set by the launcher's ``PROMPT_DATA``).

Recipes:
  - 1.7B: single-host smoke (proves the sandbox -> Claude Code -> adapter ->
    grading -> GRPO step path end to end).
  - 32B: the FSDP-8 scale baseline.
  - Qwen3.5-9B: the base the tmax recipe builds on
    (``backbone/torchtitan/tmax/config_registry.py``), via the 32B and 1.7B configs.
"""

from __future__ import annotations

import dataclasses
import os

from torchtitan.components.checkpoint import CheckpointManager
from torchtitan.components.loss import ChunkedLossWrapper
from torchtitan.components.lr_scheduler import LRSchedulersContainer
from torchtitan.components.optimizer import default_adamw
from torchtitan.config import CompileConfig, ParallelismConfig, TrainingConfig
from torchtitan.distributed.activation_checkpoint import FullAC
from backbone.torchtitan.rl.actors.generator import (
    SamplingConfig,
    VLLMCudagraphConfig,
    VLLMGenerator,
)
from backbone.torchtitan.rl.actors.trainer import PolicyTrainer
from backbone.torchtitan.rl.components.batcher import BatchConfig, Batcher
from backbone.torchtitan.rl.components.training_sample_builder import (
    TrainingSampleBuilder,
)
from backbone.torchtitan.rl.controller import (
    AsyncLoopConfig,
    Controller,
    ValidationConfig,
)
from backbone.torchtitan.rl.examples.swe_r2e.data import SWER2EDataset
from backbone.torchtitan.rl.examples.swe_r2e.rollouter import SWER2ERollouter
from backbone.torchtitan.rl.losses import DAPOLoss
from backbone.torchtitan.rl.models.cast_linear import LMHeadCastConverter
from backbone.torchtitan.rl.models.vllm_registry import InferenceParallelismConfig
from backbone.torchtitan.rl.observability.metrics import MetricsProcessor
from backbone.torchtitan.rl.renderer import RendererConfig
from backbone.torchtitan.rl.routing.inter_generator_router import (
    InterGeneratorRouter,
)
from backbone.torchtitan.rl.routing.strategies import (
    LeastLoadedRoutingStrategy,
    StickySessionRoutingStrategy,
)
from torchtitan.models.qwen3 import model_registry
from torchtitan.models.qwen3_5 import model_registry as qwen3_5_model_registry
from torchtitan.protocols.model_spec import ModelSpec

# R2E JSONL path, supplied by the launcher (PROMPT_DATA -> SWE_PROMPT_DATA).
# Empty by default; SWER2EDataset raises a clear error if it is not set.
_DEFAULT_DATA = os.environ.get("SWE_PROMPT_DATA", "")
_CKPT_DIR = "backbone/torchtitan/rl/example_checkpoint"
# qwen3 specs default max_seq_len to 4096; _set_max_seq_len raises every layer's
# RoPE max_seq_len (== vLLM max_model_len) so a full coding-agent episode fits.
_SWE_MAX_MODEL_LEN = 24576
_SMOKE_SEQ_LEN = 24576


def _set_max_seq_len(model_spec: ModelSpec, max_seq_len: int) -> None:
    """Raise the model's context length by setting every layer's RoPE max_seq_len
    (``ModelSpec.model.max_seq_len`` is a read-only property derived from it)."""
    for layer in model_spec.model.layers:
        rope = getattr(getattr(layer, "attention", None), "rope", None)
        if rope is not None:
            rope.max_seq_len = max_seq_len


def _qwen3_rl_model_registry(flavor: str, *, attn_backend: str) -> ModelSpec:
    """``qwen3.model_registry`` with the lm_head fp32 cast always on.

    RL logprob / KL math needs the lm_head logits in fp32; ``LMHeadCastConverter``
    makes the (chunked) loss apply an fp32 lm_head on top of the bf16 model.
    """
    return model_registry(
        flavor, attn_backend=attn_backend, converters=[LMHeadCastConverter.Config()]
    )


def _qwen3_5_rl_model_registry(flavor: str, *, attn_backend: str) -> ModelSpec:
    """``qwen3_5.model_registry`` (Gated DeltaNet hybrid) with the lm_head fp32 cast
    always on, mirroring ``_qwen3_rl_model_registry``."""
    return qwen3_5_model_registry(
        flavor, attn_backend=attn_backend, converters=[LMHeadCastConverter.Config()]
    )


def _swe_rollouter() -> SWER2ERollouter.Config:
    """Train/validation datasets for the coding-agent rollouter (rubric + env
    defaults live on the rollouter Config)."""
    return SWER2ERollouter.Config(
        train_dataset=SWER2EDataset.Config(
            data_path=_DEFAULT_DATA,
            seed=42,
            # SWE_DISABLE_SHUFFLE=1 -> deterministic prompt order (per-rollout
            # inspection / reproducible first-step batch); default shuffle on.
            shuffle=(os.environ.get("SWE_DISABLE_SHUFFLE", "0") != "1"),
        ),
        validation_dataset=SWER2EDataset.Config(
            data_path=_DEFAULT_DATA, seed=99, shuffle=False
        ),
    )


def rl_grpo_qwen3_1_7b_swe_r2e() -> Controller.Config:
    """Fast full-pipeline smoke: Qwen3-1.7B, 1 R2E task x 2 samples -> backward.

    2 GPUs: 1 trainer (TP=1) + 1 generator (TP=1). ``max_offpolicy_steps=0`` keeps
    the smoke fully on-policy (sync): one group of 2 sibling rollouts, one step.
    Launch with ``python -m backbone.torchtitan.rl.train --module backbone.torchtitan.rl.examples.swe_r2e
    --config rl_grpo_qwen3_1_7b_swe_r2e`` (see README.md). Proves the sandbox ->
    Claude Code -> adapter -> grading -> GRPO step path end to end.
    """
    return Controller.Config(
        model_spec=_qwen3_rl_model_registry("1.7B", attn_backend="varlen"),
        hf_assets_path=f"{_CKPT_DIR}/Qwen3-1.7B",
        compile=CompileConfig(enable=False),
        async_loop=AsyncLoopConfig(
            num_training_steps=1,
            num_groups_per_train_step=1,
            group_size=2,
            max_offpolicy_steps=0,
            validation=ValidationConfig(num_samples=0),
            batcher=Batcher.Config(
                batch=BatchConfig(local_batch_size=1, seq_len=_SMOKE_SEQ_LEN),
            ),
        ),
        rollouter=_swe_rollouter(),
        renderer=RendererConfig(name="qwen3"),
        generator_router=InterGeneratorRouter.Config(
            strategy=StickySessionRoutingStrategy.Config(
                fallback_strategy=LeastLoadedRoutingStrategy.Config()
            )
        ),
        metrics=MetricsProcessor.Config(enable_wandb=True),
        trainer=PolicyTrainer.Config(
            optimizer=default_adamw(lr=1e-6),
            lr_scheduler=LRSchedulersContainer.Config(
                warmup_steps=1, decay_type="linear", min_lr_factor=1.0
            ),
            training=TrainingConfig(),
            # FullAC: long SWE episodes make activation memory large; recompute
            # the forward to fit. The chunked loss (below) bounds the logits.
            ac_config=FullAC.Config(),
            parallelism=ParallelismConfig(
                data_parallel_shard_degree=1,
                tensor_parallel_degree=1,
            ),
            checkpoint=CheckpointManager.Config(
                enable=True,
                initial_load_in_hf=True,
                interval=10000,  # initial HF load only; no mid-run checkpoints
                last_save_model_only=True,
            ),
            # Chunked loss splits [B, L, V] logits over the sequence dim so the
            # fp32 lm_head + GRPO loss fit at long context (no full-vocab OOM).
            loss=ChunkedLossWrapper.Config(
                num_chunks=16,
                loss_fn=DAPOLoss.Config(ratio_clip_low=0.2, ratio_clip_high=0.28),
            ),
        ),
        generator=VLLMGenerator.Config(
            model_dtype="bfloat16",
            parallelism=InferenceParallelismConfig(
                data_parallel_degree=1,
                tensor_parallel_degree=1,
            ),
            gpu_memory_limit=0.6,
            cudagraph=VLLMCudagraphConfig(enable=True, mode="FULL_DECODE_ONLY"),
            checkpoint=CheckpointManager.Config(enable=False),
            sampling=SamplingConfig(temperature=1.0, top_p=1.0, max_tokens=2048),
        ),
    )


def rl_grpo_qwen3_32b_swe_r2e() -> Controller.Config:
    """Qwen3-32B (dense) SWE-R2E: single FSDP-8 trainer host + TP-8 generator host.

    The FSDP-8 baseline (2 hosts: 1 trainer + 1 generator). Trainer FSDP-8
    (data_parallel_shard_degree=8, TP=1) with bf16 master + bf16 AdamW states
    (fused_opt_states_bf16) + FullAC to fit 32B in one 8x80GB host; the chunked
    loss bounds the long-context (24576) logits. Generator is dense TP=8 with
    decode-only CUDA graphs. ``group_size=8`` mirrors slime's n_samples_per_prompt.
    """
    config = rl_grpo_qwen3_1_7b_swe_r2e()
    config.model_spec = _qwen3_rl_model_registry("32B", attn_backend="varlen")
    _set_max_seq_len(config.model_spec, _SWE_MAX_MODEL_LEN)
    config.hf_assets_path = f"{_CKPT_DIR}/Qwen3-32B"
    config.async_loop = dataclasses.replace(
        config.async_loop,
        num_training_steps=1,
        num_groups_per_train_step=8,
        group_size=8,
        max_offpolicy_steps=0,
    )
    # bf16 master + bf16 Adam states to fit 32B in the FSDP-8 trainer's 8 GPUs.
    bf16_adam = default_adamw(lr=1e-6)
    bf16_adam.implementation = "fused_opt_states_bf16"
    config.trainer = dataclasses.replace(
        config.trainer,
        optimizer=bf16_adam,
        training=dataclasses.replace(config.trainer.training, dtype="bfloat16"),
        parallelism=dataclasses.replace(
            config.trainer.parallelism,
            data_parallel_shard_degree=8,
            tensor_parallel_degree=1,
        ),
    )
    config.generator = dataclasses.replace(
        config.generator,
        # Per-turn generation cap. 4096 truncated ~41% of turns (finish=length ->
        # broken/garbage tool calls); 8192 dropped that to ~0 and lifted the 32B
        # solve rate from ~1% to ~7% (the adapter further caps it at the remaining
        # context budget each turn, so this is an upper bound, not the typical len).
        sampling=dataclasses.replace(config.generator.sampling, max_tokens=8192),
        parallelism=dataclasses.replace(
            config.generator.parallelism, tensor_parallel_degree=8
        ),
    )
    return config


def rl_grpo_qwen3_5_9b_swe_r2e() -> Controller.Config:
    """Qwen3.5-9B (Gated DeltaNet hybrid, text-only) SWE-R2E base recipe.

    Builds on ``rl_grpo_qwen3_32b_swe_r2e`` (bf16 master/Adam + FullAC + chunked DAPO
    loss) with off-policy 2, drop_zero_std False, 8x8, host_loop and the 9B flavor:
    the HF checkpoint is the multimodal ``Qwen3_5ForConditionalGeneration`` but the
    torchtitan ``qwen3_5`` "9B" flavor is text-only (the vision tower is a separate
    component not built here), so generation/training run text-only. The generator
    uses TP-4: TP>1 parallelizes the long-context (22K) prefill + decode so each
    host_loop turn is fast -- TP-1 made generation the per-turn bottleneck. Used as
    the base for the tmax terminal-agent config.
    """
    config = rl_grpo_qwen3_32b_swe_r2e()
    config.model_spec = _qwen3_5_rl_model_registry("9B", attn_backend="varlen")
    _set_max_seq_len(config.model_spec, _SWE_MAX_MODEL_LEN)
    config.hf_assets_path = f"{_CKPT_DIR}/Qwen3.5-9B"
    config.compile = CompileConfig(enable=False, backend="aot_eager")
    config.renderer = RendererConfig(name="qwen3.5")
    config.async_loop = dataclasses.replace(
        config.async_loop,
        num_training_steps=100,
        num_groups_per_train_step=8,
        group_size=8,
        max_offpolicy_steps=2,
        training_sample_builder=TrainingSampleBuilder.Config(
            drop_zero_std_reward_groups=False,
        ),
    )
    config.trainer = dataclasses.replace(
        config.trainer,
        parallelism=dataclasses.replace(
            config.trainer.parallelism,
            data_parallel_shard_degree=8,
            tensor_parallel_degree=1,
        ),
    )
    generator_backend = os.environ.get("SWE_GEN_BACKEND", "vllm_native")
    config.generator = dataclasses.replace(
        config.generator,
        backend=generator_backend,
        vllm_additional_config={"gdn_prefill_backend": "triton"},
        mamba_ssm_cache_dtype=os.environ.get(
            "SWE_GEN_MAMBA_SSM_CACHE_DTYPE",
            "float32",
        ),
        # Default vllm_native (vLLM's own Qwen3.5, weights via state_dict_adapter);
        # set SWE_GEN_BACKEND=torchtitan_wrapper for the unified GDN path (TT's FLA
        # recurrence in vLLM's paged state). Keep GDN temporal state fp32 by
        # default: vLLM "auto" follows model dtype (bf16), while the trainer FLA
        # recurrent state is fp32. Cudagraph default off (eager).
        cudagraph=VLLMCudagraphConfig(
            enable=(os.environ.get("SWE_GEN_CUDAGRAPH", "0") == "1"),
            mode="FULL_DECODE_ONLY",
        ),
        # Prefix caching default ON: vLLM auto-selects align-mode mamba prefix
        # caching for the GDN model (native or the unified wrapper), caching the
        # conv/ssm state at block boundaries -- a big win for multi-turn agents
        # whose prompt grows each turn. Stale state across weight syncs is dropped
        # by reset_prefix_cache_on_weight_sync=True. Validated: on the torchtitan
        # wrapper, a reused prefix reproduces the no-cache output token-for-token
        # (isolated repro) and the full async RL loop runs stably (alphabet_sort
        # 2-step e2e). Set SWE_GEN_PREFIX_CACHE=0 to disable.
        enable_prefix_caching=(os.environ.get("SWE_GEN_PREFIX_CACHE", "1") == "1"),
        # DP-8 x TP-1 = 8 TP-1 engines per 8-GPU host (matches the paper's
        # vllm_num_engines 48 across 6 gen hosts). TP-4 used only 4 of 8 GPUs/host
        # (world_size 4) -- half idle. TP-1 fits the 9B (~18GB) on one GPU and gives
        # 8x the engines: far more concurrent rollout collection AND fewer rollouts
        # per engine, so prefix-cache blocks are evicted less (higher hit rate).
        parallelism=dataclasses.replace(
            config.generator.parallelism,
            data_parallel_degree=8,
            tensor_parallel_degree=1,
        ),
    )
    return config
