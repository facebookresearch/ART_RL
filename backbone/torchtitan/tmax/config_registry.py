# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Config entry points for the tmax terminal-agent (host_loop) example.

``ConfigManager`` discovers these from the fully-qualified example module path::

    python -m backbone.torchtitan.rl.train \
        --module backbone.torchtitan.tmax \
        --config rl_grpo_qwen3_5_9b_tmax \
        --hf_assets_path <path/to/Qwen3.5-9B>

Name the config module in full: a short ``--module`` name resolves only under
core TorchTitan's own packages.

The 9B recipe builds on the 9B SWE-R2E recipe, restores standard mixed
precision (fp32 master parameters, bf16 compute, fp32 AdamW states) and takes
the optimizer settings from open-instruct's TMax recipe. It swaps the rollouter
to ``TMaxRollouter`` + ``TMaxDataset``. The tmax JSONL path comes from
``SWE_PROMPT_DATA`` (set by the launcher's ``PROMPT_DATA``), matching the
swe_r2e convention.
"""

from __future__ import annotations

import dataclasses
import os

from torchtitan.components.optimizer import default_adamw, OptimizersContainer

from torchtitan.config import DebugConfig

from torchtitan.distributed.activation_checkpoint import SelectiveAC
from backbone.torchtitan.rl.actors.generator import VLLMCudagraphConfig
from backbone.torchtitan.rl.components.training_sample_builder import (
    TrainingSampleBuilder,
)
from backbone.torchtitan.rl.controller import (
    _split_rollout_concurrency,
    Controller,
    ValidationConfig,
)
from backbone.torchtitan.rl.eval_trace_recorder import ValidationTraceRecorder
from backbone.torchtitan.rl.validation_stream import ValidationStreamConfig
from backbone.torchtitan.rl.examples.swe_r2e.config_registry import (
    _CKPT_DIR,
    _qwen3_rl_model_registry,
    _set_max_seq_len,
    rl_grpo_qwen3_5_9b_swe_r2e as _swe_9b,
)
from backbone.torchtitan.tmax.data import TMaxDataset
from backbone.torchtitan.tmax.rollouter import TMaxRollouter
from backbone.torchtitan.rl.losses import DPPOLoss, GRPOLoss, ScoreCenteringLoss
from torchtitan.tools.logging import logger

# tmax JSONL path, supplied by the launcher (PROMPT_DATA -> SWE_PROMPT_DATA).
# Empty by default; TMaxDataset raises a clear error if it is not set.
_DEFAULT_DATA = os.environ.get("SWE_PROMPT_DATA", "")

# Optional train-only instance-ID whitelist. Validation deliberately remains on
# the original holdout split so curriculum selection cannot contaminate eval.
_INCLUDE_IDS = os.environ.get("SWE_INCLUDE_PROMPTS", "")

# Optional skip source: a prior run's signals/ directory (one <task>--g<group>.json
# per training group with zero reward variance, see LAYOUT.md) or a JSONL/bare-id
# file. Every task id in it is dropped at dataset load so all-pass / all-fail
# prompts (no learning signal) are not sampled again. Empty = keep all rows.
_SKIP_IDS = os.environ.get("SWE_SKIP_PROMPTS", "")

# Terminal-Bench 2.1 eval (rl_grpo_qwen3_5_9b_tmax_tb2_eval, runbook/eval.sh): the
# TB2.1 JSONL (prepare_tb2_1_data.py output, tmax schema) and the trained DCP
# checkpoint dir to score. Both empty by default: the eval config then reads
# SWE_TB2_VAL_DATA and the base HF weights. The SWE_TB2_* names predate TB2.1 and
# are kept so existing launchers and configs work unchanged.
_TB2_DATA = os.environ.get("SWE_TB2_DATA", "")
_TB2_CKPT = os.environ.get("SWE_TB2_CKPT", "")
# TB2.1 ships exactly 89 tasks (prepare_tb2_1_data._EXPECTED_TASKS).
_TB2_NUM_TASKS = 89

# Inline TB2.1 validation (rl_grpo_qwen3_5_9b_tmax): point the TRAINING recipe's
# validation_dataset at the TB2.1 JSONL so the periodic pass reports the real
# benchmark instead of a tmax holdout slice. Empty = keep the holdout split.
_TB2_VAL_DATA = os.environ.get("SWE_TB2_VAL_DATA", "")
# A plain prepare_tb2_1_data.py build leaves the published images as they are, and
# they ship without tmux; bake it into each row's Dockerfile at load
# (TMaxDataset.Config.bake_tmux) instead of installing it in every sandbox. The
# install is a no-op on an image that already has tmux.
_TB2_BAKE_TMUX = os.environ.get("SWE_TB2_BAKE_TMUX", "1") == "1"
# Sampling for inline and standalone TB2.1 evaluation (default temperature 1.0,
# top_p 1.0, k=5); explicit environment overrides win.
_TB2_VAL_TEMPERATURE = float(os.environ.get("SWE_TB2_VAL_TEMPERATURE", "1.0"))
_TB2_VAL_TOP_P = float(os.environ.get("SWE_TB2_VAL_TOP_P", "1.0"))
_TB2_VAL_K = int(os.environ.get("SWE_TB2_VAL_K", "5"))
# Per-turn generation cap for the pass. Unset inherits the training value (16384,
# the Harbor Vanillux2Agent default). Raising it is a probe for turns that burn the
# whole cap inside <think> and are cut off before emitting a tool call.
# It trades against turns-per-episode: preserve_all_thinking keeps every turn's
# reasoning in later prompts, so longer turns fill the context sooner.
_TB2_VAL_MAX_TOKENS = int(os.environ.get("SWE_TB2_VAL_MAX_TOKENS", "0")) or None

# Full TMax-9B recipe context (open-instruct qwen35_9b.sh: response_length 65536)
# and per-turn generation cap (per_turn_max_tokens 16384). The context is the
# generator's vLLM max_model_len AND the trainer batcher's packing width: both are
# raised together (the controller mirrors the batcher width into the trainer
# seq_len), or a full episode is truncated by vLLM / dropped during packing.
# SWE_TMAX_CONTEXT overrides both at once (see _tmax_context). The agent-side
# budget SWE_MAX_CONTEXT_LEN defaults to that context minus a small headroom, so
# the agent ends a rollout before vLLM would reject it.
_TMAX_9B_CONTEXT = 65536
_AGENT_CONTEXT_HEADROOM = 2048
_TMAX_9B_PER_TURN_TOKENS = 16384
# Held-out prompts per periodic validation pass (greedy, n=1). Runs concurrently, so its
# wall time is ~one rollout regardless of count; 32 gives a stable enough solve-rate.
_TMAX_9B_VAL_SAMPLES = 32
# Use all training rows by default with a separate benchmark for validation.
# SWE_HOLDOUT_N opts into reserving the last N rows for same-file validation.
_TMAX_9B_HOLDOUT_N = 0


def _tmax_context() -> int:
    """Model max_seq_len (= vLLM max_model_len) and batcher packing width for the
    tmax recipes. Read at recipe build time so SWE_TMAX_CONTEXT is honored.
    Qwen3.5's native RoPE range is 262144, so any value up to that needs no
    scaling; it must stay divisible by the loss chunk count (32)."""
    return int(os.environ.get("SWE_TMAX_CONTEXT", _TMAX_9B_CONTEXT))


def _num_groups_per_train_step() -> int:
    return int(os.environ.get("SWE_NUM_GROUPS_PER_TRAIN_STEP", "8"))


def _hotreload_reinsert_window_samples() -> int:
    """SWE_HOTRELOAD_REINSERT=1 (default 0): a task the hot reload replaces after
    this epoch drew it is drawn once more within the next
    SWE_HOTRELOAD_REINSERT_WINDOW_STEPS (default 5) steps' worth of draws
    (TMaxDataset.Config.reinsert_window_samples). 0 = off."""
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


def _tmax_rollouter(*, validation_from_caller: bool = False) -> TMaxRollouter.Config:
    """Train/validation datasets for the tmax rollouter (rubric + env defaults live
    on the rollouter Config). Train and validation read the same JSONL but disjoint
    slices via holdout_n (last N rows = validation).

    ``validation_from_caller`` is for a recipe that replaces ``validation_dataset``
    after this returns, so the guard below cannot see the dataset it will get. Only
    the eval-only recipe does that; a training recipe must never pass it, because
    the guard is what stops a run from validating against nothing.
    """
    holdout_n = int(os.environ.get("SWE_HOLDOUT_N", _TMAX_9B_HOLDOUT_N))
    if holdout_n < 0:
        raise ValueError("SWE_HOLDOUT_N must be nonnegative")
    if (
        holdout_n == 0
        and not _TB2_VAL_DATA
        and not validation_from_caller
        and int(os.environ.get("SWE_VAL_SAMPLES", _TMAX_9B_VAL_SAMPLES)) > 0
    ):
        raise ValueError(
            "SWE_HOLDOUT_N=0 requires a separate SWE_TB2_VAL_DATA dataset "
            "or disabled validation (SWE_VAL_SAMPLES=0)"
        )
    return TMaxRollouter.Config(
        train_dataset=TMaxDataset.Config(
            data_path=_DEFAULT_DATA,
            seed=42,
            # SWE_DISABLE_SHUFFLE=1 -> take training rows in file order (0,1,2,...)
            # for deterministic per-rollout inspection / open-instruct cross-check.
            shuffle=(os.environ.get("SWE_DISABLE_SHUFFLE", "0") != "1"),
            # SWE_RESHUFFLE_EACH_EPOCH=0 -> shuffle once, then keep that order every
            # epoch (fixed one-epoch gap between a task's exposures).
            reshuffle_each_epoch=(
                os.environ.get("SWE_RESHUFFLE_EACH_EPOCH", "1") != "0"
            ),
            holdout_n=holdout_n,
            split="train",
            include_ids_path=_INCLUDE_IDS,
            skip_ids_path=_SKIP_IDS,
            initial_skip_samples=int(os.environ.get("SWE_INITIAL_SKIP_SAMPLES", "0")),
            reinsert_window_samples=_hotreload_reinsert_window_samples(),
        ),
        # SWE_TB2_VAL_DATA swaps the held-out tmax slice for the whole TB2.1 task
        # set (holdout_n=0 -> the file IS the validation split), so the periodic
        # pass reports the benchmark. Unset keeps the tmax holdout.
        validation_dataset=(
            TMaxDataset.Config(
                data_path=_TB2_VAL_DATA,
                seed=99,
                shuffle=False,
                holdout_n=0,
                bake_tmux=_TB2_BAKE_TMUX,
            )
            if _TB2_VAL_DATA
            else TMaxDataset.Config(
                data_path=_DEFAULT_DATA,
                seed=99,
                shuffle=False,
                holdout_n=holdout_n,
                split="validation",
                skip_ids_path=_SKIP_IDS,
            )
        ),
        # Run knobs resolved from the launcher env ONCE, into config fields so they
        # land in the W&B run config. The RolloutWorker pool splits
        # rollout_concurrency across workers.
        rollout_concurrency=int(os.environ.get("SWE_ROLLOUT_CONCURRENCY", "16")),
        # 1900 keeps a group's slowest rollout (plus ~50 s boot) inside the 5-step
        # off-policy window at ~7 min/step. Groups with slower rollouts mostly
        # arrive stale, and rollouts that long rarely solve.
        time_budget_sec=int(os.environ.get("SWE_TIME_BUDGET_SEC", "1900")),
        eval_timeout_sec=int(os.environ.get("TMAX_EVAL_TIMEOUT_SEC", "600")),
        max_context_tokens=int(
            os.environ.get(
                "SWE_MAX_CONTEXT_LEN", _tmax_context() - _AGENT_CONTEXT_HEADROOM
            )
        ),
        # Validation-only agent cap (0 = max_context_tokens). Pair with
        # SWE_EVAL_MAX_MODEL_LEN so the eval generators can hold it.
        eval_max_context_tokens=int(os.environ.get("SWE_EVAL_MAX_CONTEXT_LEN", "0")),
        # Validation-only turn cap: 0 keeps TMAX_TERMINUS_MAX_TURNS, -1 = no cap.
        eval_max_turns=int(os.environ.get("SWE_EVAL_MAX_TURNS", "0")),
        # Validation-only caps on the per-task agent / grader budgets (0 = off).
        eval_agent_budget_cap_sec=int(
            os.environ.get("SWE_EVAL_AGENT_BUDGET_CAP_SEC", "0")
        ),
        eval_verifier_budget_cap_sec=int(
            os.environ.get("SWE_EVAL_VERIFIER_BUDGET_CAP_SEC", "0")
        ),
        # Validation-only harness ("" = TMAX_AGENT); a row's metadata.agent wins.
        eval_agent=os.environ.get("SWE_EVAL_AGENT", ""),
        # Where the adapter serves HTTP for a harness that dials it from inside
        # the sandbox (Claude Code, OpenHands).
        adapter_bind_host=os.environ.get("TMAX_ADAPTER_BIND_HOST", "127.0.0.1"),
        # Strict opening rule (TMaxRollouter.Config.strict_opening): a rejected
        # opening turn ends the episode with reward 0 and no re-ask (the turn-0
        # format drift). Validation stays lenient so its scores compare with upstream.
        strict_opening=os.environ.get("SWE_STRICT_OPENING", "1") == "1",
        # 5 rejected turns in a row end a training episode (0 = off); a rollout
        # rarely recovers after such a streak.
        format_streak_limit=int(os.environ.get("TMAX_FORMAT_STREAK_LIMIT", "5")),
        eval_strict_opening=os.environ.get("SWE_EVAL_STRICT_OPENING", "0") == "1",
        evolution_harder_ratio=float(
            os.environ.get("SWE_EVOLUTION_HARDER_RATIO", "1.0")
        ),
        # SWE_EVOLUTION_MIN_SCORED: scored siblings a group needs to emit an
        # evolution signal (both directions); match EVOLVE_EASIER_MIN_SCORED_ATTEMPTS.
        evolution_min_scored=int(os.environ.get("SWE_EVOLUTION_MIN_SCORED", "2")),
        evolution_easier_ratio=float(
            os.environ.get("SWE_EVOLUTION_EASIER_RATIO", "0.0")
        ),
        # SWE_REWARD_DENSE=1 trains on the verifier's per-test pass fraction instead
        # of its binary reward (see TMaxRollouter.Config.reward_mode). Same env name
        # as the swe_r2e knob (grading.py) since it is the same concept -- there, the
        # fraction comes from junit-xml; here, from the verifier's CTRF report. The
        # default keeps the sparse tmax/RTS contract; validation stays binary either
        # way so its solve rate remains comparable across runs.
        reward_mode=(
            "dense" if os.environ.get("SWE_REWARD_DENSE", "0") == "1" else "sparse"
        ),
        # Grade unsubmitted rollouts for the record only (reward unchanged): how
        # many context/time/turn-limit zeros were actually solved. On by default;
        # TMAX_SHADOW_GRADE_UNSUBMITTED=0 skips the extra verifier run.
        shadow_grade_unsubmitted=(
            os.environ.get("TMAX_SHADOW_GRADE_UNSUBMITTED", "1") == "1"
        ),
        # Validation rollouts that ran out their time budget are the tail of every
        # pass; their shadow grade added up to 900 s more. Off unless
        # SWE_EVAL_SHADOW_GRADE_TIMEOUTS=1.
        eval_shadow_grade_timeouts=(
            os.environ.get("SWE_EVAL_SHADOW_GRADE_TIMEOUTS", "0") == "1"
        ),
        # Validation scores every trial at its verifier verdict, submitted or not,
        # as Harbor / TB-2.x do (their trial verifies after an agent timeout too).
        # SWE_EVAL_GRADE_UNSUBMITTED=0 restores submit-only validation, which
        # validation/strict_reward_mean reports either way.
        # Training counterpart, off unless TMAX_GRADE_UNSUBMITTED_TRAIN=1: a
        # training rollout that ends without submitting scores its verifier
        # verdict instead of 0; a context-wall-truncated last turn is not trained.
        grade_unsubmitted=(
            os.environ.get("TMAX_GRADE_UNSUBMITTED_TRAIN", "0") == "1"
        ),
        # Validation shows no terminus context warning or status line: it grades
        # unsubmitted trials, so the wall no longer costs a 0, and the notice makes
        # many trials wrap up early with much of the context left. Training keeps
        # the notice. SWE_EVAL_CONTEXT_NOTICE=1 shows it in validation as well.
        eval_context_notice=os.environ.get("SWE_EVAL_CONTEXT_NOTICE", "0") == "1",
        eval_grade_unsubmitted=(
            os.environ.get("SWE_EVAL_GRADE_UNSUBMITTED", "1") == "1"
        ),
        # MiMo-style in-group length penalty on solves (TMaxRollouter.Config.
        # length_penalty*), off unless SWE_LENGTH_PENALTY=1. Defaults are MiMo's
        # general recipe. Nothing in the binary reward prefers a short solve, so
        # without it solving trajectories keep growing toward the context wall.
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


def _tmax_9b_validation() -> ValidationConfig:
    """Periodic held-out eval for the 9B recipe.

    Two modes, selected by ``SWE_TB2_VAL_DATA``:

    - unset: greedy pass@1 over 32 held-out tmax prompts (the historical behavior).
      The trained-batch reward is pinned near ~0.5 by drop_zero_std and is NOT a
      learning signal, so this is the real solve-rate curve.
    - set: the full Terminal-Bench 2.1 task set, k=5 samples per task at
      temperature 1.0 / top_p 1.0 (``SWE_TB2_VAL_K`` / ``_TEMPERATURE`` /
      ``_TOP_P``), so the inline ``validation/reward/mean`` reads as avg@5 and
      ``validation/pass_at_k`` as pass@5.

    With ``SWE_NUM_EVAL_GENERATORS`` the pass runs on its own generator hosts and
    ``run_async`` lets training continue through it. The eval generators pull only
    on the steps they score, so a background pass measures a frozen policy version.
    """
    if _TB2_VAL_DATA:
        num_samples = int(os.environ.get("SWE_VAL_SAMPLES", _TB2_NUM_TASKS))
        group_size, temperature, top_p = (
            _TB2_VAL_K,
            _TB2_VAL_TEMPERATURE,
            _TB2_VAL_TOP_P,
        )
    else:
        # SWE_VAL_SAMPLES=0 skips the pre/periodic held-out validation entirely
        # (e.g. a pure step-time / speedup run); defaults to the paper's 32.
        num_samples = int(os.environ.get("SWE_VAL_SAMPLES", _TMAX_9B_VAL_SAMPLES))
        group_size, temperature, top_p = 1, 0.0, 1.0
    return ValidationConfig(
        num_samples=num_samples,
        interval=int(os.environ.get("SWE_VAL_INTERVAL", "20")),
        group_size=group_size,
        temperature=temperature,
        top_p=top_p,
        max_tokens=_TB2_VAL_MAX_TOKENS if _TB2_VAL_DATA else None,
        # Async needs somewhere else to run; without eval generators it would just
        # contend with rollout collection for the training ones. SWE_VAL_ASYNC=1
        # overrides that coupling deliberately: on a restart-heavy tuning cycle the
        # blocking pre-training pass costs a serial ~1h per boot, while sharing the
        # training generators turns that into max(assembly, validation) at the price
        # of some contention. Default (unset) keeps the historical behavior.
        run_async=(
            int(os.environ.get("SWE_NUM_EVAL_GENERATORS", "0")) > 0
            or os.environ.get("SWE_VAL_ASYNC", "0") == "1"
        ),
        # SWE_VAL_SKIP_UNCHANGED=1: no periodic pass until a step has had a nonzero
        # gradient (a run of zero-advantage batches leaves the weights unchanged).
        skip_until_weights_change=os.environ.get("SWE_VAL_SKIP_UNCHANGED", "0") == "1",
        # The trace report is written outside the pass so the pass ends when its
        # rollouts are in. SWE_VAL_DEFER=1 also defers a pass that comes due
        # under a running one instead of skipping it (off by default).
        defer_busy_passes=os.environ.get("SWE_VAL_DEFER", "0") == "1",
        trace_report_in_background=(
            os.environ.get("SWE_VAL_TRACE_BACKGROUND", "1") == "1"
        ),
        trace=ValidationTraceRecorder.Config(
            enable=os.environ.get("SWE_VAL_TRACES", "1") == "1"
        ),
        # SWE_VAL_STREAM_QUEUE=<dir> turns a 0-step run's pass into streaming
        # validation over that queue (validation_stream.py). Unset: the batch pass.
        stream=ValidationStreamConfig(
            queue_dir=os.environ.get("SWE_VAL_STREAM_QUEUE", ""),
            idle_exit_sec=float(os.environ.get("SWE_VAL_STREAM_IDLE_EXIT_SEC", "3600")),
        ),
    )


def _tmax_recipe_loss(loss):
    """Apply the tmax recipe's DEFAULT loss to a base loss config.

    The recipe (open-instruct qwen35_9b.sh loss_fn dppo) is DPPO: UNCLIPPED -A*ratio
    + a TV divergence trust-region mask (delta=0.1) that drops the loss on tokens
    pushed further off-policy past the divergence ball (the mask replaces the PPO
    clip -- faithful to open-instruct, no ratio clip). SWE_LOSS=dapo reverts to the
    swe base's DAPO clip-higher for a clean A/B. Only loss_fn is swapped; other loss
    fields (e.g. num_chunks) are preserved.
    """
    _which = os.environ.get("SWE_LOSS", "dppo").lower()
    if _which == "dapo":
        return loss
    if _which == "sc":
        # Score centering (arXiv 2609.20807); _tmax_score_centering_sampling turns
        # on the sampler top-k it needs.
        return dataclasses.replace(
            loss,
            loss_fn=ScoreCenteringLoss.Config(
                weight=os.environ.get("SWE_SC_WEIGHT", "tis"),
                tis_cap=float(os.environ.get("SWE_SC_TIS_CAP", "2.0")),
            ),
        )
    if _which == "grpo":
        # Standard GRPO clipped surrogate (swaps the DPPO trust-region for the PPO
        # clip). Only loss_fn swapped; num_chunks etc. preserved.
        return dataclasses.replace(loss, loss_fn=GRPOLoss.Config())
    return dataclasses.replace(
        loss,
        loss_fn=DPPOLoss.Config(
            divergence_threshold=float(
                os.environ.get("SWE_DPPO_DIVERGENCE_THRESHOLD", "0.1")
            ),
            divergence_type="tv",
            # Truncated-IS ratio cap (0 = disabled/recipe-faithful). SWE_DPPO_RATIO_CAP=2
            # clamps the surrogate ratio so a residual GDN gen/train logprob-mismatch
            # tail cannot spike the gradient.
            ratio_cap=float(os.environ.get("SWE_DPPO_RATIO_CAP", "0")),
        ),
    )


def _tmax_score_centering_sampling(generator):
    """Under SWE_LOSS=sc, have the generator return the sampler's top-k logprobs
    (SWE_SC_TOPK, default 32; the paper finds k=32 matches the full vocabulary)."""
    if os.environ.get("SWE_LOSS", "dppo").lower() != "sc":
        return generator
    return dataclasses.replace(
        generator,
        sampling=dataclasses.replace(
            generator.sampling,
            num_topk_logprobs=int(os.environ.get("SWE_SC_TOPK", "32")),
        ),
    )


def _tmax_9b_adamw(lr: float = 1e-6) -> OptimizersContainer.Config:
    """Build the AdamW config used by open-instruct's TMax-9B recipe.

    With the 9B trainer's fp32 master parameters, ordinary fused AdamW keeps its
    optimizer states in fp32. ``fused_opt_states_bf16`` must not be used here:
    it would intentionally quantize the moment states and break recipe parity.
    Full checkpoints from the former bf16-state recipe are not compatible; start
    this recipe from a fresh dump folder or a model-only checkpoint.
    """
    optimizer = default_adamw(
        lr=lr,
        betas=(0.9, 0.999),
        eps=1e-8,
        weight_decay=0.0,
    )
    optimizer.implementation = "fused"
    return optimizer


def rl_grpo_qwen3_5_9b_tmax(
    *, validation_from_caller: bool = False
) -> Controller.Config:
    """Qwen3.5-9B (Gated DeltaNet hybrid, text-only) AI2 tmax terminal-agent recipe.

    Base = ``rl_grpo_qwen3_5_9b_swe_r2e`` (9B GDN, generator DP-8 x TP-1),
    rollouter swapped to ``TMaxRollouter``. Matches the paper's open-instruct run
    (``scripts/tmax/RL/qwen35_9b.sh``): ``group_size=32``
    (num_samples_per_prompt_rollout), off-policy 4 (async_steps), per-turn 16384,
    full 65536 context (response_length), and ``drop_zero_std_reward_groups=True``
    (``filter_zero_std_samples``) -- terminal tasks are sparse binary, so keeping
    all-fail groups would zero out the gradient. Temperature 1.0, constant LR,
    and beta 0 are inherited from the swe base. When 32 groups leave queued
    siblings behind every worker gate (including concurrency 512 and 1000), it
    uses the paper implementation's ``async_steps * num_groups = 32`` prompt-group
    start. At concurrency 1024 it starts all 40 groups so every worker has queued
    siblings behind its 128 active slots instead of draining on slow tails.
    The trainer restores standard
    mixed precision (fp32 master parameters, bf16 FSDP compute/reduce in fp32)
    and open-instruct's fused AdamW settings: lr 1e-6, betas (0.9, 0.999),
    eps 1e-8, and no weight decay.
    ``num_groups_per_train_step=8`` matches the target run's
    ``num_unique_prompts_rollout``.

    Two knobs must move together with the context: the batcher packing width
    (``seq_len``) and the model RoPE / vLLM max_model_len, both to 65536. The loss
    is re-chunked to 32 chunks (from 16) so the per-chunk fp32 logits stay in the
    validated ~1 GiB envelope at the 4x longer sequence. The full end-to-end active
    ceiling is (off+1) x num_groups x group_size = 5 x 8 x 32 = 1280 sibling slots,
    while the OI-aligned cold-start admission is 4 x 8 x 32 = 1024 logical
    siblings. ``SWE_ROLLOUT_CONCURRENCY`` throttles the sandbox count and may raise
    startup admission to preserve queued work at higher concurrency.
    """
    config = _swe_9b()
    config.rollouter = _tmax_rollouter(validation_from_caller=validation_from_caller)
    from tmax.policy_canary import PolicyCanaryConfig

    canary = PolicyCanaryConfig.from_env()
    if canary.group_size:
        from backbone.torchtitan.tmax.policy_canary_controller import (
            PolicyCanaryController,
        )

        # Wrap before the recipe overrides: Controller.Config.__post_init__ mutates
        # nested trainer settings and would otherwise change a completed recipe.
        config = PolicyCanaryController.Config(
            **{
                field.name: getattr(config, field.name)
                for field in dataclasses.fields(config)
            },
            policy_canary=canary,
            policy_canary_root=os.environ.get("TRL_BASE", ""),
        )
    from backbone.torchtitan.tmax.student_try import StudentTryConfig

    student_try = StudentTryConfig.from_env()
    if student_try.enabled:
        if canary.group_size:
            raise ValueError(
                "SWE_STUDENT_TRY=1 runs alone: not with SWE_POLICY_CANARY_K"
            )
        from backbone.torchtitan.tmax.student_try_controller import (
            StudentTryController,
        )

        # Wrapped before the recipe overrides, as the canary is.
        config = StudentTryController.Config(
            **{
                field.name: getattr(config, field.name)
                for field in dataclasses.fields(config)
            },
            student_try=student_try,
            # R in the interface: the run's evolution root. A stream job has no
            # TRL_BASE and names it with SWE_STUDENT_TRY_ROOT.
            student_try_root=os.environ.get("SWE_STUDENT_TRY_ROOT")
            or os.environ.get("TRL_BASE", ""),
        )
    assert config.model_spec is not None
    _set_max_seq_len(config.model_spec, _tmax_context())
    # Interleaved thinking: keep each turn's <think> in later prompts (the tmax
    # recipe's preserve_thinking). The qwen3.5 renderer strips prior-turn reasoning
    # by default; tmax's single-user tool loop keeps every past turn in the current
    # cycle. Trade-off: prompts grow, so the 65536 context fills sooner.
    config.renderer = dataclasses.replace(config.renderer, thinking_retention="all")
    num_groups_per_train_step = _num_groups_per_train_step()
    group_size = int(os.environ.get("SWE_GROUP_SIZE", "32"))
    max_offpolicy_steps = int(os.environ.get("SWE_OFFPOLICY_STEPS", "4"))
    max_active_rollout_groups = int(os.environ.get("SWE_MAX_ACTIVE_GROUPS", "40"))
    drop_zero_std_reward_groups = os.environ.get("SWE_DROP_ZERO_STD", "1") == "1"
    num_groups_in_selection_window_env = os.environ.get("SWE_SELECTION_WINDOW_GROUPS")
    num_groups_in_selection_window = (
        int(num_groups_in_selection_window_env)
        if num_groups_in_selection_window_env
        else None
    )
    max_bypass_groups_env = os.environ.get("SWE_MAX_BYPASS_GROUPS")
    if not max_bypass_groups_env or max_bypass_groups_env.lower() == "off":
        max_bypass_groups = None
    else:
        max_bypass_groups = int(max_bypass_groups_env)
    num_rollout_workers = int(os.environ.get("SWE_NUM_ROLLOUT_WORKERS", "8"))
    rollout_concurrency = config.rollouter.rollout_concurrency
    # Open-Instruct cold-starts with async_steps * num_groups prompt groups. Also
    # keep at least one queued group per worker gate, or an early completion leaves
    # its slot idle until the whole group's tail finishes.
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
        # SWE_ALLOW_IDLE_ROLLOUT_SLOTS=1: a deliberately synchronous run (one
        # active group) accepts slots idling through each group's tail.
        if os.environ.get("SWE_ALLOW_IDLE_ROLLOUT_SLOTS", "0") != "1":
            raise ValueError(msg)
        logger.warning(f"{msg} Continuing: SWE_ALLOW_IDLE_ROLLOUT_SLOTS=1.")
    default_initial_active_groups = min(
        max_active_rollout_groups,
        max(oi_initial_active_groups, min_work_conserving_groups),
    )
    initial_active_rollout_groups = int(
        os.environ.get("SWE_INITIAL_ACTIVE_GROUPS", str(default_initial_active_groups))
    )
    config.async_loop = dataclasses.replace(
        config.async_loop,
        # Total optimizer steps (swe base = 100).
        num_training_steps=int(os.environ.get("SWE_TRAIN_STEPS", "100")),
        num_groups_per_train_step=num_groups_per_train_step,
        group_size=group_size,
        # Policy-age cap (Open-Instruct async_steps=4).
        max_offpolicy_steps=max_offpolicy_steps,
        # Run-ahead buffer, decoupled from the staleness cap: (off+1)*num_groups,
        # since trainable groups stay charged through the weight pull. The initial
        # limit keeps that headroom from filling with policy-version-0 groups.
        max_active_rollout_groups=max_active_rollout_groups,
        initial_active_rollout_groups=initial_active_rollout_groups,
        # vLLM max_num_seqs per engine; unset = derived from the rollout pool
        # (capped 512).
        generator_max_num_seqs=(
            int(os.environ["SWE_MAX_NUM_SEQS"])
            if os.environ.get("SWE_MAX_NUM_SEQS")
            else None
        ),
        # Batcher take order (default take-any). SWE_SELECTION_WINDOW_GROUPS=W:
        # sliding-prefix selection; SWE_MAX_BYPASS_GROUPS: direct-bypass stall
        # protection; SWE_STRICT_FIFO=1 is an alias for W=1.
        group_buffer=dataclasses.replace(
            config.async_loop.group_buffer,
            num_groups_in_selection_window=num_groups_in_selection_window,
            max_bypass_groups=max_bypass_groups,
            strict_fifo=os.environ.get("SWE_STRICT_FIFO", "0") == "1",
        ),
        training_sample_builder=TrainingSampleBuilder.Config(
            drop_zero_std_reward_groups=drop_zero_std_reward_groups,
            # Open-Instruct keeps an exhausted sandbox/reset failure as a
            # zero-reward sibling. It participates in centered advantage while
            # its empty completion contributes no training tokens.
            drop_groups_with_untrainable_rollouts=False,
        ),
        batcher=dataclasses.replace(
            config.async_loop.batcher,
            batch=dataclasses.replace(
                config.async_loop.batcher.batch, seq_len=_tmax_context()
            ),
            # A zero-advantage sample contributes nothing to `-advantage * ratio`, so
            # with the zero-std drop off (most groups all-solved or all-failed) it is
            # kept out of the forward pass; gradient and loss denominator unchanged.
            skip_zero_advantage_samples=not drop_zero_std_reward_groups,
            # SWE_LOSS_EXCLUDE_ZERO_ADV=1 divides the loss by the nonzero-advantage
            # tokens only. With the drop off, zero-advantage samples can be half the
            # batch, so the default denominator shrinks the effective step by that
            # moving share. Expect a larger effective step at the same SWE_LR.
            zero_advantage_tokens_in_loss_denominator=(
                os.environ.get("SWE_LOSS_EXCLUDE_ZERO_ADV", "0") != "1"
            ),
            # prompt_mean (default) weighs rollout groups equally: under token_mean
            # a long (mostly failed, context-limited) group carries several times
            # the gradient of a short one. SWE_LOSS_AGG=token_mean is per-token.
            loss_aggregation=os.environ.get("SWE_LOSS_AGG", "prompt_mean"),
            # First-fit-decreasing packs rows tighter (fewer microbatches); only the
            # sample-to-row assignment changes, loss and gradients do not.
            # SWE_PACKING=next_fit restores arrival-order packing.
            packing=os.environ.get("SWE_PACKING", "first_fit_decreasing"),
        ),
        # Periodic validation (off in the swe_r2e base); see _tmax_9b_validation.
        validation=_tmax_9b_validation(),
    )
    # RolloutWorker pool: group rollouts run in N CPU processes, since per-turn
    # agent orchestration otherwise serializes on the controller GIL.
    # SWE_NUM_ROLLOUT_WORKERS=0 keeps the in-process path.
    config.num_rollout_workers = num_rollout_workers
    # SWE_ROLLOUT_WORKER_RESPAWN=1 replaces a rollout worker (training or eval)
    # whose process dies or wedges instead of letting it end the run.
    config.rollout_worker_respawn = (
        os.environ.get("SWE_ROLLOUT_WORKER_RESPAWN", "0") == "1"
    )
    # SWE_NUM_EVAL_GENERATORS=1 adds a generator host that only serves validation,
    # so a full TB2.1 sweep runs alongside training instead of stalling the step.
    config.num_eval_generators = int(os.environ.get("SWE_NUM_EVAL_GENERATORS", "0"))
    # SWE_EVAL_GEN_DP sizes that host independently of SWE_GEN_DP (0 = the width of
    # a training generator). A pass that outlasts the interval is skipped, not
    # queued (_start_async_validation), so undersizing costs a thinner eval curve.
    config.eval_generator_data_parallel_degree = int(
        os.environ.get("SWE_EVAL_GEN_DP", "0")
    )
    # SWE_EVAL_GEN_TP / SWE_EVAL_GEN_EP: eval-only TP / EP (0 = the training
    # generator's); with SWE_PACK_GENERATORS=1 an MoE eval host runs small engines.
    config.eval_generator_tensor_parallel_degree = int(
        os.environ.get("SWE_EVAL_GEN_TP", "0")
    )
    config.eval_generator_expert_parallel_degree = int(
        os.environ.get("SWE_EVAL_GEN_EP", "0")
    )
    config.num_eval_rollout_workers = (
        int(os.environ.get("SWE_NUM_EVAL_ROLLOUT_WORKERS", "4"))
        if config.num_eval_generators
        else 0
    )
    # Cap the eval sandbox burst: a k=5 TB2.1 sweep is 445 rollouts, far past
    # Daytona's sandbox creation rate on top of the training pool. Rollouts spend
    # most of their life in the sandbox, so more seats mostly widen the burst; a
    # pass in waves costs wall clock, not accuracy. validation/skipped staying 0
    # checks that the interval and this concurrency fit the benchmark.
    config.eval_rollout_concurrency = int(
        os.environ.get("SWE_EVAL_ROLLOUT_CONCURRENCY", "64")
    )
    # Eval-only context: SWE_EVAL_MAX_MODEL_LEN is the eval generators' vLLM
    # max_model_len (unset = training context), SWE_EVAL_MAX_CONTEXT_LEN the
    # matching agent cap. Size SWE_MAX_NUM_SEQS against the extra KV.
    config.eval_generator_max_model_len = int(
        os.environ.get("SWE_EVAL_MAX_MODEL_LEN", "0")
    )
    _eval_cap = config.rollouter.eval_max_context_tokens
    if _eval_cap:
        _eval_model_len = (
            config.eval_generator_max_model_len
            if config.num_eval_generators and config.eval_generator_max_model_len
            else config.model_spec.model.max_seq_len
        )
        if _eval_cap > _eval_model_len:
            raise ValueError(
                f"SWE_EVAL_MAX_CONTEXT_LEN={_eval_cap} exceeds the max_model_len "
                f"{_eval_model_len} validation runs at; set SWE_EVAL_MAX_MODEL_LEN "
                "(with SWE_NUM_EVAL_GENERATORS>0) or lower the cap."
            )
    # Weight-sync KV policy. SWE_SALT_KV=1 (default) keeps in-flight KV and salts the
    # prefix cache per group (as open-instruct's inflight update): new groups
    # recompute under new weights, no re-prefill storm. 0 = reset and re-prefill.
    _salt_kv = os.environ.get("SWE_SALT_KV", "1") == "1"
    # cudagraph FULL_DECODE_ONLY: about 3x GDN decode throughput (fewer time-budget
    # cutoffs). A mixed prefill-decode FULL graph corrupts, so it stays decode-only.
    # SWE_GEN_CUDAGRAPH=0 is eager decode; SWE_GDN_BI below forces it on.
    _cudagraph_on = os.environ.get("SWE_GEN_CUDAGRAPH", "1") == "1"
    # Prefix caching targets prefill (a long episode re-prefills a growing
    # context). vLLM leaves it off for hybrid GDN and runs experimental `align`
    # mode when forced. Unset keeps vLLM's choice; SWE_GDN_BI below wins.
    _prefix_cache_env = os.environ.get("SWE_GEN_PREFIX_CACHE", "")
    _prefix_cache = None if _prefix_cache_env == "" else _prefix_cache_env == "1"
    # LeastLoaded rotates ties; request count is not KV occupancy.
    from backbone.torchtitan.rl.routing.strategies import (
        LeastLoadedRoutingStrategy,
        RoundRobinRoutingStrategy,
        StickySessionRoutingStrategy,
    )

    # Sticky routing is always the outer strategy here; this knob selects only
    # where a new/unpinned session goes (and where a broken pin is reattached).
    # SWE_DP_ROUTER is a compatibility alias.
    _routing_name = os.environ.get(
        "SWE_DP_FALLBACK_ROUTER",
        os.environ.get("SWE_DP_ROUTER", "roundrobin"),
    ).lower()
    _fallback = (
        LeastLoadedRoutingStrategy.Config()
        if _routing_name in ("leastloaded", "least", "ll")
        else RoundRobinRoutingStrategy.Config()
    )
    _dp_router = dataclasses.replace(
        config.generator.intra_generator_router,
        strategy=StickySessionRoutingStrategy.Config(
            fallback_strategy=_fallback,
            # Rebalancing is opt-in: reserved request count is not KV usage.
            rebalance_load_ratio=float(
                os.environ.get("SWE_DP_STICKY_REBALANCE", "0.0")
            ),
            rebalance_min_gap=8,
            max_sessions=int(os.environ.get("SWE_DP_STICKY_MAX_SESSIONS", "16384")),
        ),
    )
    # Use the same session affinity at the controller boundary. With DP=1
    # replicas this is the only routing decision; no GPU owns peer results.
    config.generator_router = dataclasses.replace(
        config.generator_router,
        strategy=_dp_router.strategy,
        # SWE_GEN_ROUTE_RANK0_ONLY=1: stop sending every prompt to all ranks.
        generate_rank0_only=os.environ.get("SWE_GEN_ROUTE_RANK0_ONLY", "0") == "1",
    )

    config.generator = dataclasses.replace(
        config.generator,
        intra_generator_router=_dp_router,
        sampling=dataclasses.replace(
            config.generator.sampling,
            max_tokens=int(
                os.environ.get("TMAX_TURN_MAX_TOKENS", _TMAX_9B_PER_TURN_TOKENS)
            ),
        ),
        cudagraph=VLLMCudagraphConfig(enable=_cudagraph_on, mode="FULL_DECODE_ONLY"),
        enable_prefix_caching=_prefix_cache,
        # Engine steps between admission decisions: larger values let DP ranks
        # prefill in the same step instead of stalling each other's decode (MoE EP
        # steps are lockstep). Scheduling only; sampling is unchanged.
        max_engine_steps_between_decisions=int(
            os.environ.get("SWE_GEN_STEPS_PER_DECISION", "16")
        ),
        salt_prefix_cache_on_weight_sync=_salt_kv,
        reset_prefix_cache_on_weight_sync=not _salt_kv,
        reset_running_requests_on_weight_sync=not _salt_kv,
        # Overlap the weight-pull FETCH with generation (only the APPLY pauses the
        # engine). Default off; for a larger model where the pull is a large
        # fraction of the step. Pairs with salt-KV (in-flight KV survives the sync).
        overlap_weight_fetch=os.environ.get("SWE_OVERLAP_WEIGHT_FETCH", "0") == "1",
        # DP weight broadcast: one rank per vLLM DP group pulls from TorchStore and
        # broadcasts (torchtitan_wrapper fill-in-place path only). Default off:
        # validate the fused-qkv merge under broadcast before relying on it.
        enable_dp_weight_broadcast=os.environ.get("SWE_DP_WEIGHT_BROADCAST", "0")
        == "1",
        # SWE_CPU_STAGED_WEIGHT_PULL=1: pull into CPU, then copy to GPU. Needed when
        # several single-GPU generators share a host (SWE_PACK_GENERATORS): the
        # installed monarch picks the wrong NIC for their GPU memory.
        cpu_staged_weight_pull=os.environ.get("SWE_CPU_STAGED_WEIGHT_PULL", "0")
        == "1",
    )
    # 32 chunks keeps per-chunk fp32 lm_head logits ~1.2 GiB at seq_len 65536
    # (16 chunks -> ~2.3 GiB, an OOM risk); 65536 % 32 == 0 for the chunk split.
    # Loss: the tmax recipe's DPPO by default (see _tmax_recipe_loss).
    # Checkpoint: a full save every 20 steps (the paper's save_freq), so a crash is
    # resumable. The final save is full too: continuing from a model-only step
    # needs a fresh AdamW, which spikes grad_norm and logprob_diff.
    _loss = _tmax_recipe_loss(dataclasses.replace(config.trainer.loss, num_chunks=32))
    config.generator = _tmax_score_centering_sampling(config.generator)
    config.trainer = dataclasses.replace(
        config.trainer,
        loss=_loss,
        optimizer=_tmax_9b_adamw(),
        training=dataclasses.replace(
            config.trainer.training,
            dtype="float32",
            mixed_precision_param="bfloat16",
            mixed_precision_reduce="float32",
        ),
        checkpoint=dataclasses.replace(
            config.trainer.checkpoint,
            interval=int(os.environ.get("SWE_CKPT_INTERVAL", "20")),
            enable_first_step_checkpoint=os.environ.get("SWE_CKPT_FIRST_STEP", "0") == "1",
            initial_load_path=os.environ.get("SWE_INITIAL_DCP_CHECKPOINT")
            or config.trainer.checkpoint.initial_load_path,
            initial_load_in_hf=False
            if os.environ.get("SWE_INITIAL_DCP_CHECKPOINT")
            else config.trainer.checkpoint.initial_load_in_hf,
            initial_load_model_only=True
            if os.environ.get("SWE_INITIAL_DCP_CHECKPOINT")
            else config.trainer.checkpoint.initial_load_model_only,
            last_save_model_only=os.environ.get("SWE_LAST_SAVE_MODEL_ONLY", "0") == "1",
            # Cap disk as the search_r1 recipe does: at the framework default of
            # 10, a 9B run parks ~1 TiB of checkpoints and can hit the disk quota
            # mid-save, leaving a truncated checkpoint behind.
            keep_latest_k=int(os.environ.get("SWE_CKPT_KEEP", "3")),
            # A synchronous save of the ~109 GB state blocks the loop for about a
            # minute; "async" blocks only for the GPU-to-CPU copy, and the next
            # save waits on the previous one. A kill mid-write leaves no .metadata,
            # which _find_load_step refuses. "async_with_pinned_mem" is NOT safe:
            # this trainer does not await its staging future before the optimizer
            # step (maybe_wait_for_staging).
            async_mode=os.environ.get("SWE_CKPT_ASYNC", "async"),
            # SWE_CKPT_FOLDER: an absolute path moves checkpoint I/O off the dump
            # filesystem (os.path.join drops the dump prefix), e.g. to a host-local
            # disk that a shared-quota fileset cannot fill mid-save.
            folder=os.environ.get("SWE_CKPT_FOLDER", config.trainer.checkpoint.folder),
        ),
        initial_policy_version=int(os.environ.get("SWE_INITIAL_POLICY_VERSION", "0")),
    )
    config.training_heartbeat_interval_sec = 30
    # SWE_EVAL_PULL_ONLY_BEFORE_VALIDATION=1: eval generators pull weights only on
    # steps followed by a validation pass.
    config.eval_pull_only_before_validation = (
        os.environ.get("SWE_EVAL_PULL_ONLY_BEFORE_VALIDATION", "0") == "1"
    )
    # SWE_TRAINER_COLUMN_SEND=1: send each trainer DP rank only its own microbatch
    # (Controller.send_trainer_microbatch_columns) instead of the whole row.
    config.send_trainer_microbatch_columns = (
        os.environ.get("SWE_TRAINER_COLUMN_SEND", "0") == "1"
    )
    # SWE_CONTROLLER_ASYNC_BOOKKEEPING=1: see Controller.async_bookkeeping.
    config.async_bookkeeping = (
        os.environ.get("SWE_CONTROLLER_ASYNC_BOOKKEEPING", "0") == "1"
    )
    config.isolate_rollout_artifacts = True
    # On by default so a restart loses no work: the checkpoint carries the data
    # cursor and pending prompts, the resume journal everything since.
    config.trainer.checkpoint_training_data = (
        os.environ.get("SWE_CKPT_CONTROLLER_DATA", "1") == "1"
    )
    config.resume_journal = config.trainer.checkpoint_training_data and (
        os.environ.get("SWE_RESUME_JOURNAL", "1") == "1"
    )
    # SWE_CKPT_KEEP_EVERY=N keeps every N-th step's checkpoint for good, on top of
    # the SWE_CKPT_KEEP rolling resume copies (0 = off).
    config.trainer.checkpoint_keep_every = int(os.environ.get("SWE_CKPT_KEEP_EVERY", "0"))
    # SWE_SKIP_ZERO_GRAD_STEP=1: no optimizer step at grad norm exactly 0.0 (AdamW
    # otherwise keeps moving the weights on zero-advantage steps).
    config.trainer.skip_zero_grad_step = (
        os.environ.get("SWE_SKIP_ZERO_GRAD_STEP", "0") == "1"
    )
    # Optional trainer FSDP / HSDP override (0 = the base FSDP-8). For 16 ranks on
    # 2 hosts use SWE_DP_REPLICATE=2 with shard 8, not dp_shard=16: a cross-host
    # FSDP all-gather hung at the first fwd/bwd; HSDP keeps it within a host.
    _dp_shard = int(os.environ.get("SWE_DP_SHARD", "0"))
    _dp_replicate = int(os.environ.get("SWE_DP_REPLICATE", "0"))
    if _dp_shard or _dp_replicate:
        _dp_overrides = {}
        if _dp_shard:
            _dp_overrides["data_parallel_shard_degree"] = _dp_shard
        if _dp_replicate:
            _dp_overrides["data_parallel_replicate_degree"] = _dp_replicate
        config.trainer = dataclasses.replace(
            config.trainer,
            parallelism=dataclasses.replace(
                config.trainer.parallelism, **_dp_overrides
            ),
        )
    # Generator VRAM fraction override for a shared box where other users hold GPU
    # memory. Default (0) keeps the base fraction.
    _gml = float(os.environ.get("SWE_GPU_MEM_LIMIT", "0"))
    if _gml:
        config.generator = dataclasses.replace(config.generator, gpu_memory_limit=_gml)
    # Fixed generator KV cache (GiB) for a shared box, see VLLMGenerator.Config.kv_cache_gb.
    _kvgb = float(os.environ.get("SWE_KV_CACHE_GB", "0"))
    if _kvgb:
        config.generator = dataclasses.replace(config.generator, kv_cache_gb=_kvgb)
    # CPU KV offload per engine (GiB over its TP ranks), see VLLMGenerator.Config.kv_offload_gb.
    _kvoff = float(os.environ.get("SWE_GEN_KV_OFFLOAD_GB", "0"))
    if _kvoff:
        config.generator = dataclasses.replace(config.generator, kv_offload_gb=_kvoff)
    # Generator DP override (base DP-8 fills an 8-GPU host); pair with SWE_DP_SHARD
    # so the two sum to the GPUs available.
    _gdp = int(os.environ.get("SWE_GEN_DP", "0"))
    if _gdp:
        config.generator = dataclasses.replace(
            config.generator,
            parallelism=dataclasses.replace(
                config.generator.parallelism, data_parallel_degree=_gdp
            ),
        )
    # Separate proc meshes have independent engine loops and process groups.
    # Five single-GPU engines: SWE_NUM_GENERATORS=5 SWE_GEN_DP=1.
    _num_generators = int(os.environ.get("SWE_NUM_GENERATORS", "1"))
    if _num_generators < 1:
        raise ValueError("SWE_NUM_GENERATORS must be at least 1")
    config.num_generators = _num_generators
    # SWE_NUM_GENERATORS_ON_TRAINER_HOST=N: N of them on the trainer's GPUs (0-step
    # eval jobs only; Controller.Config.num_generators_on_trainer_host). Default 0.
    config.num_generators_on_trainer_host = int(
        os.environ.get("SWE_NUM_GENERATORS_ON_TRAINER_HOST", "0")
    )
    # SWE_TRAINER_HOST_GENERATORS_SHARE_GPUS=0: those generators take the trainer
    # host's free GPUs instead of the trainer's (e.g. a 1-GPU trainer + 7 DP-1).
    config.trainer_host_generators_share_gpus = (
        os.environ.get("SWE_TRAINER_HOST_GENERATORS_SHARE_GPUS", "1") != "0"
    )
    # AC override (base FullAC, needed at seq 65536). SWE_AC=selective: per-op SAC;
    # the fla GDN kernel is invisible to the SAC aten policy and still recomputes.
    # SWE_LEAN_NORMS=1 / SWE_MOE_EXPERT_RECOMPUTE=1: trainer-only memory overrides
    # with unchanged math (nested checkpoints; see the modules).
    for _flag, _mod in (
        ("SWE_LEAN_NORMS", "backbone.torchtitan.rl.models.lean_norms"),
        (
            "SWE_MOE_EXPERT_RECOMPUTE",
            "backbone.torchtitan.rl.models.moe_expert_recompute",
        ),
    ):
        if os.environ.get(_flag, "0") == "1":
            config.trainer = dataclasses.replace(
                config.trainer,
                override=dataclasses.replace(
                    config.trainer.override,
                    imports=[*config.trainer.override.imports, _mod],
                ),
            )
    _ac = os.environ.get("SWE_AC", "").lower()
    if _ac == "selective":
        config.trainer = dataclasses.replace(
            config.trainer, ac_config=SelectiveAC.Config()
        )
    elif _ac in ("none", "off"):
        # No activation checkpointing: less compute, much more memory (a memory
        # probe; likely OOMs at seq 65536).
        config.trainer = dataclasses.replace(config.trainer, ac_config=None)
    # Rows per forward pass (default 1): more rows = fewer microbatches, but that
    # many times the activation memory.
    _lbsz = int(os.environ.get("SWE_LOCAL_BSZ", "0"))
    if _lbsz:
        config.async_loop = dataclasses.replace(
            config.async_loop,
            batcher=dataclasses.replace(
                config.async_loop.batcher,
                batch=dataclasses.replace(
                    config.async_loop.batcher.batch, local_batch_size=_lbsz
                ),
            ),
        )
    # Optional chunked-loss width override (base 32). Fewer chunks = larger lm_head
    # GEMMs at ~32/N GiB of per-chunk logits. Loss math is unchanged: chunking is
    # along the sequence and CE has no cross-token reduction.
    _lchunks = int(os.environ.get("SWE_LOSS_CHUNKS", "0"))
    if _lchunks:
        config.trainer = dataclasses.replace(
            config.trainer,
            loss=dataclasses.replace(config.trainer.loss, num_chunks=_lchunks),
        )
    # SWE_LR: rebuilt through _tmax_9b_adamw so the other open-instruct optimizer
    # settings are kept.
    _lr = float(os.environ.get("SWE_LR", "0") or "0")
    if _lr > 0:
        config.trainer = dataclasses.replace(
            config.trainer, optimizer=_tmax_9b_adamw(lr=_lr)
        )
    # Batch-invariant GDN mode (SWE_GDN_BI=1): generator decode == prefill ==
    # trainer logprobs BITWISE, by routing the trainer and the unified vLLM wrapper
    # GDN core through the same fla recurrent kernel. One switch flips the four
    # coupled settings the path requires:
    #   - trainer.debug batch_invariant  -> _RecurrentFwdChunkBwd (recurrent fwd, chunk bwd)
    #   - generator.debug batch_invariant -> the _forward_recurrent_bi decode path
    #   - generator.backend torchtitan_wrapper -> the unified GDN core that holds it
    #   - generator.gdn_trainer_parity   -> _TRAINER_PARITY_FLA (selects the fla recurrence)
    # Cudagraph and prefix caching stay on (both bitwise there). Salt-KV is kept:
    # only sync-straddling in-flight samples drift (generator warns). SP must be
    # off for BI (already is at trainer TP=1; set explicitly).
    if os.environ.get("SWE_GDN_BI", "0") == "1":
        _bi = DebugConfig(batch_invariant=True, deterministic=True)
        config.trainer = dataclasses.replace(
            config.trainer,
            debug=_bi,
            parallelism=dataclasses.replace(
                config.trainer.parallelism, enable_sequence_parallel=False
            ),
        )
        config.generator = dataclasses.replace(
            config.generator,
            backend="torchtitan_wrapper",
            gdn_trainer_parity=True,
            debug=_bi,
            enable_prefix_caching=True,
            cudagraph=VLLMCudagraphConfig(enable=True, mode="FULL_DECODE_ONLY"),
        )
    # SWE_GEN_COMPILE=1: torch.compile the generator's torchtitan model
    # (torchtitan_wrapper only). Sets ``generator_compile``, never
    # ``config.compile``: in the trainer, dynamo meets fla's compiler-disabled
    # causal_conv1d inside the activation-checkpoint HOP and every
    # forward_backward raises Unsupported. SWE_GEN_COMPILE_BACKEND: aot_eager
    # (default) or "inductor" (safe only at TP=1: allreduce fusion).
    if os.environ.get("SWE_GEN_COMPILE", "0") == "1":
        config.generator_compile = dataclasses.replace(
            config.compile,
            enable=True,
            components=["model"],
            backend=os.environ.get("SWE_GEN_COMPILE_BACKEND", "aot_eager"),
        )
    return config


def rl_grpo_qwen3_4b_tmax() -> Controller.Config:
    """Qwen3-4B (DENSE softmax attention) tmax recipe in BATCH-INVARIANT mode.

    A numerics control for the Qwen3.5-9B GDN recipe. It reuses every tmax delta
    from ``rl_grpo_qwen3_5_9b_tmax`` (TMaxRollouter, group_size 32, off-policy,
    chunked DPPO loss, 65536 context, preserve_all_thinking) but swaps the model to
    the DENSE Qwen3-4B (no Gated DeltaNet) and turns on ``batch_invariant`` +
    ``deterministic`` on BOTH the trainer and the generator.

    The generator runs the SAME torchtitan model inside vLLM
    (``backend="torchtitan_wrapper"``, not the 9B base's ``vllm_native`` GDN) with
    matched varlen attention (``num_splits=1`` / FA3) and the fp32 lm_head, so batch
    invariance makes the trainer and generator per-token logprobs bitwise-identical
    (see ``tests/rl/test_bitwise_parity.py``). Expectation:
    ``bit_wise/logprob_diff/{mean,abs_mean,max}`` collapse to ~0 -- isolating how
    much of the 9B GDN logprob drift is GDN-specific (chunk-parallel train vs
    recurrent decode) rather than generic batch/kernel nondeterminism.

    The trainer keeps the 9B recipe's fp32 master parameters and uses bf16 forward
    parameters through FSDP mixed precision. It also requires no sequence parallel
    and the reset (not salt) prefix-cache policy; the 9B tmax base enables salt-KV,
    so it is turned off here.
    """
    _bi = DebugConfig(batch_invariant=True, deterministic=True)
    config = rl_grpo_qwen3_5_9b_tmax()
    # DENSE Qwen3-4B (softmax attention, varlen batch-invariant path); fp32 lm_head.
    config.model_spec = _qwen3_rl_model_registry("4B", attn_backend="varlen")
    _set_max_seq_len(config.model_spec, _tmax_context())
    config.hf_assets_path = f"{_CKPT_DIR}/Qwen3-4B"
    # Dense Qwen3 chat template (the 9B base uses the qwen3.5 renderer).
    config.renderer = dataclasses.replace(config.renderer, name="qwen3")
    # Trainer: batch-invariant + deterministic; SP must be off (already is at TP=1).
    config.trainer = dataclasses.replace(
        config.trainer,
        debug=_bi,
        parallelism=dataclasses.replace(
            config.trainer.parallelism, enable_sequence_parallel=False
        ),
    )
    # Generator: run the SAME torchtitan model in vLLM (not vllm_native GDN), drop the
    # GDN-only engine config + mamba cache dtype, and use the reset (not salt)
    # prefix-cache policy required under batch invariance.
    config.generator = dataclasses.replace(
        config.generator,
        backend="torchtitan_wrapper",
        vllm_additional_config={},
        mamba_ssm_cache_dtype="auto",
        debug=_bi,
        salt_prefix_cache_on_weight_sync=False,
        reset_prefix_cache_on_weight_sync=True,
        reset_running_requests_on_weight_sync=True,
    )
    return config


def rl_grpo_qwen3_5_9b_tmax_tb2_eval() -> Controller.Config:
    """Eval-only: score the Qwen3.5-9B tmax policy on the full Terminal-Bench 2.1
    benchmark (89 tasks, k samples each), via the same Daytona rollout + grade path.
    ``runbook/eval.sh`` is the launcher.

    Base = ``rl_grpo_qwen3_5_9b_tmax`` (same model / generator / renderer so the
    trainer->generator weight sync works unchanged). Three changes make it eval-only:

      1. Datasets point at the TB2.1 JSONL (``SWE_TB2_DATA``, prepare_tb2_1_data.py
         output; unset falls back to ``SWE_TB2_VAL_DATA``). ``holdout_n=0`` makes
         both splits read the WHOLE file, so a validation pass scores every task;
         the train stream only feeds the transient background collection that
         ``run()`` cancels once the 0-step trainer returns.
      2. ``num_training_steps=0`` -> ``run()`` does only the pre-training validation
         pass (= the TB2.1 solve-rate), no optimizer steps. ``interval=0`` disables
         mid-training validation.
      3. The trained DCP checkpoint (``SWE_TB2_CKPT``, e.g. the run's
         ``checkpoint/step-100``) loads as the INITIAL model weights (not a resume):
         a fresh dump dir has no ``checkpoint/`` to resume, so CheckpointManager
         falls to ``initial_load_path``. ``initial_load_in_hf=False`` -> native titan
         DCP (the run saved it that way); model-only -> just the policy weights.
         Unset, the weights load from ``hf_assets_path`` in HF format, so an HF
         checkpoint is scored by pointing ``--hf_assets_path`` at it.

    Sampling is ``SWE_TB2_VAL_K`` (5) samples per task at ``SWE_TB2_VAL_TEMPERATURE``
    (1.0) / ``SWE_TB2_VAL_TOP_P`` (1.0), the values the training recipe's inline
    validation uses. Set ``SWE_ROLLOUT_CONCURRENCY`` >= 89 x k so all rollouts run
    at once (validation shares the global rollout semaphore).
    """
    # This recipe supplies its own validation_dataset below (the whole TB file), so
    # the training recipe's holdout guard has nothing to check yet.
    config = rl_grpo_qwen3_5_9b_tmax(validation_from_caller=True)
    tb2_data = _TB2_DATA or _TB2_VAL_DATA
    config.rollouter = dataclasses.replace(
        config.rollouter,
        train_dataset=TMaxDataset.Config(
            data_path=tb2_data, seed=42, holdout_n=0, split="train", shuffle=False
        ),
        validation_dataset=TMaxDataset.Config(
            data_path=tb2_data,
            seed=99,
            holdout_n=0,
            split="validation",
            shuffle=False,
            bake_tmux=_TB2_BAKE_TMUX,
        ),
        # Pin the eval budget in code so a stray launcher env cannot cap it. TB2.1
        # rows declare 360-12000s; the floor raises anything below 5400 (a 120-turn
        # Terminus-2 episode at ~47s/turn needs it). time_budget_sec=3600 is for
        # the few rows that declare nothing. Hardwired, NOT read from
        # SWE_AGENT_TIMEOUT_FLOOR_SEC / SWE_TIME_BUDGET_SEC, so the training
        # launcher's values can never reach the eval. The eval-only overrides are
        # SWE_EVAL_BUDGET_FLOOR_SEC and SWE_EVAL_TIME_BUDGET_SEC; runbook/eval.sh
        # sets both to the training recipe's 7200 to match inline validation.
        agent_budget_floor_sec=int(os.environ.get("SWE_EVAL_BUDGET_FLOOR_SEC", "5400")),
        time_budget_sec=int(os.environ.get("SWE_EVAL_TIME_BUDGET_SEC", "3600")),
    )
    config.async_loop = dataclasses.replace(
        config.async_loop,
        num_training_steps=0,
        validation=dataclasses.replace(
            _tmax_9b_validation(),
            num_samples=int(os.environ.get("SWE_VAL_SAMPLES", _TB2_NUM_TASKS)),
            interval=0,
            # Nothing to overlap with at 0 training steps.
            run_async=False,
            group_size=_TB2_VAL_K,
            temperature=_TB2_VAL_TEMPERATURE,
            top_p=_TB2_VAL_TOP_P,
            max_tokens=_TB2_VAL_MAX_TOKENS,
        ),
    )
    if _TB2_CKPT:
        config.trainer = dataclasses.replace(
            config.trainer,
            checkpoint=dataclasses.replace(
                config.trainer.checkpoint,
                enable=True,
                initial_load_path=_TB2_CKPT,
                initial_load_in_hf=False,
                initial_load_model_only=True,
            ),
        )
    return config
