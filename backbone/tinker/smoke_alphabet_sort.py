# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Standalone Tinker cloud LoRA RL smoke test on ``alphabet_sort``.

    TINKER_API_KEY=... python -m backbone.tinker.smoke_alphabet_sort \\
        --steps 6 --budget-usd 5.0

    # Offline / zero-cost check (no Tinker API calls, $0 spent):
    python -m backbone.tinker.smoke_alphabet_sort --dry-run

Runs a real closed-loop RL job on Tinker cloud (``Qwen/Qwen3.5-9B`` LoRA) with
no local GPUs and no Daytona sandboxes, wiring together ``art-rl``'s real
``AlphabetSortRollouter``, ``RendererConfig(name="qwen3_5", enable_thinking=False)``,
``TrainingSampleBuilder``, ``TinkerGenerateFn``, ``SpendMeter``, and
``backbone.tinker.loss.dppo_tv`` + ``batch_to_data``.
"""

from __future__ import annotations

import argparse
import asyncio
import dataclasses
import json
import math
import os
import sys
import time
from pathlib import Path

from backbone.torchtitan.rl.components.training_sample_builder import (
    TrainingSampleBuilder,
)
from backbone.torchtitan.rl.examples.alphabet_sort import (
    AlphabetSortDataset,
    AlphabetSortRollouter,
)
from backbone.torchtitan.rl.renderer import RendererConfig
from backbone.torchtitan.rl.rollout.types import is_scored
from backbone.torchtitan.rl.types import RolloutTurnID, TrainingSample
from harness.generation import SamplingConfig

_PRICES = {"Qwen/Qwen3.5-9B": "QWEN35_9B"}


@dataclasses.dataclass(kw_only=True, slots=True)
class SmokeConfig:
    """Self-contained configuration for the AlphabetSort Tinker smoke loop."""

    base_model: str
    tokenizer_path: str
    rollouter: AlphabetSortRollouter.Config
    renderer: RendererConfig
    training_sample_builder: TrainingSampleBuilder.Config
    train_sampling: SamplingConfig
    val_sampling: SamplingConfig
    adam: dict[str, float]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="End-to-end Tinker cloud LoRA RL smoke test on alphabet_sort.",
    )
    ap.add_argument("--base-model", default="Qwen/Qwen3.5-9B")
    ap.add_argument(
        "--tokenizer-path",
        default=None,
        help="HF repo id or local tokenizer dir (defaults to TRL_MODEL or --base-model)",
    )
    ap.add_argument("--steps", type=int, default=6)
    ap.add_argument("--groups-per-step", type=int, default=8)
    ap.add_argument("--group-size", type=int, default=8)
    ap.add_argument("--val-samples", type=int, default=16)
    ap.add_argument("--lora-rank", type=int, default=32)
    ap.add_argument("--lr", type=float, default=4e-5)
    ap.add_argument("--budget-usd", type=float, default=5.0)
    ap.add_argument(
        "--spend-file",
        default="/tmp/tinker_alphabet_sort_spend.jsonl",
        help="JSONL path where SpendMeter appends running cost checkpoints",
    )
    ap.add_argument("--max-tokens", type=int, default=700)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument(
        "--dry-run",
        action="store_true",
        help="Verify imports, dataset/renderer build, and local dppo_tv trace without calling Tinker API",
    )
    return ap.parse_args(argv)


def _import_tinker():
    site = os.environ.get("TINKER_SITE")
    if site and site not in sys.path:
        sys.path.append(site)
    import tinker

    return tinker


def build_smoke_config(args: argparse.Namespace) -> SmokeConfig:
    """Build the real art-rl component configs for the AlphabetSort smoke run."""
    tokenizer_path = (
        args.tokenizer_path or os.environ.get("TRL_MODEL") or args.base_model
    )
    rollouter = AlphabetSortRollouter.Config(
        train_dataset=AlphabetSortDataset.Config(seed=args.seed),
        validation_dataset=AlphabetSortDataset.Config(seed=args.seed + 57),
    )
    renderer = RendererConfig(name="qwen3_5", enable_thinking=False)
    training_sample_builder = TrainingSampleBuilder.Config(
        drop_zero_std_reward_groups=False,
        drop_groups_with_untrainable_rollouts=False,
    )
    train_sampling = SamplingConfig(
        temperature=0.8,
        top_p=0.95,
        max_tokens=args.max_tokens,
        seed=args.seed,
    )
    val_sampling = SamplingConfig(
        temperature=0.0,
        top_p=1.0,
        max_tokens=args.max_tokens,
        seed=args.seed + 57,
    )
    adam = {
        "beta1": 0.9,
        "beta2": 0.999,
        "eps": 1e-8,
        "weight_decay": 0.0,
        "grad_clip_norm": 1.0,
        "learning_rate": float(args.lr),
    }
    return SmokeConfig(
        base_model=args.base_model,
        tokenizer_path=tokenizer_path,
        rollouter=rollouter,
        renderer=renderer,
        training_sample_builder=training_sample_builder,
        train_sampling=train_sampling,
        val_sampling=val_sampling,
        adam=adam,
    )


def _resolve_prices(gen_mod, base_model: str):
    attr = _PRICES.get(base_model)
    if attr is not None:
        return getattr(gen_mod, attr)
    return gen_mod.QWEN35_9B


def run_dry_run(args: argparse.Namespace) -> dict:
    """Verify imports, dataset, renderer, batch conversion, and local DPPO trace."""
    tinker = _import_tinker()
    from importlib.metadata import version as dist_version
    from tinker.lib.public_interfaces.custom_loss import trace_loss

    from backbone.tinker import generate as gen_mod
    from backbone.tinker import loss as loss_mod

    cfg = build_smoke_config(args)
    rollouter = cfg.rollouter.build()
    builder = cfg.training_sample_builder.build()
    renderer = cfg.renderer.build(tokenizer_path=cfg.tokenizer_path)
    stops = list(renderer.get_stop_token_ids())

    train_sample = rollouter.get_training_sample()
    val_sample = rollouter.get_validation_sample()

    sort_type = "FIRST" if train_sample.sort_by_first_name else "LAST"
    names = ", ".join(train_sample.new_names_per_turn[0])
    sample_prompt = (
        f"Sort these names in alphabetical order by {sort_type} name: {names}"
    )
    prompt_ids = list(
        renderer.render_ids(
            [{"role": "user", "content": sample_prompt}],
            add_generation_prompt=True,
        )
    )

    traced = trace_loss(loss_mod.dppo_tv, loss_mod.DPPO_INPUT_RANKS, "local")
    synthetic_completion = prompt_ids[-4:] if len(prompt_ids) >= 4 else [1, 2, 3, 4]
    synthetic_tokens = prompt_ids + synthetic_completion
    n_prompt = len(prompt_ids)
    n_comp = len(synthetic_completion)
    synthetic = TrainingSample(
        rollout_id=RolloutTurnID(group_id=0, rollout_id=0, turn_id=0),
        min_policy_version=0,
        max_policy_version=0,
        token_ids=synthetic_tokens,
        loss_mask=[False] * n_prompt + [True] * n_comp,
        logprobs=[0.0] * n_prompt + [-0.5] * n_comp,
        advantage=[0.0] * n_prompt + [1.0] * n_comp,
    )
    data, denom, stats = loss_mod.batch_to_data(tinker, [synthetic])

    prices = _resolve_prices(gen_mod, args.base_model)
    meter = gen_mod.SpendMeter(prices, args.budget_usd, Path(args.spend_file))
    _ = gen_mod.TinkerGenerateFn(meter)

    summary = {
        "mode": "dry_run",
        "tinker_version": dist_version("tinker"),
        "base_model": cfg.base_model,
        "tokenizer_path": cfg.tokenizer_path,
        "renderer": type(renderer).__name__,
        "stop_token_ids": stops,
        "builder": type(builder).__name__,
        "train_sample_turns": len(train_sample.expected_names),
        "val_sample_turns": len(val_sample.expected_names),
        "rendered_prompt_tokens": len(prompt_ids),
        "dppo_traced": traced is not None,
        "synthetic_datums": len(data),
        "synthetic_denom": denom,
        "synthetic_stats": stats,
        "steps": args.steps,
        "groups_per_step": args.groups_per_step,
        "group_size": args.group_size,
        "val_samples": args.val_samples,
        "lora_rank": args.lora_rank,
        "lr": args.lr,
        "budget_usd": args.budget_usd,
        "spent_usd": 0.0,
    }
    print(json.dumps(summary, indent=2), flush=True)
    return summary


async def _gather_with_budget(coros, meter) -> tuple[list | None, bool]:
    """Await ``coros`` concurrently, cancelling them cleanly if ``meter`` exhausts."""
    tasks = [asyncio.create_task(coro) for coro in coros]
    if not tasks:
        return [], False
    gather_fut = asyncio.gather(*tasks)
    budget_waiter = asyncio.create_task(meter.exhausted.wait())
    try:
        done, _ = await asyncio.wait(
            {gather_fut, budget_waiter},
            return_when=asyncio.FIRST_COMPLETED,
        )
        if gather_fut in done:
            return gather_fut.result(), False
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        return None, True
    finally:
        budget_waiter.cancel()
        await asyncio.gather(budget_waiter, return_exceptions=True)


def _mean_scored_reward(groups) -> float:
    rewards = [
        rollout.reward
        for group in groups
        for rollout in group.rollouts
        if is_scored(rollout)
    ]
    return sum(rewards) / len(rewards) if rewards else math.nan


async def run_smoke(args: argparse.Namespace) -> dict:
    """Run the live Tinker cloud LoRA RL smoke loop on AlphabetSort."""
    if args.dry_run:
        return run_dry_run(args)

    if not os.environ.get("TINKER_API_KEY"):
        raise SystemExit(
            "TINKER_API_KEY is not set. Export TINKER_API_KEY or pass --dry-run "
            "for a zero-cost offline verification."
        )

    tinker = _import_tinker()
    from backbone.tinker import generate as gen_mod
    from backbone.tinker import loss as loss_mod

    cfg = build_smoke_config(args)
    rollouter = cfg.rollouter.build()
    builder = cfg.training_sample_builder.build()
    renderer = cfg.renderer.build(tokenizer_path=cfg.tokenizer_path)
    stops = list(renderer.get_stop_token_ids())
    train_sampling = dataclasses.replace(cfg.train_sampling, stop_token_ids=stops)
    val_sampling = dataclasses.replace(cfg.val_sampling, stop_token_ids=stops)

    spend_path = Path(args.spend_file)
    spend_path.parent.mkdir(parents=True, exist_ok=True)
    prices = _resolve_prices(gen_mod, args.base_model)
    meter = gen_mod.SpendMeter(prices, args.budget_usd, spend_path)
    generate_fn = gen_mod.TinkerGenerateFn(meter)

    service = tinker.ServiceClient(user_metadata={"run": "smoke-alphabet-sort"})
    training = await gen_mod.wait(
        service.create_lora_training_client(
            base_model=args.base_model, rank=args.lora_rank
        )
    )
    dppo = await gen_mod.wait(
        service.create_custom_loss(loss_mod.dppo_tv, loss_mod.DPPO_INPUT_RANKS)
    )
    sampler = await gen_mod.wait(training.save_weights_and_get_sampling_client())
    generate_fn.set_policy(sampler, 0)

    print(
        f"[smoke] model={args.base_model} rank={args.lora_rank} lr={args.lr} "
        f"steps={args.steps} groups={args.groups_per_step}x{args.group_size} "
        f"val={args.val_samples} budget=${args.budget_usd:.2f} "
        f"server_side_loss={dppo.loss_id is not None}",
        flush=True,
    )

    val_samples = [rollouter.get_validation_sample() for _ in range(args.val_samples)]

    async def evaluate(tag: str, step_idx: int) -> float | None:
        if not val_samples:
            return None
        t0 = time.monotonic()
        base_gid = -(step_idx * max(1, len(val_samples)) + 1)

        async def _eval_one(idx: int, sample):
            gid = base_gid - idx
            try:
                return await rollouter.run_group_rollouts(
                    generate_fn=generate_fn,
                    sample=sample,
                    group_id=gid,
                    group_size=1,
                    sampling=val_sampling,
                    renderer=renderer,
                )
            finally:
                generate_fn.forget(f"group={gid}/rollout=0")

        groups, exhausted = await _gather_with_budget(
            [_eval_one(i, sample) for i, sample in enumerate(val_samples)],
            meter,
        )
        if exhausted or groups is None:
            print(f"[smoke] val({tag}) stopped: budget exhausted", flush=True)
            return None
        mean_reward = _mean_scored_reward(groups)
        print(
            f"[smoke] val({tag}) step={step_idx} reward={mean_reward:.4f} "
            f"n={len(val_samples)} secs={time.monotonic() - t0:.1f} "
            f"spent=${meter.spent_usd:.4f}",
            flush=True,
        )
        return mean_reward

    step_records: list[dict] = []
    val_before: float | None = None
    val_after: float | None = None
    next_gid = 0
    done_reason = "completed"

    try:
        val_before = await evaluate("before", 0)
        for step in range(args.steps):
            if meter.exhausted.is_set():
                done_reason = "budget"
                break
            t0 = time.monotonic()
            step_samples = [
                (next_gid + offset, rollouter.get_training_sample())
                for offset in range(args.groups_per_step)
            ]
            next_gid += args.groups_per_step

            async def _run_train_group(gid: int, sample):
                try:
                    return await rollouter.run_group_rollouts(
                        generate_fn=generate_fn,
                        sample=sample,
                        group_id=gid,
                        group_size=args.group_size,
                        sampling=train_sampling,
                        renderer=renderer,
                    )
                finally:
                    for i in range(args.group_size):
                        generate_fn.forget(f"group={gid}/rollout={i}")

            groups, exhausted = await _gather_with_budget(
                [_run_train_group(gid, sample) for gid, sample in step_samples],
                meter,
            )
            if exhausted or groups is None:
                done_reason = "budget"
                break

            train_reward = _mean_scored_reward(groups)
            batch: list[TrainingSample] = []
            for group in groups:
                tsg = builder.build_from_group(rollout_group=group)
                batch.extend(tsg.training_samples)

            data, denom, stats = loss_mod.batch_to_data(tinker, batch)
            passes = 1 if dppo.loss_id is not None else 2
            if data and not meter.reserve(train=stats["train_tokens_sent"] * passes):
                done_reason = "budget"
                break

            fb_out = None
            if data:
                fb_out = await gen_mod.wait(training.forward_backward_custom(data, dppo))
                await gen_mod.wait(training.optim_step(tinker.AdamParams(**cfg.adam)))
                sampler = await gen_mod.wait(
                    training.save_weights_and_get_sampling_client()
                )
                generate_fn.set_policy(sampler, step + 1)

            elapsed = round(time.monotonic() - t0, 1)
            rec = {
                "step": step,
                "train_reward": round(train_reward, 4)
                if not math.isnan(train_reward)
                else None,
                "loss": getattr(fb_out, "loss", None) if fb_out else None,
                "metrics": getattr(fb_out, "metrics", None) if fb_out else None,
                "denom": denom,
                **stats,
                "secs": elapsed,
                "spent_usd": round(meter.spent_usd, 4),
            }
            step_records.append(rec)
            print(
                f"[smoke] step={step} train_reward={rec['train_reward']} "
                f"samples_sent={stats['samples_sent']}/{stats['samples']} "
                f"train_tokens={stats['train_tokens_sent']} "
                f"loss={rec['loss']} secs={elapsed} spent=${rec['spent_usd']:.4f}",
                flush=True,
            )

        if not meter.exhausted.is_set() and args.steps > 0:
            val_after = await evaluate("after", len(step_records))
    finally:
        meter.flush()

    delta = (
        round(val_after - val_before, 4)
        if val_before is not None
        and val_after is not None
        and not math.isnan(val_before)
        and not math.isnan(val_after)
        else None
    )
    summary = {
        "mode": "live",
        "done_reason": done_reason,
        "base_model": args.base_model,
        "steps_completed": len(step_records),
        "val_reward_before": val_before,
        "val_reward_after": val_after,
        "val_reward_delta": delta,
        "spend": meter.state(),
    }
    print(json.dumps(summary, indent=2), flush=True)
    return summary


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    asyncio.run(run_smoke(args))


if __name__ == "__main__":
    main()
