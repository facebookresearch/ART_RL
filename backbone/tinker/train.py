# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""tmax RL with Tinker as the trainer, the evolve loop attached through two hooks.

    TRL_PROFILE=... TRL_BASE=<root> TRL_TT=<checkout> TRL_MODEL=<HF tokenizer dir> \\
    TINKER_API_KEY=... DAYTONA_API_KEY=... <the run's SWE_*/TMAX_*/TT_DAYTONA_* env> \\
      python -m backbone.tinker.train \\
        --lora-rank 32 --lr 1.5e-5 --budget-usd 500

Everything that touches a task is the torchtitan harness, built from the 9B
recipe (``backbone.tinker.recipe.build_tmax_9b_tinker_recipe``, matching
``config_registry.rl_grpo_qwen3_5_9b_tmax`` without GPU-only imports) and the
same environment variables a torchtitan launch reads: ``TMaxRollouter`` boots
the Daytona sandbox, runs the agent (``TMAX_AGENT``), grades, writes the rollout
records and centers the advantage; ``TrainingSampleBuilder`` packs each group.
Tinker replaces the generator (``generate.py``) and the trainer: the recipe's
DPPO loss and ``prompt_mean`` weighting run as a Tinker custom loss
(``loss.py``), AdamW with the recipe's betas/eps/clip.

The loop is the controller's async shape: groups are admitted while fewer than
the active limit are in flight (``SWE_INITIAL_ACTIVE_GROUPS``, growing by one
per trainable group up to ``SWE_MAX_ACTIVE_GROUPS``), finished groups are
taken in admission order, a group older than ``SWE_OFFPOLICY_STEPS`` policy
versions is dropped, and every ``SWE_NUM_GROUPS_PER_TRAIN_STEP`` groups make
one optimizer step, after which the samplers move to the new weights.

The evolve plug-in is the two calls the torchtitan trainer already makes:

- serve: every group's task is drawn from ``TMaxDataset`` over the root's
  ``data/mix/live.jsonl`` with ``SWE_DATA_HOT_RELOAD=1``, so a version the loop
  publishes is picked up at the next draw (``trainer/mix_versions.jsonl``).
- observe: after a group is graded, ``TMaxRollouter`` writes its evolution
  signal into ``runs/<run>/signals/`` exactly as under torchtitan; the unchanged
  loop (``evolve_ondella.py``) reads it from there.

The run is one directory under the root (LAYOUT.md): ``launch.json``,
``inputs/mix.jsonl``, ``stdout.log``, ``rollouts/``, ``signals/``, and under
``trainer/``: ``tinker.log`` (one timestamped line per draw, group, drop and
step), ``steps.jsonl``, ``spend.jsonl``, ``checkpoints.jsonl`` (Tinker state
paths after every step; ``--resume-from`` restarts from the last, and they are
what evaluation downloads), ``fds.jsonl`` (the process's open descriptors by kind, once a minute and at every
step), ``mix_versions.jsonl`` and ``evolution_flow.jsonl`` (one line per step; the
loop's stall check reads it).
"""

from __future__ import annotations

import argparse
import asyncio
import dataclasses
import datetime as dt
import json
import logging
import collections
import math
import os
import resource
import stat
import subprocess
import sys
import time
from pathlib import Path

_PRICES = {"Qwen/Qwen3.5-9B": "QWEN35_9B"}
_ENV_PREFIXES = ("SWE_", "TMAX_", "TT_DAYTONA", "RL_", "TRL_", "EVOLVE_", "TINKER_BASE")


def _args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--base-model", default="Qwen/Qwen3.5-9B")
    ap.add_argument("--model-max-context", type=int, default=65536,
                    help="Tinker's context for the base model; a larger SWE_TMAX_CONTEXT is refused")
    ap.add_argument("--lora-rank", type=int, required=True)
    ap.add_argument("--lr", type=float, required=True)
    budget = ap.add_mutually_exclusive_group(required=True)
    budget.add_argument("--budget-usd", type=float,
                        help="hard ceiling on this run's Tinker spend; reaching it cancels every group")
    budget.add_argument("--root-cap-usd", type=float,
                        help="hard ceiling on the Tinker spend of every run in this root together: "
                             "this run's ceiling is the cap less what the root's earlier runs spent")
    ap.add_argument("--stop-after-revision-step", action="store_true",
                    help="end the run after the first step that trained on a group drawn at rev > 0")
    ap.add_argument("--max-hours", type=float, default=24.0)
    ap.add_argument("--max-steps", type=int, default=0, help="end after this many optimizer steps (0 = no limit)")
    ap.add_argument("--billing-poll-sec", type=int, default=600)
    ap.add_argument("--resume-from", default="", help="a run directory under this root to resume")
    ap.add_argument("--run-prefix", default="tinker-9b")
    ap.add_argument("--keep-every", type=int, default=25,
                    help="keep the saved state of every this many updates; any other state is deleted "
                         "once two newer ones exist and trainer/archived_states.jsonl lists it as "
                         "archived (Tinker's free checkpoint storage holds ~90)")
    return ap.parse_args()


def _git(tt: Path, *args: str) -> str:
    return subprocess.check_output(["git", "-C", str(tt), *args], text=True).strip()


def _make_run(layout, root, args, tinker_version: str):
    """runs/<prefix>--<stamp>/ with launch.json and inputs/mix.jsonl, as launch_9b.sh writes them."""
    started = layout.stamp()
    run = root.run(f"{args.run_prefix}--{started}")
    run.trainer.mkdir(parents=True, exist_ok=False)
    tt = Path(os.environ["TRL_TT"])
    commit = _git(tt, "rev-parse", "--short=10", "HEAD")
    if _git(tt, "status", "--porcelain", "--untracked-files=no"):
        commit += "-dirty"
        run.launch_diff.write_text(_git(tt, "diff", "HEAD"))
    served = root.mix.live_version()
    if served is None:
        raise SystemExit(f"{root.path} serves no mix version")
    version, version_path = served
    mix_sha = json.loads(layout.MixDir.manifest_of(version_path).read_text())["sha256"]
    layout.link_or_copy(version_path, run.inputs_mix)
    layout.write_json_atomic(run.launch_json, {
        "run": run.name,
        "started": started,
        "trainer": "tinker",
        "profile": os.environ["TRL_PROFILE"],
        "tt": str(tt),
        "tt_commit": commit,
        "mix_version": version,
        "mix_sha256": mix_sha,
        "resumed_from": args.resume_from or None,
        "checkpoint_step": None,
        "tinker": {**{k: v for k, v in vars(args).items()}, "sdk": tinker_version},
        "env": {k: v for k, v in os.environ.items() if k.startswith(_ENV_PREFIXES)},
    })
    tmp = root.latest.with_name("latest.incoming")
    if tmp.is_symlink() or tmp.exists():
        tmp.unlink()
    os.symlink(run.name, tmp)
    os.replace(tmp, root.latest)
    return run


class _Log:
    """trainer/tinker.log: one flushed, timestamped key=value line per event."""

    def __init__(self, path: Path) -> None:
        self._f = path.open("a", encoding="utf-8", buffering=1)

    def __call__(self, event: str, **kv) -> None:
        t = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        body = " ".join(
            f"{k}={json.dumps(v) if isinstance(v, (dict, list, tuple)) or v is None else v}"
            for k, v in kv.items()
        )
        line = f"[{t}] event={event} {body}"
        self._f.write(line + "\n")
        print(line, flush=True)


def _root_spent(root) -> float:
    """What the root's runs spent on Tinker, from each run's last spend.jsonl line."""
    total = 0.0
    for spend in sorted(root.path.glob("runs/*/trainer/spend.jsonl")):
        if spend.parent.parent.is_symlink():  # runs/latest points at a run already counted
            continue
        lines = spend.read_text().splitlines()
        if lines:
            total += float(json.loads(lines[-1])["spent_usd"])
    return total


def _fds() -> dict:
    """Open descriptors of this process by kind (socket, pipe, file, ...) against the soft limit."""
    limit = resource.getrlimit(resource.RLIMIT_NOFILE)[0]
    kinds: collections.Counter = collections.Counter()
    fd_dir = "/proc/self/fd" if os.path.isdir("/proc/self/fd") else "/dev/fd"
    try:
        entries = os.listdir(fd_dir)
    except OSError:
        return {"fds": None, "limit": limit}
    for fd in entries:
        if fd_dir == "/proc/self/fd":
            try:
                target = os.readlink(f"{fd_dir}/{fd}")
            except OSError:
                continue
            kinds["file" if target.startswith("/") else target.split(":")[0]] += 1
        else:
            try:
                mode = os.fstat(int(fd)).st_mode
            except (OSError, ValueError):
                continue
            if stat.S_ISSOCK(mode):
                kinds["socket"] += 1
            elif stat.S_ISFIFO(mode):
                kinds["pipe"] += 1
            elif stat.S_ISREG(mode) or stat.S_ISDIR(mode) or stat.S_ISCHR(mode) or stat.S_ISBLK(mode):
                kinds["file"] += 1
            else:
                kinds["other"] += 1
    return {"fds": sum(kinds.values()), "limit": limit, **dict(kinds)}


def _check_recipe(config, max_context: int, model_max: int) -> dict:
    """The recipe values this run claims to match, read back from the built config."""
    ab = config.async_loop
    loss = getattr(config.trainer.loss, "loss_fn", config.trainer.loss)
    got = {
        "loss": type(loss).__qualname__,
        "divergence_threshold": getattr(loss, "divergence_threshold", None),
        "divergence_type": getattr(loss, "divergence_type", None),
        "ratio_cap": getattr(loss, "ratio_cap", None),
        "loss_aggregation": ab.batcher.loss_aggregation,
        "skip_zero_advantage_samples": ab.batcher.skip_zero_advantage_samples,
        "zero_advantage_tokens_in_loss_denominator": ab.batcher.zero_advantage_tokens_in_loss_denominator,
        "drop_zero_std_reward_groups": ab.training_sample_builder.drop_zero_std_reward_groups,
        "drop_groups_with_untrainable_rollouts": ab.training_sample_builder.drop_groups_with_untrainable_rollouts,
        "std_normalize": config.rollouter.advantage.should_std_normalize,
        "group_size": ab.group_size,
        "num_groups_per_train_step": ab.num_groups_per_train_step,
        "max_offpolicy_steps": ab.max_offpolicy_steps,
        "max_active_rollout_groups": ab.resolved_max_active_rollout_groups(),
        "initial_active_rollout_groups": ab.resolved_initial_active_rollout_groups(),
        "temperature": config.generator.sampling.temperature,
        "top_p": config.generator.sampling.top_p,
        "max_tokens_per_turn": config.generator.sampling.max_tokens,
        "agent_context_cap": max_context,
        "time_budget_sec": config.rollouter.time_budget_sec,
        "eval_timeout_sec": config.rollouter.eval_timeout_sec,
        "grade_unsubmitted": config.rollouter.grade_unsubmitted,
        "shadow_grade_unsubmitted": config.rollouter.shadow_grade_unsubmitted,
        "strict_opening": config.rollouter.strict_opening,
        "format_streak_limit": config.rollouter.format_streak_limit,
        "evolution_harder_ratio": config.rollouter.evolution_harder_ratio,
        "evolution_easier_ratio": config.rollouter.evolution_easier_ratio,
        "evolution_min_scored": config.rollouter.evolution_min_scored,
    }
    if max_context > model_max:
        raise SystemExit(f"agent context cap {max_context} exceeds the Tinker model's {model_max}")
    return got


def _adam(config, lr: float):
    """AdamW as ``recipe._tmax_9b_adamw`` / ``config_registry._tmax_9b_adamw``
    builds it (betas (0.9, 0.999), eps 1e-8, no weight decay) with the trainer's
    grad-norm clip, at ``lr``. Warmup 1 step then constant: torchtitan's factor
    at step 0 is (0 + 1) / 1 = 1, so every step runs at ``lr``."""
    adamw = getattr(config, "adamw", None)
    beta1, beta2 = adamw.betas if adamw is not None else (0.9, 0.999)
    eps = adamw.eps if adamw is not None else 1e-8
    weight_decay = adamw.weight_decay if adamw is not None else 0.0
    return {
        "beta1": beta1,
        "beta2": beta2,
        "eps": eps,
        "weight_decay": weight_decay,
        "grad_clip_norm": float(config.trainer.training.max_norm),
        "learning_rate": lr,
    }


async def main() -> None:
    args = _args()
    site = os.environ.get("TINKER_SITE")
    if site:
        # tinker's own dependencies, installed beside (not into) the training venv;
        # appended so every package the venv has keeps the venv's version.
        sys.path.append(site)
    import tinker
    from importlib.metadata import version as dist_version

    from tmax import layout

    root = layout.Root.from_env()
    if root is None:
        raise SystemExit("TRL_BASE is not set")
    # Serve: the trainer reads the root's live mix, hot-reloaded.
    os.environ["SWE_PROMPT_DATA"] = str(root.mix.live)
    os.environ["SWE_DATA_HOT_RELOAD"] = "1"
    if args.root_cap_usd is not None:
        before = _root_spent(root)
        args.budget_usd = round(args.root_cap_usd - before, 4)
        if args.budget_usd <= 0:
            raise SystemExit(f"root cap {args.root_cap_usd} USD already spent ({before:.2f} USD)")
    run = _make_run(layout, root, args, dist_version("tinker"))
    os.environ["TRL_RUN_DIR"] = str(run.path)

    log = _Log(run.trainer / "tinker.log")
    logging.Formatter.converter = time.gmtime
    logging.basicConfig(
        level=os.environ.get("TT_ROLLOUT_LOG_LEVEL", "INFO"),
        format="[%(asctime)sZ] %(levelname)s %(name)s: %(message)s",
        handlers=[logging.FileHandler(run.stdout_log)],
    )

    from tmax.evolution_metrics import EvolutionMetrics
    from backbone.tinker import generate as gen_mod
    from backbone.tinker import loss as loss_mod
    from backbone.tinker.recipe import build_tmax_9b_tinker_recipe

    config = build_tmax_9b_tinker_recipe()
    rollouter = config.rollouter.build()
    tokenizer_path = os.environ.get("TRL_MODEL") or args.base_model
    renderer = config.renderer.build(tokenizer_path=tokenizer_path)
    builder = config.async_loop.training_sample_builder.build()
    sampling = dataclasses.replace(
        config.generator.sampling,
        seed=config.generator.debug.seed,
        stop_token_ids=list(renderer.get_stop_token_ids()),
    )
    recipe = _check_recipe(config, config.rollouter.max_context_tokens, args.model_max_context)
    ab = config.async_loop
    group_size = ab.group_size
    per_step = ab.num_groups_per_train_step
    max_lag = ab.max_offpolicy_steps
    max_active = ab.resolved_max_active_rollout_groups()
    active_limit = ab.resolved_initial_active_rollout_groups()
    adam = _adam(config, args.lr)
    prices = getattr(gen_mod, _PRICES[args.base_model])
    meter = gen_mod.SpendMeter(prices, args.budget_usd, run.trainer / "spend.jsonl")
    generate_fn = gen_mod.TinkerGenerateFn(meter)
    log("config", run=run.name, base_model=args.base_model, lora_rank=args.lora_rank,
        lr=args.lr, adam=adam, budget_usd=args.budget_usd, agent=os.environ.get("TMAX_AGENT"),
        terminus_max_turns=os.environ.get("TMAX_TERMINUS_MAX_TURNS"),
        exec_timeout=os.environ.get("TMAX_EXEC_TIMEOUT_SEC"),
        context_notice=os.environ.get("TMAX_CONTEXT_NOTICE_STYLE"),
        context_warn_frac=os.environ.get("TMAX_CONTEXT_WARN_FRAC"),
        recipe=recipe, prices=dataclasses.asdict(prices),
        stop_token_ids=sampling.stop_token_ids, seed=sampling.seed)

    service = tinker.ServiceClient(user_metadata={"run": run.name})
    rest = tinker.RestClient()
    states: dict[int, str] = {}  # this run's saved states not yet deleted
    step, next_group = 0, 0
    if args.resume_from:
        prev = layout.Run(Path(args.resume_from))
        ck = json.loads(prev.trainer.joinpath("checkpoints.jsonl").read_text().splitlines()[-1])
        training = await gen_mod.wait(
            service.create_training_client_from_state_with_optimizer(ck["state_path"]))
        step, next_group = ck["step"] + 1, ck["next_group"]
        log("resume", from_run=prev.name, state_path=ck["state_path"], step=step)
    else:
        training = await gen_mod.wait(
            service.create_lora_training_client(base_model=args.base_model, rank=args.lora_rank))
    dppo = await gen_mod.wait(service.create_custom_loss(loss_mod.dppo_tv, loss_mod.DPPO_INPUT_RANKS))
    log("custom_loss", name=dppo.name, server_side=dppo.loss_id is not None)
    sampler = await gen_mod.wait(training.save_weights_and_get_sampling_client())
    generate_fn.set_policy(sampler, step)
    flow = EvolutionMetrics(run, root)
    started = time.monotonic()

    # ---- the controller's async shape -------------------------------------
    inflight: dict[int, asyncio.Task] = {}
    admitted: list[int] = []  # admission order of groups not yet taken
    drawn: dict[int, object] = {}
    slots = asyncio.Condition()
    active = 0
    stop = asyncio.Event()
    done_reason = ""

    async def run_group(gid: int, sample) -> object:
        log("group_start", group=gid, task=sample.instance_id, rev=sample.rev, policy=generate_fn._version)
        t0 = time.monotonic()
        group = await rollouter.run_group_rollouts(
            generate_fn=generate_fn, sample=sample, group_id=gid,
            group_size=group_size, sampling=sampling, renderer=renderer)
        signal = run.signal(sample.instance_id, gid)
        rewards = [r.reward for r in group.rollouts]
        log("group_end", group=gid, task=sample.instance_id, rev=sample.rev,
            secs=round(time.monotonic() - t0),
            rewards=[None if r is None or math.isnan(r) else r for r in rewards],
            finish=[r.diagnostics.get("finish_reason") for r in group.rollouts],
            signal=(json.loads(signal.read_text())["direction"] if signal.exists() else None))
        for i in range(group_size):
            generate_fn.forget(f"group={gid}/rollout={i}")
        return group

    async def admit() -> None:
        nonlocal active, next_group

        def _has_slot() -> bool:
            return active < active_limit or stop.is_set()

        while not stop.is_set():
            async with slots:
                await slots.wait_for(_has_slot)
                if stop.is_set():
                    return
                active += 1
            sample = rollouter.get_training_sample()  # serve
            gid = next_group
            next_group += 1
            drawn[gid] = sample
            admitted.append(gid)
            for ev in rollouter.drain_training_data_events():
                log("mix_reload", version=ev.get("source_version"), replaced=ev.get("replaced"),
                    appended=ev.get("appended"), retired=ev.get("retired"))
            log("draw", group=gid, task=sample.instance_id, rev=sample.rev,
                mix_version=rollouter._train_dataset._mix_version, active=active, limit=active_limit)
            inflight[gid] = asyncio.create_task(run_group(gid, sample), name=f"group-{gid}")

    async def release(n: int) -> None:
        nonlocal active
        async with slots:
            active -= n
            slots.notify_all()

    async def billing() -> None:
        admin = tinker.AdminClient()
        t_start = dt.datetime.now(dt.timezone.utc).replace(minute=0, second=0, microsecond=0)
        while not stop.is_set():
            try:
                end = dt.datetime.now(dt.timezone.utc).replace(minute=0, second=0, microsecond=0) + dt.timedelta(hours=1)
                usage = await gen_mod.wait(admin.get_billing_usage(t_start, end))
                mine = {sid for sid, s in usage.sessions.items()
                        if (s.user_metadata or {}).get("run") == run.name}
                billed = sum(e.estimated_cost_usd or 0.0 for e in usage.data if e.session_id in mine)
                meter.reconcile(billed)
                log("billing", billed_usd=round(billed, 4), meter_usd=meter.state()["meter_usd"],
                    sessions=len(mine))
            except Exception as e:  # noqa: BLE001 -- the meter alone still bounds spend
                log("billing_unavailable", error=f"{type(e).__name__}: {e}"[:300])
                return
            try:
                await asyncio.wait_for(stop.wait(), args.billing_poll_sec)
            except asyncio.TimeoutError:
                pass

    async def watch_fds() -> None:
        while not stop.is_set():
            layout.append_jsonl(run.trainer / "fds.jsonl", {
                "stamp": layout.stamp(), "step": step, "active_groups": active, **_fds()})
            try:
                await asyncio.wait_for(stop.wait(), 60)
            except asyncio.TimeoutError:
                pass

    async def watch_budget() -> None:
        nonlocal done_reason
        await meter.exhausted.wait()
        done_reason = done_reason or "budget"
        stop.set()

    tasks = [asyncio.create_task(admit()), asyncio.create_task(billing()),
             asyncio.create_task(watch_budget()), asyncio.create_task(watch_fds())]
    stop_waiter = asyncio.ensure_future(stop.wait())
    tasks.append(stop_waiter)
    batch: list = []
    batch_groups: list[int] = []
    revision_in_batch = False
    try:
        while not stop.is_set():
            if time.monotonic() - started > args.max_hours * 3600:
                done_reason = "max_hours"
                break
            # The oldest-admitted group, once finished (the batcher's order).
            if not admitted:
                await asyncio.sleep(1)
                continue
            gid = admitted[0]
            task = inflight[gid]
            finished, _ = await asyncio.wait({task, stop_waiter}, return_when=asyncio.FIRST_COMPLETED)
            if task not in finished:
                continue
            admitted.pop(0)
            inflight.pop(gid)
            sample = drawn.pop(gid)
            try:
                group = task.result()
            except Exception as e:  # noqa: BLE001
                log("group_failed", group=gid, task=sample.instance_id, error=f"{type(e).__name__}: {e}"[:300])
                await release(1)
                continue
            versions = [t.min_policy_version for r in group.rollouts for t in r.turns
                        if t.min_policy_version is not None]
            age = step - min(versions) if versions else 0
            if age > max_lag:
                log("group_stale", group=gid, task=sample.instance_id, age=age)
                await release(1)
                continue
            tsg = builder.build_from_group(rollout_group=group)
            if not tsg.training_samples:
                log("group_untrainable", group=gid, task=sample.instance_id)
                await release(1)
                continue
            batch.extend(tsg.training_samples)
            batch_groups.append(gid)
            revision_in_batch |= int(sample.rev or 0) > 0
            async with slots:  # a retained trainable group grows admission by one
                active_limit = min(max_active, active_limit + 1)
                slots.notify_all()
            if len(batch_groups) < per_step:
                continue

            # ---- one optimizer step on per_step groups ----
            data, denom, stats = loss_mod.batch_to_data(tinker, batch)
            # A client-side custom loss is a forward pass, then a forward/backward
            # with the loss's gradients: both are billed at the training rate.
            passes = 1 if dppo.loss_id is not None else 2
            if data and not meter.reserve(train=stats["train_tokens_sent"] * passes):
                break
            t0 = time.monotonic()
            fb_out = None
            if data:
                fb_out = await gen_mod.wait(training.forward_backward_custom(data, dppo))
            await gen_mod.wait(training.optim_step(tinker.AdamParams(**adam)))
            state = await gen_mod.wait(training.save_state(name=f"{run.name}-step{step}"))
            sampler = await gen_mod.wait(training.save_weights_and_get_sampling_client())
            generate_fn.set_policy(sampler, step + 1)
            layout.append_jsonl(run.trainer / "checkpoints.jsonl", {
                "stamp": layout.stamp(), "step": step, "state_path": state.path,
                "next_group": next_group})
            # Every state is ~1.1 GB with the optimizer, and the free tier closes the
            # training client once it is full (step 70, 2026-11-20). Keep every
            # --keep-every updates and the last two; delete the rest once the archive
            # pipeline (scripts/tinker-e100-archive: adapter to S3, verified) has
            # listed them in archived_states.jsonl. Unarchived states wait.
            states[step] = state.path
            archived_file = run.trainer / "archived_states.jsonl"
            archived = ({json.loads(x)["state_path"] for x in archived_file.read_text().splitlines() if x}
                        if archived_file.exists() else set())
            for old in sorted(states):
                if old > step - 2 or not (old + 1) % args.keep_every or states[old] not in archived:
                    continue
                try:
                    await gen_mod.wait(rest.delete_checkpoint_from_tinker_path(states[old]))
                    layout.append_jsonl(run.trainer / "deleted_states.jsonl", {
                        "stamp": layout.stamp(), "step": old, "state_path": states.pop(old)})
                except Exception as e:  # noqa: BLE001 -- storage is not training; retry next step
                    log("state_delete_failed", step=old, error=f"{type(e).__name__}: {e}"[:300])
            record = {"stamp": layout.stamp(), "step": step, "groups": batch_groups,
                      "revision_in_batch": revision_in_batch, **stats,
                      "loss": getattr(fb_out, "loss", None) if fb_out else None,
                      "metrics": getattr(fb_out, "metrics", None) if fb_out else None,
                      "secs": round(time.monotonic() - t0), **meter.state()}
            layout.append_jsonl(run.trainer / "steps.jsonl", record)
            log("step", step=step, groups=len(batch_groups), revision_in_batch=revision_in_batch,
                samples=stats["samples"], sent=stats["samples_sent"],
                train_tokens=stats["train_tokens_sent"], denom=denom,
                metrics=record["metrics"], state_path=state.path, spent_usd=meter.state()["spent_usd"],
                secs=record["secs"], **_fds())
            counts = flow.poll(step=step)  # evolution_flow.jsonl: the loop's stall check
            log("evolution_flow", step=step,
                **{k.rsplit("/", 1)[1]: v for k, v in counts.items() if k.startswith("evolution/flow/")})
            step += 1
            await release(len(batch_groups))
            if args.max_steps and step >= args.max_steps:
                done_reason = "max_steps"
                break
            if args.stop_after_revision_step and revision_in_batch:
                done_reason = "trained_on_revision"
                break
            batch, batch_groups, revision_in_batch = [], [], False
    finally:
        done_reason = done_reason or ("budget" if meter.exhausted.is_set() else "stopped")
        stop.set()
        async with slots:
            slots.notify_all()
        for t in list(inflight.values()) + tasks:
            t.cancel()
        await asyncio.gather(*inflight.values(), *tasks, return_exceptions=True)
        meter.flush()
        log("done", reason=done_reason, steps=step, cancelled_groups=sorted(inflight),
            **meter.state())


if __name__ == "__main__":
    asyncio.run(main())
