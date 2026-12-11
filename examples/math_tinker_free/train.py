# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""The trainer: group RL on math problems, LoRA on Inkling 2 Mini, Tinker free tier.

    python -m examples.math_tinker_free.train --base exp/artrl --steps 50

Each step reads the experiment root's live mix (``data/mix/live.jsonl``; a version the
author loop published since the last step replaces the rows it changed), takes the next
``--groups`` problems, samples ``--k`` attempts of each with the current weights, grades
them, and takes one optimizer step with the TorchTitan recipe's DPPO loss
(``backbone.tinker.loss``) on advantage ``reward - group mean``. A group whose attempts
all passed or all failed has zero advantage; the trainer writes its rollouts and a
signal (``runs/<run>/signals/<task>--g<group>.json``) for the author loop and trains on
the rest. The trainer never waits on the author: with no author running (Fixed-task RL)
it is the same program on a mix that never changes.

Per step it appends to ``runs/<run>/trainer/steps.jsonl`` the three group counts (mixed,
all solved, all failed), the attempts' finish reasons (``stop``: the model ended its answer;
``length``: cut off at ``--max-tokens``), which rows were rewrites (``rev`` > 0) and how they
came out; every ``--eval-every`` steps it scores the held-out set into ``trainer/evals.jsonl``,
and a ``--reference-eval-set`` only before the first step and after the last.

After every step it saves the Tinker training state (weights and optimizer) and writes
``trainer/state.json`` (the step, the state's path, the mix order); ``--resume`` continues the
root's unfinished run from there as a new run directory with ``resumed_from`` set, so a crash
loses at most the step in flight. Only the two newest states of a run are kept (each is a few
GB of Tinker checkpoint storage), with a TTL so none outlives the run by long.
"""

from __future__ import annotations

import argparse
import asyncio
import dataclasses
import json
import os
import random
import sys
import time
from collections import Counter
from pathlib import Path

from tmax import layout

from examples.math_tinker_free import data, grader
from examples.math_tinker_free.model import Chat, FREE_MODEL, require_free, Sampler
from examples.math_tinker_free.report import chain

RUN_PREFIX = "math-inkling"


# --------------------------------------------------------------------------- the live mix


class LiveMix:
    """The rows the trainer serves, re-read from ``live.jsonl`` whenever its version moves.

    Problems are served in epochs: each epoch is every current label once, shuffled. A
    label whose row a new version replaced is served with the new row from then on, so a
    published rewrite is trained on at that label's next turn without restarting the epoch.
    """

    def __init__(self, root: layout.Root, run: layout.Run, seed: int) -> None:
        self.root, self.run = root, run
        self.rng = random.Random(seed)
        self.version: int | None = None
        self.rows: dict[str, dict] = {}
        self.queue: list[str] = []

    def refresh(self) -> dict | None:
        """Re-read the mix if its version changed; returns the reload record or None."""
        live = self.root.mix.live_version()
        if live is None:
            raise SystemExit(f"{self.root.path} has no live mix; build the root first")
        version, path = live
        if version == self.version:
            return None
        text = path.read_text()
        rows = {
            r["label"]: r
            for r in (json.loads(x) for x in text.splitlines() if x.strip())
        }
        replaced = sorted(
            k for k, r in rows.items() if k in self.rows and r != self.rows[k]
        )
        appended = sorted(set(rows) - set(self.rows))
        retired = sorted(set(self.rows) - set(rows))
        event = "boot" if self.version is None else "reload"
        self.version, self.rows = version, rows
        self.queue = [q for q in self.queue if q in rows] + (
            [] if event == "boot" else appended
        )
        rec = {
            "stamp": layout.stamp(),
            "event": event,
            "version": version,
            "sha256": layout.sha256_file(path),
            "replaced": len(replaced) if event == "reload" else 0,
            "appended": len(appended) if event == "reload" else len(rows),
            "retired": len(retired),
            "replaced_labels": replaced[:50] if event == "reload" else [],
        }
        layout.append_jsonl(self.run.mix_versions, rec)
        return rec

    def state(self) -> dict:
        v, internal, gauss = self.rng.getstate()
        return {"queue": list(self.queue), "rng": [v, list(internal), gauss]}

    def restore(self, state: dict) -> None:
        """The serving order a previous run had reached (call after ``refresh``)."""
        v, internal, gauss = state["rng"]
        self.rng.setstate((v, tuple(internal), gauss))
        self.queue = [q for q in state["queue"] if q in self.rows]

    def take(self, n: int) -> list[dict]:
        out = []
        while len(out) < n:
            if not self.queue:
                labels = sorted(self.rows)
                self.rng.shuffle(labels)
                self.queue = labels
            out.append(self.rows[self.queue.pop(0)])
        return out


# --------------------------------------------------------------------------- run directory


def unfinished_run(root: layout.Root) -> tuple[layout.Run, dict] | None:
    """The latest run that saved a state and has no ``final.json``, with that state."""
    runs = root.run_dirs()
    if not runs:
        return None
    last = runs[-1]
    if (last.trainer / "final.json").exists():
        return None
    for run in reversed(runs):  # a run that died before its first step saved nothing
        if (run.trainer / "final.json").exists():
            return None
        state = run.trainer / "state.json"
        if state.exists():
            return run, json.loads(state.read_text())
    return None


def start_run(
    root: layout.Root,
    args,
    resumed_from: str | None = None,
    checkpoint_step: int | None = None,
) -> layout.Run:
    run = root.run(root.new_run_name(prefix=args.run_prefix))
    run.path.mkdir(parents=True, exist_ok=False)
    for d in (run.trainer, run.rollouts, run.signals):
        d.mkdir(parents=True, exist_ok=True)
    live = root.mix.live_version()
    if live is not None:
        layout.link_or_copy(live[1], run.inputs_mix)
    layout.write_json_atomic(
        run.launch_json,
        {
            "run": run.name,
            "started": layout.stamp(),
            "model": args.model,
            "mix_version": live[0] if live else None,
            "mix_sha256": layout.sha256_file(live[1]) if live else None,
            "args": {k: v for k, v in vars(args).items()},
            "resumed_from": resumed_from,
            "checkpoint_step": checkpoint_step,
        },
    )
    latest = root.latest
    tmp = latest.with_name("latest.incoming")
    if tmp.is_symlink() or tmp.exists():
        tmp.unlink()
    tmp.symlink_to(run.name)
    os.replace(tmp, latest)
    return run


def write_group(run: layout.Run, row: dict, group: int, attempts, rewards) -> list[str]:
    """One rollout record per attempt (LAYOUT.md's format: header line, then one turn)."""
    rels = []
    for i, (a, r) in enumerate(zip(attempts, rewards)):
        path = run.rollout_record(row["label"], group, i)
        header = {
            "task": row["label"],
            "rev": row["metadata"]["rev"],
            "version": None,
            "run": run.name,
            "group": group,
            "rollout": i,
            "reward": r,
            "status": "completed",
            "finish_reason": a.stop_reason,
            "submitted": grader.last_boxed(a.answer_text) is not None,
            "format_errors": int(a.parse_error is not None),
            "infra_failed": False,
            "error": a.parse_error or "",
            "turns": 1,
            "started": layout.stamp(),
            "final_answer": grader.last_boxed(a.answer_text),
            "completion_tokens": len(a.tokens),
        }
        turn = {"turn": 1, "answer": a.answer_text, "thinking_chars": a.thinking_chars}
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(header, ensure_ascii=False)
            + "\n"
            + json.dumps(turn, ensure_ascii=False)
            + "\n"
        )
        rels.append(str(path.relative_to(run.path)))
    return rels


def write_signal(
    run: layout.Run, row: dict, group: int, solved: int, total: int, attempts: list[str]
) -> Path:
    path = run.signal(row["label"], group)
    sig = {
        "task": row["label"],
        "rev": row["metadata"]["rev"],
        "version": None,
        "run": run.name,
        "group": group,
        "direction": "harder" if solved == total else "easier",
        "solved": solved,
        "total": total,
        "created": layout.stamp(),
        "attempts": attempts,
    }
    tmp = path.with_name(path.name + ".incoming")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp.write_text(json.dumps(sig, ensure_ascii=False, indent=1))
    os.replace(tmp, path)
    return path


# --------------------------------------------------------------------------- one step


@dataclasses.dataclass
class Group:
    row: dict
    group: int
    attempts: list
    rewards: list[float]

    @property
    def solved(self) -> int:
        return int(sum(self.rewards))

    @property
    def kind(self) -> str:
        k = len(self.rewards)
        return (
            "all_solved"
            if self.solved == k
            else "all_failed"
            if self.solved == 0
            else "mixed"
        )


def training_samples(groups: list[Group], chat: Chat, policy_version: int):
    """``TrainingSample``s with advantage ``reward - group mean`` on the completion tokens."""
    from backbone.torchtitan.rl.types import RolloutTurnID, TrainingSample

    out = []
    for g in groups:
        mean = sum(g.rewards) / len(g.rewards)
        prompt, _ = chat.render(data.user_text(g.row))
        for i, (a, r) in enumerate(zip(g.attempts, g.rewards)):
            n = len(a.tokens)
            if n == 0:
                continue
            out.append(
                TrainingSample(
                    rollout_id=RolloutTurnID(group_id=g.group, rollout_id=i, turn_id=0),
                    min_policy_version=policy_version,
                    max_policy_version=policy_version,
                    token_ids=prompt + a.tokens,
                    loss_mask=[False] * len(prompt) + [True] * n,
                    logprobs=[0.0] * len(prompt) + a.logprobs,
                    advantage=[0.0] * len(prompt) + [r - mean] * n,
                )
            )
    return out


async def run_groups(
    sampler: Sampler, rows: list[dict], first_gid: int, k: int, max_tokens: int
):
    async def one(i, row):
        attempts = await sampler.sample(data.user_text(row), k, max_tokens=max_tokens)
        rewards = [grader.reward(a.answer_text, row["answer"]) for a in attempts]
        return Group(row, first_gid + i, attempts, rewards)

    return await asyncio.gather(*(one(i, r) for i, r in enumerate(rows)))


async def evaluate(
    sampler: Sampler, rows: list[dict], samples: int, max_tokens: int
) -> dict:
    """avg@``samples`` over the held-out rows, plus how many rows each pass count had."""

    async def one(row):
        attempts = await sampler.sample(
            data.user_text(row), samples, max_tokens=max_tokens
        )
        finish.update(a.stop_reason for a in attempts)
        return row["label"], [
            grader.reward(a.answer_text, row["answer"]) for a in attempts
        ]

    finish: Counter = Counter()
    got = await asyncio.gather(*(one(r) for r in rows))
    solved = [int(sum(r)) for _, r in got]
    return {
        "finish": dict(finish),
        "problems": len(rows),
        "samples": samples,
        "accuracy": round(sum(solved) / (samples * len(rows)), 4),
        "pass_at_samples": round(sum(1 for s in solved if s) / len(rows), 4),
        "all_solved": sum(1 for s in solved if s == samples),
        "all_failed": sum(1 for s in solved if s == 0),
        "per_problem": {label: int(sum(r)) for label, r in got},
    }


# --------------------------------------------------------------------------- main loop


def dry_run(args) -> dict:
    """Everything up to the first Tinker call: root, mix, rendering, grading, loss batch."""
    import tinker

    from backbone.tinker import loss as loss_mod

    from examples.math_tinker_free.model import Attempt

    root = layout.Root(Path(args.base))
    live = root.mix.live_version()
    if live is None:
        raise SystemExit(f"{root.path} has no live mix; run prepare first")
    chat = Chat(effort=args.effort)
    rows = data.read_rows(live[1])[: args.groups]
    groups = []
    for i, row in enumerate(rows):
        fake = [
            Attempt(
                [1, 2, 3],
                [-0.1, -0.2, -0.3],
                f"\\boxed{{{row['answer'] if j % 2 else 'x'}}}",
                0,
                "stop",
            )
            for j in range(args.k)
        ]
        groups.append(
            Group(
                row,
                i,
                fake,
                [grader.reward(a.answer_text, row["answer"]) for a in fake],
            )
        )
    batch = training_samples(groups, chat, 0)
    datums, denom, stats = loss_mod.batch_to_data(tinker, batch)
    evalset = root.data / "evalsets" / f"{args.eval_set}.jsonl"
    summary = {
        "mode": "dry_run",
        "model": require_free(args.model),
        "mix_version": live[0],
        "mix_rows": len(data.read_rows(live[1])),
        "eval_rows": len(data.read_rows(evalset)) if evalset.exists() else None,
        "prompt_tokens_first_row": len(chat.render(data.user_text(rows[0]))[0]),
        "fake_group_kinds": [g.kind for g in groups],
        "datums": len(datums),
        "loss_stats": stats,
        "tinker_calls": 0,
    }
    print(json.dumps(summary, indent=1))
    return summary


async def train(args) -> None:
    import tinker

    from backbone.tinker import generate as gen_mod, loss as loss_mod

    model = require_free(args.model)
    root = layout.Root(Path(args.base))
    evalset = data.read_rows(root.data / "evalsets" / f"{args.eval_set}.jsonl")
    if args.eval_limit:
        evalset = evalset[: args.eval_limit]
    reference = (
        data.read_rows(root.data / "evalsets" / f"{args.reference_eval_set}.jsonl")
        if args.reference_eval_set
        else []
    )
    prior = unfinished_run(root) if args.resume else None
    if args.resume and prior is None and root.run_dirs():
        last = root.run_dirs()[-1]
        if (last.trainer / "final.json").exists():
            print(f"[train] {last.path} already finished", flush=True)
            return
    done_evals = {
        (e["eval_set"], e["step"])
        for r in (chain(root) if prior else [])
        for e in layout.read_jsonl(r.trainer / "evals.jsonl")
    }
    state = prior[1] if prior else None
    run = start_run(
        root,
        args,
        resumed_from=prior[0].name if prior else None,
        checkpoint_step=state["step"] if state else None,
    )
    mix = LiveMix(root, run, args.seed)
    print(
        f"[train] run={run.path} model={model}"
        + (
            f" resumed_from={prior[0].name} after step {state['step']}" if state else ""
        ),
        flush=True,
    )
    mix.refresh()
    if state:
        mix.restore(state["mix"])

    free = gen_mod.Prices(0.0, 0.0, 0.0, 0.0, source="Tinker free tier: " + model)
    meter = gen_mod.SpendMeter(free, 0.0, run.trainer / "spend.jsonl")
    chat = Chat(effort=args.effort)
    sampler = Sampler(chat, args.concurrency, meter)

    svc = tinker.ServiceClient(user_metadata={"run": run.name})
    rest = svc.create_rest_client()
    if state:
        training = await gen_mod.wait(
            svc.create_training_client_from_state_with_optimizer(state["state_path"])
        )
    else:
        training = await gen_mod.wait(
            svc.create_lora_training_client(base_model=model, rank=args.rank)
        )
    dppo = await gen_mod.wait(
        svc.create_custom_loss(loss_mod.dppo_tv, loss_mod.DPPO_INPUT_RANKS)
    )
    first_step = state["step"] + 1 if state else 0
    sampler.set_client(
        await gen_mod.wait(training.save_weights_and_get_sampling_client()), first_step
    )
    kept: list[str] = list(state.get("kept", [])) if state else []
    adam = tinker.AdamParams(learning_rate=args.lr, beta1=0.9, beta2=0.999, eps=1e-8)

    async def do_eval(step: int, name: str, rows: list[dict]) -> None:
        if not rows or (name, step) in done_evals:
            return
        t0 = time.monotonic()
        rec = {
            "stamp": layout.stamp(),
            "step": step,
            "eval_set": name,
            **await evaluate(sampler, rows, args.eval_samples, args.max_tokens),
            "secs": round(time.monotonic() - t0, 1),
        }
        layout.append_jsonl(run.trainer / "evals.jsonl", rec)
        done_evals.add((name, step))
        print(
            f"[eval] {name} step={step} acc={rec['accuracy']} pass@{args.eval_samples}={rec['pass_at_samples']} "
            f"all_solved={rec['all_solved']} all_failed={rec['all_failed']} finish={rec['finish']} "
            f"secs={rec['secs']}",
            flush=True,
        )

    async def save(step: int, gid: int) -> None:
        """The training state after ``step``, then ``state.json`` naming it; two kept."""
        saved = await gen_mod.wait(
            training.save_state(
                f"{run.base.name}-step{step}", ttl_seconds=args.state_ttl
            )
        )
        kept.append(saved.path)
        while len(kept) > 2:
            old = kept.pop(0)
            try:
                await gen_mod.wait(rest.delete_checkpoint_from_tinker_path(old))
            except Exception as e:  # it expires by its TTL anyway
                print(f"[train] could not delete {old}: {type(e).__name__}", flush=True)
        layout.write_json_atomic(
            run.trainer / "state.json",
            {
                "stamp": layout.stamp(),
                "step": step,
                "gid": gid,
                "state_path": saved.path,
                "kept": kept,
                "mix": mix.state(),
            },
        )

    gid = state["gid"] if state else 0
    if first_step == 0:
        await do_eval(0, args.reference_eval_set, reference)
    for step in range(first_step, args.steps):
        if args.eval_every and step % args.eval_every == 0:
            await do_eval(step, args.eval_set, evalset)
        t0 = time.monotonic()
        reload = mix.refresh()
        rows = mix.take(args.groups)
        groups = await run_groups(sampler, rows, gid, args.k, args.max_tokens)
        gid += len(groups)
        signals = []
        for g in groups:
            rels = write_group(run, g.row, g.group, g.attempts, g.rewards)
            if g.kind != "mixed":
                signals.append(
                    write_signal(
                        run, g.row, g.group, g.solved, len(g.rewards), rels
                    ).name
                )
        t_sample = time.monotonic() - t0
        batch = training_samples(groups, chat, step)
        datums, denom, stats = loss_mod.batch_to_data(tinker, batch)
        train_metrics = None
        if datums:
            fb = await gen_mod.wait(training.forward_backward_custom(datums, dppo))
            await gen_mod.wait(training.optim_step(adam))
            train_metrics = getattr(fb, "metrics", None)
            sampler.set_client(
                await gen_mod.wait(training.save_weights_and_get_sampling_client()),
                step + 1,
            )
        counts = {
            kind: sum(1 for g in groups if g.kind == kind)
            for kind in ("mixed", "all_solved", "all_failed")
        }
        finish = Counter(a.stop_reason for g in groups for a in g.attempts)
        unboxed = sum(
            1
            for g in groups
            for a in g.attempts
            if grader.last_boxed(a.answer_text) is None
        )
        rec = {
            "stamp": layout.stamp(),
            "step": step,
            "mix_version": mix.version,
            "mix_reload": reload["version"]
            if reload and reload["event"] == "reload"
            else None,
            **counts,
            "finish": dict(finish),
            "no_boxed_answer": unboxed,
            "groups": len(groups),
            "k": args.k,
            "rewrites_trained": [
                {
                    "task": g.row["label"],
                    "rev": g.row["metadata"]["rev"],
                    "solved": g.solved,
                    "group": g.group,
                }
                for g in groups
                if g.row["metadata"]["rev"] > 0
            ],
            "signals": signals,
            "train_metrics": train_metrics,
            "train_datums": len(datums),
            "train_tokens": stats["train_tokens_sent"],
            "mean_completion_tokens": round(
                sum(len(a.tokens) for g in groups for a in g.attempts)
                / max(1, sum(len(g.attempts) for g in groups))
            ),
            "sample_secs": round(t_sample, 1),
            "secs": round(time.monotonic() - t0, 1),
        }
        layout.append_jsonl(run.trainer / "steps.jsonl", rec)
        layout.append_jsonl(
            run.evolution_flow,
            {"stamp": rec["stamp"], "step": step, "signals": len(signals), **counts},
        )
        print(
            f"[step] {step} mix=v{mix.version} mixed={counts['mixed']} all_solved={counts['all_solved']} "
            f"all_failed={counts['all_failed']} rewrites_trained={len(rec['rewrites_trained'])} "
            f"finish={dict(finish)} signals={len(signals)} secs={rec['secs']}",
            flush=True,
        )
        await save(step, gid)
    if args.eval_every:
        await do_eval(args.steps, args.eval_set, evalset)
    await do_eval(args.steps, args.reference_eval_set, reference)
    meter.flush()
    final = await gen_mod.wait(
        training.save_state(f"{run.base.name}-final", ttl_seconds=args.final_ttl)
    )
    for old in kept:
        try:
            await gen_mod.wait(rest.delete_checkpoint_from_tinker_path(old))
        except Exception as e:
            print(f"[train] could not delete {old}: {type(e).__name__}", flush=True)
    layout.write_json_atomic(
        run.trainer / "final.json",
        {
            "stamp": layout.stamp(),
            "steps": args.steps,
            "state": final.path,
            "runs": [r.name for r in chain(root)],
        },
    )
    print(f"[train] done run={run.path}", flush=True)


def parse_args(argv=None):
    ap = argparse.ArgumentParser(
        description="ART-RL math trainer on Tinker's free tier."
    )
    ap.add_argument(
        "--base",
        default=os.environ.get("TRL_BASE"),
        help="experiment root (default $TRL_BASE)",
    )
    ap.add_argument("--model", default=FREE_MODEL)
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--groups", type=int, default=16, help="problems per step")
    ap.add_argument("--k", type=int, default=8, help="attempts per problem")
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--lr", type=float, default=4e-5)
    ap.add_argument("--max-tokens", type=int, default=32768)
    ap.add_argument(
        "--effort", type=float, default=None, help="Inkling thinking effort in [0,1]"
    )
    ap.add_argument(
        "--concurrency", type=int, default=16, help="sampling requests in flight"
    )
    ap.add_argument("--eval-set", default="heldout")
    ap.add_argument(
        "--reference-eval-set",
        default="",
        help="an evalset scored only before the first step and after the last",
    )
    ap.add_argument("--eval-every", type=int, default=10)
    ap.add_argument("--eval-samples", type=int, default=4)
    ap.add_argument(
        "--eval-limit", type=int, default=0, help="score only the first N held-out rows"
    )
    ap.add_argument("--run-prefix", default=RUN_PREFIX)
    ap.add_argument(
        "--resume",
        action="store_true",
        help="continue the root's unfinished run from its last saved step (a fresh run if none)",
    )
    ap.add_argument(
        "--state-ttl",
        type=int,
        default=3 * 86400,
        help="seconds a per-step state is kept",
    )
    ap.add_argument(
        "--final-ttl",
        type=int,
        default=30 * 86400,
        help="seconds the final state is kept",
    )
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--dry-run", action="store_true", help="check everything without calling Tinker"
    )
    args = ap.parse_args(argv)
    if not args.base:
        ap.error("--base (or TRL_BASE) names the experiment root")
    return args


def main(argv=None) -> None:
    args = parse_args(argv)
    if args.dry_run:
        dry_run(args)
        return
    if not os.environ.get("TINKER_API_KEY"):
        sys.exit("TINKER_API_KEY is not set (or pass --dry-run)")
    asyncio.run(train(args))


if __name__ == "__main__":
    main()
