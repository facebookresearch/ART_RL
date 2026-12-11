# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""The task author loop: zero-variance signals in, verified rewrites out, as new mix versions.

    python -m examples.math_tinker_free.author --base exp/artrl

A separate process beside the trainer, over the same experiment root and the files of
``tmax/LAYOUT.md`` only. Each round it lists ``runs/*/signals/*.json`` that have no
line in ``evolution/ledger.jsonl``, and for each (several at once) it:

1. asks the task author for a rewrite: after all-solved, a problem that needs at least one
   more reasoning step than the original; after all-failed, the same problem with a hint
   or split into a first part, leaving the core skill to the solver. The author states
   the new reference answer;
2. checks it with ``n`` blind solves: fresh samples of the frozen base model that see only
   the new problem (never the author's answer or the original). The rewrite is accepted
   when at least ``m`` of them reach the author's answer, and a harder rewrite also needs
   at least one solve to miss it (all ``n`` agreeing means it is still too easy). A
   rejected rewrite is retried once, with the failure stated;
3. on acceptance writes revision ``r<N+1>`` and publishes the mix with that row replaced
   through ``tmax.layout.write_mix``, which the trainer picks up at its next step.

Everything is recorded where LAYOUT.md puts it: the ledger, ``tasks/<task>/rewrites/
<stamp>--<job>/rewrite.json`` (signal, both problems, the author's output, every blind
solve, verdict, result rev, mix version), the sessions' prompts and outputs beside it,
and ``tasks/<task>/lineage.jsonl`` (``rewrite`` and ``fold`` events: which revision came
from which and entered which mix version).

The author is pluggable: ``--author tinker`` (default) samples the frozen base model
through the same free-tier ID as the policy, so the example needs one key;
``--author openai`` posts to any OpenAI-compatible ``/chat/completions`` endpoint.
"""

from __future__ import annotations

import argparse
import asyncio
import dataclasses
import fcntl
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Protocol

from tmax import layout

from examples.math_tinker_free import data, grader
from examples.math_tinker_free.model import Chat, FREE_MODEL, require_free, Sampler

HARDER = """You write math problems for a student who is being trained with reinforcement learning.

The student solved the problem below correctly on every attempt, so it no longer teaches them anything.
Write a HARDER version of it.

Rules:
- The new problem must require every step the original needs, plus at least one additional,
  genuinely different reasoning step (for example: use the original's result as an intermediate
  quantity in a further question, add a constraint that must be analysed, or ask for a related
  quantity that needs a new idea). Making the numbers bigger or the arithmetic longer does not count.
- It must be self-contained, unambiguous, and have exactly one final answer that is a number or a
  short closed-form expression.
- Solve it yourself carefully and state its final answer.

Original problem:
{problem}

Original answer: {answer}

One of the student's correct solutions, for reference:
{trace}

Reply in exactly this format and nothing after it:
<problem>
the new problem
</problem>
<answer>
the new final answer only, no \\boxed
</answer>
<change>
one sentence: which additional step the new problem requires
</change>"""

EASIER = """You write math problems for a student who is being trained with reinforcement learning.

The student failed the problem below on every attempt, so it teaches them nothing yet.
Write an EASIER version that still exercises the same core skill.

Rules:
- Either add a hint that points to the key idea (without doing the work), or split the problem
  and ask only for its first substantial part.
- Do not give away the final answer or carry out the core reasoning for the student.
- It must be self-contained, unambiguous, and have exactly one final answer that is a number or a
  short closed-form expression. If you split the problem, the answer is the answer to the part you ask.
- Solve it yourself carefully and state its final answer.

Original problem:
{problem}

Original answer: {answer}

The student's final answers on their failed attempts: {wrong}

Reply in exactly this format and nothing after it:
<problem>
the new problem
</problem>
<answer>
the new final answer only, no \\boxed
</answer>
<change>
one sentence: what hint or split you made
</change>"""

RETRY = """

Your previous rewrite was rejected: {why}
Write a different rewrite that fixes this."""


# --------------------------------------------------------------------------- authors


class Author(Protocol):
    """Anything that turns one prompt into one completion text."""

    name: str

    async def complete(self, prompt: str) -> str:
        ...


class TinkerAuthor:
    """The frozen base model on Tinker (the free-tier ID by default)."""

    def __init__(self, sampler: Sampler, max_tokens: int, model: str) -> None:
        self.sampler, self.max_tokens, self.name = (
            sampler,
            max_tokens,
            f"tinker:{model}",
        )

    async def complete(self, prompt: str) -> str:
        (a,) = await self.sampler.sample(
            prompt, 1, max_tokens=self.max_tokens, temperature=1.0
        )
        return a.answer_text


class OpenAIAuthor:
    """Any OpenAI-compatible chat endpoint; the key is read from ``api_key_env``."""

    def __init__(
        self, base_url: str, model: str, api_key_env: str, max_tokens: int
    ) -> None:
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.model, self.key_env, self.max_tokens = model, api_key_env, max_tokens
        self.name = f"openai:{model}"

    async def complete(self, prompt: str) -> str:
        import httpx

        headers = {"Authorization": f"Bearer {os.environ.get(self.key_env, '')}"}
        body = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": self.max_tokens,
        }
        async with httpx.AsyncClient(timeout=600) as client:
            r = await client.post(self.url, json=body, headers=headers)
            r.raise_for_status()
            return r.json()["choices"][0]["message"]["content"] or ""


class Solver(Protocol):
    """Blind solves: ``n`` final answers to a problem, from completions that see only it."""

    async def solve(self, problem: str, n: int) -> list[str | None]:
        ...


class TinkerSolver:
    def __init__(self, sampler: Sampler, max_tokens: int) -> None:
        self.sampler, self.max_tokens = sampler, max_tokens

    async def solve(self, problem: str, n: int) -> list[str | None]:
        got = await self.sampler.sample(
            problem + data.PROMPT_SUFFIX, n, max_tokens=self.max_tokens
        )
        return [grader.last_boxed(a.answer_text) for a in got]


# --------------------------------------------------------------------------- one rewrite


_TAG = {
    t: re.compile(rf"<{t}>\s*(.*?)\s*</{t}>", re.S)
    for t in ("problem", "answer", "change")
}


def parse_author(text: str) -> dict | None:
    got = {}
    for tag, pat in _TAG.items():
        m = pat.findall(text or "")
        if not m:
            return None
        got[tag] = m[-1].strip()
    boxed = grader.last_boxed(got["answer"])
    got["answer"] = (boxed or got["answer"]).strip().strip("$")
    return got if got["problem"] and got["answer"] else None


@dataclasses.dataclass
class Config:
    verify_n: int = 8
    verify_m: int = 3
    retries: int = 1
    max_rewrites_per_rev: int = 2


def judge(job: str, agree: int, cfg: Config) -> tuple[bool, str | None, str | None]:
    """(accepted, stage, reason) from how many of the n blind solves matched the author."""
    if agree < cfg.verify_m:
        return (
            False,
            "verify",
            (
                f"only {agree} of {cfg.verify_n} independent solvers reached your stated "
                f"answer, so it is likely wrong or the problem is ambiguous"
            ),
        )
    if job == "harder" and agree == cfg.verify_n:
        return (
            False,
            "not_harder",
            (
                f"all {cfg.verify_n} independent solvers solved it, so it is not harder "
                f"in a way that matters"
            ),
        )
    return True, None, None


def _trace_text(
    run_dir: Path, signal: dict, want_reward: float
) -> tuple[str, list[str]]:
    """A passing answer (for harder) and the failing final answers (for easier) from the signal."""
    passing, finals = "", []
    for rel in signal.get("attempts", []):
        try:
            head, turn = (
                json.loads(x) for x in (run_dir / rel).read_text().splitlines()[:2]
            )
        except (OSError, ValueError):
            continue
        finals.append(str(head.get("final_answer")))
        if not passing and head.get("reward") == want_reward:
            passing = turn.get("answer", "")[-3000:]
    return passing, finals


class Loop:
    def __init__(
        self, root: layout.Root, author: Author, solver: Solver, cfg: Config
    ) -> None:
        self.root, self.author, self.solver, self.cfg = root, author, solver, cfg
        self.evo = root.evolution
        self.publish_lock = asyncio.Lock()

    # ---- pending signals

    def handled_ids(self) -> set[str]:
        return {line["signal"] for line in layout.read_jsonl(self.evo.ledger)}

    def pending(self) -> list[tuple[str, Path, dict]]:
        seen = self.handled_ids()
        out = []
        for run in self.root.run_dirs():
            for p in run.signal_files():
                try:
                    sig = json.loads(p.read_text())
                except (OSError, ValueError):
                    continue
                sid = layout.signal_id(sig["run"], sig["task"], sig["group"])
                if sid not in seen:
                    out.append((sid, run.path, sig))
        return sorted(out, key=lambda x: x[2]["created"])

    def ledger(self, sid: str, sig: dict, outcome: str, **extra) -> None:
        layout.append_jsonl(
            self.evo.ledger,
            {
                "stamp": layout.stamp(),
                "signal": sid,
                "task": sig["task"],
                "rev": sig["rev"],
                "run": sig["run"],
                "group": sig["group"],
                "direction": sig["direction"],
                "outcome": outcome,
                **extra,
            },
        )

    def live_rows(self) -> list[dict]:
        return [
            json.loads(x) for x in self.root.mix.read_live().splitlines() if x.strip()
        ]

    def rewrites_of(self, task: str, rev: int) -> int:
        task_dir = self.evo.task(task)
        n = 0
        for rd in task_dir.rewrite_dirs():
            try:
                meta = json.loads(rd.meta.read_text())
            except (OSError, ValueError):
                continue
            n += meta.get("input_rev") == rev
        return n

    # ---- one signal

    async def session(self, rd: layout.RewriteDir, kind: str, prompt: str, fn) -> str:
        s = rd.session(kind, layout.stamp() + f"-{time.monotonic_ns() % 10**6:06d}")
        s.path.mkdir(parents=True, exist_ok=True)
        s.prompt.write_text(prompt)
        meta = {
            "kind": kind,
            "model": self.author.name if kind == "author" else "blind-solver",
            "started": layout.stamp(),
            "status": "running",
        }
        try:
            out = await fn()
            meta["status"] = "completed"
        except Exception as e:
            meta.update(status="failed", error=f"{type(e).__name__}: {e}"[:500])
            layout.write_json_atomic(s.meta, {**meta, "finished": layout.stamp()})
            raise
        s.stdout.write_text(out if isinstance(out, str) else json.dumps(out))
        layout.write_json_atomic(s.meta, {**meta, "finished": layout.stamp()})
        return out

    async def handle(self, sid: str, run_dir: Path, sig: dict) -> dict:
        task, job = sig["task"], sig["direction"]
        rows = {r["label"]: r for r in self.live_rows()}
        row = rows.get(task)
        if row is None:
            self.ledger(sid, sig, "junk", reason="unknown task")
            return {"outcome": "junk"}
        if row["metadata"]["rev"] != sig["rev"]:
            self.ledger(
                sid, sig, "superseded", reason="the task has moved past this rev"
            )
            return {"outcome": "superseded"}
        if job not in ("harder", "easier"):
            self.ledger(
                sid, sig, "deferred", reason=f"direction {job} is not handled here"
            )
            return {"outcome": "deferred"}
        if self.rewrites_of(task, sig["rev"]) >= self.cfg.max_rewrites_per_rev:
            self.ledger(sid, sig, "deferred", reason="rewrite cap for this rev reached")
            return {"outcome": "deferred"}

        task_dir = self.evo.task(task)
        if not task_dir.rev(0).exists():
            seed = row if row["metadata"]["rev"] == 0 else None
            if seed is not None:
                layout.write_json_atomic(task_dir.rev(0) / "task.json", seed)
        rd = task_dir.rewrite(job)
        rd.path.mkdir(parents=True, exist_ok=False)
        meta = {
            "task": task,
            "job": job,
            "signal": sid,
            "input_rev": sig["rev"],
            "started": layout.stamp(),
            "finished": None,
            "status": "running",
            "stage": None,
            "reason": None,
            "author": self.author.name,
            "verify": {"n": self.cfg.verify_n, "m": self.cfg.verify_m},
            "input": {"problem": row["prompt"], "answer": row["answer"]},
            "tries": [],
            "result_rev": None,
            "mix_version": None,
            "sessions": [],
        }
        layout.write_json_atomic(rd.meta, meta)
        self.ledger(
            sid, sig, "handled", rewrite=str(rd.path.relative_to(self.evo.path))
        )

        passing, finals = _trace_text(run_dir, sig, 1.0 if job == "harder" else 0.0)
        template = HARDER if job == "harder" else EASIER
        prompt = template.format(
            problem=row["prompt"],
            answer=row["answer"],
            trace=passing or "(not kept)",
            wrong=", ".join(finals) or "(none)",
        )
        accepted = None
        for attempt in range(1 + self.cfg.retries):
            try_rec: dict = {"try": attempt}
            try:
                text = await self.session(
                    rd, "author", prompt, lambda: self.author.complete(prompt)
                )
            except Exception as e:
                try_rec.update(stage="author", reason=f"{type(e).__name__}: {e}"[:300])
                meta["tries"].append(try_rec)
                continue
            new = parse_author(text)
            if new is None:
                try_rec.update(
                    stage="format",
                    reason="the reply lacked <problem>/<answer>/<change>",
                )
                meta["tries"].append(try_rec)
                prompt += RETRY.format(
                    why="your reply did not follow the required format"
                )
                continue
            try_rec.update(
                problem=new["problem"], answer=new["answer"], change=new["change"]
            )
            if grader.normalize(new["problem"]) == grader.normalize(row["prompt"]):
                try_rec.update(
                    stage="unchanged", reason="the problem text did not change"
                )
                meta["tries"].append(try_rec)
                prompt += RETRY.format(why="the problem is unchanged")
                continue
            finals_v = await self.session(
                rd,
                "verifier",
                new["problem"],
                lambda: self.solver.solve(new["problem"], self.cfg.verify_n),
            )
            agree = sum(grader.answers_match(f, new["answer"]) for f in finals_v)
            ok, stage, why = judge(job, agree, self.cfg)
            try_rec.update(
                blind_answers=finals_v,
                agree=agree,
                accepted=ok,
                stage=stage,
                reason=why,
            )
            meta["tries"].append(try_rec)
            layout.write_json_atomic(rd.meta, meta)
            if ok:
                accepted = new
                break
            prompt += RETRY.format(why=why)
        meta["sessions"] = [str(s.path.relative_to(rd.path)) for s in rd.session_dirs()]

        if accepted is None:
            last = meta["tries"][-1] if meta["tries"] else {}
            meta.update(
                status="rejected",
                stage=last.get("stage"),
                reason=last.get("reason"),
                finished=layout.stamp(),
            )
            layout.write_json_atomic(rd.meta, meta)
            layout.append_jsonl(
                task_dir.lineage,
                {
                    "stamp": layout.stamp(),
                    "event": "rewrite",
                    "rewrite": str(rd.path.relative_to(task_dir.path)),
                    "job": job,
                    "input_rev": sig["rev"],
                    "status": "rejected",
                },
            )
            self.outcome(sig, rd, job, "rejected")
            return {"outcome": "rejected", "rewrite": rd.path}

        async with self.publish_lock:
            rows = self.live_rows()
            current = next((r for r in rows if r["label"] == task), None)
            if current is None or current["metadata"]["rev"] != sig["rev"]:
                meta.update(
                    status="rejected",
                    stage="stale",
                    reason="the task changed while this rewrite ran",
                    finished=layout.stamp(),
                )
                layout.write_json_atomic(rd.meta, meta)
                self.outcome(sig, rd, job, "rejected")
                return {"outcome": "rejected", "rewrite": rd.path}
            new_rev = max(task_dir.revs() + [sig["rev"]]) + 1
            new_row = {
                "label": task,
                "prompt": accepted["problem"],
                "answer": accepted["answer"],
                "metadata": {
                    **current["metadata"],
                    "rev": new_rev,
                    "parent_rev": sig["rev"],
                    "job": job,
                    "rewrite": str(rd.path.relative_to(self.root.path)),
                    "change": accepted["change"],
                },
            }
            layout.write_json_atomic(task_dir.rev(new_rev) / "task.json", new_row)
            out_rows = [data.dumps(new_row if r["label"] == task else r) for r in rows]
            version, _ = layout.write_mix(self.root.mix.live, out_rows)
            meta.update(
                status="accepted",
                result_rev=new_rev,
                mix_version=version,
                finished=layout.stamp(),
            )
            layout.write_json_atomic(rd.meta, meta)
            rel = str(rd.path.relative_to(task_dir.path))
            layout.append_jsonl(
                task_dir.lineage,
                {
                    "stamp": layout.stamp(),
                    "event": "rewrite",
                    "rewrite": rel,
                    "job": job,
                    "input_rev": sig["rev"],
                    "status": "accepted",
                },
            )
            layout.append_jsonl(
                task_dir.lineage,
                {
                    "stamp": layout.stamp(),
                    "event": "fold",
                    "from_rev": sig["rev"],
                    "to_rev": new_rev,
                    "mix_version": version,
                    "rewrite": rel,
                },
            )
        self.outcome(sig, rd, job, "accepted")
        return {
            "outcome": "accepted",
            "rewrite": rd.path,
            "mix_version": version,
            "rev": new_rev,
        }

    def outcome(self, sig: dict, rd: layout.RewriteDir, job: str, status: str) -> None:
        layout.append_jsonl(
            self.evo.run_outcomes(sig["run"]),
            {
                "rewrite": str(rd.path.relative_to(self.evo.path)),
                "task": sig["task"],
                "direction": job,
                "status": status,
                "finished": layout.stamp(),
            },
        )

    def finalize_interrupted(self) -> int:
        """Mark rewrites a previous loop left ``running`` as ``interrupted`` (LAYOUT.md's status).

        Their signals stay handled in the ledger; the task gets a new signal the next time
        one of its groups comes out zero-variance."""
        n = 0
        for td in self.evo.task_dirs():
            for rd in td.rewrite_dirs():
                try:
                    m = json.loads(rd.meta.read_text())
                except (OSError, ValueError):
                    continue
                if m.get("status") == "running":
                    m.update(status="interrupted", finished=layout.stamp())
                    layout.write_json_atomic(rd.meta, m)
                    n += 1
        return n

    def write_status(self, running: int) -> None:
        ledger = layout.read_jsonl(self.evo.ledger)
        counts: dict = {"accepted": 0, "rejected": {}, "failed": 0}
        for td in self.evo.task_dirs():
            for rd in td.rewrite_dirs():
                try:
                    m = json.loads(rd.meta.read_text())
                except (OSError, ValueError):
                    continue
                if m["status"] == "accepted":
                    counts["accepted"] += 1
                elif m["status"] == "rejected":
                    counts["rejected"][m.get("stage") or "?"] = (
                        counts["rejected"].get(m.get("stage") or "?", 0) + 1
                    )
                elif m["status"] in ("failed", "interrupted"):
                    counts["failed"] += 1
        live = self.root.mix.live_version()
        layout.write_json_atomic(
            self.evo.status,
            {
                "updated": layout.stamp(),
                "mix_version": live[0] if live else None,
                "pending": len(self.pending()),
                "rewrites_running": running,
                **{
                    o: sum(1 for x in ledger if x["outcome"] == o)
                    for o in ("handled", "deferred", "junk", "superseded")
                },
                **counts,
            },
        )

    # ---- rounds

    def training_finished(self) -> bool:
        """Whether the root's latest run wrote ``final.json`` (its training is over)."""
        runs = self.root.run_dirs()
        return bool(runs) and (runs[-1].trainer / "final.json").exists()

    async def serve(
        self,
        concurrency: int,
        poll_secs: float,
        once: bool,
        exit_when_trained: bool = False,
    ) -> None:
        """Signals are handled as they arrive, ``concurrency`` at a time, without rounds blocking each other."""
        self.finalize_interrupted()
        running: dict[str, asyncio.Task] = {}
        sem = asyncio.Semaphore(concurrency)

        async def one(item):
            async with sem:
                try:
                    res = await self.handle(*item)
                except Exception as e:
                    with self.evo.loop_log.open("a") as f:
                        f.write(f"{layout.stamp()} {item[0]} {type(e).__name__}: {e}\n")
                    res = {"outcome": "failed", "error": str(e)}
                    # One rewrite per task runs at a time, so a running one here is this one.
                    for rd in self.evo.task(item[2]["task"]).rewrite_dirs():
                        try:
                            m = json.loads(rd.meta.read_text())
                        except (OSError, ValueError):
                            continue
                        if m.get("status") == "running":
                            m.update(
                                status="failed",
                                reason=f"{type(e).__name__}: {e}"[:300],
                                finished=layout.stamp(),
                            )
                            layout.write_json_atomic(rd.meta, m)
                print(
                    f"[author] {item[2]['task']} rev{item[2]['rev']} {item[2]['direction']}: "
                    f"{res.get('outcome')} {('-> v' + str(res['mix_version'])) if res.get('mix_version') else ''}",
                    flush=True,
                )
                return res

        while True:
            busy = {t for t, task in running.items() if not task.done()}
            running = {t: running[t] for t in busy}
            for sid, run_dir, sig in self.pending():
                if sig["task"] in running:
                    continue  # one rewrite per task at a time; the later signal waits its turn
                running[sig["task"]] = asyncio.create_task(one((sid, run_dir, sig)))
            self.write_status(len(running))
            if once or (exit_when_trained and self.training_finished()):
                await asyncio.gather(*running.values())
                self.write_status(0)
                return
            await asyncio.sleep(poll_secs)


# --------------------------------------------------------------------------- main


def build(args, root: layout.Root):
    model = require_free(args.model)
    chat = Chat(effort=args.effort)
    solver_sampler = Sampler(chat, args.concurrency)
    import tinker

    svc = tinker.ServiceClient(user_metadata={"role": "task-author"})
    base = svc.create_sampling_client(base_model=model).result()
    solver_sampler.set_client(base, 0)
    if args.author == "tinker":
        author: Author = TinkerAuthor(solver_sampler, args.author_max_tokens, model)
    else:
        author = OpenAIAuthor(
            args.openai_base_url,
            args.openai_model,
            args.openai_key_env,
            args.author_max_tokens,
        )
    return author, TinkerSolver(solver_sampler, args.max_tokens)


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="ART-RL math task-author loop.")
    ap.add_argument("--base", default=os.environ.get("TRL_BASE"))
    ap.add_argument(
        "--model",
        default=FREE_MODEL,
        help="blind solvers, and the author when --author tinker",
    )
    ap.add_argument("--author", choices=("tinker", "openai"), default="tinker")
    ap.add_argument("--openai-base-url", default="")
    ap.add_argument("--openai-model", default="")
    ap.add_argument("--openai-key-env", default="OPENAI_API_KEY")
    ap.add_argument("--verify-n", type=int, default=8)
    ap.add_argument("--verify-m", type=int, default=3)
    ap.add_argument("--retries", type=int, default=1)
    ap.add_argument("--max-tokens", type=int, default=32768, help="per blind solve")
    ap.add_argument("--author-max-tokens", type=int, default=32768)
    ap.add_argument("--effort", type=float, default=None)
    ap.add_argument(
        "--concurrency", type=int, default=8, help="signals handled at once"
    )
    ap.add_argument("--poll-secs", type=float, default=15.0)
    ap.add_argument(
        "--once", action="store_true", help="handle what is pending now, then exit"
    )
    ap.add_argument(
        "--exit-when-trained",
        action="store_true",
        help="exit (after the rewrites in flight) once the latest run has finished training",
    )
    ap.add_argument(
        "--dry-run", action="store_true", help="list pending signals; no model calls"
    )
    args = ap.parse_args(argv)
    if not args.base:
        ap.error("--base (or TRL_BASE) names the experiment root")
    if args.author == "openai" and not (args.openai_base_url and args.openai_model):
        ap.error("--author openai needs --openai-base-url and --openai-model")
    return args


def main(argv=None) -> None:
    args = parse_args(argv)
    root = layout.Root(Path(args.base))
    cfg = Config(verify_n=args.verify_n, verify_m=args.verify_m, retries=args.retries)
    if args.dry_run:
        loop = Loop(root, author=None, solver=None, cfg=cfg)  # type: ignore[arg-type]
        pend = loop.pending()
        print(
            json.dumps(
                {
                    "mode": "dry_run",
                    "pending": [sid for sid, _, _ in pend],
                    "mix_version": (root.mix.live_version() or (None,))[0],
                    "model_calls": 0,
                },
                indent=1,
            )
        )
        return
    if not os.environ.get("TINKER_API_KEY"):
        sys.exit("TINKER_API_KEY is not set (or pass --dry-run)")
    root.evolution.path.mkdir(parents=True, exist_ok=True)
    lock = open(root.evolution.loop_lock, "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        sys.exit(f"another author loop holds {root.evolution.loop_lock}")
    author, solver = build(args, root)
    asyncio.run(
        Loop(root, author, solver, cfg).serve(
            args.concurrency, args.poll_secs, args.once, args.exit_when_trained
        )
    )


if __name__ == "__main__":
    main()
