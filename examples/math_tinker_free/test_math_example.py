# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""CPU tests for the math example: no network, no Tinker calls.

    python -m pytest examples/math_tinker_free
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest
from tmax import layout

from examples.math_tinker_free import (
    author as author_mod,
    data,
    grader,
    train as train_mod,
)
from examples.math_tinker_free.model import Attempt, require_free

# --------------------------------------------------------------------------- grader


@pytest.mark.parametrize(
    "text,box",
    [
        ("so the answer is \\boxed{29}.", "29"),
        ("\\boxed{1} then \\boxed{\\frac{1}{2}}", "\\frac{1}{2}"),
        ("\\boxed{\\{1,2\\}}", "\\{1,2\\}"),
        ("no box here 29", None),
        ("\\boxed{unbalanced", None),
    ],
)
def test_last_boxed(text, box):
    assert grader.last_boxed(text) == box


@pytest.mark.parametrize(
    "pred,ref,want",
    [
        ("\\boxed{29}", "29", 1.0),
        ("\\boxed{28}", "29", 0.0),
        ("29", "29", 0.0),  # no \boxed: no answer
        ("\\boxed{x = 3}", "3", 1.0),
        ("\\boxed{90^\\circ}", "90", 1.0),
        ("\\boxed{\\text{(B)}}", "(B)", 1.0),
    ],
)
def test_reward_by_normalization(pred, ref, want):
    assert grader.reward(pred, ref) == want


@pytest.mark.parametrize(
    "pred,ref,want",
    [
        ("\\boxed{\\dfrac{1}{2}}", "0.5", 1.0),
        ("\\boxed{2\\sqrt{2}}", "\\sqrt{8}", 1.0),
        ("\\boxed{\\pi/2}", "\\frac{\\pi}{2}", 1.0),
        ("\\boxed{1,000}", "1000", 1.0),
        ("\\boxed{\\frac{1}{3}}", "0.5", 0.0),
    ],
)
def test_reward_by_math_verify(pred, ref, want):
    pytest.importorskip("math_verify")
    assert grader.reward(pred, ref) == want


def test_only_free_models():
    assert require_free("thinkingmachines/Inkling-2-Mini:peft:65536:free")
    with pytest.raises(SystemExit):
        require_free("thinkingmachines/Inkling-2-Mini")


# --------------------------------------------------------------------------- fixtures


def _row(label, prompt, answer, rev=0):
    return {
        "label": label,
        "prompt": prompt,
        "answer": answer,
        "metadata": {"rev": rev, "corpus": "t"},
    }


def _root(tmp_path: Path) -> layout.Root:
    from tmax.new_root import create

    seed = tmp_path / "seed.jsonl"
    seed.write_text(
        "".join(
            data.dumps(r) + "\n"
            for r in [
                _row("p1", "What is 2+3?", "5"),
                _row("p2", "What is 7*8?", "56"),
                _row("p3", "Solve x^2=49 for x>0.", "7"),
            ]
        )
    )
    return create(
        tmp_path / "root",
        mix=seed,
        sources=[],
        bin_dir=None,
        name="t",
        purpose="test",
        profile=None,
        fork_from=None,
    )


def _run(root: layout.Root) -> layout.Run:
    run = root.run("math-inkling--20260101-000000Z")
    for d in (run.trainer, run.rollouts, run.signals):
        d.mkdir(parents=True, exist_ok=True)
    return run


def _emit(run, row, group, solved, k=4):
    """What the trainer writes for one zero-variance group."""
    attempts = [
        Attempt(
            [1],
            [0.0],
            f"\\boxed{{{row['answer'] if i < solved else 'wrong'}}}",
            0,
            "stop",
        )
        for i in range(k)
    ]
    rewards = [grader.reward(a.answer_text, row["answer"]) for a in attempts]
    rels = train_mod.write_group(run, row, group, attempts, rewards)
    return train_mod.write_signal(run, row, group, int(sum(rewards)), k, rels)


class FakeAuthor:
    name = "fake"

    def __init__(self, replies):
        self.replies, self.prompts = list(replies), []

    async def complete(self, prompt):
        self.prompts.append(prompt)
        return self.replies.pop(0)


class FakeSolver:
    def __init__(self, answers):
        self.answers, self.problems = list(answers), []

    async def solve(self, problem, n):
        self.problems.append(problem)
        return self.answers.pop(0)[:n]


def _reply(problem, answer, change="adds a step"):
    return f"thinking...\n<problem>\n{problem}\n</problem>\n<answer>\n{answer}\n</answer>\n<change>\n{change}\n</change>"


def _loop(root, author, solver, **cfg):
    return author_mod.Loop(
        root, author, solver, author_mod.Config(**{"verify_n": 4, "verify_m": 2, **cfg})
    )


# --------------------------------------------------------------------------- signal -> rewrite -> verify -> publish


def test_signal_rewrite_verify_publish(tmp_path):
    root = _root(tmp_path)
    run = _run(root)
    _emit(
        run, _row("p1", "What is 2+3?", "5"), group=0, solved=4
    )  # all solved -> harder
    author = FakeAuthor([_reply("What is (2+3)^2 - 4?", "21")])
    solver = FakeSolver([["21", "21", "20", "21"]])
    asyncio.run(_loop(root, author, solver).serve(1, 0, once=True))

    # The blind solvers saw the new problem only.
    assert solver.problems == ["What is (2+3)^2 - 4?"]
    assert "What is 2+3?" in author.prompts[0] and "HARDER" in author.prompts[0]

    ledger = layout.read_jsonl(root.evolution.ledger)
    assert [x["outcome"] for x in ledger] == ["handled"]
    task = root.evolution.task("p1")
    (rd,) = task.rewrite_dirs()
    meta = json.loads(rd.meta.read_text())
    assert (
        meta["status"] == "accepted"
        and meta["result_rev"] == 1
        and meta["mix_version"] == 2
    )
    assert meta["tries"][0]["agree"] == 3 and meta["tries"][0]["blind_answers"] == [
        "21",
        "21",
        "20",
        "21",
    ]
    assert {p.name.split("--")[1] for p in rd.sessions.iterdir()} == {
        "author",
        "verifier",
    }

    lineage = layout.read_jsonl(task.lineage)
    assert [e["event"] for e in lineage] == ["rewrite", "fold"]
    assert (
        lineage[1]["from_rev"] == 0
        and lineage[1]["to_rev"] == 1
        and lineage[1]["mix_version"] == 2
    )
    assert (
        json.loads((task.rev(0) / "task.json").read_text())["prompt"] == "What is 2+3?"
    )

    version, path = root.mix.live_version()
    assert version == 2
    rows = {r["label"]: r for r in data.read_rows(path)}
    assert (
        rows["p1"]["prompt"] == "What is (2+3)^2 - 4?" and rows["p1"]["answer"] == "21"
    )
    assert (
        rows["p1"]["metadata"]["rev"] == 1 and rows["p1"]["metadata"]["parent_rev"] == 0
    )
    assert rows["p2"]["metadata"]["rev"] == 0
    outcomes = layout.read_jsonl(root.evolution.run_outcomes(run.name))
    assert outcomes[0]["status"] == "accepted"
    assert json.loads(root.evolution.status.read_text())["accepted"] == 1


def test_rejected_then_retried_once(tmp_path):
    root = _root(tmp_path)
    run = _run(root)
    _emit(
        run, _row("p2", "What is 7*8?", "56"), group=3, solved=0
    )  # all failed -> easier
    author = FakeAuthor(
        [
            _reply("Hint: 7*8 = 7*4*2. What is 7*8?", "57"),
            _reply("Hint: 7*8 = 7*4*2. What is 7*4?", "28"),
        ]
    )
    solver = FakeSolver([["56", "56", "56", "56"], ["28", "28", "27", "28"]])
    asyncio.run(_loop(root, author, solver).serve(1, 0, once=True))
    assert "EASIER" in author.prompts[0] and "wrong" in author.prompts[0]
    assert "rejected" in author.prompts[1]  # the retry states why
    meta = json.loads(root.evolution.task("p2").rewrite_dirs()[0].meta.read_text())
    assert [t["accepted"] for t in meta["tries"]] == [False, True]
    assert meta["tries"][0]["stage"] == "verify" and meta["status"] == "accepted"
    assert root.mix.live_version()[0] == 2


def test_rejected_twice_publishes_nothing(tmp_path):
    root = _root(tmp_path)
    run = _run(root)
    _emit(run, _row("p3", "Solve x^2=49 for x>0.", "7"), group=1, solved=4)
    author = FakeAuthor([_reply("Solve x^2=49 for x>0, then add 0.", "7")] * 2)
    solver = FakeSolver([["7"] * 4, ["7"] * 4])  # every solver solves it: not harder
    asyncio.run(_loop(root, author, solver).serve(1, 0, once=True))
    meta = json.loads(root.evolution.task("p3").rewrite_dirs()[0].meta.read_text())
    assert meta["status"] == "rejected" and meta["stage"] == "not_harder"
    assert root.mix.live_version()[0] == 1
    assert (
        layout.read_jsonl(root.evolution.task("p3").lineage)[-1]["status"] == "rejected"
    )


def test_stale_and_handled_signals_are_not_redone(tmp_path):
    root = _root(tmp_path)
    run = _run(root)
    _emit(run, _row("p1", "What is 2+3?", "5"), group=0, solved=4)
    loop = _loop(
        root,
        FakeAuthor([_reply("What is (2+3)^2?", "25")]),
        FakeSolver([["25", "25", "24", "1"]]),
    )
    asyncio.run(loop.serve(1, 0, once=True))
    # A group of the old rev that was still in flight when the mix moved.
    _emit(run, _row("p1", "What is 2+3?", "5"), group=9, solved=4)
    asyncio.run(loop.serve(1, 0, once=True))
    outcomes = [x["outcome"] for x in layout.read_jsonl(root.evolution.ledger)]
    assert outcomes == ["handled", "superseded"]
    assert loop.pending() == []


def test_failed_and_interrupted_rewrites_are_marked(tmp_path):
    root = _root(tmp_path)
    run = _run(root)
    _emit(run, _row("p1", "What is 2+3?", "5"), group=0, solved=4)

    class Boom:
        name = "boom"

        async def complete(self, prompt):
            return _reply("What is (2+3)^2?", "25")

    class BadSolver:
        async def solve(self, problem, n):
            raise RuntimeError("solver down")

    asyncio.run(_loop(root, Boom(), BadSolver()).serve(1, 0, once=True))
    (rd,) = root.evolution.task("p1").rewrite_dirs()
    assert json.loads(rd.meta.read_text())["status"] == "failed"

    # A loop killed mid-rewrite leaves status "running"; the next loop marks it.
    meta = json.loads(rd.meta.read_text())
    layout.write_json_atomic(rd.meta, {**meta, "status": "running"})
    asyncio.run(_loop(root, Boom(), BadSolver()).serve(1, 0, once=True))
    assert json.loads(rd.meta.read_text())["status"] == "interrupted"
    assert json.loads(root.evolution.status.read_text())["failed"] == 1


@pytest.mark.parametrize(
    "text,ok",
    [
        (
            _reply("P", "\\boxed{12}"),
            {"problem": "P", "answer": "12", "change": "adds a step"},
        ),
        ("<problem>P</problem><answer>3</answer>", None),
        ("nothing", None),
    ],
)
def test_parse_author(text, ok):
    assert author_mod.parse_author(text) == ok


# --------------------------------------------------------------------------- trainer re-reads the mix


def test_trainer_rereads_live_mix(tmp_path):
    root = _root(tmp_path)
    run = _run(root)
    mix = train_mod.LiveMix(root, run, seed=0)
    assert mix.refresh()["event"] == "boot" and mix.version == 1
    assert mix.refresh() is None  # unchanged version: nothing re-read
    first = mix.take(2)
    rest = [
        r["label"]
        for r in mix.rows.values()
        if r["label"] not in {x["label"] for x in first}
    ]

    # The author publishes a rewrite of the problem not yet served this epoch.
    rows = data.read_rows(root.mix.live)
    new = [
        data.dumps(
            _row(r["label"], "rewritten", "1", rev=1) if r["label"] == rest[0] else r
        )
        for r in rows
    ]
    assert layout.write_mix(root.mix.live, new)[0] == 2

    rec = mix.refresh()
    assert (
        rec["event"] == "reload"
        and rec["version"] == 2
        and rec["replaced_labels"] == rest
    )
    (served,) = mix.take(1)
    assert (
        served["label"] == rest[0]
        and served["prompt"] == "rewritten"
        and served["metadata"]["rev"] == 1
    )
    log = layout.read_jsonl(run.mix_versions)
    assert [x["event"] for x in log] == ["boot", "reload"] and log[1]["replaced"] == 1


def test_training_samples_advantage():
    pytest.importorskip("torch")
    pytest.importorskip("tml_renderers")
    from examples.math_tinker_free.model import Chat

    row = _row("p1", "What is 2+3?", "5")
    atts = [
        Attempt([5, 6], [-0.1, -0.2], "\\boxed{5}", 0, "stop"),
        Attempt([7], [-0.3], "\\boxed{4}", 0, "stop"),
    ]
    g = train_mod.Group(row, 0, atts, [1.0, 0.0])
    s1, s2 = train_mod.training_samples([g], Chat(), 0)
    n = len(s1.token_ids) - 2
    assert s1.advantage[n:] == [0.5, 0.5] and s2.advantage[-1] == -0.5
    assert s1.loss_mask[:n] == [False] * n and s1.logprobs[n:] == [-0.1, -0.2]


def test_dry_runs_make_no_tinker_calls(tmp_path, monkeypatch, capsys):
    tinker = pytest.importorskip("tinker")
    pytest.importorskip("tml_renderers")
    pytest.importorskip("torch")

    def refuse(*a, **k):
        raise AssertionError("a dry run reached Tinker")

    monkeypatch.setattr(tinker, "ServiceClient", refuse)
    root = _root(tmp_path)
    (root.data / "evalsets").mkdir(parents=True, exist_ok=True)
    (root.data / "evalsets" / "heldout.jsonl").write_text(
        data.dumps(_row("e1", "1+1?", "2")) + "\n"
    )
    got = train_mod.dry_run(
        train_mod.parse_args(
            ["--base", str(root.path), "--dry-run", "--groups", "2", "--k", "4"]
        )
    )
    assert got["tinker_calls"] == 0 and got["mix_rows"] == 3 and got["eval_rows"] == 1
    assert got["fake_group_kinds"] == ["mixed", "mixed"] and got["datums"] == 8
    capsys.readouterr()
    run = _run(root)
    _emit(run, _row("p1", "What is 2+3?", "5"), group=0, solved=4)
    author_mod.main(["--base", str(root.path), "--dry-run"])
    out = json.loads(capsys.readouterr().out)
    assert out["model_calls"] == 0 and out["pending"] == [f"{run.name}/p1--g0"]


# --------------------------------------------------------------------------- resume and report


def _fake_run(root, name, resumed_from=None, steps=(), state_step=None, final=False):
    run = root.run(name)
    run.trainer.mkdir(parents=True, exist_ok=True)
    layout.write_json_atomic(
        run.launch_json, {"run": name, "resumed_from": resumed_from}
    )
    for s in steps:
        layout.append_jsonl(
            run.trainer / "steps.jsonl",
            {
                "step": s,
                "mix_version": 1,
                "mixed": s,
                "all_solved": 1,
                "all_failed": 0,
                "finish": {"stop": 7, "length": 1},
                "rewrites_trained": [],
                "run": name,
            },
        )
    if state_step is not None:
        layout.write_json_atomic(
            run.trainer / "state.json",
            {"step": state_step, "state_path": f"tinker://{name}"},
        )
    if final:
        layout.write_json_atomic(run.trainer / "final.json", {"steps": 3})
    return run


def test_live_mix_order_survives_a_resume(tmp_path):
    root = _root(tmp_path)
    a = train_mod.LiveMix(root, _run(root), seed=7)
    a.refresh()
    a.take(1)
    saved = json.loads(json.dumps(a.state()))  # through state.json
    want = [r["label"] for r in a.take(5)]

    b = train_mod.LiveMix(root, _run(root), seed=123)
    b.refresh()
    b.restore(saved)
    assert [r["label"] for r in b.take(5)] == want


def test_resume_picks_the_unfinished_run_and_report_dedups_steps(tmp_path):
    from examples.math_tinker_free import report as report_mod

    root = _root(tmp_path)
    first, empty, last = (f"math-inkling--20260101-0{h}0000Z" for h in (0, 1, 2))
    assert train_mod.unfinished_run(root) is None
    _fake_run(root, first, steps=[0, 1, 2], state_step=1)  # died saving after step 2
    run, state = train_mod.unfinished_run(root)
    assert run.name == first and state["step"] == 1

    # A resume that died before its first step saved nothing: resume from the first again.
    _fake_run(root, empty, resumed_from=first)
    assert train_mod.unfinished_run(root)[0].name == first

    _fake_run(root, last, resumed_from=first, steps=[2, 3], state_step=3, final=True)
    assert train_mod.unfinished_run(root) is None
    got = report_mod.load(root.path)
    assert got["runs"] == [first, last]
    assert sorted(got["steps"]) == [0, 1, 2, 3]
    assert got["steps"][2]["run"] == last  # the run that completed step 2
    assert "| 2 | 2 | 1 | 0 | 7/1 | 0 |" in report_mod.report(
        [root.path], markdown=True
    )


def test_author_exits_once_training_finished(tmp_path):
    root = _root(tmp_path)
    run = _run(root)
    _emit(run, _row("p1", "What is 2+3?", "5"), group=0, solved=4)
    loop = _loop(
        root,
        FakeAuthor([_reply("What is (2+3)^2?", "25")]),
        FakeSolver([["25", "25", "24", "1"]]),
    )
    assert not loop.training_finished()
    layout.write_json_atomic(run.trainer / "final.json", {"steps": 1})
    # Not --once: it returns only because training is over, after the rewrite in flight.
    asyncio.run(
        asyncio.wait_for(loop.serve(1, 0.01, once=False, exit_when_trained=True), 10)
    )
    meta = json.loads(root.evolution.task("p1").rewrite_dirs()[0].meta.read_text())
    assert meta["status"] == "accepted"


def test_run_sh_help_and_missing_key_guard(tmp_path):
    import os
    import subprocess

    script = Path(__file__).with_name("run.sh")
    help_res = subprocess.run(
        ["bash", str(script), "--help"], capture_output=True, text=True, check=False
    )
    assert help_res.returncode == 0
    assert "--smoke" in help_res.stdout and "--dry-run" in help_res.stdout

    env = {k: v for k, v in os.environ.items() if k != "TINKER_API_KEY"}
    res = subprocess.run(
        ["bash", str(script), "--detach", "--base", str(tmp_path / "r")],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 1
    assert "TINKER_API_KEY is not set" in res.stderr


def test_run_sh_dry_run_dispatches_single_arm_without_prepare(tmp_path):
    import os
    import stat
    import subprocess

    root = _root(tmp_path)
    recorded = tmp_path / "calls.jsonl"
    fake_py = tmp_path / "fake_python.py"
    fake_py.write_text(
        "#!/usr/bin/env python3\n"
        "import json, sys\n"
        f"with open({str(recorded)!r}, 'a') as f:\n"
        "    f.write(json.dumps(sys.argv[1:]) + '\\n')\n"
    )
    fake_py.chmod(fake_py.stat().st_mode | stat.S_IXUSR)

    script = Path(__file__).with_name("run.sh")
    env = {k: v for k, v in os.environ.items() if k != "TINKER_API_KEY"}
    env["PY"] = str(fake_py)

    res = subprocess.run(
        [
            "bash",
            str(script),
            "--smoke",
            "--dry-run",
            "--base",
            str(root.path),
            "--steps",
            "2",
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, res.stderr
    calls = [json.loads(line) for line in recorded.read_text().splitlines()]
    assert len(calls) == 2
    assert calls[0][:2] == ["-m", "examples.math_tinker_free.train"]
    assert "--dry-run" in calls[0] and "--max-tokens" in calls[0] and "8192" in calls[0]
    assert calls[0][-3:] == ["--steps", "2", "--dry-run"]
    assert calls[1][:2] == ["-m", "examples.math_tinker_free.author"]
    assert "--dry-run" in calls[1] and "--concurrency" in calls[1]

    # A brand-new --base directory auto-runs prepare before train/author.
    recorded.unlink()
    fresh = tmp_path / "fresh-root"
    res2 = subprocess.run(
        ["bash", str(script), "--dry-run", "--base", str(fresh)],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res2.returncode == 0, res2.stderr
    calls2 = [json.loads(line) for line in recorded.read_text().splitlines()]
    assert len(calls2) == 3
    assert calls2[0] == ["-m", "examples.math_tinker_free.prepare", "roots", str(fresh)]
    assert calls2[1][:2] == ["-m", "examples.math_tinker_free.train"]
    assert calls2[2][:2] == ["-m", "examples.math_tinker_free.author"]
