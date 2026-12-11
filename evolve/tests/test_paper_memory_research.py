# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""EVOLVE_HIER_MEMORY (horizon + vertical teacher memory), EVOLVE_HORIZON_ROOTS, EVOLVE_PEER_RUN and
EVOLVE_DEEP_RESEARCH (opus_short loop; default off): with every switch off the job prompt is
unchanged; on, it names what was staged."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import evolve_ondella as od  # noqa: E402
import peer_context as pc  # noqa: E402
import rewriter_v2new as v2  # noqa: E402
from tmax import layout, rollout_record  # noqa: E402

FLAGS = ("EVOLVE_HIER_MEMORY", "EVOLVE_DEEP_RESEARCH", "EVOLVE_HORIZON_ROOTS", "EVOLVE_PEER_RUN",
         "EVOLVE_PEER_MAX_GROUP", "EVOLVE_HARDER_TARGET")
RUN = "static-9b--20261030-000000Z"


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.setenv("EVOLVE_REWRITER", "opus_short")
    for f in FLAGS:
        monkeypatch.delenv(f, raising=False)
    pc._cache.clear()
    pc._index.clear()
    pc._live.clear()


def _traces(tmp_path, reward):
    traces = tmp_path / "traces"
    traces.mkdir()
    for i in range(12):
        (traces / f"attempt-{i:02d}.jsonl").write_text(
            json.dumps({"reward": reward, "finish_reason": "submitted"}) + "\n"
            + json.dumps({"turn": 1, "keystrokes": "ls", "output": ""}) + "\n")
    return SimpleNamespace(traces=traces)


def _prompt(monkeypatch, rw, job):
    if job == "easier":
        return v2._job_prompt(rw, {}, "easier", 0, 12, 600, {})
    monkeypatch.setattr(v2.ts, "size_of", lambda *a, **k: {"solution_lines": 10, "verifier_asserts": 5})
    return v2._job_prompt(rw, {"solve_sh": "", "test_state_py": ""}, "harder", 12, 12, 600,
                          {"test_state_py": "tests/test_outputs.py", "solve_sh": "solution/solve.sh"})


def _stage_memory(traces):
    (traces / "history").mkdir()
    (traces / "history" / "summary.md").write_text("# Earlier rewrites\n")
    (traces / "history" / "index.jsonl").write_text('{"rewrite": "a"}\n{"rewrite": "b"}\n')
    (traces / "horizon").mkdir()
    (traces / "horizon" / "index.json").write_text(json.dumps({"roots": [
        {"root": "/r/1030c", "dir": "traces/horizon/root-1", "rewrites": 3, "same_original": True}]}))
    (traces / "peers").mkdir()
    (traces / "peers" / "index.json").write_text(json.dumps({"root": "/r", "peers": [
        {"task": "p1", "solved": 5, "total": 12, "dir": "traces/peers/peer-1"}]}))


@pytest.mark.parametrize("job,reward", [("easier", 0.0), ("harder", 1.0)])
def test_memory_names_what_was_staged_and_replaces_the_history_line(tmp_path, monkeypatch, job, reward):
    rw = _traces(tmp_path, reward)
    _stage_memory(rw.traces)
    off = _prompt(monkeypatch, rw, job)
    assert v2._HISTORY in off and "MEMORY" not in off
    monkeypatch.setenv("EVOLVE_HIER_MEMORY", "1")
    on = _prompt(monkeypatch, rw, job)
    assert v2._HISTORY not in on
    assert on == off.replace(v2._HISTORY, v2._memory_job(rw.traces))
    assert "traces/history/summary.md: 2 earlier rewrites" in on
    assert "traces/horizon/root-1/summary.md: 3 rewrites of this task in an earlier run, from the same original" in on
    assert "traces/peers/peer-1/: another task, solved 5 of 12" in on
    assert "run/memory.md" in on and "the decisive step stays the student's" in on


def test_memory_with_nothing_staged_says_so(tmp_path, monkeypatch):
    rw = _traces(tmp_path, 0.0)
    off = _prompt(monkeypatch, rw, "easier")
    monkeypatch.setenv("EVOLVE_HIER_MEMORY", "1")
    on = _prompt(monkeypatch, rw, "easier")
    assert "- none: this is the task's first rewrite." in on and "- none staged." in on
    assert on.replace(v2._memory_job(rw.traces), "", 1) == off


@pytest.mark.parametrize("job,reward", [("easier", 0.0), ("harder", 1.0)])
def test_research_adds_only_its_own_direction(tmp_path, monkeypatch, job, reward):
    rw = _traces(tmp_path, reward)
    off = _prompt(monkeypatch, rw, job)
    monkeypatch.setenv("EVOLVE_DEEP_RESEARCH", "1")
    on = _prompt(monkeypatch, rw, job)
    other = "easier" if job == "harder" else "harder"
    assert v2._RESEARCH[job] in on and v2._RESEARCH[other] not in on
    assert on.replace(v2._RESEARCH[job], "", 1) == off


def test_research_rewrites_the_obscure_rule_of_the_opus_short_role():
    role = v2.OPUS_SHORT_SPEC.read_text()
    assert role.count(v2._OBSCURE_RULE) == 1
    assert v2._OBSCURE_RULE_RESEARCH not in role


def _group(run_dir, task, group, solved, total=12):
    run = layout.Run(run_dir)
    for i in range(total):
        rollout_record.write_record(
            run.rollout_record(task, group, i),
            {"task": task, "rev": 0, "run": run_dir.name, "group": group, "rollout": i,
             "reward": 1.0 if i < solved else 0.0, "agent": "terminus"},
            [{"turn": 1, "keystrokes": [f"echo {task}-{i}\n"], "output": ""}])


def test_peer_run_takes_peers_from_the_source_run_at_or_before_the_signal(tmp_path, monkeypatch):
    bench = layout.Root(tmp_path / "bench")
    src = layout.Root(tmp_path / "src")
    run_dir = src.run(RUN).path
    _group(run_dir, "self", 40, 0)
    _group(run_dir, "early", 30, 6)
    _group(run_dir, "late", 90, 6)      # after the signal: a later student
    _group(run_dir, "flat", 35, 12)     # out of band
    d = src.evolution.task("early").rev(0)
    d.mkdir(parents=True)
    (d / "instruction.md").write_text("Do early.\n")
    _group(bench.run("staged").path, "self", 40, 0)  # the bench root: signal groups only
    signal = {"run": "staged", "group": 40}
    assert pc.stage(bench, "self", tmp_path / "t0", signal) == 0
    monkeypatch.setenv("EVOLVE_PEER_RUN", str(run_dir))
    traces = tmp_path / "t1"
    assert pc.stage(bench, "self", traces, signal) == 1
    index = json.loads((traces / "peers" / "index.json").read_text())
    assert index["root"] == str(src.path)
    assert [(p["task"], p["group"]) for p in index["peers"]] == [("early", 30)]
    assert (traces / "peers" / "peer-1" / "instruction.md").read_text() == "Do early.\n"


def _source_run(tmp_path):
    src = layout.Root(tmp_path / "src")
    run_dir = src.run(RUN).path
    _group(run_dir, "early", 30, 6)
    _group(run_dir, "mid", 300, 6)
    _group(run_dir, "late", 900, 6)
    return layout.Root(tmp_path / "bench"), run_dir


def test_peer_max_group_replaces_the_signal_group_and_covers_negative_signals(tmp_path, monkeypatch):
    bench, run_dir = _source_run(tmp_path)
    monkeypatch.setenv("EVOLVE_PEER_RUN", str(run_dir))
    easier = {"run": "staged", "group": -3}   # a base k=12 measurement
    assert pc.stage(bench, "self", tmp_path / "t0", easier) == 0
    monkeypatch.setenv("EVOLVE_PEER_MAX_GROUP", "364")
    for name, signal in (("t1", easier), ("t2", {"run": "staged", "group": 40})):
        assert pc.stage(bench, "self", tmp_path / name, signal) == 2
        index = json.loads((tmp_path / name / "peers" / "index.json").read_text())["peers"]
        assert [(p["task"], p["group"]) for p in index] == [("mid", 300), ("early", 30)]


def test_peer_run_is_listed_once_per_process(tmp_path, monkeypatch):
    bench, run_dir = _source_run(tmp_path)
    calls = []
    real = pc._list_groups
    monkeypatch.setattr(pc, "_list_groups", lambda run: calls.append(run.path) or real(run))
    monkeypatch.setenv("EVOLVE_PEER_RUN", str(run_dir))
    for group in (40, 350, 1000):      # three selection keys, one listing
        pc.stage(bench, "self", tmp_path / f"t{group}", {"run": "staged", "group": group})
    assert calls == [run_dir]
    monkeypatch.delenv("EVOLVE_PEER_RUN")
    _group(bench.run("own").path, "x", 5, 6)
    pc.stage(bench, "self", tmp_path / "o1", {"run": "own", "group": 5})
    pc._cache.clear()
    pc.stage(bench, "self", tmp_path / "o2", {"run": "own", "group": 5})
    assert calls[1:] == [bench.run("own").path]  # a live run's listing is reused within its TTL


def _rewrite(task, stamp, job, status, input_rev, result_rev=None):
    rw = layout.RewriteDir(task.rewrites / f"{stamp}--{job}")
    rw.package.mkdir(parents=True)
    (rw.package / "instruction.md").write_text(f"{job} attempt\n")
    layout.write_json_atomic(rw.meta, {"job": job, "input_rev": input_rev, "result_rev": result_rev,
                                       "status": status})
    return rw


def test_horizon_stages_other_roots_and_says_whether_the_original_matches(tmp_path, monkeypatch):
    here = layout.Root(tmp_path / "bench")
    task = here.evolution.task("t")
    task.rev(0).mkdir(parents=True)
    (task.rev(0) / "instruction.md").write_text("Original.\n")
    now = layout.RewriteDir(task.rewrites / "20261111-000000Z--easier")
    now.traces.mkdir(parents=True)
    assert od._write_horizon(task, now) == 0  # no roots named

    same, other, empty = (layout.Root(tmp_path / n) for n in ("same", "other", "empty"))
    for root, text in ((same, "Original.\n"), (other, "Something else.\n")):
        t = root.evolution.task("t")
        t.rev(0).mkdir(parents=True)
        (t.rev(0) / "instruction.md").write_text(text)
        t.rev(1).mkdir(parents=True)
        (t.rev(1) / "instruction.md").write_text(text + "Hint.\n")
        _rewrite(t, "20261101-000000Z", "easier", "accepted", 0, 1)
    _rewrite(same.evolution.task("t"), "20261102-000000Z", "harder", "rejected", 1)
    monkeypatch.setenv("EVOLVE_HORIZON_ROOTS", f"{same.path}:{empty.path}:{other.path}")
    assert od._write_horizon(task, now) == 3
    index = json.loads((now.traces / "horizon" / "index.json").read_text())["roots"]
    assert [(r["dir"], r["rewrites"], r["same_original"]) for r in index] == [
        ("traces/horizon/root-1", 2, True), ("traces/horizon/root-3", 1, False)]
    assert (now.traces / "horizon" / "root-1" / "summary.md").is_file()
    assert "+Hint." in (now.traces / "horizon" / "root-1" / "20261101-000000Z--easier.diff").read_text()
    assert not (now.traces / "history").exists()  # this root's own history is untouched


def test_switches_are_off_by_default():
    assert not v2._hier_memory() and not v2._deep_research() and not od.hier_memory()
