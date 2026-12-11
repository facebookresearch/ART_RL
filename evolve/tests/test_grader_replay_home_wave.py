# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""The home wave of grader_replay.check run concurrently (EVOLVE_REPLAY_HOME_CONCURRENT) or read from a cache
(EVOLVE_REPLAY_HOME_CACHE) gives the sequential path's verdicts."""

from __future__ import annotations

import json
import sys
import threading
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import grader_replay
from recorded_solution import ACTION_PATH
from tmax import rollout_record

# final j's outcome: (under the rewrite's grader, in its home package); "infra" = a probe that did not complete
OUTCOMES = {0: ("pass", None), 1: ("fail", "pass"), 2: ("fail", "fail"), 3: ("infra", None), 4: ("fail", "infra")}
EXPECTED = ["stricter", "pass", "stricter", "unreplayable", "error", "error"]  # parent_reference, then finals 0..4


def _pkg(base: Path, grader: str, solve_sh: str) -> Path:
    for rel, text in {"tests/test.sh": grader, "solution/solve.sh": solve_sh, "instruction.md": "do it\n",
                      "traces/attempt-01.jsonl": "{}\n", "run/notes.md": "x\n"}.items():
        (base / rel).parent.mkdir(parents=True, exist_ok=True)
        (base / rel).write_text(text)
    return base


def _finals(tmp_path: Path) -> list[Path]:
    out = []
    for j in OUTCOMES:
        path = tmp_path / "runs" / "run1" / "rollouts" / "tw_a" / f"g3-r{j}.jsonl"
        rollout_record.write_record(
            path, {"task": "tw_a", "rev": 0, "group": 3, "rollout": j, "reward": 1.0},
            [{"turn": 1, "keystrokes": [f"echo final{j}\n"], "output": ""},
             {"turn": 2, "keystrokes": [], "task_complete": True, "output": ""}],
        )
        out.append(path)
    return out


class Grader:
    """daytona_probe double: the staged package's tests/test.sh says which package it is, the recorded actions (or
    the reference solution) which item. ``gate`` (concurrent test) holds every rewrite probe until a home probe has
    started, which only the concurrent path can satisfy."""

    def __init__(self, gate: bool = False):
        self.calls: list[tuple[str, str]] = []
        self.lock = threading.Lock()
        self.home_started = threading.Event()
        self.gate = gate

    def __call__(self, work, *, resources=None, pretest_file=None, **_):
        work = Path(work)
        assert not (work / "traces").exists() and not (work / "run").exists()
        side = "home" if (work / "tests/test.sh").read_text() == "parent\n" else "rewrite"
        if (work / ACTION_PATH).exists():
            keys = "".join(a["keystrokes"] for a in json.loads((work / ACTION_PATH).read_text()))
            item = f"final{keys.split('final')[1][0]}" if "final" in keys else "?"
        else:
            item = "parent_reference"
        with self.lock:
            self.calls.append((side, item))
        if side == "home":
            self.home_started.set()
        elif self.gate:
            assert self.home_started.wait(10), "no home probe started while the rewrite wave ran"
        if item == "parent_reference":
            outcome = "fail" if side == "rewrite" else "pass"
        else:
            here, home = OUTCOMES[int(item[-1])]
            outcome = here if side == "rewrite" else home
        if outcome == "infra":
            return {"ok": False, "stage": "daytona_error", "why": "BadGateway"}
        return {"ok": outcome == "pass", "stage": "daytona_oracle", "reward": float(outcome == "pass")}


def _check(tmp_path: Path, probe: Grader, *, parent_test: str = "parent\n") -> dict:
    parent = _pkg(tmp_path / "parent", parent_test, "echo parent ref\n")
    rewrite = _pkg(tmp_path / "rewrite", "rewrite\n", "echo rewrite ref\n")
    return grader_replay.check(rewrite, parent=parent, original=None, finals=_finals(tmp_path), probe=probe,
                               scratch=tmp_path / "scratch")


def _verdicts(out: dict) -> dict:
    return {k: out[k] for k in ("ok", "why", "counts", "results", "finals_replayed", "references_replayed") if k in out}


def test_off_by_default_runs_the_home_wave_after_the_rewrite_wave(tmp_path, monkeypatch):
    monkeypatch.delenv(grader_replay.HOME_CONCURRENT_ENV, raising=False)
    monkeypatch.delenv(grader_replay.HOME_CACHE_ENV, raising=False)
    probe = Grader()
    out = _check(tmp_path, probe)
    assert [r["verdict"] for r in out["results"]] == EXPECTED
    sides = [side for side, _ in probe.calls]
    assert sides == ["rewrite"] * 6 + ["home"] * 4  # parent_reference, finals 1, 2, 4
    assert "home_wave" not in out and "home_cache_hits" not in out
    assert not (tmp_path / "scratch").exists()


def test_concurrent_home_wave_gives_the_sequential_verdicts(tmp_path, monkeypatch):
    monkeypatch.delenv(grader_replay.HOME_CACHE_ENV, raising=False)
    monkeypatch.delenv(grader_replay.HOME_CONCURRENT_ENV, raising=False)
    sequential = _check(tmp_path / "a", Grader())
    monkeypatch.setenv(grader_replay.HOME_CONCURRENT_ENV, "1")
    probe = Grader(gate=True)
    concurrent = _check(tmp_path / "b", probe)
    assert _verdicts(concurrent) == _verdicts(sequential)
    assert [r["verdict"] for r in concurrent["results"]] == EXPECTED
    # every item's home probe ran (6), but only the four the sequential path asks for are read
    assert sorted(item for side, item in probe.calls if side == "home") == sorted(
        ["parent_reference"] + [f"final{j}" for j in OUTCOMES])
    assert [("home" in r) for r in concurrent["results"]] == [("home" in r) for r in sequential["results"]]
    assert concurrent["home_wave"] == "concurrent"
    assert not (tmp_path / "b" / "scratch").exists()


@pytest.mark.parametrize("concurrent", ["0", "1"])
def test_home_cache_reuses_completed_home_probes(tmp_path, monkeypatch, concurrent):
    monkeypatch.setenv(grader_replay.HOME_CONCURRENT_ENV, concurrent)
    monkeypatch.setenv(grader_replay.HOME_CACHE_ENV, str(tmp_path / "cache"))
    first = _check(tmp_path / "a", Grader())
    assert first["home_cache_hits"] == 0
    probe = Grader()
    second = _check(tmp_path / "b", probe)
    assert _verdicts(second) == _verdicts(first)
    assert [r["verdict"] for r in second["results"]] == EXPECTED
    # final4's home probe did not complete, so it was not stored and runs again; the others are read
    assert second["home_cache_hits"] == (5 if concurrent == "1" else 3)
    assert ("home", "final4") in probe.calls
    assert ("home", "final1") not in probe.calls and ("home", "parent_reference") not in probe.calls


def test_home_cache_misses_when_the_home_package_changes(tmp_path, monkeypatch):
    monkeypatch.delenv(grader_replay.HOME_CONCURRENT_ENV, raising=False)
    monkeypatch.setenv(grader_replay.HOME_CACHE_ENV, str(tmp_path / "cache"))
    _check(tmp_path / "a", Grader())
    probe = Grader()
    parent = _pkg(tmp_path / "b" / "parent", "parent\n", "echo parent ref\n")
    (parent / "instruction.md").write_text("do it, differently\n")
    rewrite = _pkg(tmp_path / "b" / "rewrite", "rewrite\n", "echo rewrite ref\n")
    out = grader_replay.check(rewrite, parent=parent, original=None, finals=_finals(tmp_path / "b"), probe=probe,
                              scratch=tmp_path / "b" / "scratch")
    assert out["home_cache_hits"] == 0
    assert sum(side == "home" for side, _ in probe.calls) == 4


def test_probe_key_covers_files_modes_resources_and_pretest(tmp_path):
    work = _pkg(tmp_path / "w", "parent\n", "echo ref\n")
    base = grader_replay.probe_key(work, {"cpu": 1}, None)
    assert grader_replay.probe_key(work, {"cpu": 1}, None) == base
    assert grader_replay.probe_key(work, {"cpu": 2}, None) != base
    pretest = tmp_path / "pretest.json"
    pretest.write_text("{}")
    assert grader_replay.probe_key(work, {"cpu": 1}, pretest) != base
    (work / "solution/solve.sh").chmod(0o755)
    assert grader_replay.probe_key(work, {"cpu": 1}, None) != base
