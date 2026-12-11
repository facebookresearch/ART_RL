# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""EVOLVE_HARDER_REPLAY_MIN_FAIL (XLR; default off): a harder rewrite is published only when at
least the given fraction of the student's replayed passing attempts fail its tests; short of that one revision
turn with the counts, one more replay of the same attempts, and a rewrite still short is not published."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import evolve_codex as ec  # noqa: E402
import evolve_ondella as eo  # noqa: E402
import rewriter_v2new as v2  # noqa: E402
import test_rewriter_v2new as trv  # noqa: E402


def _verdict(broken: int, held: int) -> dict:
    results = ([{"kind": "final", "name": f"attempt-{i:02d}.jsonl", "verdict": "stricter"} for i in range(broken)]
               + [{"kind": "final", "name": f"attempt-{i:02d}.jsonl", "verdict": "pass"}
                  for i in range(broken, broken + held)])
    return {"results": results, "finals_broken": broken, "finals_held": held, "ok": bool(broken) or not held}


def test_need_counts_only_replays_with_a_verdict():
    assert v2._replay_need(_verdict(4, 4), 0.5) is None
    assert v2._replay_need(_verdict(3, 4), 0.5) == (7, 4)
    assert v2._replay_need(_verdict(0, 8), 0.5) == (8, 4)
    assert v2._replay_need({"ok": True, "skipped": "no passing attempts"}, 0.5) is None
    assert v2._replay_need({"ok": True, "error": "x"}, 0.5) is None


def test_off_by_default_and_bad_values_are_off(monkeypatch):
    monkeypatch.delenv("EVOLVE_HARDER_REPLAY_MIN_FAIL", raising=False)
    assert v2._replay_min_fail() == 0.0
    monkeypatch.setenv("EVOLVE_HARDER_REPLAY_MIN_FAIL", "half")
    assert v2._replay_min_fail() == 0.0
    monkeypatch.setenv("EVOLVE_HARDER_REPLAY_MIN_FAIL", "0.5")
    assert v2._replay_min_fail() == 0.5
    assert "EVOLVE_HARDER_REPLAY_MIN_FAIL" in eo.REWRITER_FLAGS


def _evolve(tmp_path, monkeypatch, verdicts, env):
    rw, sessions, _, checks, task = trv._run_v2(tmp_path, monkeypatch, "harder",
                                                change={"requirements_changed": True})
    for f in ("EVOLVE_HARDER_REPLAY_MIN_FAIL", "EVOLVE_HARDER_REPLAY_REPAIR"):
        monkeypatch.delenv(f, raising=False)
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    monkeypatch.setenv("EVOLVE_REWRITER", "v2new")
    calls = []

    def fake_replay(rewrite, task, seed, tag):
        calls.append(tag)
        return verdicts[len(calls) - 1]

    monkeypatch.setattr(v2, "_harder_replay", fake_replay)
    return ec.evolve_agentic(rw, task, "harder"), sessions, calls


ON = {"EVOLVE_HARDER_REPLAY_MIN_FAIL": "0.5"}


def test_off_runs_no_replay(tmp_path, monkeypatch):
    out, sessions, calls = _evolve(tmp_path, monkeypatch, [], {})
    assert calls == [] and [s["role"] for s in sessions] == ["author", "verifier"]
    assert "replay_short" not in out["_v2new"]["gates"]


def test_enough_failures_publish_without_a_turn(tmp_path, monkeypatch):
    out, sessions, calls = _evolve(tmp_path, monkeypatch, [_verdict(4, 4)], ON)
    assert calls == ["1"] and [s["role"] for s in sessions] == ["author", "verifier"]
    assert out["_v2new"]["gates"] == []


def test_short_gets_one_revision_then_publishes_when_fixed(tmp_path, monkeypatch):
    out, sessions, calls = _evolve(tmp_path, monkeypatch, [_verdict(2, 6), _verdict(5, 3)], ON)
    assert calls == ["1", "2"] and [s["role"] for s in sessions] == ["author", "author", "verifier"]
    msg = sessions[1]["prompt"]
    assert "only 2 of them fail; 6 still pass" in msg and "at least\n4 of these 8 must fail" in msg
    assert "attempt-02.jsonl" in msg and "attempt-00.jsonl" not in msg
    assert out["_v2new"]["gates"] == ["replay_short"]


def test_still_short_after_the_revision_is_not_published(tmp_path, monkeypatch):
    with pytest.raises(RuntimeError, match="replay k short after revision: 3 of 8"):
        _evolve(tmp_path, monkeypatch, [_verdict(0, 8), _verdict(3, 5)], ON)


def test_no_verdict_decides_nothing(tmp_path, monkeypatch):
    out, sessions, calls = _evolve(tmp_path, monkeypatch, [{"ok": True, "skipped": "no passing attempts"}], ON)
    assert calls == ["1"] and [s["role"] for s in sessions] == ["author", "verifier"]


def test_legacy_repair_is_unchanged_without_the_fraction(tmp_path, monkeypatch):
    # REPLAY_REPAIR alone: 1 of 8 failing is enough (only all-pass triggers), and nothing is refused after it.
    out, sessions, calls = _evolve(tmp_path, monkeypatch, [_verdict(1, 7)], {"EVOLVE_HARDER_REPLAY_REPAIR": "1"})
    assert calls == ["1"] and out["_v2new"]["gates"] == []
    out, sessions, calls = _evolve(tmp_path / "b", monkeypatch, [_verdict(0, 8), _verdict(0, 8)],
                                   {"EVOLVE_HARDER_REPLAY_REPAIR": "1"})
    assert calls == ["1", "2"] and out["_v2new"]["gates"] == ["replay_held"]
