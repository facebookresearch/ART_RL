# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""EVOLVE_HARDER_REPLAY_REPAIR (opus_short loop; default off): the student's own passing
attempts are replayed on a harder rewrite; all still passing means the change missed the student's path."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import grader_replay  # noqa: E402
import rewriter_v2new as v2  # noqa: E402


def _traces(tmp_path, rewards, infra=()):
    t = tmp_path / "traces"
    t.mkdir()
    for i, r in enumerate(rewards):
        (t / f"attempt-{i:02d}.jsonl").write_text(json.dumps({"reward": r, "infra_failed": i in infra}) + "\n"
                                                  + json.dumps({"turn": 1, "keystrokes": ["ls\n"]}) + "\n")
    return t


def test_off_by_default(monkeypatch):
    monkeypatch.delenv("EVOLVE_HARDER_REPLAY_REPAIR", raising=False)
    assert not v2._harder_replay_repair()


def test_only_scored_passing_attempts_are_replayed(tmp_path):
    t = _traces(tmp_path, [1.0, 0.0, 1.0, 1.0], infra={3})
    assert [p.name for p in v2._passing_attempts(t)] == ["attempt-00.jsonl", "attempt-02.jsonl"]


def _rewrite(tmp_path, rewards):
    pkg = tmp_path / "rw" / "package"
    pkg.mkdir(parents=True)
    return SimpleNamespace(traces=_traces(tmp_path, rewards), package=pkg, path=tmp_path / "rw",
                           pretest=tmp_path / "rw" / "pretest.json")


def test_every_attempt_still_passing_is_not_ok(tmp_path, monkeypatch):
    seen = {}

    def fake_check(package, *, parent, original, finals, probe, scratch, resources, pretest_file, max_finals):
        seen.update(finals=[f.name for f in finals], resources=resources)
        return {"ok": True, "results": [{"kind": "final", "name": f.name, "verdict": "pass"} for f in finals]}

    monkeypatch.setattr(grader_replay, "check", fake_check)
    v = v2._harder_replay(_rewrite(tmp_path, [1.0, 1.0, 0.0]), {"_resources": {"cpu": 1}}, tmp_path, "1")
    assert seen["finals"] == ["attempt-00.jsonl", "attempt-01.jsonl"] and seen["resources"] == {"cpu": 1}
    assert v["ok"] is False and v["finals_held"] == 2 and "still pass" in v["why"]


def test_one_broken_attempt_is_ok(tmp_path, monkeypatch):
    def fake_check(package, **k):
        fs = k["finals"]
        return {"ok": False, "results": [{"kind": "final", "name": fs[0].name, "verdict": "stricter"}]
                + [{"kind": "final", "name": f.name, "verdict": "pass"} for f in fs[1:]]}

    monkeypatch.setattr(grader_replay, "check", fake_check)
    assert v2._harder_replay(_rewrite(tmp_path, [1.0, 1.0]), {}, tmp_path, "1")["ok"] is True


def test_nothing_to_replay_is_skipped(tmp_path):
    v = v2._harder_replay(_rewrite(tmp_path, [0.0, 0.0]), {}, tmp_path, "1")
    assert v["ok"] is True and "skipped" in v
