# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""EVOLVE_NO_PEERS (memory ablation; default off): traces/peers is not staged even under
EVOLVE_HIER_MEMORY; horizon memory is untouched. Off or "0": unchanged."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import evolve_ondella as eo  # noqa: E402
import test_history_outcome_only as oo  # noqa: E402

FLAGS = (*oo.FLAGS, "EVOLVE_NO_PEERS", "EVOLVE_HISTORY_HARDER")
PEER = {"dir": "traces/peers/peer-1", "task": "p1", "group": 3, "solved": 5, "total": 12}


def _clean(monkeypatch, **env):
    for f in FLAGS:
        monkeypatch.delenv(f, raising=False)
    for k, v in env.items():
        monkeypatch.setenv(k, v)


def _fake_peers(monkeypatch):
    """peer_context.stage stand-in: writes one peer, records each call."""
    calls = []

    def stage(root, tid, traces, d):
        calls.append(tid)
        (traces / "peers" / "peer-1").mkdir(parents=True, exist_ok=True)
        (traces / "peers" / "index.json").write_text(json.dumps({"root": "<root>", "peers": [PEER]}))
        return 1

    monkeypatch.setattr(eo.peer_context, "stage", stage)
    return calls


def _stage(tmp_path, name, job="harder"):
    root, task, now, d = oo._lineage(tmp_path / name)
    eo._stage_earlier_rewrites(root, task, now, d, job=job)
    return now


def test_off_by_default(monkeypatch):
    _clean(monkeypatch)
    assert not eo.no_peers()


def test_zero_is_byte_identical_to_unset(tmp_path, monkeypatch):
    _fake_peers(monkeypatch)
    for job in ("harder", "easier"):
        _clean(monkeypatch, EVOLVE_HIER_MEMORY="1")
        ref = oo._tree(_stage(tmp_path, f"unset-{job}", job).traces)
        _clean(monkeypatch, EVOLVE_HIER_MEMORY="1", EVOLVE_NO_PEERS="0")
        assert oo._tree(_stage(tmp_path, f"zero-{job}", job).traces) == ref
        assert "peers/index.json" in ref


def test_no_peers_drops_only_peers(tmp_path, monkeypatch):
    calls = _fake_peers(monkeypatch)
    for job in ("harder", "easier"):
        _clean(monkeypatch, EVOLVE_HIER_MEMORY="1")
        ref = oo._tree(_stage(tmp_path, f"ref-{job}", job).traces)
        n_ref = len(calls)
        _clean(monkeypatch, EVOLVE_HIER_MEMORY="1", EVOLVE_NO_PEERS="1")
        got = oo._tree(_stage(tmp_path, f"np-{job}", job).traces)
        assert len(calls) == n_ref  # peer_context.stage not called
        assert not any(k.startswith("peers") for k in got)
        assert got == {k: v for k, v in ref.items() if not k.startswith("peers")}


def test_no_peers_with_no_history_stages_neither(tmp_path, monkeypatch):
    _fake_peers(monkeypatch)
    _clean(monkeypatch, EVOLVE_HIER_MEMORY="1", EVOLVE_NO_HISTORY="1", EVOLVE_NO_PEERS="1")
    now = _stage(tmp_path, "both")
    tree = oo._tree(now.traces)
    assert not any(k.startswith(("peers", "history", "horizon")) for k in tree)


def test_flag_is_logged():
    assert "EVOLVE_NO_PEERS" in eo.REWRITER_FLAGS
