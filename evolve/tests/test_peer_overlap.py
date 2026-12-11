# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""EVOLVE_PEER_OVERLAP=record: overlap between the text a rewrite added and
the peers/horizon memory staged for its author; record only, off by default."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import check_peer_overlap as po  # noqa: E402

PEER = "run the parser with --strict and compare the checksum column against the manifest before writing any output file"


def _pkg(root: Path, instruction: str) -> Path:
    (root / "environment").mkdir(parents=True)
    (root / "instruction.md").write_text(instruction)
    (root / "environment" / "data.bin").write_bytes(b"\x00\x01")
    return root


def _traces(root: Path) -> Path:
    (root / "peers" / "peer-1").mkdir(parents=True)
    (root / "peers" / "peer-1" / "solved.md").write_text(f"## turn 1\n{PEER}\n")
    return root


def test_copied_peer_text_is_recorded(tmp_path):
    parent = _pkg(tmp_path / "r0", "Fix the report.\n")
    pkg = _pkg(tmp_path / "r1", f"Fix the report.\nHint: {PEER}.\n")
    v = po.check(pkg, parent, _traces(tmp_path / "traces"))
    assert v["ok"] and v["shingle_overlap"] > 0.8 and v["longest_run_words"] >= 15


def test_unrelated_added_text_has_no_overlap(tmp_path):
    parent = _pkg(tmp_path / "r0", "Fix the report.\n")
    pkg = _pkg(tmp_path / "r1", "Fix the report.\nThe totals row must count refunds once, after currency conversion, per invoice.\n")
    v = po.check(pkg, parent, _traces(tmp_path / "traces"))
    assert v["ok"] and v["shingle_overlap"] == 0 and v["longest_run"] == ""


def test_no_memory_staged_is_skipped(tmp_path):
    parent = _pkg(tmp_path / "r0", "a\n")
    pkg = _pkg(tmp_path / "r1", "a\nb c d e f g h i j k\n")
    assert po.check(pkg, parent, tmp_path / "none") == {"ok": True, "skipped": "no_memory"}


def test_off_by_default(monkeypatch):
    monkeypatch.delenv("EVOLVE_PEER_OVERLAP", raising=False)
    assert po.mode() == ""
    monkeypatch.setenv("EVOLVE_PEER_OVERLAP", "record")
    assert po.mode() == "record"


def test_staged_traces_inside_the_package_are_not_added_text(tmp_path):
    # The workspace package carries staged traces that publish leaves behind:
    # a one-line rewrite must not count them as added text that matches the memory.
    parent = _pkg(tmp_path / "r0", "Fix the report.\n")
    pkg = _pkg(tmp_path / "r1", "Fix the report.\nThe totals row must count refunds once, after currency conversion, per invoice.\n")
    _traces(pkg / "traces")
    (pkg / "traces" / "peers.json").write_text('{"peers": [{"dir": "traces/peers/peer-1"}]}\n')
    v = po.check(pkg, parent, _traces(tmp_path / "traces"))
    assert v["ok"] and v["shingle_overlap"] == 0 and v["added_words"] < 20
