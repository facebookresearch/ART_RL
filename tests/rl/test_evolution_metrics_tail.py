# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Incremental JSONL reads in evolution_metrics survive a replaced, truncated or
corrupt file, and an evolution metrics failure never ends the training loop."""

import json
import os
import types

from backbone.torchtitan.rl.controller import Controller
from tmax.evolution_metrics import (
    _JsonlTail,
    _new_lines,
)


def _line(i: int) -> str:
    return json.dumps({"signal": f"run--attempt-1/s{i}", "outcome": "accepted", "pad": "x" * 40}) + "\n"


def _replace(path, text: str) -> None:
    # Atomic replace, as the loop writes the ledger: a new inode.
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


def _signals(events):
    return [e["signal"] for e in events]


def test_appends_are_read_once(tmp_path):
    path = tmp_path / "ledger.jsonl"
    path.write_text(_line(0) + _line(1))
    tail = _JsonlTail(path, dedup=True)
    assert _signals(tail.read()) == ["run--attempt-1/s0", "run--attempt-1/s1"]
    assert tail.read() == []
    with path.open("a") as f:
        f.write(_line(2) + '{"partial": ')
    assert _signals(tail.read()) == ["run--attempt-1/s2"]
    with path.open("a") as f:
        f.write('1}\n')
    assert tail.read() == [{"partial": 1}]


def test_replaced_by_shorter_file_rereads_without_double_counting(tmp_path):
    path = tmp_path / "ledger.jsonl"
    path.write_text("".join(_line(i) for i in range(5)))
    tail = _JsonlTail(path, dedup=True)
    assert len(tail.read()) == 5
    # Compacted ledger: shorter, keeps s3 and s4, adds s5.
    _replace(path, _line(3) + _line(4) + _line(5))
    assert os.path.getsize(path) < tail.offset
    assert _signals(tail.read()) == ["run--attempt-1/s5"]
    assert tail.read() == []


def test_truncated_in_place_rereads(tmp_path):
    path = tmp_path / "ledger.jsonl"
    path.write_text("".join(_line(i) for i in range(4)))
    tail = _JsonlTail(path, dedup=True)
    assert len(tail.read()) == 4
    path.write_text(_line(9))  # same inode, size < offset
    assert _signals(tail.read()) == ["run--attempt-1/s9"]


def test_offset_inside_a_line_skips_to_the_next_line(tmp_path):
    path = tmp_path / "ledger.jsonl"
    path.write_text(_line(0) + _line(1) + _line(2))
    tail = _JsonlTail(path, dedup=False)
    tail.inode = os.stat(path).st_ino
    tail.offset = len(_line(0)) + 7  # middle of line 1
    assert _signals(tail.read()) == ["run--attempt-1/s2"]
    assert tail.offset == os.path.getsize(path)


def test_replacement_with_offset_inside_a_line_of_the_new_file(tmp_path):
    # The 18:44Z crash: same size class, new inode, old offset lands mid-line.
    path = tmp_path / "ledger.jsonl"
    path.write_text(_line(0) + _line(1))
    tail = _JsonlTail(path, dedup=True)
    tail.read()
    _replace(path, '{"signal": "run--attempt-1/s7", "outcome": "rejected", "note": "' + "y" * 300 + '"}\n')
    assert _signals(tail.read()) == ["run--attempt-1/s7"]


def test_bad_lines_are_skipped(tmp_path, caplog):
    path = tmp_path / "ledger.jsonl"
    path.write_text(_line(0) + "not json\n" + '{"signal": \n' + _line(1))
    tail = _JsonlTail(path, dedup=True)
    assert _signals(tail.read()) == ["run--attempt-1/s0", "run--attempt-1/s1"]
    assert "unparsable" in caplog.text
    events, offset = _new_lines(path, 0)
    assert _signals(events) == ["run--attempt-1/s0", "run--attempt-1/s1"]
    assert offset == os.path.getsize(path)


def test_missing_file(tmp_path):
    assert _JsonlTail(tmp_path / "nope.jsonl", dedup=True).read() == []


def test_evolution_metrics_failure_does_not_raise():
    def boom(step):
        raise json.JSONDecodeError("Expecting value", "x", 0)

    fake = types.SimpleNamespace(_evolution_metrics=boom)
    assert Controller._evolution_metrics_or_none(fake, 7) == []
    ok = types.SimpleNamespace(_evolution_metrics=lambda step: ["m"])
    assert Controller._evolution_metrics_or_none(ok, 7) == ["m"]
