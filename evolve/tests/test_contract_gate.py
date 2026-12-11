# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""EVOLVE_EASIER_CONTRACT_AUDIT_GATED (opus_short loop; default off): the contract
audit only when the original grader has >= 10 checks or most base attempts ended at a limit."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import rewriter_v2new as v2  # noqa: E402


def _seed(tmp_path, n_checks):
    seed = tmp_path / "seed"
    (seed / "tests").mkdir(parents=True)
    (seed / "tests/test_outputs.py").write_text("".join(f"def test_c{i}():\n    assert True\n\n" for i in range(n_checks)))
    return seed


def _traces(tmp_path, ends):
    traces = tmp_path / "traces"
    traces.mkdir()
    for i, e in enumerate(ends):
        (traces / f"attempt-{i:02d}.jsonl").write_text(json.dumps({"reward": 0.0, "finish_reason": e}) + "\n"
                                                       + json.dumps({"turn": 1, "keystrokes": "ls"}) + "\n")
    return traces


def _prompts(tmp_path, monkeypatch, n_checks, ends):
    seed, traces = _seed(tmp_path, n_checks), _traces(tmp_path, ends)
    monkeypatch.setenv("EVOLVE_REWRITER", "opus_short")
    for f in ("EVOLVE_EASIER_CONTRACT_AUDIT", "EVOLVE_EASIER_CONTRACT_AUDIT_GATED"):
        monkeypatch.delenv(f, raising=False)
    rw, task = SimpleNamespace(traces=traces), {"_seed_dir": str(seed)}
    off = v2._job_prompt(rw, task, "easier", 0, 12, 600, {})
    monkeypatch.setenv("EVOLVE_EASIER_CONTRACT_AUDIT_GATED", "1")
    gated = v2._job_prompt(rw, task, "easier", 0, 12, 600, {})
    monkeypatch.delenv("EVOLVE_EASIER_CONTRACT_AUDIT_GATED")
    monkeypatch.setenv("EVOLVE_EASIER_CONTRACT_AUDIT", "1")
    always = v2._job_prompt(rw, task, "easier", 0, 12, 600, {})
    return off, gated, always


def test_a_large_grader_gets_the_audit(tmp_path, monkeypatch):
    off, gated, always = _prompts(tmp_path, monkeypatch, 12, ["submit"] * 12)
    assert "CONTRACT AUDIT" not in off and gated == always


def test_limit_bound_attempts_get_the_audit(tmp_path, monkeypatch):
    off, gated, always = _prompts(tmp_path, monkeypatch, 4, ["hit_context_limit"] * 8 + ["submit"] * 4)
    assert gated == always and "CONTRACT AUDIT" in gated


def test_a_small_grader_with_wrong_answers_gets_nothing(tmp_path, monkeypatch):
    off, gated, always = _prompts(tmp_path, monkeypatch, 4, ["hit_context_limit"] * 7 + ["submit"] * 5)
    assert gated == off and "CONTRACT AUDIT" in always
