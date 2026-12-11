# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""EVOLVE_HARDER_TRAP_GATE (TRP2; default off): the trap-record format block and checker, and
EVOLVE_KEEP_RUN's copy of run/."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import evolve_ondella as eo  # noqa: E402
import rewriter_v2new as v2  # noqa: E402
import test_harder_escalate as he  # noqa: E402

GOOD = """# trap
## Shortcut
All passing attempts read the totals from summary.csv instead of recomputing them from the raw rows.
## Attempts
- attempt-01.jsonl: `cat summary.csv`
- attempt-02.jsonl: `head summary.csv`
- attempt-03.jsonl: `python -c 'import csv'`
## Replay
- attempt-01.jsonl: `cat summary.csv` -> total 1043; rejected by test_total
- attempt-02.jsonl: `head summary.csv` -> total 1043; rejected by test_total
- attempt-03.jsonl: `python agg.py` -> 1043.0; rejected by test_total (AssertionError)
"""


def _pkg(tmp_path: Path, text: str | None) -> Path:
    pkg = tmp_path / "rw" / "package"
    (pkg / "run").mkdir(parents=True)
    if text is not None:
        (pkg / "run" / "trap.md").write_text(text)
    return pkg


def test_complete_record_passes(tmp_path):
    traces = he._traces(tmp_path, 1.0).traces
    assert v2._trap_problems(_pkg(tmp_path, GOOD), traces) == []


def test_missing_and_incomplete(tmp_path):
    traces = he._traces(tmp_path, 1.0).traces
    assert v2._trap_problems(_pkg(tmp_path / "a", None), traces) == ["run/trap.md does not exist"]
    assert "no '## Replay' section" in v2._trap_problems(_pkg(tmp_path / "b", GOOD.split("## Replay")[0]), traces)
    two = GOOD.replace("- attempt-03.jsonl: `python -c 'import csv'`\n", "")
    assert any("need 3" in p for p in v2._trap_problems(_pkg(tmp_path / "c", two), traces))
    err = GOOD.replace("-> 1043.0; rejected", "-> Traceback: KeyError; rejected")
    assert any("records an error" in p for p in v2._trap_problems(_pkg(tmp_path / "d", err), traces))
    nocmd = GOOD.replace("- attempt-02.jsonl: `head summary.csv` -> total 1043", "- attempt-02.jsonl: ran it")
    assert any("attempt-02" in p for p in v2._trap_problems(_pkg(tmp_path / "e", nocmd), traces))
    short = GOOD.replace("All passing attempts read the totals from summary.csv instead of recomputing them from the raw rows.", "csv")
    assert any("Shortcut" in p for p in v2._trap_problems(_pkg(tmp_path / "f", short), traces))


def test_failing_attempts_do_not_count(tmp_path):
    assert v2._trap_need(he._traces(tmp_path, 0.0).traces) == 0


def test_format_block_only_with_gate(tmp_path, monkeypatch):
    monkeypatch.setenv("EVOLVE_REWRITER", "opus_short")
    for f in ("EVOLVE_HARDER_TRAP_GATE", "EVOLVE_HARDER_ESCALATE"):
        monkeypatch.delenv(f, raising=False)
    monkeypatch.setenv("EVOLVE_HARDER_TRAP", "1")
    hrw = he._traces(tmp_path / "h", 1.0)
    off = v2._job_prompt(hrw, dict(he.TASK), "harder", 12, 12, 600, he.FMAP)
    monkeypatch.setenv("EVOLVE_HARDER_TRAP_GATE", "1")
    on = v2._job_prompt(hrw, dict(he.TASK), "harder", 12, 12, 600, he.FMAP)
    assert on.replace(v2._TRAP_FORMAT.format(need=3), "") == off and on.count("TRAP RECORD") == 1
    monkeypatch.setenv("EVOLVE_HARDER_TRAP", "0")
    assert "TRAP RECORD" not in v2._job_prompt(hrw, dict(he.TASK), "harder", 12, 12, 600, he.FMAP)


def test_keep_run(tmp_path, monkeypatch):
    pkg = _pkg(tmp_path, GOOD)
    (pkg / "run" / "big.bin").write_bytes(b"x" * ((1 << 20) + 1))
    rw = SimpleNamespace(package=pkg, path=pkg.parent)
    monkeypatch.delenv("EVOLVE_KEEP_RUN", raising=False)
    v2._keep_run(rw)
    assert not (pkg.parent / "run-kept").exists()
    monkeypatch.setenv("EVOLVE_KEEP_RUN", "1")
    v2._keep_run(rw)
    assert (pkg.parent / "run-kept" / "trap.md").read_text() == GOOD
    assert not (pkg.parent / "run-kept" / "big.bin").exists()


def test_flags_logged():
    assert {"EVOLVE_HARDER_TRAP_GATE", "EVOLVE_KEEP_RUN"} <= set(eo.REWRITER_FLAGS)
