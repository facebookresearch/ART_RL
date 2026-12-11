# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""EVOLVE_HARDER_RETRACT_SCAFFOLD (opus_short loop; default off): only a k/k harder signal on a revision
that descends from accepted easier rewrites gets the retract paragraph and the widened size bound; every
other prompt is unchanged."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import evolve_ondella as eo  # noqa: E402
import feedback_loop  # noqa: E402
import rewriter_v2new as v2  # noqa: E402
import task_size as ts  # noqa: E402

FLAGS = ("EVOLVE_HARDER_RETRACT_SCAFFOLD", "EVOLVE_HARDER_TWO_DECISIONS", "EVOLVE_HARDER_AIM_CALIBRATED",
         "EVOLVE_HARDER_PASS_PATH_BRIEF", "EVOLVE_HIER_MEMORY", "EVOLVE_NO_HISTORY")


def _clean(monkeypatch):
    monkeypatch.setenv("EVOLVE_REWRITER", "opus_short")
    for f in FLAGS:
        monkeypatch.delenv(f, raising=False)


class _Task:
    def __init__(self, root: Path, metas, revs=(0, 1, 2, 3)):
        self.root, self.dirs = root, []
        for n in revs:
            (root / f"r{n}").mkdir(parents=True)
        for i, m in enumerate(metas):
            d = root / "rewrites" / f"rw{i}"
            d.mkdir(parents=True)
            (d / "rewrite.json").write_text(json.dumps(m))
            self.dirs.append(SimpleNamespace(meta=d / "rewrite.json"))

    def rewrite_dirs(self):
        return self.dirs

    def rev(self, n):
        return self.root / f"r{n}"


def _acc(job, i, r):
    return {"status": "accepted", "job": job, "input_rev": i, "result_rev": r}


def test_the_case_is_k_of_k_harder_on_an_easier_lineage(tmp_path, monkeypatch):
    _clean(monkeypatch)
    t = _Task(tmp_path / "a", [_acc("easier", 0, 1), _acc("harder", 1, 2),
                               {"status": "rejected", "job": "easier", "input_rev": 2, "result_rev": 3}])
    assert eo.harder_retract_case(t, job="harder", rev=2, solved=12, total=12) is None  # flag off
    monkeypatch.setenv("EVOLVE_HARDER_RETRACT_SCAFFOLD", "1")
    assert eo.harder_retract_case(t, job="harder", rev=2, solved=12, total=12) == {
        "easier_revs": [1], "pre_easier_rev": 0}
    assert eo.harder_retract_case(t, job="harder", rev=2, solved=11, total=12) is None
    assert eo.harder_retract_case(t, job="easier", rev=2, solved=0, total=12) is None
    assert eo.harder_retract_case(t, job="harder", rev=0, solved=12, total=12) is None
    only_harder = _Task(tmp_path / "b", [_acc("harder", 0, 1), _acc("harder", 1, 2)])
    assert eo.harder_retract_case(only_harder, job="harder", rev=2, solved=12, total=12) is None
    chain = _Task(tmp_path / "c", [_acc("harder", 0, 1), _acc("easier", 1, 2), _acc("easier", 2, 3)])
    assert eo.harder_retract_case(chain, job="harder", rev=3, solved=12, total=12) == {
        "easier_revs": [3, 2], "pre_easier_rev": 1}
    monkeypatch.setenv("EVOLVE_NO_HISTORY", "1")
    assert eo.harder_retract_case(t, job="harder", rev=2, solved=12, total=12) is None


def test_prompt_changes_only_in_the_flagged_case(tmp_path, monkeypatch):
    _clean(monkeypatch)
    rw = SimpleNamespace(traces=tmp_path / "traces")
    rw.traces.mkdir()
    task = {"solve_sh": "echo hi\n", "test_state_py": "def test_a():\n    assert 1\n"}
    fmap = {"test_state_py": "tests/test_state.py", "solve_sh": "solution/solve.sh"}
    case = {**task, "_harder_retract": {"easier_revs": [2, 1], "pre_easier_rev": 0}}
    base = v2._job_prompt(rw, case, "harder", 12, 12, 600, fmap)
    monkeypatch.setenv("EVOLVE_HARDER_RETRACT_SCAFFOLD", "1")
    assert v2._job_prompt(rw, task, "harder", 12, 12, 600, fmap) == base  # flag on, not the case
    on = v2._job_prompt(rw, case, "harder", 12, 12, 600, fmap)
    paragraph = v2._RETRACT.format(easier_revs="1, 2", pre=0, attempts=12)
    assert on.replace(paragraph, "") == base and paragraph in on
    assert "traces/pre-easier/" in on and "Never keep that help" in on and "REVERTED" in on


def test_caps_cover_restoring_the_pre_easier_revision():
    cur = {"solution_lines": 10, "verifier_asserts": 6}
    pre = {"solution_lines": 25, "verifier_asserts": 4}
    caps = v2._retract_caps(cur, pre)
    assert caps == {"max_added": ts.MAX_ADDED + 15, "max_added_asserts": ts.MAX_ADDED_ASSERTS}
    assert not ts.violations({**cur, **caps}, pre, require_growth=False)
    assert v2._retract_caps({"solution_lines": None, "verifier_asserts": 6}, pre)["max_added"] == ts.MAX_ADDED


def test_signal_field_reaches_the_task():
    src = Path(feedback_loop.__file__).read_text()
    assert 'if signal.get("harder_retract"):\n            task["_harder_retract"] = signal["harder_retract"]' in src


def test_start_pre_easier_mode_parses_and_triggers(tmp_path, monkeypatch):
    _clean(monkeypatch)
    for value, mode in (("0", ""), ("1", "retract"), ("start_pre_easier", "start_pre_easier")):
        monkeypatch.setenv("EVOLVE_HARDER_RETRACT_SCAFFOLD", value)
        assert v2._retract_mode() == mode
        assert eo._harder_retract_scaffold() == bool(mode)
    monkeypatch.setenv("EVOLVE_HARDER_RETRACT_SCAFFOLD", "yes")
    import pytest
    with pytest.raises(ValueError):
        v2._retract_mode()


def test_start_pre_easier_prompt(tmp_path, monkeypatch):
    _clean(monkeypatch)
    rw = SimpleNamespace(traces=tmp_path / "traces")
    rw.traces.mkdir()
    task = {"solve_sh": "echo hi\n", "test_state_py": "def test_a():\n    assert 1\n",
            "_harder_retract": {"easier_revs": [1], "pre_easier_rev": 0}}
    fmap = {"test_state_py": "tests/test_state.py", "solve_sh": "solution/solve.sh"}
    base = v2._job_prompt(rw, task, "harder", 12, 12, 600, fmap)
    monkeypatch.setenv("EVOLVE_HARDER_RETRACT_SCAFFOLD", "start_pre_easier")
    on = v2._job_prompt(rw, task, "harder", 12, 12, 600, fmap)
    assert on.replace(v2._START_PRE_EASIER.format(easier_revs="1", pre=0, attempts=12), "") == base
    assert "RETRACT THE EARLIER HELP" not in on and "traces/current/" in on and "AT_SEED" in on


def test_start_from_pre_easier_resets_the_task_files(tmp_path):
    pkg, traces = tmp_path / "package", tmp_path / "package" / "traces"
    for root, tag in ((pkg, "current"), (traces / "pre-easier", "pre")):
        (root / "environment").mkdir(parents=True)
        (root / "tests").mkdir()
        (root / "solution").mkdir()
        (root / "instruction.md").write_text(f"{tag} statement\n")
        (root / "environment" / "Dockerfile").write_text(f"FROM {tag}\n")
        (root / "tests" / "test_state.py").write_text(f"# {tag}\n")
        (root / "solution" / "solve.sh").write_text(f"echo {tag}\n")
    (pkg / "environment" / "scaffold.py").write_text("help\n")  # added by the easier rewrite
    (pkg / "run").mkdir()
    (pkg / "run" / "seed_size.json").write_text("{}")
    v2._start_from_pre_easier(pkg, traces)
    assert (pkg / "instruction.md").read_text() == "pre statement\n"
    assert not (pkg / "environment" / "scaffold.py").exists()
    assert (pkg / "solution" / "solve.sh").read_text() == "echo pre\n"
    assert (traces / "current" / "environment" / "scaffold.py").read_text() == "help\n"
    assert (traces / "current" / "instruction.md").read_text() == "current statement\n"
    assert (pkg / "run" / "seed_size.json").exists()  # harness files untouched
