# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""XLQ1/XLQ0 (default off): EVOLVE_HARDER_CLASS_K puts the class paragraph and run/class.md before
the cross-check block, adds the Q/S/L/D rules, skips G1/G2 and accepts measured evidence in N2 for those classes, and
lets L/D grow the reference solution by EVOLVE_HARDER_LD_MAX_ADDED; EVOLVE_HARDER_ASSIGN_CLASS fixes Q or L/D per task."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import agent_sandbox as sb  # noqa: E402
import evolve_ondella as eo  # noqa: E402
import rewriter_v2new as v2  # noqa: E402
import test_harder_escalate as he  # noqa: E402
import test_xck as tx  # noqa: E402

XNKA = {"EVOLVE_HARDER_CROSSCHECK": "1", "EVOLVE_SCRIPT_GATE": "1", "EVOLVE_HARDER_XCK_CALIB": "1", "EVOLVE_HARDER_XCK_NOTICE": "1"}
TBC = {**XNKA, "EVOLVE_HARDER_TB_CLASSES": "1"}
K = {**TBC, "EVOLVE_HARDER_CLASS_K": "1"}
FLAGS = ("EVOLVE_HARDER_TB_CLASSES", "EVOLVE_HARDER_CLASS_K", "EVOLVE_HARDER_ASSIGN_CLASS", "EVOLVE_HARDER_LD_MAX_ADDED",
         "EVOLVE_HARDER_XCK_CALIB", "EVOLVE_HARDER_XCK_NOTICE")


def _prompt(tmp_path, monkeypatch, env, job="harder"):
    for k in FLAGS:
        monkeypatch.delenv(k, raising=False)
    tx._clean(monkeypatch, **env)
    rw = he._traces(tmp_path / job, 1.0 if job == "harder" else 0.0)
    return v2._job_prompt(rw, dict(he.TASK), job, 12 if job == "harder" else 0, 12, 600, he.FMAP)


def test_default_off(monkeypatch):
    for k in FLAGS:
        monkeypatch.delenv(k, raising=False)
    assert not v2._harder_class_k() and not v2._harder_assign_class()


def test_off_prompt_is_tb_classes_prompt(tmp_path, monkeypatch):
    a = _prompt(tmp_path / "a", monkeypatch, TBC)
    b = _prompt(tmp_path / "b", monkeypatch, {**TBC, "EVOLVE_HARDER_CLASS_K": "0"})
    assert a == b


def test_on_reorders_and_adds_rules(tmp_path, monkeypatch):
    off = _prompt(tmp_path / "a", monkeypatch, TBC)
    on = _prompt(tmp_path / "b", monkeypatch, K)
    cls = on.index(v2._TB_CLASSES)
    assert cls < on.index("CROSS-CHECK, NOT A VISIBLE FAILURE") < on.index("IF YOUR CLASS IS Q, S, L OR D")
    assert on.index(v2._CLASS_FIRST) == cls + len(v2._TB_CLASSES)
    assert "a shadowed config or" in off and "a shadowed config or" not in on
    assert "40 non-comment lines" in on and "ASSIGNED CLASS" not in on
    # nothing else of the TB-classes prompt is lost
    for line in off.splitlines():
        if line.strip() and "shadowed config" not in line and line.strip() != "executable, a leftover service or process; or (b) a two-step chain where fixing the first visible problem":
            assert line in on, line


def test_easier_unchanged(tmp_path, monkeypatch):
    assert _prompt(tmp_path / "a", monkeypatch, TBC, "easier") == _prompt(tmp_path / "b", monkeypatch, K, "easier")


def test_assigned_class(tmp_path, monkeypatch):
    on = _prompt(tmp_path / "a", monkeypatch, {**K, "EVOLVE_HARDER_ASSIGN_CLASS": "1"})
    assert "ASSIGNED CLASS: Q." in on or "ASSIGNED CLASS: L/D." in on
    assert v2.assigned_class("t1") == v2.assigned_class("t1")
    got = {v2.assigned_class(f"task_{i}") for i in range(40)}
    assert got == {"Q", "L/D"}


def test_requires(tmp_path, monkeypatch):
    for k in FLAGS:
        monkeypatch.delenv(k, raising=False)
    with pytest.raises(ValueError, match="EVOLVE_HARDER_CLASS_K"):
        tx._evolve(tmp_path / "a", monkeypatch, "harder", {**XNKA, "EVOLVE_HARDER_CLASS_K": "1"})
    for k in FLAGS:
        monkeypatch.delenv(k, raising=False)
    with pytest.raises(ValueError, match="EVOLVE_HARDER_ASSIGN_CLASS"):
        tx._evolve(tmp_path / "b", monkeypatch, "harder", {**TBC, "EVOLVE_HARDER_ASSIGN_CLASS": "1"})


def _pkg(tmp_path, chosen, change_cls=None, lines=None):
    pkg = tmp_path / "pkg"; (pkg / "run").mkdir(parents=True)
    rows = lines if lines is not None else [f"- {c}: infeasible -- reason" for c in ("K", "S", "E", "G", "C", "Q", "L/D", "P")]
    (pkg / "run" / "class.md").write_text("\n".join(rows + ([f"Chosen: {chosen}"] if chosen else [])) + "\n")
    (pkg / "run" / "change.json").write_text(json.dumps({"class": change_cls or chosen or ""}))
    return pkg


def test_class_gate(tmp_path):
    assert v2._class_hits(_pkg(tmp_path / "a", "Q"), {"class": "Q"}) == []
    assert any("change.json says class E" in h for h in v2._class_hits(_pkg(tmp_path / "b", "Q", "E"), {"class": "E"}))
    assert any("Chosen" in h for h in v2._class_hits(_pkg(tmp_path / "c", None, "E"), {"class": "E"}))
    assert any("no feasible|infeasible line for: P" in h
               for h in v2._class_hits(_pkg(tmp_path / "d", "E", lines=["- K: feasible -- x", "- S: feasible -- x", "- E: feasible -- x",
                                                                        "- G: feasible -- x", "- C: feasible -- x", "- Q: feasible -- x",
                                                                        "- L/D: feasible -- x"]), {"class": "E"}))
    nopkg = tmp_path / "e"; (nopkg / "run").mkdir(parents=True)
    assert v2._class_hits(nopkg, {}) == ["K1: run/class.md does not exist"]


def test_n2_accepts_measured_only_for_stated(tmp_path):
    pkg = tmp_path / "p"; (pkg / "run").mkdir(parents=True)
    rows = [f"- attempt-0{i}.jsonl: `./measure.sh` -> fails: {'yes' if i < 5 else 'no'} (measured 0.81, target 0.90); grade 1"
            for i in range(1, 9)]
    (pkg / "run" / "expose.md").write_text("\n".join(rows + ["k = 6"]) + "\n")
    assert not any(h.startswith("N2") for h in v2._xck_notice_hits(pkg, measured=True))
    assert any(h.startswith("N2") for h in v2._xck_notice_hits(pkg))


def test_ld_size_cap(tmp_path, monkeypatch):
    pkg = _pkg(tmp_path, "L")
    seed = {"solution_lines": 20, "verifier_asserts": 5}
    monkeypatch.delenv("EVOLVE_HARDER_CLASS_K", raising=False)
    assert sb._ld_caps(pkg, seed) == seed
    monkeypatch.setenv("EVOLVE_HARDER_CLASS_K", "1")
    assert sb._ld_caps(pkg, seed)["max_added"] == 40
    assert sb._ld_caps(_pkg(tmp_path / "q", "Q"), seed) == seed


def test_flags_logged():
    for k in ("EVOLVE_HARDER_CLASS_K", "EVOLVE_HARDER_ASSIGN_CLASS", "EVOLVE_HARDER_LD_MAX_ADDED"):
        assert k in eo.REWRITER_FLAGS
