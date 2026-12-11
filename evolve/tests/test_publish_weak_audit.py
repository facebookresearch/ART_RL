# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""EVOLVE_PUBLISH_WEAK_AUDIT (default off): the bench's blind audit on one accepted rewrite before it is
published; "record" never blocks and writes the verdict beside rewrite.json, "reject" rejects a WEAK."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import evolve_ondella as eo  # noqa: E402
import publish_weak_audit as pwa  # noqa: E402


def _pkg(root: Path, instruction: str, test: str) -> Path:
    (root / "tests").mkdir(parents=True)
    (root / "solution").mkdir()
    (root / "environment").mkdir()
    (root / "instruction.md").write_text(instruction)
    (root / "tests" / "test_outputs.py").write_text(test)
    (root / "solution" / "solve.sh").write_text("echo ok\n")
    (root / "environment" / "Dockerfile").write_text("FROM x\n")
    return root


@pytest.fixture
def three(tmp_path):
    original = _pkg(tmp_path / "secret-root" / "r0", "Do A.", "def test_a():\n    assert 1\n")
    parent = _pkg(tmp_path / "secret-root" / "r1", "Do A and B.", "def test_a():\n    assert 1\n")
    new = _pkg(tmp_path / "secret-root" / "r2", "Do A.", "def test_a():\n    assert 1\n")
    (new / "traces").mkdir()
    (new / "traces" / "record.md").write_text("history")
    return original, parent, new


def _reply(label: str) -> str:
    return json.dumps({"result": json.dumps({"label": label, "findings": [{"id": "f1", "class": label}], "notes": "n"}),
                       "total_cost_usd": 0.1})


def test_mode_is_off_by_default(monkeypatch):
    monkeypatch.delenv(pwa.ENV, raising=False)
    assert pwa.mode() == ""
    for v, want in (("0", ""), ("off", ""), ("record", "record"), ("reject", "reject"), ("reject_easier", "reject_easier"),
                    ("reject_defects", "reject_defects"), ("reject_defects_all", "reject_defects_all")):
        monkeypatch.setenv(pwa.ENV, v)
        assert pwa.mode() == want
    for v in ("yes", "reject_all", "reject_defects_ALL"):
        monkeypatch.setenv(pwa.ENV, v)
        with pytest.raises(ValueError, match="reject_defects_all"):
            pwa.mode()
    assert eo.PUBLISH_WEAK_AUDIT in ("", "record", "reject", "reject_easier", "reject_defects", "reject_defects_all")


def test_bundle_has_the_bench_layout_and_no_root_path(three, tmp_path):
    original, parent, new = three
    td = pwa.bundle(package=new, parent=parent, original=original, job="easier", out=tmp_path / "b")
    assert (td.parent / "INSTRUCTIONS.md").read_text().strip()
    assert (td / "original" / "instruction.md").read_text() == "Do A."
    v = td / "V1"
    assert (v / "package" / "instruction.md").is_file()
    assert not (v / "package" / "traces").exists()  # the author's traces are not the auditor's business
    assert (v / "direction.txt").read_text().strip() == "easier"
    # Diffs are against the seed (original/): r2 reverted r1's instruction change, so against r0 nothing differs.
    assert (v / "diff_instruction.txt").read_text() == ""
    assert not any("secret-root" in f.read_text() for f in v.glob("diff_*.txt"))


def test_bundle_diffs_every_round_against_the_seed(tmp_path):
    """Regression: r1 added a restart test, r2 changed only the environment; diffed against the input revision
    (r1) the tests diff was empty next to original/ = r0, and the auditor read the tests as the seed's."""
    original = _pkg(tmp_path / "secret-root" / "r0", "Serve it.", "def test_a():\n    assert 1\n")
    test_r1 = "def test_a():\n    assert 1\ndef test_services_recover_after_restart():\n    assert 1\n"
    parent = _pkg(tmp_path / "secret-root" / "r1", "Serve it; it must work after a restart.", test_r1)
    new = _pkg(tmp_path / "secret-root" / "r2", "Serve it; it must work after a restart.", test_r1)
    (new / "environment" / "Dockerfile").write_text("FROM x\nRUN watch_parent\n")
    td = pwa.bundle(package=new, parent=parent, original=original, job="harder", out=tmp_path / "b")
    v = td / "V1"
    assert "+def test_services_recover_after_restart" in (v / "diff_tests.txt").read_text()
    assert "+Serve it; it must work after a restart." in (v / "diff_instruction.txt").read_text()
    assert "+RUN watch_parent" in (v / "diff_environment.txt").read_text()
    assert (td / "original" / "tests" / "test_outputs.py").read_text() == "def test_a():\n    assert 1\n"


def test_audit_parses_the_label_and_records_latency(three, tmp_path, monkeypatch):
    original, parent, new = three
    td = pwa.bundle(package=new, parent=parent, original=original, job="easier", out=tmp_path / "b")
    seen = {}

    def runner(argv, prompt, cwd, env, timeout):
        seen.update(cwd=cwd, env=env, argv=argv)
        return _reply("WEAK")

    v = pwa.audit(td, runner=runner)
    assert v["label"] == "WEAK" and v["weak"] and v["findings"] == ["WEAK"]
    assert v["latency_s"] >= 0 and v["cost_usd"] == 0.1
    assert seen["cwd"] == td and set(seen["env"]) == {"PATH", "HOME", "CLAUDE_CONFIG_DIR"}
    assert "--tools" in seen["argv"] and "Read" in seen["argv"]


def test_audit_failure_is_recorded_not_raised(three, tmp_path):
    original, parent, new = three
    td = pwa.bundle(package=new, parent=parent, original=original, job="harder", out=tmp_path / "b")
    v = pwa.audit(td, runner=lambda *a: json.dumps({"result": json.dumps({"label": "MAYBE", "findings": []})}))
    assert "error" in v and "label" not in v

    def boom(*a):
        raise TimeoutError("slow")

    assert "TimeoutError" in pwa.audit(td, runner=boom)["error"]


def test_apply_rejects_only_weak_under_reject():
    for how, label, status in (("record", "WEAK", "accepted"), ("reject", "EFFECTIVE", "accepted"),
                               ("reject", "WEAK", "rejected")):
        rec = {"status": "accepted"}
        pwa.apply(rec, {"label": label, "weak": label == "WEAK", "notes": "n", "latency_s": 1.0}, how)
        assert rec["status"] == status
        assert rec["publish_weak_audit"]["mode"] == how and rec["publish_weak_audit"]["latency_s"] == 1.0
    rec = {"status": "accepted"}
    pwa.apply(rec, {"error": "x"}, "reject")
    assert rec["status"] == "accepted"


def test_record_mode_spawns_and_never_waits(three, tmp_path):
    original, parent, new = three
    calls = []
    entry = pwa.start_record(package=new, parent=parent, original=original, job="easier",
                             result_dir=tmp_path / "rw", spawn=calls.append)
    assert entry["pending"] and entry["result"] == pwa.RESULT and entry["mode"] == "record"
    assert len(calls) == 1 and calls[0][2] == "run" and calls[0][-1] == str(tmp_path / "rw" / pwa.RESULT)
    assert (Path(calls[0][3]) / "V1" / "package" / "instruction.md").is_file()


def test_detached_run_writes_the_result(three, tmp_path, monkeypatch):
    original, parent, new = three
    td = pwa.bundle(package=new, parent=parent, original=original, job="easier", out=tmp_path / "b")
    monkeypatch.setattr(pwa, "_run", lambda *a: _reply("EFFECTIVE"))
    (tmp_path / "rw").mkdir()
    out = tmp_path / "rw" / pwa.RESULT
    assert pwa._main(["x", "run", str(td), str(out)]) == 0
    got = json.loads(out.read_text())
    assert got["mode"] == "record" and got["label"] == "EFFECTIVE" and not got["weak"]
    assert not td.exists()  # the temporary bundle is cleaned up


def test_handle_wires_the_check_after_the_removal_gate():
    src = Path(eo.__file__).read_text()
    i = src.index("if TEST_REMOVAL_GATE and rec.get(\"status\") == \"accepted\":")
    j = src.index("if PUBLISH_WEAK_AUDIT and rec.get(\"status\") == \"accepted\" and not dry:")
    k = src.index("if PEER_OVERLAP and rec.get(\"status\") == \"accepted\":")
    assert i < j < k


def test_reject_easier_rejects_easier_and_records_harder():
    assert [pwa.mode_for("reject_easier", j) for j in ("easier", "harder")] == ["reject", "record"]
    for how in ("", "record", "reject"):
        assert pwa.mode_for(how, "easier") == pwa.mode_for(how, "harder") == how
    weak = {"label": "WEAK", "weak": True, "notes": "n", "latency_s": 1.0}
    rec = {"status": "accepted"}
    pwa.apply(rec, weak, pwa.mode_for("reject_easier", "easier"))
    assert rec["status"] == "rejected" and rec["stage"] == "publish_weak_audit"


def test_handle_runs_the_per_job_mode():
    src = Path(eo.__file__).read_text()
    assert "how = publish_weak_audit.mode_for(PUBLISH_WEAK_AUDIT, job)" in src
    assert 'if how == "record":' in src and "publish_weak_audit.apply(rec, verdict, how)" in src
    assert "verdict = publish_weak_audit.audit(\n                            td, keep=durable_rewrite.path" in src
    assert 'rec["publish_weak_audit"]["configured"] = PUBLISH_WEAK_AUDIT' in src


def test_reject_defects_rejects_only_leaky_or_broken():
    assert pwa.mode_for("reject_defects", "easier") == pwa.mode_for("reject_defects", "harder") == "reject_defects"
    cases = ((("WEAK", []), "accepted"), (("EFFECTIVE", []), "accepted"), (("LEAKY", []), "rejected"),
             (("BROKEN", []), "rejected"), (("WEAK", ["WEAK", "BROKEN"]), "rejected"), (("EFFECTIVE", ["LEAKY"]), "rejected"),
             (("UNFAIR", ["UNFAIR"]), "accepted"))
    for (label, findings), status in cases:
        rec = {"status": "accepted"}
        pwa.apply(rec, {"label": label, "weak": label == "WEAK", "findings": findings, "notes": "n"}, "reject_defects")
        assert rec["status"] == status, (label, findings)
        assert rec["publish_weak_audit"]["mode"] == "reject_defects" and rec["publish_weak_audit"]["label"] == label
    rec = {"status": "accepted"}
    pwa.apply(rec, {"error": "x"}, "reject_defects")  # an audit failure never rejects
    assert rec["status"] == "accepted"


def _applied(how: str, label: str, findings: list[str]) -> dict:
    rec = {"status": "accepted"}
    pwa.apply(rec, {"label": label, "weak": label == "WEAK", "findings": findings, "notes": "n"}, how)
    assert rec["publish_weak_audit"]["mode"] == how and rec["publish_weak_audit"]["label"] == label
    return rec


def test_reject_defects_all_classes_are_valid_audit_defect_labels():
    import bench_audit as ba

    expected = {"LEAKY", "BROKEN", "UNFAIR", "UNSTATED-ENVIRONMENT-TRAP"}
    assert set(pwa.DEFECTS_ALL) == expected
    assert set(pwa.DEFECTS) < set(pwa.DEFECTS_ALL) < set(ba.AUDIT_LABELS)
    assert pwa.mode_for("reject_defects_all", "easier") == pwa.mode_for("reject_defects_all", "harder") == "reject_defects_all"


def test_reject_defects_all_rejects_each_defect_as_label_or_finding():
    for cls in ("LEAKY", "BROKEN", "UNFAIR", "UNSTATED-ENVIRONMENT-TRAP"):
        for label, findings in ((cls, []), (cls, [cls]), ("EFFECTIVE", [cls]), ("WEAK", ["WEAK", cls]),
                                ("GRADER-TIGHTENING-ONLY", [cls])):
            rec = _applied("reject_defects_all", label, findings)
            assert rec["status"] == "rejected" and rec["stage"] == "publish_weak_audit", (label, findings)
            assert rec["reason"] == f"blind audit: {cls} (n)", (label, findings)


def test_reject_defects_all_publishes_weak_effective_and_grader_tightening():
    for label in ("WEAK", "EFFECTIVE", "GRADER-TIGHTENING-ONLY"):
        for findings in ([], [label], ["WEAK", "GRADER-TIGHTENING-ONLY", "SEED"]):
            rec = _applied("reject_defects_all", label, findings)
            assert rec["status"] == "accepted" and "stage" not in rec and "reason" not in rec, (label, findings)
    rec = {"status": "accepted"}
    pwa.apply(rec, {"error": "TimeoutError: slow", "model": "m", "latency_s": 900.0}, "reject_defects_all")
    assert rec == {"status": "accepted", "publish_weak_audit": {"mode": "reject_defects_all", "error": "TimeoutError: slow",
                                                                "model": "m", "latency_s": 900.0}}


def test_reject_defects_still_rejects_only_leaky_or_broken():
    for cls in ("UNFAIR", "UNSTATED-ENVIRONMENT-TRAP"):
        for label, findings in ((cls, []), (cls, [cls]), ("EFFECTIVE", [cls]), ("WEAK", ["WEAK", cls])):
            rec = _applied("reject_defects", label, findings)
            assert rec["status"] == "accepted" and "stage" not in rec, (label, findings)
    for cls in ("LEAKY", "BROKEN"):
        for label, findings in ((cls, []), ("EFFECTIVE", [cls]), ("UNFAIR", ["UNFAIR", cls])):
            rec = _applied("reject_defects", label, findings)
            assert rec["status"] == "rejected" and rec["reason"] == f"blind audit: {cls} (n)", (label, findings)


def test_reject_defects_all_end_to_end_through_the_audit(three, tmp_path):
    original, parent, new = three
    td = pwa.bundle(package=new, parent=parent, original=original, job="harder", out=tmp_path / "b")
    for label, under_all, under_defects in (("UNSTATED-ENVIRONMENT-TRAP", "rejected", "accepted"),
                                            ("UNFAIR", "rejected", "accepted"), ("BROKEN", "rejected", "rejected"),
                                            ("GRADER-TIGHTENING-ONLY", "accepted", "accepted"),
                                            ("WEAK", "accepted", "accepted")):
        verdict = pwa.audit(td, runner=lambda *a, label=label: _reply(label))
        assert verdict["label"] == label and verdict["findings"] == [label], verdict
        for how, status in (("reject_defects_all", under_all), ("reject_defects", under_defects)):
            rec = {"status": "accepted"}
            pwa.apply(rec, verdict, how)
            assert rec["status"] == status, (label, how)
