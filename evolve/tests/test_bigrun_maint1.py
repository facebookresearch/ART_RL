# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Big-run maintenance: EVOLVE_CLI_START_RETRY (default off) restarts a CLI that exited while setting
up its CA trust; EVOLVE_PUBLISH_WEAK_AUDIT=reject_defects_no_trap rejects LEAKY/BROKEN/UNFAIR and only
records UNSTATED-ENVIRONMENT-TRAP; every audit keeps the auditor's whole answer beside rewrite.json."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import evolve_codex as ec  # noqa: E402
import evolve_ondella as eo  # noqa: E402
import publish_weak_audit as pwa  # noqa: E402
import test_evolve_codex_traces as tt  # noqa: E402
import test_publish_weak_audit as tp  # noqa: E402

three = tp.three
CA = "Error installing proxy CA trust: original namespace mount activity during certificate isolation\n"


# --- EVOLVE_CLI_START_RETRY -------------------------------------------------------------------------------

def _cli(tmp_path, monkeypatch, errs):
    """Run one session whose n-th CLI call fails with errs[n] (None = succeeds)."""
    rw = tt._rewrite(tmp_path, monkeypatch, job="easier")
    monkeypatch.setattr(ec, "CLI_START_WAIT_SEC", (0.0, 0.0))
    calls = []

    def factory(command, **kwargs):
        calls.append(command)
        err = errs[min(len(calls), len(errs)) - 1]
        return tt._FakePopen(command, **kwargs, returncode=1 if err else 0, err=err or "", out="" if err else "done\n")

    monkeypatch.setattr(ec.subprocess, "Popen", factory)
    monkeypatch.setattr(ec, "_codex_env", lambda sd: {"CODEX_HOME": str(sd.codex_home)})
    monkeypatch.setattr(ec, "_codex_bin", lambda: Path("/opt/bin/codex"))
    with ec.session(rw, "agent", timeout=5) as run:
        try:
            return ec._run_codex(run, rw.package, "simplify it"), calls, run
        except ec.AgentSessionError as e:
            return e, calls, run


def test_start_failure_marker():
    assert ec._cli_start_failed("", CA) and ec._cli_start_failed(CA.upper(), "")
    assert not ec._cli_start_failed("", "ERROR: rate limit exceeded\n")
    assert not ec._cli_start_failed("", "certificate isolation\n") and not ec._cli_start_failed("", "CA trust\n")


def test_off_by_default_no_retry(tmp_path, monkeypatch):
    assert ec.CLI_START_RETRY is False and ec.CLI_START_RETRIES == 2
    monkeypatch.setattr(ec, "CLI_START_RETRY", False)
    res, calls, _ = _cli(tmp_path, monkeypatch, [CA, None])
    assert isinstance(res, ec.AgentSessionError) and len(calls) == 1


def test_on_restarts_the_same_job_in_place(tmp_path, monkeypatch):
    monkeypatch.setattr(ec, "CLI_START_RETRY", True)
    res, calls, run = _cli(tmp_path, monkeypatch, [CA, None])
    assert res.returncode == 0 and len(calls) == 2 and "resume" not in calls[1]
    assert run.dir.prompt.read_text().startswith("simplify it")
    assert "certificate isolation" in (run.dir.path / "stderr.start0.txt").read_text()
    assert json.loads(run.dir.meta.read_text())["status"] == "completed"


def test_on_gives_up_after_two_restarts(tmp_path, monkeypatch):
    monkeypatch.setattr(ec, "CLI_START_RETRY", True)
    res, calls, run = _cli(tmp_path, monkeypatch, [CA, CA, CA, None])
    assert isinstance(res, ec.AgentSessionError) and len(calls) == 3
    assert (run.dir.path / "stderr.start0.txt").is_file() and (run.dir.path / "stderr.start1.txt").is_file()


def test_on_other_failures_take_the_old_path(tmp_path, monkeypatch):
    monkeypatch.setattr(ec, "CLI_START_RETRY", True)
    monkeypatch.setattr(ec, "PROVIDER_RESUMES", 0)
    res, calls, _ = _cli(tmp_path, monkeypatch, ["ERROR: something else broke\n", None])
    assert isinstance(res, ec.AgentSessionError) and len(calls) == 1


def test_cli_start_retry_flag_logged():
    assert "EVOLVE_CLI_START_RETRY" in eo.REWRITER_FLAGS


# --- reject_defects_no_trap -------------------------------------------------------------------------------

TRAP = "UNSTATED-ENVIRONMENT-TRAP"


def test_no_trap_mode_is_accepted_and_others_unchanged(monkeypatch):
    for v in ("reject_defects", "reject_defects_all", "reject_defects_no_trap"):
        monkeypatch.setenv(pwa.ENV, v)
        assert pwa.mode() == v
    monkeypatch.setenv(pwa.ENV, "reject_no_trap")
    with pytest.raises(ValueError, match="reject_defects_no_trap"):
        pwa.mode()
    assert pwa.REJECTS["reject_defects"] == ("LEAKY", "BROKEN")
    assert pwa.REJECTS["reject_defects_all"] == ("LEAKY", "BROKEN", "UNFAIR", TRAP)
    assert pwa.mode_for("reject_defects_no_trap", "easier") == pwa.mode_for("reject_defects_no_trap", "harder") \
        == "reject_defects_no_trap"


def test_no_trap_rejects_leaky_broken_unfair_as_label_or_finding():
    for cls in ("LEAKY", "BROKEN", "UNFAIR"):
        for label, findings in ((cls, []), (cls, [cls]), ("EFFECTIVE", [cls]), (TRAP, [TRAP, cls]), ("WEAK", ["WEAK", cls])):
            rec = tp._applied("reject_defects_no_trap", label, findings)
            assert rec["status"] == "rejected" and rec["reason"] == f"blind audit: {cls} (n)", (label, findings)


def test_no_trap_records_and_publishes_a_trap():
    for label, findings in ((TRAP, []), (TRAP, [TRAP]), ("EFFECTIVE", [TRAP]), ("WEAK", ["WEAK", TRAP]),
                            ("GRADER-TIGHTENING-ONLY", [])):
        rec = tp._applied("reject_defects_no_trap", label, findings)
        assert rec["status"] == "accepted" and "stage" not in rec and "reason" not in rec, (label, findings)
        assert rec["publish_weak_audit"]["findings"] == findings
    assert tp._applied("reject_defects_all", TRAP, [TRAP])["status"] == "rejected"
    assert tp._applied("reject_defects", "UNFAIR", ["UNFAIR"])["status"] == "accepted"


# --- the auditor's whole answer is kept -------------------------------------------------------------------

FULL = {"label": TRAP, "findings": [{"id": "f1", "class": TRAP, "file": "V1/package/environment/Dockerfile", "line": 7,
                                     "evidence": "ENV PYTHONDONTWRITEBYTECODE unset", "would_fail": "a correct fix"}],
        "notes": "x" * 900}


def _full_reply(payload=FULL):
    return json.dumps({"result": json.dumps(payload), "total_cost_usd": 0.2})


def test_audit_keeps_the_whole_answer_and_returns_the_same(three, tmp_path):
    original, parent, new = three
    td = pwa.bundle(package=new, parent=parent, original=original, job="harder", out=tmp_path / "b")
    keep = tmp_path / "rw" / pwa.VERDICT
    keep.parent.mkdir()
    with_keep = pwa.audit(td, runner=lambda *a: _full_reply(), keep=keep)
    without = pwa.audit(td, runner=lambda *a: _full_reply())
    strip = lambda v: {k: x for k, x in v.items() if k != "latency_s"}  # noqa: E731
    assert strip(with_keep) == strip(without) and len(with_keep["notes"]) == 500
    got = json.loads(keep.read_text())
    assert got["verdict"] == FULL and got["verdict"]["findings"][0]["line"] == 7 and got["cost_usd"] == 0.2
    assert not list(tmp_path.glob("**/*.incoming"))


def test_audit_keeps_an_off_schema_or_unparsed_reply_and_nothing_on_a_cli_error(three, tmp_path):
    original, parent, new = three
    td = pwa.bundle(package=new, parent=parent, original=original, job="harder", out=tmp_path / "b")
    a, b, c = (tmp_path / f"{n}.json" for n in "abc")
    bad = {"label": "MAYBE", "findings": []}
    assert "error" in pwa.audit(td, runner=lambda *x: _full_reply(bad), keep=a)
    assert json.loads(a.read_text())["verdict"] == bad
    assert "error" in pwa.audit(td, runner=lambda *x: "not json", keep=b)
    assert json.loads(b.read_text())["reply"] == "not json"

    def boom(*x):
        raise TimeoutError("slow")

    assert "TimeoutError" in pwa.audit(td, runner=boom, keep=c)["error"] and not c.exists()


def test_inline_call_site_and_detached_run_keep_the_answer(three, tmp_path, monkeypatch):
    src = Path(eo.__file__).read_text()
    assert "td, keep=durable_rewrite.path / publish_weak_audit.VERDICT)" in src
    assert "publish_weak_audit.apply(rec, verdict, how)" in src
    original, parent, new = three
    td = pwa.bundle(package=new, parent=parent, original=original, job="easier", out=tmp_path / "b")
    monkeypatch.setattr(pwa, "_run", lambda *a: _full_reply())
    (tmp_path / "rw").mkdir()
    out = tmp_path / "rw" / pwa.RESULT
    assert pwa._main(["x", "run", str(td), str(out)]) == 0
    assert json.loads(out.read_text())["label"] == TRAP
    assert json.loads((tmp_path / "rw" / pwa.VERDICT).read_text())["verdict"] == FULL
