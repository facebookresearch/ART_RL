# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""A blind WEAK check of an accepted rewrite before it reaches training.

EvolveBench's blind audit (evolve_bench audit-bundle / audit-run, rubric
agents/bench_audit.md) found 20% of r4's first accepted rewrites and 33% of its
later ones WEAK. ``EVOLVE_PUBLISH_WEAK_AUDIT`` runs the same
auditor on one accepted rewrite at a time:

- unset, "0" or "off" (default): nothing runs;
- "record": the rewrite is bundled exactly as the bench bundles it (original/ =
  r0, V1/package = the new revision, diffs against r0, the direction), and a
  detached process audits it and writes
  ``publish_weak_audit.json`` (label, findings' classes, notes, latency) beside
  the rewrite's rewrite.json. Publishing never waits for it;
- "reject": the audit runs in line and a WEAK label rejects the rewrite as
  ``publish_weak_audit``. An audit that fails (CLI error, timeout, an answer
  outside the rubric) is recorded and never rejects.
- "reject_easier": "reject" for easier rewrites and "record" for harder ones
  (r4's later harder WEAK rewrites are almost all inherited from the
  input revision, the easier ones hand over one more step each time).
- "reject_defects": the audit runs in line and rejects only a clear defect, a
  label or finding class of LEAKY or BROKEN; everything else (WEAK included)
  is recorded and published.
- "reject_defects_all": "reject_defects" over all four of the bench's defect
  classes (evolve_bench.DEFECT_LABELS): a label or finding class of LEAKY,
  BROKEN, UNFAIR or UNSTATED-ENVIRONMENT-TRAP rejects; WEAK, EFFECTIVE and
  GRADER-TIGHTENING-ONLY are recorded and published.
- "reject_defects_no_trap": "reject_defects_all" without UNSTATED-ENVIRONMENT-TRAP: a label or finding
  class of LEAKY, BROKEN or UNFAIR rejects; a TRAP is recorded and published like WEAK (a review
  of one arm's ten rejects found every TRAP reject to be a false kill).

Every in-line or detached audit also keeps the auditor's whole answer (findings with file, line and
evidence; the record keeps only the label, finding classes and 500 characters of notes) as
publish_weak_audit_verdict.json beside rewrite.json. That file is never read back.

Only the audit stage runs (no adversarial verify): the label is the auditor's.
``EVOLVE_PUBLISH_WEAK_AUDIT_MODEL`` picks the model (default claude-opus-5-5).
The CLI reaches the model through its own installed provider, with an empty
home and no inherited environment beyond PATH, as ``audit-run --runner
claude-local`` does.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import bench_audit as ba

ENV = "EVOLVE_PUBLISH_WEAK_AUDIT"
MODES = ("", "0", "off", "record", "reject", "reject_easier", "reject_defects", "reject_defects_all",
         "reject_defects_no_trap")
DEFECTS = ("LEAKY", "BROKEN")
DEFECTS_ALL = ("LEAKY", "BROKEN", "UNFAIR", "UNSTATED-ENVIRONMENT-TRAP")  # = evolve_bench.DEFECT_LABELS
DEFECTS_NO_TRAP = ("LEAKY", "BROKEN", "UNFAIR")
# The classes each defect mode rejects on, as the label or a finding class.
REJECTS = {"reject_defects": DEFECTS, "reject_defects_all": DEFECTS_ALL, "reject_defects_no_trap": DEFECTS_NO_TRAP}
RESULT = "publish_weak_audit.json"
VERDICT = "publish_weak_audit_verdict.json"
_EVO = Path(__file__).resolve().parent
PARTS = ("instruction.md", "tests", "solution", "environment")


def mode() -> str:
    """"" (off), "record", "reject", "reject_easier", "reject_defects", "reject_defects_all" or
    "reject_defects_no_trap"."""
    value = os.environ.get(ENV, "")
    if value not in MODES:
        raise ValueError(f"{ENV} must be off, record, reject, reject_easier, reject_defects, reject_defects_all, "
                         f"reject_defects_no_trap, 0 or unset, not {value!r}")
    return value if value in MODES[3:] else ""


def mode_for(how: str, job: str) -> str:
    """The mode one rewrite runs under: "reject_easier" is "reject" for an easier rewrite, "record" otherwise."""
    if how == "reject_easier":
        return "reject" if job == "easier" else "record"
    return how


def model() -> str:
    return os.environ.get("EVOLVE_PUBLISH_WEAK_AUDIT_MODEL", "claude-opus-5-5")


def _diff(a: Path, b: Path) -> str:
    """diff -ruN with neutral headers, so no root path or mtime reaches the auditor."""
    out = subprocess.run(["diff", "-ruN", "--label", f"before/{a.name}", "--label", f"after/{b.name}", str(a), str(b)],
                         capture_output=True, text=True, errors="replace").stdout
    return out


def bundle(*, package: Path, parent: Path, original: Path, job: str, out: Path, task: str = "task") -> Path:
    """One-task, one-variant bundle in the bench layout; returns the task directory.

    The diffs are taken against ``original`` (r0, copied as original/), as the rubric tells the auditor ("each
    against the seed"). They used to be taken against ``parent``, the rewrite's input revision: for a rewrite of r1
    or later the auditor then saw only the last step, and nothing an earlier round had changed (a restart test
    added in r1 was in no diff when r2 was audited). ``parent`` is kept in the signature for the callers."""
    out.mkdir(parents=True, exist_ok=True)
    shutil.copy2(_EVO / "agents" / "bench_audit.md", out / "INSTRUCTIONS.md")
    td = out / task
    shutil.copytree(original, td / "original", symlinks=True)
    vd = td / "V1"
    vd.mkdir(parents=True)
    shutil.copytree(package, vd / "package", symlinks=True,
                    ignore=shutil.ignore_patterns("traces", "run", ".git"))
    for part in PARTS:
        name = part.replace(".md", "")
        (vd / f"diff_{name}.txt").write_text(_diff(original / part, package / part))
    (vd / "agent_summary.md").write_text("(no agent summary found)")
    (vd / "direction.txt").write_text(f"{job}\n")
    assert ba.AUDIT_TOOLS  # the bench's read-only tool set is what the auditor gets
    return td


def _env(home: Path) -> dict[str, str]:
    config = home / "claude-config"
    config.mkdir(parents=True, exist_ok=True)
    return {"PATH": ba._audit_path(), "HOME": str(home), "CLAUDE_CONFIG_DIR": str(config)}


def _keep(path: Path | None, content: dict) -> None:
    """Write the auditor's whole answer to ``path`` (evidence only; a failure to write changes nothing)."""
    if path is None:
        return
    try:
        tmp = path.with_name(path.name + ".incoming")
        tmp.write_text(json.dumps(content, indent=1, ensure_ascii=False) + "\n")
        os.replace(tmp, path)
    except OSError:
        pass


def audit(task_dir: Path, *, runner=None, keep: Path | None = None) -> dict:
    """The auditor's verdict on V1 of ``task_dir``: label, WEAK flag, finding classes, latency.
    ``runner(argv, prompt, cwd, env, timeout) -> stdout`` is the CLI call (tests replace it). With ``keep``
    the whole answer (or the raw reply when it does not parse) is also written there; the return is the same."""
    started = time.monotonic()
    rubric = task_dir.parent / "INSTRUCTIONS.md"
    argv = ba._audit_argv(model(), rubric)
    prompt = ba._audit_prompt("audit", "V1")
    stdout = None
    try:
        with tempfile.TemporaryDirectory(prefix="publish-weak-audit-") as home:
            stdout = (runner or _run)(argv, prompt, task_dir, _env(Path(home)), ba.AUDIT_TIMEOUT_SEC)
        payload, envelope = ba._audit_json_reply(stdout)
        _keep(keep, {"verdict": payload, "model": model(), "cost_usd": envelope.get("total_cost_usd")})
        if not ba._valid_verdict(payload):
            raise ValueError("auditor result does not match verdict schema")
        return {
            "label": payload["label"],
            "weak": payload["label"] == "WEAK",
            "findings": sorted({f.get("class") for f in payload.get("findings", []) if f.get("class")}),
            "notes": str(payload.get("notes", ""))[:500],
            "model": model(),
            "latency_s": round(time.monotonic() - started, 1),
            "cost_usd": envelope.get("total_cost_usd"),
        }
    except Exception as e:  # noqa: BLE001 -- an audit failure is recorded, never fatal
        if stdout is not None and keep is not None and not keep.exists():
            _keep(keep, {"error": f"{type(e).__name__}: {e}"[:300], "reply": str(stdout)[-20000:], "model": model()})
        return {"error": f"{type(e).__name__}: {e}"[:300], "model": model(), "latency_s": round(time.monotonic() - started, 1)}


def _run(argv: list[str], prompt: str, cwd: Path, env: dict[str, str], timeout: int) -> str:
    proc = subprocess.run(argv, input=prompt, capture_output=True, text=True, cwd=cwd, env=env, timeout=timeout, check=False)
    if proc.returncode:
        raise RuntimeError(f"claude exited {proc.returncode}: {(proc.stdout or proc.stderr or '').strip()[-200:]}")
    return proc.stdout


def apply(rec: dict, verdict: dict, how: str) -> None:
    """Record the verdict on the rewrite record; under "reject" a WEAK label rejects it, under
    "reject_defects" a LEAKY or BROKEN label or finding class does, under "reject_defects_all" a
    LEAKY, BROKEN, UNFAIR or UNSTATED-ENVIRONMENT-TRAP one does, under "reject_defects_no_trap" a LEAKY,
    BROKEN or UNFAIR one does."""
    rec["publish_weak_audit"] = {"mode": how, **verdict}
    if how == "reject" and verdict.get("weak"):
        rec.update(status="rejected", stage="publish_weak_audit",
                   reason=f"blind audit: WEAK ({verdict.get('notes', '')[:200]})")
    if how in REJECTS and (defect := _defect(verdict, REJECTS[how])):
        rec.update(status="rejected", stage="publish_weak_audit",
                   reason=f"blind audit: {defect} ({verdict.get('notes', '')[:200]})")


def _defect(verdict: dict, classes: tuple[str, ...] = DEFECTS) -> str | None:
    """The first of ``classes`` (LEAKY, BROKEN by default) that is the label or a finding class, else
    None (always None for an audit error, which has neither)."""
    found = {verdict.get("label"), *verdict.get("findings", [])}
    return next((d for d in classes if d in found), None)


def start_record(*, package: Path, parent: Path, original: Path, job: str, result_dir: Path, spawn=None) -> dict:
    """Bundle now (the package may move once published) and audit in a detached process that
    writes result_dir/RESULT. Returns the pending entry for the rewrite record."""
    work = Path(tempfile.mkdtemp(prefix="publish-weak-audit-bundle-"))
    try:
        td = bundle(package=package, parent=parent, original=original, job=job, out=work)
    except Exception as e:  # noqa: BLE001
        shutil.rmtree(work, ignore_errors=True)
        return {"mode": "record", "error": f"bundle: {type(e).__name__}: {e}"[:300]}
    argv = [sys.executable, str(Path(__file__).resolve()), "run", str(td), str(result_dir / RESULT)]
    (spawn or _spawn)(argv)
    return {"mode": "record", "pending": True, "result": RESULT, "queued_at": time.time()}


def _spawn(argv: list[str]) -> None:
    subprocess.Popen(argv, start_new_session=True, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                     stderr=subprocess.DEVNULL, close_fds=True)


def _main(argv: list[str]) -> int:
    if len(argv) != 4 or argv[1] != "run":
        print("usage: publish_weak_audit.py run <bundle task dir> <result json>", file=sys.stderr)
        return 2
    td, out = Path(argv[2]), Path(argv[3])
    sys.path.insert(0, str(_EVO))
    verdict = {"mode": "record", **audit(td, keep=out.with_name(VERDICT))}
    tmp = out.with_name(out.name + ".incoming")
    tmp.write_text(json.dumps(verdict, indent=1) + "\n")
    os.replace(tmp, out)
    shutil.rmtree(td.parent, ignore_errors=True)
    return 0


if __name__ == "__main__":
    sys.exit(_main(sys.argv))
