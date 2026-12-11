# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""The author's student tool (EVOLVE_STUDENT_TOOL=1, default 0 = off).

While a rewrite runs, its author may start attempts by the measurement student on the package as it is on disk:

    ./student try          start one attempt in the background; prints its id and returns at once
    ./student stop <id>    terminate it (recorded as terminated, never a reading)
    ./student list         every attempt of this rewrite and where it stands

Each attempt writes ``run/student/<id>/``: ``turns.jsonl`` gains one line per event while the attempt runs (the
student's reply, the keystrokes it sent, the terminal output it was shown), ``result.json`` appears when it ends
(passed, failing tests and the grader's first lines, turns, finish reason; or terminated). At most
EVOLVE_STUDENT_TOOL_MAX (4) run at once.

The attempt runs on the student tool line: a stream job serving the measurement lines' step-60 checkpoint with the
measurement harness and sampling, at k=1, with per-turn spooling and cancel markers on
(validation.stream.turn_spool / cancel_markers). ``./student try`` snapshots the package, builds the row the fold
would publish (evolve_ondella.candidate_row), tags it ``ST<ARM>R<rev>T<n>`` and writes a request under
EVOLVE_STUDENT_TOOL_DIR; an external student-tool broker stages it, copies the line's spool into
the attempt's directory and writes result.json. Never a readout: the label is no driver prefix
(``<ARM><round>P<n>`` / ``<ARM>FP<n>``), eval directories live under the tool directory, the line is in no
measurement STREAM and nothing goes into accept.tsv. The rewrite is measured on fresh attempts after acceptance,
as without the tool. Usage per rewrite (tries, turns reached, terminated) goes into rewrite.json
``student_tool``.

Off (default): nothing is installed, the prompt and AGENTS.md are byte-identical, HARNESS is unchanged.

EVOLVE_STUDENT_TOOL_V2=1 (default 0; from the tool-usage audit): the prompt says how to read the
attempts (batches of 4 against the direction's aim, the last batch on the submitted draft, read how a passing attempt
passed, the tool grades with the author's own tests/); every try records the draft it ran on (instruction.md,
environment/, tests/ hashes); ``./student list`` adds the current draft's tally and draft=current|older per attempt;
``./student show <id> [--last N]`` prints one line per turn; an ended attempt's result.json gains ``digest`` (last
turns, passed tests, the draft) and summary.txt; rewrite.json ``student_tool`` gains final_draft_tried/passed (the
draft as the author phase ended). The broker is unchanged: digests are written by ./student and by the loop. Off,
prompt, list/result output and rewrite.json are byte-identical.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import sys
import threading
import time
import uuid
from pathlib import Path

ENV = "EVOLVE_STUDENT_TOOL"
DIR_ENV = "EVOLVE_STUDENT_TOOL_DIR"
MAX_ENV = "EVOLVE_STUDENT_TOOL_MAX"
ARM_ENV = "EVOLVE_STUDENT_TOOL_ARM"
V2_ENV = "EVOLVE_STUDENT_TOOL_V2"
# V2: where the tool line's graded groups are readable (the broker's TOOL_STREAM_ROOT); unset = no passed_tests.
STREAM_ROOT_ENV = "EVOLVE_STUDENT_TOOL_STREAM_ROOT"

LABEL_PREFIX = "ST"
_LABEL = re.compile(r"ST[A-Z0-9]+R\d+T\d+")
CONTEXT = "student-tool-context.json"  # beside rewrite.json: written by the loop, read by ./student
RECORD = "student-tool.json"  # beside rewrite.json: the usage record
RUN_SUBDIR = "student"  # run/student/<id>/
HEARTBEAT = "broker.heartbeat"  # <tool dir>/: the broker's last pass
BROKER_STALE_SEC = 60
QUIET_SEC = 600  # a running attempt with no new event for this long is shown as quiet
FINAL = "student-tool-final.json"  # V2, beside rewrite.json: the draft as the author phase ended
SUMMARY = "summary.txt"  # V2, run/student/<id>/: the digest as text
DRAFT_PARTS = ("instruction.md", "environment", "tests")  # V2: what a draft is
DIGEST_TURNS = 5
DIGEST_OUT_CHARS = 300
PASS_SLOW_SEC = 900  # V2: a stale heartbeat whose pass started this recently is a slow pass, not a DOWN service
GRADER_READ_SEC = 5.0  # V2: the graded groups live on a network mount; a read that hangs is given up on
GRADER_WAIT_SEC = 600  # V2: an ended attempt's digest waits this long for an unreadable grader record, then goes without
SCRIPT = Path(__file__).resolve().parent / "student_tool.sh"
TERMINAL = ("done", "terminated", "infra_failed", "error")

LIMIT_ENDS = {"hit_context_limit": "context", "hit_time_budget": "time", "hit_max_turns": "max_turns"}
# Ends the measurement grades as a failed attempt (infra_failed false) that the sandbox or harness caused, not the
# student's answer: kept as "done" so the tool reads like the measurement, and flagged so the author can tell.
HARNESS_ENDS = ("sandbox_destroyed", "terminal_exited", "disk_exhausted")
_NODE = re.compile(r"^(FAILED|ERROR|PASSED)\s+(\S+)")
_ELINE = re.compile(r"^E\s+(.*)$")
_ANSI = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]|\x1b[()][A-Za-z0-9]|\x1b[=>]")


PROMPT = """
STUDENT TRIALS (optional). You can watch the measurement student -- the same model, harness, limits and sampling the
measurement uses -- attempt the task as your package stands on disk:

```
./student try          # start one attempt in the background; prints its id and returns at once
./student stop <id>    # terminate an attempt you no longer need
./student list         # every attempt and where it stands
```

Each attempt writes run/student/<id>/: turns.jsonl gets one JSON line per event while it runs (the student's reply,
the keystrokes it sent, and the terminal output it was shown), and result.json appears when it ends (passed or not,
the failing tests and the grader's first lines, turns, finish reason). Read them with ordinary file reads whenever you
like. Up to 4 attempts run at once; an attempt can take up to 50 minutes and its container is built from the package
first. These attempts are for your information only: they are never the rewrite's measurement -- an accepted rewrite
is measured afterwards on fresh attempts.
"""

PROMPT_V2 = """
STUDENT TRIALS. You can watch the measurement student -- the same model, harness, limits and sampling the
measurement uses -- attempt the task as your package stands on disk:

```
./student try                     # start one attempt in the background; prints its id and returns at once
./student list                    # every attempt, the draft it ran on, and the current draft's tally
./student show <id> [--last N]    # one line per turn: the commands and the end of their output
./student stop <id>               # terminate an attempt you no longer need
```

How to read them:
- Run attempts in batches of 4 on one draft. For a harder rewrite, 4 of 4 passed means the task is still too easy;
  for an easier rewrite, 0 of 4 passed means it is still too hard. Either way change the package and run a new
  batch. 1-3 of 4 passed is in line with the aim.
- The last batch must run on the exact draft you submit. Once it has run, do not change instruction.md,
  environment/ or tests/ any more; if you do, run a new batch. `./student list` marks every attempt draft=current or
  draft=older and says when the current draft has no finished attempt.
- For every attempt that passed, read its last 3-5 turns (`./student show <id> --last 5`) and check that the
  deliverable was produced the way your new requirement asks. If it passed without taking that step, tighten the
  tests and state the requirement in instruction.md. The tool grades with your own tests/ as they are on disk. With
  requirements_changed true, the grader that ships is written afterwards by a separate blind session from your
  instruction alone, so a student that passes around your tests usually means the instruction does not say it either.
- An attempt takes minutes (up to 50; its container is built from the package first): check with `./student list`
  every few minutes. When you change the draft, stop the attempts still running on the older draft
  (`./student stop <id>`). Every attempt gets its own fresh sandbox; nothing needs resetting between attempts.
- Each attempt writes run/student/<id>/: turns.jsonl, the full record (one JSON line per event), and when it ends
  result.json: passed or not; failed_tests and grader_messages are the failing lines of the grader's output. Once
  `./student list` or `./student show` has seen it end, result.json also has a `digest` (the last turns, the tests
  that passed, the draft) and summary.txt has the same in a few dozen lines. Up to 4 attempts run at once. These
  attempts are never the rewrite's measurement -- an accepted rewrite is measured afterwards on fresh attempts.
"""


def enabled() -> bool:
    raw = os.environ.get(ENV, "0").strip() or "0"
    if raw not in ("0", "1"):
        raise ValueError(f"{ENV} must be 0 or 1, got {raw!r}")
    return raw == "1"


# Harness files the fold strips: the tool's script, only when the tool is on (off, a task file named
# `student` at the package root is the task's own, as before).
HARNESS_EXTRA: tuple[str, ...] = ("student",) if enabled() else ()


def v2_enabled() -> bool:
    raw = os.environ.get(V2_ENV, "0").strip() or "0"
    if raw not in ("0", "1"):
        raise ValueError(f"{V2_ENV} must be 0 or 1, got {raw!r}")
    return raw == "1"


def max_parallel() -> int:
    n = int(os.environ.get(MAX_ENV, "4"))
    if n < 1:
        raise ValueError(f"{MAX_ENV} must be at least 1, got {n}")
    return n


def tool_dir() -> Path:
    d = os.environ.get(DIR_ENV, "").strip()
    if not d:
        raise ValueError(f"{ENV}=1 needs {DIR_ENV} (the student tool broker's directory)")
    return Path(d)


def arm_name(root_name: str) -> str:
    """The arm of an EvB root (``c122s60--evb3-S6ST-p1l`` -> ``S6ST``), or EVOLVE_STUDENT_TOOL_ARM."""
    name = os.environ.get(ARM_ENV, "").strip()
    if not name:
        m = re.search(r"--evb\d+-([A-Za-z0-9]+)-p\d+l?$", root_name)
        name = m.group(1) if m else re.sub(r"[^A-Za-z0-9]", "", root_name)[-12:]
    name = name.upper()
    if not re.fullmatch(r"[A-Z0-9]+", name):
        raise ValueError(f"student tool arm name must be letters and digits, got {name!r}")
    return name


def label(arm: str, rev: int, n: int) -> str:
    out = f"{LABEL_PREFIX}{arm}R{int(rev)}T{int(n)}"
    assert _LABEL.fullmatch(out), out
    return out


def is_tool_label(prefix: str) -> bool:
    return bool(_LABEL.fullmatch(prefix))


def tag_row(row: dict, prefix: str) -> dict:
    """The measurement feeder's tag with the tool label: instance_id ``<label>__<task>``."""
    r = json.loads(json.dumps(row))
    md = r["metadata"]
    md["bench_orig_instance_id"] = md["instance_id"]
    md["bench_group"] = prefix
    md["instance_id"] = f"{prefix}__{md['instance_id']}"
    r["label"] = md["instance_id"]
    return r


def write_json_atomic(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp{os.getpid()}")
    tmp.write_text(json.dumps(value, indent=1, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


def read_json(path: Path, default=None):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return default


# --------------------------------------------------------------------------
# Loop side: context before the rewrite, install into the package, usage after
# --------------------------------------------------------------------------


def write_context(rewrite_path: Path, *, task: str, input_rev: int, input_row: dict | None, resources: dict | None,
                  root_name: str, direction: str | None = None) -> None:
    """What ./student needs to build the candidate row; beside rewrite.json, outside the package. V2 also records
    itself (./student reads it from here), the direction (harder/easier) and the graded groups' root."""
    ctx = {
        "task": task, "input_rev": int(input_rev), "input_row": input_row, "resources": resources or {},
        "arm": arm_name(root_name), "tool_dir": str(tool_dir()), "max_parallel": max_parallel(),
        "harness_dir": str(Path(__file__).resolve().parent), "created": time.time(),
    }
    if v2_enabled():
        name = Path(rewrite_path).name
        ctx.update(v2=True, direction=direction or (name.rsplit("--", 1)[-1] if "--" in name else None),
                   stream_root=os.environ.get(STREAM_ROOT_ENV, "").strip())
    write_json_atomic(Path(rewrite_path) / CONTEXT, ctx)


def install(pkg: Path, rewrite_path: Path) -> None:
    """Put ./student into the package (stripped at the fold with HARNESS_EXTRA) and point it at the context."""
    shutil.copy2(SCRIPT, pkg / "student")
    os.chmod(pkg / "student", 0o755)
    d = pkg / "run" / RUN_SUBDIR
    d.mkdir(parents=True, exist_ok=True)
    write_json_atomic(d / ".context.json", {"context": str(Path(rewrite_path) / CONTEXT)})


def attempts_of(run_dir: Path) -> list[dict]:
    """Every attempt under run/student/, in start order: status, turns reached, result."""
    out = []
    d = Path(run_dir)
    if not d.is_dir():
        return out
    for a in sorted(p for p in d.iterdir() if p.is_dir()):
        st = read_json(a / "status.json", {}) or {}
        res = read_json(a / "result.json")
        out.append({
            "id": a.name, "label": st.get("label"), "created": st.get("created"),
            "status": (res or {}).get("status") or st.get("status") or "unknown",
            "turns_reached": max((res or {}).get("turns") or 0, _turns_in(a / "turns.jsonl")),
            "terminated": (res or {}).get("status") == "terminated",
            "passed": (res or {}).get("passed"),
            "finish_reason": (res or {}).get("finish_reason"),
        })
    return sorted(out, key=lambda x: (x.get("created") or 0, x["id"]))


def _turns_in(path: Path) -> int:
    n = 0
    try:
        with open(path) as f:
            for line in f:
                try:
                    n = max(n, int(json.loads(line).get("turn") or 0))
                except (ValueError, AttributeError):
                    continue
    except OSError:
        pass
    return n


def usage(pkg: Path, stopped: list[str] | None = None) -> dict:
    """rewrite.json's ``student_tool``: how many attempts, how far each got, which were terminated
    (``stopped``: the ones the loop terminated as the rewrite ended)."""
    att = attempts_of(Path(pkg) / "run" / RUN_SUBDIR)
    for a in att:
        if a["id"] in (stopped or ()):
            a.update(status="terminated", terminated=True, stopped_by="rewrite_ended")
    out = {
        "tries": len(att),
        "terminated": sum(a["terminated"] for a in att),
        "finished": sum(a["status"] == "done" for a in att),
        "passed": sum(bool(a["passed"]) for a in att if a["status"] == "done"),
        "turns_reached": [a["turns_reached"] for a in att],
        "stopped_at_end": list(stopped or ()),
        "attempts": att,
    }
    ctx = _ctx_or_none(Path(pkg)) or read_json(Path(pkg).parent / CONTEXT)
    if ctx and ctx.get("v2"):
        _usage_v2(Path(pkg), ctx, out)
    return out


def stop_all(pkg: Path, why: str) -> list[str]:
    """Terminate every attempt still running (the rewrite is over: nobody reads them)."""
    stopped = []
    for a in attempts_of(Path(pkg) / "run" / RUN_SUBDIR):
        if a["status"] not in TERMINAL:
            _request_stop(Path(pkg), a["id"], why)
            stopped.append(a["id"])
    return stopped


# --------------------------------------------------------------------------
# Reading one graded attempt (no student text: the grader and the harness record)
# --------------------------------------------------------------------------


def _short_test(node: str) -> str:
    return re.sub(r"\[.*$", "", node.split("::")[-1])


def result_of(row: dict) -> dict:
    v = row.get("verifier") or {}
    tail = _ANSI.sub("", v.get("output_tail") or "")
    failed, msgs = [], []
    for line in tail.splitlines():
        m = _NODE.match(line)
        if m:
            if m.group(1) != "PASSED":
                name = _short_test(m.group(2))
                failed.append(name)
                rest = line[m.end():].strip(" -")
                if rest and len(msgs) < 8:
                    msgs.append(f"{name}: {rest[:300]}")
            continue
        e = _ELINE.match(line)
        if e and len(msgs) < 8:
            msgs.append(e.group(1)[:300])
    fr = row.get("finish_reason") or ""
    infra = bool(row.get("infra_failed"))
    return {
        "status": "infra_failed" if infra else "done",
        # The readouts' rule: state == "PASS" (reward >= 1 only for a row without a state).
        "passed": (not infra) and (row.get("state") == "PASS" if row.get("state") else float(row.get("reward") or 0.0) >= 1.0),
        "reward": row.get("reward"),
        "failed_tests": failed,
        "grader_messages": msgs,
        "turns": row.get("turns") if row.get("turns") is not None else row.get("agent_turns"),
        "finish_reason": fr,
        "end": "submit" if fr == "submit" else LIMIT_ENDS.get(fr, fr or "other"),
        "submitted": bool(row.get("submitted")) or fr == "submit",
        "infra_failed": infra,
        "harness_end": fr in HARNESS_ENDS,
        "failure": (row.get("failure") or {}) if infra else {},
    }


# --------------------------------------------------------------------------
# ./student
# --------------------------------------------------------------------------


def _context(pkg: Path) -> dict:
    pointer = read_json(pkg / "run" / RUN_SUBDIR / ".context.json")
    if not pointer:
        raise SystemExit("student: no run/student/.context.json; the tool is not set up for this package")
    ctx = read_json(Path(pointer["context"]))
    if not ctx:
        raise SystemExit(f"student: cannot read {pointer['context']}")
    return ctx


def _attempt_dirs(pkg: Path) -> list[Path]:
    d = pkg / "run" / RUN_SUBDIR
    return sorted(p for p in d.iterdir() if p.is_dir()) if d.is_dir() else []


def _snapshot(pkg: Path, dest: Path, harness: tuple[str, ...]) -> None:
    hidden = set(harness) | {"student"}
    shutil.copytree(pkg, dest, symlinks=True, ignore=lambda d, names: (
        [n for n in names if n in hidden] if Path(d) == pkg else []) + [n for n in names if n == "__pycache__"])


def cmd_try(pkg: Path) -> int:
    ctx = _context(pkg)
    running = [a for a in attempts_of(pkg / "run" / RUN_SUBDIR) if a["status"] not in TERMINAL]
    cap = int(ctx.get("max_parallel") or 4)
    if len(running) >= cap:
        print(f"student: {len(running)} attempts are running (at most {cap} at once): "
              f"{' '.join(a['id'] for a in running)}. Stop one or wait for one to finish.")
        return 2
    if ctx.get("input_row") is None:
        print("student: this rewrite has no input row to build an attempt from; the tool cannot run here.")
        return 3
    sys.path[:0] = [ctx["harness_dir"]]
    import evolve_codex as ec  # noqa: PLC0415 -- the loop's own modules, from the harness directory
    import evolve_ondella as eo  # noqa: PLC0415

    n = len(_attempt_dirs(pkg)) + 1
    prefix = label(ctx["arm"], int(ctx["input_rev"]) + 1, n)
    aid = f"t{n}"
    tdir = Path(ctx["tool_dir"])
    rid = f"{time.strftime('%Y%m%d-%H%M%S', time.gmtime())}-{prefix}-{uuid.uuid4().hex[:8]}"
    snap = tdir / "packages" / rid / "package"
    _snapshot(pkg, snap, tuple(ec.HARNESS))
    eo.strip_harness(snap)
    row = eo.candidate_row(snap, ctx["input_row"], {"task": ctx["task"], "input_rev": ctx["input_rev"],
                                                    "resources": ctx.get("resources") or {}})
    out = (pkg / "run" / RUN_SUBDIR / aid).resolve()
    out.mkdir(parents=True, exist_ok=False)
    now = time.time()
    status = {"id": aid, "request": rid, "label": prefix, "status": "queued", "created": now}
    if ctx.get("v2"):
        status.update(draft_of(snap))  # the broker's status updates keep these keys
    write_json_atomic(out / "status.json", status)
    write_json_atomic(tdir / "requests" / f"{rid}.json", {
        "id": rid, "attempt": aid, "label": prefix, "task": ctx["task"], "row": tag_row(row, prefix),
        "package": str(snap), "out_dir": str(out), "created": now,
    })
    if ctx.get("v2"):
        print(f"student: started attempt {aid} on draft {status['draft']}. It runs in the background; "
              f"./student list every few minutes shows where it stands, ./student show {aid} its turns so far; "
              f"result.json appears when it ends. Stop it with ./student stop {aid}.")
        return 0
    print(f"student: started attempt {aid}. It runs in the background; follow run/student/{aid}/turns.jsonl, "
          f"result.json appears when it ends. Stop it with ./student stop {aid}.")
    return 0


def _request_stop(pkg: Path, aid: str, why: str) -> bool:
    st = read_json(pkg / "run" / RUN_SUBDIR / aid / "status.json")
    if not st:
        return False
    ctx = _context(pkg)
    write_json_atomic(Path(ctx["tool_dir"]) / "stop" / f"{st['request']}.json",
                      {"id": st["request"], "attempt": aid, "why": why, "t": time.time()})
    return True


def cmd_stop(pkg: Path, aid: str) -> int:
    res = read_json(pkg / "run" / RUN_SUBDIR / aid / "result.json")
    if res:
        print(f"student: attempt {aid} has already ended ({res.get('status')}).")
        return 0
    if not _request_stop(pkg, aid, "author"):
        print(f"student: no attempt {aid}; ./student list shows them.")
        return 2
    print(f"student: stopping attempt {aid}; it is recorded as terminated once the line confirms.")
    return 0


def broker_age(tool: Path) -> float | None:
    hb = read_json(Path(tool) / HEARTBEAT)
    return None if not hb else time.time() - float(hb.get("t", 0))


def cmd_list(pkg: Path) -> int:
    ctx = _ctx_or_none(pkg)
    if ctx and ctx.get("v2"):
        return _list_v2(pkg, ctx)
    att = attempts_of(pkg / "run" / RUN_SUBDIR)
    if not att:
        print("student: no attempts yet. ./student try starts one.")
        return 0
    age = broker_age(Path(_context(pkg)["tool_dir"]))
    broker_down = age is None or age > BROKER_STALE_SEC
    if broker_down:
        seen = "never" if age is None else f"{age:.0f}s ago"
        print(f"student: the attempt service is DOWN (last heard {seen}); the attempts below are not being followed "
              f"and their state is unknown until it is back. This is an infrastructure problem, not the student.")
    for a in att:
        status, tail = a["status"], ""
        res = read_json(pkg / "run" / RUN_SUBDIR / a["id"] / "result.json") or {}
        if status == "done":
            tail = f" passed={a['passed']} finish={a['finish_reason']}"
            if res.get("harness_end"):
                tail += " (ended by the sandbox/harness, not the student's answer; the measurement grades it as failed)"
        elif status == "infra_failed":
            tail = f" (infrastructure, not the student: {res.get('error') or (res.get('failure') or {}).get('error') or 'sandbox/harness failure'})"[:200]
        elif status == "error":
            tail = f" (tool error: {res.get('error')})"[:200]
        elif status not in TERMINAL:
            if broker_down:
                status = "unknown"
            else:
                st = read_json(pkg / "run" / RUN_SUBDIR / a["id"] / "status.json") or {}
                last = st.get("last_event") or st.get("staged")
                if status == "running" and last and time.time() - float(last) > QUIET_SEC:
                    tail = f" (no new turn for {time.time() - float(last):.0f}s)"
                elif status == "queued" and st.get("stage_error"):
                    tail = f" (not started yet: {st['stage_error']})"[:200]
        print(f"{a['id']}  {status:<12} turns={a['turns_reached']}{tail}{_rollouter_tail(pkg, a['id'])}")
    return 0


def _rollouter_tail(pkg: Path, aid: str) -> str:
    """Attempts run in the training run's rollouter (broker TOOL_BACKEND=rollouter): how long the request waited
    before the rollouter started it, and the policy versions that produced it. Empty for the tool line."""
    d = pkg / "run" / RUN_SUBDIR / aid
    st = read_json(d / "status.json", {}) or {}
    res = read_json(d / "result.json", {}) or {}
    if "rollouter" not in (st.get("backend"), res.get("backend")):
        return ""
    q = res.get("queue_sec", st.get("queue_sec"))
    if q is None and st.get("staged") and not res:
        q = time.time() - float(st["staged"])
        out = f" queued={q:.0f}s (waiting for the training run to start it)"
    else:
        out = f" queued={q:.0f}s" if q is not None else ""
    lo = res.get("policy_version_min", st.get("policy_version_min"))
    hi = res.get("policy_version_max", st.get("policy_version_max"))
    if lo is not None:
        out += f" policy_version={lo}..{hi}"
    return out


# --------------------------------------------------------------------------
# V2 (EVOLVE_STUDENT_TOOL_V2=1, recorded in the context as "v2"): drafts, tally, show, digest
# --------------------------------------------------------------------------


def _pointer(pkg: Path) -> Path | None:
    ptr = read_json(Path(pkg) / "run" / RUN_SUBDIR / ".context.json")
    return Path(ptr["context"]) if ptr and ptr.get("context") else None


def _ctx_or_none(pkg: Path) -> dict | None:
    """The loop's context for this package, or None (never raises: the off path must not change)."""
    path = _pointer(pkg)
    return read_json(path) if path else None


def prompt_for(rewrite_path: Path) -> str:
    """The prompt section for this rewrite: V2's when the loop recorded v2 in the context, else PROMPT."""
    ctx = read_json(Path(rewrite_path) / CONTEXT) or {}
    return PROMPT_V2 if ctx.get("v2") else PROMPT


def _file_sha(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _tree_sha(path: Path) -> str | None:
    """sha256 of a file, or of a directory's relative paths and file contents (``__pycache__`` skipped); None if
    absent."""
    if path.is_symlink():
        return hashlib.sha256(f"link:{os.readlink(path)}".encode()).hexdigest()
    if path.is_file():
        return _file_sha(path)
    if not path.is_dir():
        return None
    h = hashlib.sha256()
    for top, dirs, files in os.walk(path):
        dirs[:] = sorted(d for d in dirs if d != "__pycache__")
        for name in sorted(files) + [d for d in dirs if (Path(top) / d).is_symlink()]:
            f = Path(top) / name
            rel = f.relative_to(path).as_posix()
            digest = f"link:{os.readlink(f)}" if f.is_symlink() else _file_sha(f)
            h.update(f"{rel}\0{digest}\0".encode())
    return h.hexdigest()


def draft_of(pkg: Path) -> dict:
    """The draft a package is: instruction.md, environment/ and tests/ as they are on disk."""
    parts = {name: _tree_sha(Path(pkg) / name) for name in DRAFT_PARTS}
    draft = hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()[:12]
    return {"draft": draft, "draft_parts": {k: (v[:12] if v else None) for k, v in parts.items()}}


def note_final_draft(pkg: Path, rewrite_path: Path) -> None:
    """V2: the draft as the author phase ends, before the loop restores or rewrites tests/ (final_draft_*)."""
    try:
        if (read_json(Path(rewrite_path) / CONTEXT) or {}).get("v2"):
            write_json_atomic(Path(rewrite_path) / FINAL, {**draft_of(Path(pkg)), "t": time.time()})
    except Exception:  # noqa: BLE001 -- a record must not cost the rewrite
        pass


def read_turns(adir: Path) -> list[dict]:
    """The attempt's turns, oldest first: ``{"session", "turn", "commands", "output"}``. Reads turns.jsonl (the
    broker's lines: event reply/output/end) or, without it, the spool's own events.jsonl lines (kind
    commands/observation/end, as the rollouter route writes them) under the attempt's directory."""
    adir = Path(adir)
    files: list[tuple[str, Path]] = []
    if (adir / "turns.jsonl").is_file():
        files = [("", adir / "turns.jsonl")]
    else:
        files = [("", f) for f in sorted(adir.glob("events.jsonl"))]
        files += [(f.parent.name, f) for pat in ("*/events.jsonl", "*/*/events.jsonl") for f in sorted(adir.glob(pat))]
    turns: list[dict] = []
    cur: dict[str, dict] = {}
    for session, f in files:
        try:
            raw = f.read_bytes()
        except OSError:
            continue
        for line in raw.split(b"\n"):  # bytes: a U+2028 inside a string is not a line break
            if not line.strip():
                continue
            try:
                ev = json.loads(line)
            except ValueError:
                continue
            if not isinstance(ev, dict):
                continue
            kind = ev.get("event") or ev.get("kind")
            sess = str(ev.get("session") if ev.get("session") is not None else session)
            if kind in ("reply", "commands"):
                prev = cur.get(sess)
                n = ev.get("turn")
                n = int(n) if isinstance(n, int) or (isinstance(n, str) and n.isdigit()) else (
                    prev["turn"] + 1 if prev else 1)
                cmds = [c.get("keystrokes", "") if isinstance(c, dict) else str(c) for c in ev.get("commands") or []]
                cur[sess] = {"session": sess, "turn": n, "commands": cmds, "output": ""}
                turns.append(cur[sess])
            elif kind in ("output", "observation"):
                if sess not in cur:  # the terminal before the first reply
                    cur[sess] = {"session": sess, "turn": 0, "commands": [], "output": ""}
                    turns.append(cur[sess])
                text = ev.get("output") if "output" in ev else ev.get("text")
                cur[sess]["output"] += str(text or "")
    return turns


def _flat(text: str, n: int, *, tail: bool = False) -> str:
    t = re.sub(r"[ \t]+", " ", _ANSI.sub("", text or "").replace("\r", "")).strip()
    t = re.sub(r"\s*\n\s*", " ⏎ ", t)
    if len(t) <= n:
        return t
    return "..." + t[-n:] if tail else t[:n] + "..."


def _cmds(turn: dict) -> str:
    return " ; ".join(c.rstrip("\n") for c in turn["commands"] if c.strip()) or "(no command)"


def _output_tail(text: str, n: int = DIGEST_OUT_CHARS) -> str:
    t = _ANSI.sub("", text or "").replace("\r", "").rstrip()
    return t if len(t) <= n else "..." + t[-n:]


def _read_json_bounded(path: Path, sec: float = GRADER_READ_SEC):
    """read_json in a daemon thread: (value, True), or (None, False) when the read did not return in ``sec``."""
    box: list = []
    t = threading.Thread(target=lambda: box.append(read_json(path)), daemon=True)
    t.start()
    t.join(sec)
    return (box[0], True) if box else (None, False)


def _grader_row(ctx: dict, st: dict) -> tuple[dict | None, bool]:
    """(the graded row of a tool-line attempt (broker state -> the line's group record) or None, whether the record
    could be looked at; False = the mount did not answer in time, try again later)."""
    root, req = (ctx.get("stream_root") or "").strip(), st.get("request")
    if not root or not req:
        return None, True
    bst = read_json(Path(ctx["tool_dir"]) / "state" / f"{req}.json") or {}
    if not bst.get("stream") or not bst.get("batch"):
        return None, True
    g, ok = _read_json_bounded(Path(root) / os.path.basename(bst["stream"]) / "trainer" / "validation_stream"
                               / "groups" / bst["batch"] / "00000.json")
    rows = (g or {}).get("rows") or []
    return (rows[0] if rows and isinstance(rows[0], dict) else None), ok


_VNODE = re.compile(r"^(\S+::\S+)\s+(PASSED|FAILED|ERROR)\b")


def _passed_tests(row: dict) -> list[str]:
    tail = _ANSI.sub("", (row.get("verifier") or {}).get("output_tail") or "")
    out: list[str] = []
    for line in tail.splitlines():
        m, v = _NODE.match(line), _VNODE.match(line)
        state, node = (m.group(1), m.group(2)) if m else ((v.group(2), v.group(1)) if v else (None, None))
        if state == "PASSED" and _short_test(node) not in out:
            out.append(_short_test(node))
    return out


def _infra_reason(res: dict, row: dict | None) -> str:
    for src in (res, res.get("failure"), (row or {}).get("failure"), row):
        if isinstance(src, dict):
            for key in ("infra_reason", "error", "reason", "message", "detail"):
                if src.get(key):
                    return str(src[key])[:300]
    return "the measurement side gave no reason"


def refresh_digests(pkg: Path, ctx: dict, only: str | None = None) -> None:
    """Every ended attempt without a digest gets one in result.json (the broker wrote the rest) and summary.txt."""
    for d in _attempt_dirs(Path(pkg)):
        if only is not None and d.name != only:
            continue
        try:
            res = read_json(d / "result.json")
            if not res or "digest" in res or res.get("status") not in TERMINAL:
                continue
            st = read_json(d / "status.json", {}) or {}
            row, ok = _grader_row(ctx, st)
            if not ok and time.time() - (d / "result.json").stat().st_mtime < GRADER_WAIT_SEC:
                continue
            turns = read_turns(d)
            res = dict(res)
            if res.get("status") == "infra_failed" or res.get("infra_failed"):
                res["infra_reason"] = _infra_reason(res, row)
            res["digest"] = {
                "draft": st.get("draft"), "draft_parts": st.get("draft_parts"),
                "passed_tests": _passed_tests(row) if row else None,
                "turns_seen": len(turns),
                "last_turns": [{"turn": t["turn"], **({"session": t["session"]} if t["session"] else {}),
                                "commands": _cmds(t)[:500], "output_tail": _output_tail(t["output"])}
                               for t in turns[-DIGEST_TURNS:]],
            }
            write_json_atomic(d / "result.json", res)
            (d / SUMMARY).write_text(_summary_text(d.name, res))
        except Exception:  # noqa: BLE001 -- a digest must never break list/show/usage
            continue


def _summary_text(aid: str, res: dict) -> str:
    dig = res.get("digest") or {}
    head = f"attempt {aid} ({res.get('label')}): {res.get('status')}"
    if res.get("status") == "done":
        head += f", passed={res.get('passed')}, end={res.get('end')}, finish={res.get('finish_reason')}"
    lines = [head + f", turns={res.get('turns')}"]
    parts = dig.get("draft_parts") or {}
    lines.append(f"draft at try: {dig.get('draft')} (" + ", ".join(f"{k} {v}" for k, v in parts.items()) + ")")
    if res.get("infra_reason"):
        lines.append(f"infrastructure, not the student: {res['infra_reason']}")
    if res.get("harness_end"):
        lines.append("ended by the sandbox/harness, not the student's answer; the measurement grades it as failed")
    pt = dig.get("passed_tests")
    lines.append("tests passed: not available to the tool" if pt is None else
                 f"tests passed ({len(pt)}): " + (", ".join(pt) if pt else "-"))
    ft = res.get("failed_tests") or []
    lines.append(f"tests failed ({len(ft)}): " + (", ".join(ft) if ft else "-"))
    for m in (res.get("grader_messages") or [])[:8]:
        lines.append(f"  grader: {_flat(m, 300)}")
    turns = dig.get("last_turns") or []
    lines.append(f"last {len(turns)} of {dig.get('turns_seen')} turns (commands, then the end of their output):")
    for t in turns:
        lines.append(f"  turn {t['turn']}: $ {_flat(t['commands'], 300)}")
        lines.append(f"      -> {_flat(t['output_tail'], DIGEST_OUT_CHARS, tail=True) or '(no output)'}")
    return "\n".join(lines) + "\n"


def _service(tool: Path) -> tuple[str, float | None, float | None]:
    """("up" | "slow" | "down", heartbeat age, age of the pass it reports). A heartbeat with pass_started (the
    broker's between-pass beat) that is stale while its pass started within PASS_SLOW_SEC is a slow pass; without
    that field a stale heartbeat is DOWN, as before."""
    hb = read_json(Path(tool) / HEARTBEAT)
    if not hb:
        return "down", None, None
    now = time.time()
    age = now - float(hb.get("t", 0))
    if age <= BROKER_STALE_SEC:
        return "up", age, None
    if hb.get("pass_started") is not None:
        pass_age = now - float(hb["pass_started"])
        if pass_age <= PASS_SLOW_SEC:
            return "slow", age, pass_age
    return "down", age, None


def _drafts(pkg: Path, att: list[dict]) -> dict[str, str | None]:
    return {a["id"]: (read_json(Path(pkg) / "run" / RUN_SUBDIR / a["id"] / "status.json", {}) or {}).get("draft")
            for a in att}


def _which(draft: str | None, cur: str) -> str:
    return "unknown" if not draft else ("current" if draft == cur else "older")


def tally(att: list[dict], drafts: dict, cur: str, direction: str | None) -> str:
    """The current draft's line: finished, passed, against the aim of 1-3 of 4."""
    mine = [a for a in att if drafts.get(a["id"]) == cur]
    fin = [a for a in mine if a["status"] == "done"]
    n, m = len(fin), sum(bool(a["passed"]) for a in fin)
    run = sum(a["status"] not in TERMINAL for a in mine)
    aim = f"{direction}: want 1-3 of 4" if direction in ("harder", "easier") else "want 1-3 of 4"
    running = f", {run} running" if run else ""
    if n == 0:
        return (f"current draft {cur}: no finished attempt yet{running} -- the draft as it stands has not been tried "
                f"({aim})")
    head = f"current draft {cur}: {n} finished, passed {m}/{n}{running}"
    if n < 4:
        verdict = "fewer than 4 finished, no reading yet" + ("; every one passed so far" if m == n else "")
    elif m == n:
        verdict = "outside aim: every finished attempt passed" + (
            ", the task is still too easy" if direction == "harder" else "")
    elif m == 0:
        verdict = "outside aim: no finished attempt passed" + (
            ", the task is still too hard" if direction == "easier" else "")
    else:
        verdict = "within aim"
    return f"{head} -- {verdict} ({aim})"


def _list_v2(pkg: Path, ctx: dict) -> int:
    refresh_digests(pkg, ctx)
    att = attempts_of(pkg / "run" / RUN_SUBDIR)
    cur = draft_of(pkg)["draft"]
    if not att:
        print("student: no attempts yet. ./student try starts one.")
        return 0
    state, age, pass_age = _service(Path(ctx["tool_dir"]))
    if state == "down":
        seen = "never" if age is None else f"{age:.0f}s ago"
        print(f"student: the attempt service is DOWN (last heard {seen}); the attempts below are not being followed "
              f"and their state is unknown until it is back. This is an infrastructure problem, not the student.")
    elif state == "slow":
        print(f"student: the attempt service is SLOW (one long pass, started {pass_age:.0f}s ago); the states below "
              f"may lag. This is infrastructure, not the student; nothing to do.")
    drafts = _drafts(pkg, att)
    print(tally(att, drafts, cur, ctx.get("direction")))
    older_running = []
    for a in att:
        status, tail = a["status"], ""
        res = read_json(pkg / "run" / RUN_SUBDIR / a["id"] / "result.json") or {}
        which = _which(drafts.get(a["id"]), cur)
        if status == "done":
            tail = f" passed={a['passed']} finish={a['finish_reason']}"
            if res.get("harness_end"):
                tail += " (ended by the sandbox/harness, not the student's answer; the measurement grades it as failed)"
        elif status == "infra_failed":
            tail = f" (infrastructure, not the student: {res.get('infra_reason') or _infra_reason(res, None)})"[:200]
        elif status == "error":
            tail = f" (tool error: {res.get('error')})"[:200]
        elif status not in TERMINAL:
            if state == "down":
                status = "unknown"
            else:
                st = read_json(pkg / "run" / RUN_SUBDIR / a["id"] / "status.json") or {}
                last = st.get("last_event") or st.get("staged")
                if status == "running" and last and time.time() - float(last) > QUIET_SEC:
                    tail = f" (no new turn for {time.time() - float(last):.0f}s)"
                elif status == "queued" and st.get("stage_error"):
                    tail = f" (not started yet: {st['stage_error']})"[:200]
            if which == "older":
                older_running.append(a["id"])
        print(f"{a['id']}  {status:<12} turns={a['turns_reached']} draft={which}{tail}{_rollouter_tail(pkg, a['id'])}")
    if older_running:
        print(f"still running on an older draft: {' '.join(older_running)} -- their results do not describe the "
              f"current draft; ./student stop <id> frees the slot.")
    return 0


def cmd_show(pkg: Path, ctx: dict, aid: str, last: int | None = None) -> int:
    d = pkg / "run" / RUN_SUBDIR / aid
    if not re.fullmatch(r"t\d+", aid) or not d.is_dir():
        print(f"student: no attempt {aid}; ./student list shows them.")
        return 2
    refresh_digests(pkg, ctx, only=aid)
    st = read_json(d / "status.json", {}) or {}
    res = read_json(d / "result.json") or {}
    turns = read_turns(d)
    head = f"{aid}: {res.get('status') or st.get('status') or 'unknown'}"
    if res.get("status") == "done":
        head += f" passed={res.get('passed')} finish={res.get('finish_reason')}"
    print(f"{head} turns={len(turns)} draft={_which(st.get('draft'), draft_of(pkg)['draft'])}")
    sel = turns[-last:] if last else turns
    if last and len(turns) > last:
        print(f"(last {last} of {len(turns)} turns)")
    multi = len({t["session"] for t in turns}) > 1
    for t in sel:
        where = f" [{t['session']}]" if multi else ""
        print(f"turn {t['turn']}{where}: $ {_flat(_cmds(t), 200)} -> {_flat(t['output'], 200, tail=True) or '(no output)'}")
    if not turns:
        print("(no turns yet)")
    dig = res.get("digest") or {}
    if res:
        pt = dig.get("passed_tests")
        if pt is not None:
            print(f"tests passed ({len(pt)}): " + (", ".join(pt) if pt else "-"))
        if res.get("failed_tests"):
            print(f"tests failed ({len(res['failed_tests'])}): " + ", ".join(res["failed_tests"]))
        if res.get("infra_reason"):
            print(f"infrastructure, not the student: {res['infra_reason']}")
    return 0


def _usage_v2(pkg: Path, ctx: dict, out: dict) -> None:
    """rewrite.json's student_tool, V2: the draft each attempt ran on and how the submitted draft was tried."""
    refresh_digests(pkg, ctx)
    path = _pointer(pkg)
    fin = read_json((path.parent if path else Path(pkg).parent) / FINAL)
    if fin and fin.get("draft"):
        final, at = fin["draft"], "author_end"
    else:
        final, at = draft_of(pkg)["draft"], "rewrite_end"
    drafts = _drafts(pkg, out["attempts"])
    for a in out["attempts"]:
        a["draft"] = drafts.get(a["id"])
    on = [a for a in out["attempts"] if a["draft"] == final and a["status"] == "done"]
    out.update(final_draft=final, final_draft_at=at, final_draft_tried=len(on),
               final_draft_passed=sum(bool(a["passed"]) for a in on))


def _dispatch_v2(pkg: Path, argv: list[str]) -> int:
    if not argv or argv[0] in ("help", "-h", "--help"):
        print(USAGE_V2)
        return 0
    if argv[0] == "try" and len(argv) == 1:
        return cmd_try(pkg)
    if argv[0] == "stop" and len(argv) == 2:
        return cmd_stop(pkg, argv[1])
    if argv[0] == "list" and len(argv) == 1:
        return cmd_list(pkg)
    if argv[0] == "show":
        rest, last = argv[1:], None
        if "--last" in rest:
            i = rest.index("--last")
            if i + 1 >= len(rest) or not rest[i + 1].isdigit() or int(rest[i + 1]) < 1:
                print(USAGE_V2)
                return 2
            last = int(rest[i + 1])
            rest = rest[:i] + rest[i + 2:]
        if len(rest) == 1:
            return cmd_show(pkg, _ctx_or_none(pkg) or {}, rest[0], last)
    print(USAGE_V2)
    return 2


def _main_v2(pkg: Path, argv: list[str]) -> int:
    try:
        rc = _dispatch_v2(pkg, argv)
        sys.stdout.flush()
        return rc
    except BrokenPipeError:  # `./student list | grep -q ...`: the reader closed the pipe, nothing went wrong
        try:
            os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
        except OSError:
            pass
        return 0


USAGE = """usage: ./student try | stop <id> | list

  try         start one attempt by the measurement student on the package as it is now; returns at once
  stop <id>   terminate that attempt (recorded as terminated)
  list        every attempt of this rewrite and where it stands

Each attempt writes run/student/<id>/turns.jsonl while it runs and run/student/<id>/result.json when it ends."""

USAGE_V2 = """usage: ./student try | list | show <id> [--last N] | stop <id>

  try                  start one attempt by the measurement student on the package as it is now; returns at once
  list                 every attempt, the draft it ran on (current or older), and the current draft's tally
  show <id> [--last N] one line per turn (the commands, the end of their output); --last N: only the last N turns
  stop <id>            terminate that attempt (recorded as terminated)

Each attempt writes run/student/<id>/turns.jsonl while it runs and run/student/<id>/result.json when it ends;
once list or show has seen it end, result.json has a digest and run/student/<id>/summary.txt the same as text."""


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if "--pkg" in argv:
        i = argv.index("--pkg")
        pkg = Path(argv[i + 1]).resolve()
        argv = argv[:i] + argv[i + 2:]
    else:
        pkg = Path.cwd()
    ctx = _ctx_or_none(pkg)
    if ctx and ctx.get("v2"):
        return _main_v2(pkg, argv)
    if not argv or argv[0] in ("help", "-h", "--help"):
        print(USAGE)
        return 0
    if argv[0] == "try" and len(argv) == 1:
        return cmd_try(pkg)
    if argv[0] == "stop" and len(argv) == 2:
        return cmd_stop(pkg, argv[1])
    if argv[0] == "list" and len(argv) == 1:
        return cmd_list(pkg)
    print(USAGE)
    return 2


if __name__ == "__main__":
    sys.exit(main())
