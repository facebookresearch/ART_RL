# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""EVOLVE_STUDENT_TOOL_V2 (from the tool-usage audit). Off: prompt, list/result output, usage
(rewrite.json) and the try record are byte-identical to the arm commit. On: the prompt, the draft per try, the list
tally and draft marks, show, digest + summary.txt, final_draft_* (author-end draft), SIGPIPE, the infra reason, slow
vs DOWN from the heartbeat, and both turn formats (the tool line's turns.jsonl, the rollouter's events.jsonl)."""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
import time
import types
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import evolve_codex  # noqa: F401 -- ./student try imports it from the harness directory
import student_tool as stool

EVO = Path(__file__).resolve().parents[1]
ARM_COMMIT = "21103808bc"  # student_tool.py as V2 was merged onto it: what off must reproduce (update when off changes on purpose)


def _setup(tmp_path, monkeypatch, *, v2, direction="harder"):
    monkeypatch.setenv(stool.ENV, "1")
    monkeypatch.setenv(stool.DIR_ENV, str(tmp_path / "tool"))
    monkeypatch.setenv(stool.MAX_ENV, "4")
    monkeypatch.setenv(stool.STREAM_ROOT_ENV, str(tmp_path / "streams"))
    if v2:
        monkeypatch.setenv(stool.V2_ENV, "1")
    else:
        monkeypatch.delenv(stool.V2_ENV, raising=False)
    rewrite = tmp_path / f"20261126-010101Z--{direction}"
    pkg = rewrite / "package"
    for d in ("tests", "environment", "solution", "run"):
        (pkg / d).mkdir(parents=True, exist_ok=True)
    (pkg / "instruction.md").write_text("do it\n")
    (pkg / "environment" / "Dockerfile").write_text("FROM x\n")
    (pkg / "tests" / "test_outputs.py").write_text("def test_a():\n    pass\n")
    (pkg / "solution" / "solve.sh").write_text("echo\n")
    (pkg / "AGENTS.md").write_text("role\n")
    row = {"metadata": {"instance_id": "t1", "rev": 1}}
    # the loop passes direction=job whether or not V2 is on
    stool.write_context(rewrite, task="t1", input_rev=1, input_row=row, resources={"cpu": 1},
                        root_name="c122s60--evb3-S6SV-p1l", direction=direction)
    stool.install(pkg, rewrite)
    fake_eo = types.SimpleNamespace(
        strip_harness=lambda p: [__import__("shutil").rmtree(p / n, ignore_errors=True) for n in ("run",)],
        candidate_row=lambda p, r, meta: {"metadata": {"instance_id": meta["task"], "rev": meta["input_rev"] + 1}},
    )
    monkeypatch.setitem(sys.modules, "evolve_ondella", fake_eo)
    beat(tmp_path)
    return pkg, rewrite


def beat(tmp_path, age=0.0, **extra):
    stool.write_json_atomic(tmp_path / "tool" / stool.HEARTBEAT, {"t": time.time() - age, "pid": 1, **extra})


def _attempt(pkg, aid, *, status="running", draft=None, created=None):
    """An attempt as ./student try leaves it (without the request plumbing)."""
    d = pkg / "run" / "student" / aid
    d.mkdir(parents=True)
    st = {"id": aid, "request": f"req-{aid}", "label": f"STS6SVR2T{aid[1:]}", "status": status,
          "created": created if created is not None else time.time()}
    if draft is not None:
        st.update(draft)
    stool.write_json_atomic(d / "status.json", st)
    return d


def _turns(d, n, reply="REPLYTEXT"):
    with open(d / "turns.jsonl", "a") as f:
        for i in range(1, n + 1):
            f.write(json.dumps({"turn": i, "event": "reply", "reply": reply, "commands": [f"cmd{i} arg\n"],
                                "task_complete": False, "parse_error": False, "t": "x"}) + "\n")
            f.write(json.dumps({"turn": i, "event": "output", "output": f"out{i}\n" + "x" * 400 + f" END{i}\n",
                                "t": "x"}) + "\n")
        f.write(json.dumps({"event": "end", "finish_reason": "submit", "turns": n, "submitted": True}) + "\n")


def _finish(d, *, passed, status="done", turns=6, **extra):
    """What the broker writes when the line has graded the attempt."""
    _turns(d, turns)
    st = json.loads((d / "status.json").read_text())
    st["status"] = status
    stool.write_json_atomic(d / "status.json", st)
    res = {"id": d.name, "label": st["label"], "status": status, "passed": passed if status == "done" else False,
           "reward": 1.0 if passed else 0.0, "failed_tests": [] if passed else ["test_b"],
           "grader_messages": [] if passed else ["test_b: assert 1 == 2"], "turns": turns,
           "finish_reason": "submit", "end": "submit", "submitted": True, "infra_failed": status == "infra_failed",
           "harness_end": False, "failure": {}, **extra}
    stool.write_json_atomic(d / "result.json", res)
    return res


def _grader(tmp_path, aid, tail):
    """The broker's state for the attempt and the line's group record with the grader output."""
    stream, batch = f"/elsewhere/stream-{aid}", f"batch-{aid}"
    stool.write_json_atomic(tmp_path / "tool" / "state" / f"req-{aid}.json", {"stream": stream, "batch": batch})
    stool.write_json_atomic(tmp_path / "streams" / f"stream-{aid}" / "trainer" / "validation_stream" / "groups" / batch
                            / "00000.json", {"rows": [{"verifier": {"output_tail": tail}, "reward": 1.0}]})


def _old_module():
    try:
        src = subprocess.run(["git", "show", f"{ARM_COMMIT}:torchtitan/experiments/rl/examples/tmax/evolution/"
                              "student_tool.py"], cwd=EVO, capture_output=True, text=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        pytest.skip(f"arm commit {ARM_COMMIT} not available")
    path = EVO / "tests" / f".old_student_tool_{os.getpid()}.py"
    path.write_text(src)
    try:
        spec = importlib.util.spec_from_file_location("_old_student_tool", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    finally:
        path.unlink()
    return mod


# --------------------------------------------------------------------------- off: byte-identical


def test_v2_flag_off_by_default_and_validated(monkeypatch):
    monkeypatch.delenv(stool.V2_ENV, raising=False)
    assert stool.v2_enabled() is False
    monkeypatch.setenv(stool.V2_ENV, "1")
    assert stool.v2_enabled() is True
    monkeypatch.setenv(stool.V2_ENV, "on")
    with pytest.raises(ValueError):
        stool.v2_enabled()


def test_off_is_byte_identical_to_the_arm_commit(tmp_path, monkeypatch, capsys):
    old = _old_module()
    pkg, rewrite = _setup(tmp_path, monkeypatch, v2=False)
    assert stool.PROMPT == old.PROMPT and stool.USAGE == old.USAGE
    assert stool.prompt_for(rewrite) == old.PROMPT
    ctx = json.loads((rewrite / stool.CONTEXT).read_text())
    other = tmp_path / "old_rewrite"
    old.write_context(other, task="t1", input_rev=1, input_row={"metadata": {"instance_id": "t1", "rev": 1}},
                      resources={"cpu": 1}, root_name="c122s60--evb3-S6SV-p1l")
    octx = json.loads((other / old.CONTEXT).read_text())
    assert sorted(ctx) == sorted(octx)
    assert {k: v for k, v in ctx.items() if k not in ("created", "harness_dir")} == {
        k: v for k, v in octx.items() if k not in ("created", "harness_dir")}
    # attempts in every state the list distinguishes
    _finish(_attempt(pkg, "t1", created=1), passed=True)
    _finish(_attempt(pkg, "t2", created=2), passed=False)
    _finish(_attempt(pkg, "t3", created=3), passed=False, status="infra_failed", failure={"error": "box gone"})
    d4 = _attempt(pkg, "t4", created=4)
    st = json.loads((d4 / "status.json").read_text())
    st["last_event"] = time.time() - 2 * stool.QUIET_SEC
    stool.write_json_atomic(d4 / "status.json", st)
    for args in (["list"], ["help"], ["bogus"], ["show", "t1"]):
        assert stool.main(["--pkg", str(pkg), *args]) == old.main(["--pkg", str(pkg), *args])
        out = capsys.readouterr().out
        mine, theirs = out[: len(out) // 2], out[len(out) // 2:]
        assert mine == theirs, args
    assert stool.usage(pkg, stopped=["t4"]) == old.usage(pkg, stopped=["t4"])
    for aid in ("t1", "t2", "t3"):
        res = json.loads((pkg / "run" / "student" / aid / "result.json").read_text())
        assert "digest" not in res and "infra_reason" not in res
        assert not (pkg / "run" / "student" / aid / stool.SUMMARY).exists()
    stool.note_final_draft(pkg, rewrite)
    assert not (rewrite / stool.FINAL).exists()
    row = {"reward": 1.0, "finish_reason": "submit", "verifier": {"output_tail": "PASSED t.py::test_a\n"}}
    assert stool.result_of(row) == old.result_of(row)


def test_off_try_record_and_message_unchanged(tmp_path, monkeypatch, capsys):
    pkg, _ = _setup(tmp_path, monkeypatch, v2=False)
    assert stool.cmd_try(pkg) == 0
    out = capsys.readouterr().out
    assert out == ("student: started attempt t1. It runs in the background; follow run/student/t1/turns.jsonl, "
                   "result.json appears when it ends. Stop it with ./student stop t1.\n")
    st = json.loads((pkg / "run" / "student" / "t1" / "status.json").read_text())
    assert sorted(st) == ["created", "id", "label", "request", "status"]


# --------------------------------------------------------------------------- on


def test_v2_context_records_itself_direction_and_stream_root(tmp_path, monkeypatch):
    _, rewrite = _setup(tmp_path, monkeypatch, v2=True, direction="easier")
    ctx = json.loads((rewrite / stool.CONTEXT).read_text())
    assert ctx["v2"] is True and ctx["direction"] == "easier" and ctx["stream_root"] == str(tmp_path / "streams")
    other = tmp_path / "20261126-020202Z--harder"
    stool.write_context(other, task="t1", input_rev=1, input_row=None, resources=None, root_name="x--evb3-S6SV-p1l")
    assert json.loads((other / stool.CONTEXT).read_text())["direction"] == "harder"  # from the rewrite's name


def test_v2_prompt_says_how_to_read_the_attempts(tmp_path, monkeypatch):
    _, rewrite = _setup(tmp_path, monkeypatch, v2=True)
    p = stool.prompt_for(rewrite)
    assert p == stool.PROMPT_V2 != stool.PROMPT
    assert "(optional)" not in p and "for your information only" not in p
    for phrase in ("batches of 4", "4 of 4 passed means the task is still too easy",
                   "0 of 4 passed means it is still too hard", "1-3 of 4 passed is in line with the aim",
                   "The last batch must run on the exact draft you submit", "if you do, run a new batch",
                   "last 3-5 turns", "tighten the\n  tests and state the requirement in instruction.md",
                   "grades with your own tests/", "blind session", "every few minutes",
                   "stop the attempts still running on the older draft", "its own fresh sandbox",
                   "failing lines of the grader's output", "./student show <id> [--last N]", "draft=current"):
        assert phrase in p, phrase


def test_v2_try_records_the_draft_it_ran_on(tmp_path, monkeypatch, capsys):
    pkg, _ = _setup(tmp_path, monkeypatch, v2=True)
    assert stool.cmd_try(pkg) == 0
    st = json.loads((pkg / "run" / "student" / "t1" / "status.json").read_text())
    assert st["draft"] == stool.draft_of(pkg)["draft"] and set(st["draft_parts"]) == set(stool.DRAFT_PARTS)
    assert f"on draft {st['draft']}" in capsys.readouterr().out
    a = stool.draft_of(pkg)["draft"]
    (pkg / "solution" / "solve.sh").write_text("changed\n")  # not part of the draft
    (pkg / "run" / "notes.md").write_text("scratch\n")
    assert stool.draft_of(pkg)["draft"] == a
    for path in ("instruction.md", "environment/Dockerfile", "tests/test_outputs.py"):
        before = stool.draft_of(pkg)["draft"]
        (pkg / path).write_text((pkg / path).read_text() + "#\n")
        assert stool.draft_of(pkg)["draft"] != before, path


def test_v2_list_tally_marks_drafts_and_older_running(tmp_path, monkeypatch, capsys):
    pkg, _ = _setup(tmp_path, monkeypatch, v2=True, direction="harder")
    a = stool.draft_of(pkg)
    for i in range(1, 5):
        _finish(_attempt(pkg, f"t{i}", draft=a, created=i), passed=True)
    _attempt(pkg, "t5", draft=a, created=5)  # still running on draft A
    assert stool.main(["--pkg", str(pkg), "list"]) == 0
    out = capsys.readouterr().out.splitlines()
    assert out[0] == (f"current draft {a['draft']}: 4 finished, passed 4/4, 1 running -- outside aim: every finished "
                      f"attempt passed, the task is still too easy (harder: want 1-3 of 4)")
    assert all(" draft=current" in line for line in out[1:6])
    # the author changes the instruction: nothing has run on the draft as it stands
    (pkg / "instruction.md").write_text("do it, and say how\n")
    b = stool.draft_of(pkg)["draft"]
    assert stool.main(["--pkg", str(pkg), "list"]) == 0
    out = capsys.readouterr().out.splitlines()
    assert out[0] == (f"current draft {b}: no finished attempt yet -- the draft as it stands has not been tried "
                      f"(harder: want 1-3 of 4)")
    assert all(" draft=older" in line for line in out[1:6])
    assert out[-1].startswith("still running on an older draft: t5 --") and "./student stop <id>" in out[-1]


def test_v2_tally_against_the_aim():
    att = [{"id": f"t{i}", "status": "done", "passed": p} for i, p in enumerate([False] * 4, 1)]
    drafts = {a["id"]: "d" for a in att}
    assert stool.tally(att, drafts, "d", "easier").endswith(
        "4 finished, passed 0/4 -- outside aim: no finished attempt passed, the task is still too hard "
        "(easier: want 1-3 of 4)")
    att[0]["passed"] = att[1]["passed"] = True
    assert stool.tally(att, drafts, "d", "easier").endswith("passed 2/4 -- within aim (easier: want 1-3 of 4)")
    assert stool.tally(att[:2], drafts, "d", "harder").endswith(
        "2 finished, passed 2/2 -- fewer than 4 finished, no reading yet; every one passed so far "
        "(harder: want 1-3 of 4)")
    assert "(want 1-3 of 4)" in stool.tally(att, drafts, "d", None)


def test_v2_digest_and_summary_on_an_ended_attempt(tmp_path, monkeypatch, capsys):
    pkg, _ = _setup(tmp_path, monkeypatch, v2=True)
    a = stool.draft_of(pkg)
    d = _attempt(pkg, "t1", draft=a)
    _finish(d, passed=True, turns=7)
    _grader(tmp_path, "t1", "\x1b[32mPASSED\x1b[0m tests/test_outputs.py::test_a\n"
                            "tests/test_outputs.py::test_c[1] PASSED [ 50%]\n1 passed\n")
    assert stool.main(["--pkg", str(pkg), "list"]) == 0
    capsys.readouterr()
    res = json.loads((d / "result.json").read_text())
    dig = res["digest"]
    assert dig["draft"] == a["draft"] and dig["draft_parts"] == a["draft_parts"]
    assert dig["passed_tests"] == ["test_a", "test_c"] and dig["turns_seen"] == 7
    assert [t["turn"] for t in dig["last_turns"]] == [3, 4, 5, 6, 7]
    assert dig["last_turns"][-1]["commands"] == "cmd7 arg"
    tail = dig["last_turns"][-1]["output_tail"]
    assert tail.endswith("END7") and len(tail) <= stool.DIGEST_OUT_CHARS + 3
    assert res["passed"] is True and res["status"] == "done"  # the broker's fields are kept
    text = (d / stool.SUMMARY).read_text()
    assert 8 <= len(text.splitlines()) <= 60
    assert "tests passed (2): test_a, test_c" in text and f"draft at try: {a['draft']}" in text
    assert "REPLYTEXT" not in json.dumps(dig) and "REPLYTEXT" not in text
    # written once: a later list leaves it alone
    stool.write_json_atomic(d / "result.json", {**res, "digest": {"kept": 1}})
    stool.main(["--pkg", str(pkg), "list"])
    assert json.loads((d / "result.json").read_text())["digest"] == {"kept": 1}


def test_v2_digest_without_grader_output_says_so(tmp_path, monkeypatch, capsys):
    pkg, _ = _setup(tmp_path, monkeypatch, v2=True)
    d = _attempt(pkg, "t1", draft=stool.draft_of(pkg))
    _finish(d, passed=False, turns=2)
    stool.main(["--pkg", str(pkg), "list"])
    res = json.loads((d / "result.json").read_text())
    assert res["digest"]["passed_tests"] is None
    assert "tests passed: not available to the tool" in (d / stool.SUMMARY).read_text()


def test_v2_show_one_line_per_turn(tmp_path, monkeypatch, capsys):
    pkg, _ = _setup(tmp_path, monkeypatch, v2=True)
    d = _attempt(pkg, "t1", draft=stool.draft_of(pkg))
    _turns(d, 4)  # still running
    assert stool.main(["--pkg", str(pkg), "show", "t1"]) == 0
    out = capsys.readouterr().out.splitlines()
    assert out[0] == "t1: running turns=4 draft=current"
    assert [line.split(":")[0] for line in out[1:]] == ["turn 1", "turn 2", "turn 3", "turn 4"]
    assert out[1].startswith("turn 1: $ cmd1 arg -> ...") and out[1].endswith("END1")
    assert all(len(line) < 450 for line in out)
    assert stool.main(["--pkg", str(pkg), "show", "--last", "2", "t1"]) == 0
    out = capsys.readouterr().out
    assert "(last 2 of 4 turns)" in out and "turn 3:" in out and "turn 1:" not in out
    assert "REPLYTEXT" not in out
    assert stool.main(["--pkg", str(pkg), "show", "t9"]) == 2
    assert stool.main(["--pkg", str(pkg), "show", "t1", "--last", "0"]) == 2
    capsys.readouterr()


def test_v2_reads_the_rollouter_jsonl_spool_format(tmp_path, monkeypatch, capsys):
    pkg, _ = _setup(tmp_path, monkeypatch, v2=True)
    d = _attempt(pkg, "t1", draft=stool.draft_of(pkg))
    lines = [{"seq": 0, "t": 1.0, "kind": "observation", "text": "$ "}]
    for i in range(1, 4):
        lines.append({"seq": 2 * i - 1, "t": 1.0, "kind": "commands", "turn": i, "reply": "REPLYTEXT",
                      "commands": [{"keystrokes": f"ls {i}\n", "duration": 1}]})
        lines.append({"seq": 2 * i, "t": 1.0, "kind": "observation", "text": f"file{i} more\n"})
    lines.append({"seq": 7, "t": 1.0, "kind": "end", "finish_reason": "submit", "turns": 3})
    (d / "turns" / "0").mkdir(parents=True)
    (d / "turns" / "0" / "events.jsonl").write_text(
        "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in lines))
    turns = stool.read_turns(d)
    assert [t["turn"] for t in turns] == [0, 1, 2, 3] and turns[2]["commands"] == ["ls 2\n"]
    assert turns[3]["output"].startswith("file3")
    # the same events copied raw into turns.jsonl read the same way
    (d / "turns.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in lines))
    assert [(t["turn"], t["commands"]) for t in stool.read_turns(d)] == [(t["turn"], t["commands"]) for t in turns]
    assert stool.main(["--pkg", str(pkg), "show", "t1", "--last", "1"]) == 0
    out = capsys.readouterr().out
    assert "turn 3: $ ls 3 -> file3" in out and "REPLYTEXT" not in out


def test_v2_usage_counts_tries_on_the_draft_the_author_submitted(tmp_path, monkeypatch):
    pkg, rewrite = _setup(tmp_path, monkeypatch, v2=True)
    a = stool.draft_of(pkg)
    _finish(_attempt(pkg, "t1", draft=a, created=1), passed=True)
    _finish(_attempt(pkg, "t2", draft=a, created=2), passed=False)
    # the audit's case: the last try is followed by an instruction change, then the author submits
    (pkg / "instruction.md").write_text("changed after the last try\n")
    stool.note_final_draft(pkg, rewrite)
    use = stool.usage(pkg)
    assert use["final_draft_tried"] == 0 and use["final_draft_passed"] == 0 and use["final_draft_at"] == "author_end"
    assert [x["draft"] for x in use["attempts"]] == [a["draft"], a["draft"]]
    # tried on the submitted draft; then the loop ships the previous grader into tests/: still counted
    b = stool.draft_of(pkg)
    _finish(_attempt(pkg, "t3", draft=b, created=3), passed=True)
    _finish(_attempt(pkg, "t4", draft=b, created=4), passed=False)
    _attempt(pkg, "t5", draft=b, created=5)
    stool.note_final_draft(pkg, rewrite)
    (pkg / "tests" / "test_outputs.py").write_text("def test_previous_grader():\n    pass\n")
    use = stool.usage(pkg, stopped=["t5"])
    assert (use["final_draft"], use["final_draft_tried"], use["final_draft_passed"]) == (b["draft"], 2, 1)
    assert {k for k in use if k.startswith("final_draft")} == {
        "final_draft", "final_draft_at", "final_draft_tried", "final_draft_passed"}
    # no author-end record: the package as the rewrite ended
    (rewrite / stool.FINAL).unlink()
    assert stool.usage(pkg)["final_draft_at"] == "rewrite_end"
    # the digests are written for every ended attempt by the time the loop records usage
    assert all("digest" in json.loads((pkg / "run" / "student" / f"t{i}" / "result.json").read_text())
               for i in (1, 2, 3, 4))


def test_v2_infra_failed_carries_the_measurement_reason(tmp_path, monkeypatch, capsys):
    pkg, _ = _setup(tmp_path, monkeypatch, v2=True)
    dr = stool.draft_of(pkg)
    d1 = _attempt(pkg, "t1", draft=dr, created=1)
    _finish(d1, passed=False, status="infra_failed", failure={"error": "sandbox create failed: quota"})
    d2 = _attempt(pkg, "t2", draft=dr, created=2)
    _finish(d2, passed=False, status="infra_failed")
    stool.main(["--pkg", str(pkg), "list"])
    out = capsys.readouterr().out
    assert json.loads((d1 / "result.json").read_text())["infra_reason"] == "sandbox create failed: quota"
    assert json.loads((d2 / "result.json").read_text())["infra_reason"] == "the measurement side gave no reason"
    assert "(infrastructure, not the student: sandbox create failed: quota)" in out
    assert "(infrastructure, not the student: the measurement side gave no reason)" in out


def test_v2_heartbeat_pass_started_tells_slow_from_down(tmp_path, monkeypatch, capsys):
    pkg, _ = _setup(tmp_path, monkeypatch, v2=True)
    _attempt(pkg, "t1", draft=stool.draft_of(pkg))
    beat(tmp_path, age=200, pass_started=time.time() - 250)
    stool.main(["--pkg", str(pkg), "list"])
    out = capsys.readouterr().out
    assert "SLOW" in out and "DOWN" not in out and "t1  running" in out
    beat(tmp_path, age=200)  # no pass_started: as before
    stool.main(["--pkg", str(pkg), "list"])
    out = capsys.readouterr().out
    assert "DOWN" in out and "t1  unknown" in out
    beat(tmp_path, age=2000, pass_started=time.time() - 2000)
    stool.main(["--pkg", str(pkg), "list"])
    assert "DOWN" in capsys.readouterr().out


def test_v2_broken_pipe_is_quiet(tmp_path, monkeypatch):
    pkg, _ = _setup(tmp_path, monkeypatch, v2=True)
    dr = stool.draft_of(pkg)
    for i in range(1, 400):
        _attempt(pkg, f"t{i}", draft=dr, created=i)
    r, w = os.pipe()
    os.close(r)
    env = {**os.environ, stool.V2_ENV: "0"}  # the CLI reads V2 from the context, not its own environment
    proc = subprocess.run([sys.executable, str(EVO / "student_tool.py"), "--pkg", str(pkg), "list"],
                          stdout=w, stderr=subprocess.PIPE, text=True, env=env, timeout=120)
    os.close(w)
    assert proc.returncode == 0 and "Traceback" not in proc.stderr and "BrokenPipe" not in proc.stderr

    def boom(*a):
        raise BrokenPipeError

    monkeypatch.setattr(stool, "_dispatch_v2", boom)
    monkeypatch.setattr(stool.os, "dup2", lambda *a: None)
    assert stool.main(["--pkg", str(pkg), "list"]) == 0


def test_rewriter_notes_the_final_draft_before_the_grader_steps():
    src = (EVO / "rewriter_v2new.py").read_text()
    i = src.index("student_tool.note_final_draft(pkg, rewrite.path)")
    j = src.index("# The previous grader ships byte-for-byte.")
    assert i < j and src.count("student_tool.prompt_for(rewrite.path)") == 1
    assert "direction=job" in (EVO / "evolve_ondella.py").read_text()


def test_v2_digest_waits_for_a_grader_mount_that_does_not_answer(tmp_path, monkeypatch, capsys):
    pkg, _ = _setup(tmp_path, monkeypatch, v2=True)
    d = _attempt(pkg, "t1", draft=stool.draft_of(pkg))
    _finish(d, passed=True, turns=2)
    _grader(tmp_path, "t1", "PASSED t.py::test_a\n")
    monkeypatch.setattr(stool, "_read_json_bounded", lambda path, sec=0: (None, False))
    stool.main(["--pkg", str(pkg), "list"])
    assert "digest" not in json.loads((d / "result.json").read_text())  # not yet: the next list tries again
    old = time.time() - stool.GRADER_WAIT_SEC - 5
    os.utime(d / "result.json", (old, old))
    stool.main(["--pkg", str(pkg), "list"])
    assert json.loads((d / "result.json").read_text())["digest"]["passed_tests"] is None
    capsys.readouterr()
