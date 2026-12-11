# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""EVOLVE_HARDER_DECISIVE_HELP (with EVOLVE_NO_HISTORY; default off): a harder rewrite whose revision
descends from accepted easier rewrites gets traces/decisive/ (per easier rewrite rM -> rN: rN.diff and
before-rM.md, the attempts on rM; after.md, the attempts on the current revision; index.md) and the
DECISIVE HELP block in its prompt; every other rewrite is MRGN's. Without EVOLVE_NO_HISTORY it is a
no-op with one warning; with another history arm, EVOLVE_HARDER_RETRACT_SCAFFOLD, EVOLVE_HARDER_HELP_DIFF
or EVOLVE_HARDER_HELP_CHECK it is refused."""

from __future__ import annotations

import inspect
import json
import logging
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import evolve_codex as ec  # noqa: E402
import evolve_ondella as eo  # noqa: E402
import feedback_loop  # noqa: E402
import rewriter_v2new as v2  # noqa: E402
import test_harder_help_diff as hd  # noqa: E402
import test_history_outcome_only as oo  # noqa: E402
from tmax import layout  # noqa: E402

FLAGS = (*hd.FLAGS, "EVOLVE_HARDER_HELP_CHECK", "EVOLVE_HARDER_DECISIVE_HELP")
HEAD = "DECISIVE HELP."
FMAP = hd.FMAP


def _clean(monkeypatch, **env):
    hd._clean(monkeypatch)
    for f in FLAGS:
        if f != "EVOLVE_HIER_MEMORY":
            monkeypatch.delenv(f, raising=False)
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    monkeypatch.setattr(eo, "_harder_help_check_warned", False)
    monkeypatch.setattr(eo, "_harder_decisive_help_warned", False)


def _record(path: Path, header: dict, turns: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(x) + "\n" for x in [header, *turns]))


def _with_attempts(lineage):
    """The lineage plus attempt records: 3 on r2 (before the easier r2 -> r3), 1 on r0, 2 on r1 (not the
    input of any easier rewrite), and the signal's 4 attempts on r3 staged as traces/attempt-NN.jsonl."""
    def build(tmp_path, name):
        root, task, now, d = lineage(tmp_path, name)
        rollouts = root.run(oo.RUN).rollouts / "tw_a"
        for i, (rev, reward, extra, turns) in enumerate([
            (2, 0.0, {"finish_reason": "max_turns", "turns": 30},
             [{"turn": 30, "raw": "I could not find\nthe dedup step.", "output": ""}]),
            (2, 1.0, {"finish_reason": "submit", "turns": 9},
             [{"turn": 9, "keystrokes": [""], "analysis": "Sorted with set(); report written.", "output": ""}]),
            (2, 0.0, {"finish_reason": "error", "error": "sandbox timed out | boot"}, []),
            (0, 0.0, {"finish_reason": "submit", "turns": 4},
             [{"turn": 4, "raw": "x" * 1000, "output": ""}]),
            (1, 1.0, {"finish_reason": "submit"}, []),
            (1, 0.0, {"finish_reason": "submit", "infra_failed": True}, []),
        ]):
            _record(rollouts / f"g{100 + i}-r0.jsonl",
                    {"task": "tw_a", "rev": rev, "group": 100 + i, "rollout": 0, "reward": reward, **extra}, turns)
        for i in range(4):
            reward = 1.0 if i < 3 else 0.0
            _record(now.traces / f"attempt-{i + 1:02d}.jsonl",
                    {"task": "tw_a", "rev": 3, "group": 9, "rollout": i, "reward": reward,
                     "finish_reason": "submit", "turns": 5 + i},
                    [{"turn": 5 + i, "keystrokes": ["cat report\n"], "plan": f"Done, attempt {i}.", "output": ""}])
        return root, task, now, d
    build.__name__ = lineage.__name__
    return build


EASIER = _with_attempts(hd._easier_lineage)
HARDER_ONLY = _with_attempts(hd._harder_only_lineage)


def _run(tmp_path, monkeypatch, lineage, name, job):
    """Stage and prompt as handle() and feedback_loop.process_one do: the case rides on the signal."""
    root, task, now, d = lineage(tmp_path, name)
    eo._stage_earlier_rewrites(root, task, now, d, job=job)
    steps = eo.harder_decisive_case(task, job=job, rev=d["rev"])
    t = {"solve_sh": "", "test_state_py": ""}
    if steps:
        eo.stage_decisive(root, task, now.traces, steps)
        t["_harder_decisive_help"] = {"easier": [list(s) for s in steps], "revs": [n for _, n in steps],
                                      "path": "traces/decisive"}
    monkeypatch.setattr(v2.ts, "size_of", lambda *a, **k: {"solution_lines": 10, "verifier_asserts": 5})
    solved = 12 if job == "harder" else 0
    prompt = v2._job_prompt(now, t, job, solved, 12, 600, FMAP)
    return oo._tree(now.traces), prompt, steps


def test_off_is_unchanged(tmp_path, monkeypatch):
    for lineage in (EASIER, HARDER_ONLY):
        for job in ("easier", "harder"):
            for base in ({}, {"EVOLVE_NO_HISTORY": "1"}):
                _clean(monkeypatch, **base)
                ref = _run(tmp_path, monkeypatch, lineage, f"ref-{lineage.__name__}-{job}-{len(base)}", job)
                _clean(monkeypatch, EVOLVE_HARDER_DECISIVE_HELP="0", **base)
                got = _run(tmp_path, monkeypatch, lineage, f"zero-{lineage.__name__}-{job}-{len(base)}", job)
                assert got == ref and got[2] == []
                assert HEAD not in got[1] and "decisive" not in str(got[0])


def test_harder_on_easier_lineage_gets_staging_and_block(tmp_path, monkeypatch):
    _clean(monkeypatch, EVOLVE_NO_HISTORY="1")
    mrgn_tree, mrgn_prompt, _ = _run(tmp_path, monkeypatch, EASIER, "mrgn", "harder")
    _clean(monkeypatch, EVOLVE_NO_HISTORY="1", EVOLVE_HARDER_DECISIVE_HELP="1")
    tree, prompt, steps = _run(tmp_path, monkeypatch, EASIER, "decisive", "harder")
    assert steps == [(0, 1), (2, 3)]  # oldest first; the harder r1 -> r2 is not help
    staged = {k: v.decode() for k, v in tree.items() if k.startswith("decisive/")}
    assert set(staged) == {f"decisive/{f}" for f in
                           ("r1.diff", "r3.diff", "before-r0.md", "before-r2.md", "after.md", "index.md")}
    assert {k: v for k, v in tree.items() if not k.startswith("decisive/")} == mrgn_tree
    # The diffs are the help-diff staging's.
    task = layout.Root(tmp_path / "decisive" / "root").evolution.task("tw_a")
    assert staged["decisive/r1.diff"] == eo._help_diff(task, 0, 1)
    assert staged["decisive/r3.diff"] == eo._help_diff(task, 2, 3)
    assert "SOLUTION-SECRET" not in staged["decisive/r3.diff"] and "+Hint: use set()." in staged["decisive/r3.diff"]

    before = staged["decisive/before-r2.md"]
    assert "3 attempts: 1 PASS, 2 fail, 0 infra-failed." in before
    rows = [ln for ln in before.splitlines() if ln.startswith(f"| {oo.RUN}")]
    assert rows == [
        f"| {oo.RUN} g100 #0 | fail | 0.0 | max_turns | 30 | I could not find the dedup step. |",
        f"| {oo.RUN} g101 #0 | PASS | 1.0 | submit | 9 | Sorted with set(); report written. |",
        f"| {oo.RUN} g102 #0 | fail | 0.0 | error | - | note: sandbox timed out / boot |",
    ]
    r0 = staged["decisive/before-r0.md"]
    assert "1 attempts: 0 PASS, 1 fail" in r0
    row = [ln for ln in r0.splitlines() if ln.startswith(f"| {oo.RUN}")][0]
    assert row.endswith("x" * 297 + "... |")  # excerpt cut at 300 characters
    after = staged["decisive/after.md"]
    assert "4 attempts: 3 PASS, 1 fail, 0 infra-failed." in after
    assert "| attempt-01.jsonl | PASS | 1.0 | submit | 5 | Done, attempt 0. |" in after
    assert "| attempt-04.jsonl | fail | 0.0 | submit | 8 | Done, attempt 3. |" in after
    assert staged["decisive/index.md"].splitlines()[-3:] == [
        "- easier rewrite r0 -> r1: r1.diff (its diff), before-r0.md (the 1 attempts on r0)",
        "- easier rewrite r2 -> r3: r3.diff (its diff), before-r2.md (the 3 attempts on r2)",
        "- after.md: the 4 attempts on the current revision",
    ]

    block = v2._DECISIVE_HELP.format(revs="r1, r3", attempts=12)
    assert prompt.count(block) == 1 and "(revisions r1, r3)" in block and "run/decisive.md" in block
    assert prompt.replace(block, "") == mrgn_prompt
    assert "SECRET-REASON" not in prompt and "traces/history" not in prompt
    # Deterministic: a second staging of the same lineage gives the same pages (the diffs carry file mtimes).
    again = _run(tmp_path, monkeypatch, EASIER, "decisive-again", "harder")[0]
    assert {k: v for k, v in again.items() if k.endswith(".md")} == {k: v for k, v in tree.items() if k.endswith(".md")}


def test_rows_are_capped(tmp_path, monkeypatch):
    _clean(monkeypatch, EVOLVE_NO_HISTORY="1", EVOLVE_HARDER_DECISIVE_HELP="1")
    root, task, now, d = EASIER(tmp_path, "many")
    rollouts = root.run(oo.RUN).rollouts / "tw_a"
    for i in range(60):
        _record(rollouts / f"g{500 + i}-r0.jsonl",
                {"task": "tw_a", "rev": 2, "group": 500 + i, "rollout": 0, "reward": 0.0}, [])
    eo.stage_decisive(root, task, now.traces, [(2, 3)])
    text = (now.traces / "decisive" / "before-r2.md").read_text()
    assert "63 attempts: 1 PASS, 62 fail" in text
    assert sum(1 for ln in text.splitlines() if ln.startswith(f"| {oo.RUN}")) == eo.DECISIVE_MAX_ROWS
    assert text.endswith("... 23 more attempts not shown (counted above)\n")


def test_harder_without_easier_lineage_is_mrgn(tmp_path, monkeypatch):
    _clean(monkeypatch, EVOLVE_NO_HISTORY="1")
    ref = _run(tmp_path, monkeypatch, HARDER_ONLY, "mrgn", "harder")
    _clean(monkeypatch, EVOLVE_NO_HISTORY="1", EVOLVE_HARDER_DECISIVE_HELP="1")
    got = _run(tmp_path, monkeypatch, HARDER_ONLY, "decisive", "harder")
    assert got == ref and got[2] == []
    root, task, now, d = EASIER(tmp_path, "orig")
    assert eo.harder_decisive_case(task, job="harder", rev=0) == []


def test_easier_is_mrgn(tmp_path, monkeypatch):
    for lineage in (EASIER, HARDER_ONLY):
        _clean(monkeypatch, EVOLVE_NO_HISTORY="1")
        ref = _run(tmp_path, monkeypatch, lineage, f"mrgn-{lineage.__name__}", "easier")
        _clean(monkeypatch, EVOLVE_NO_HISTORY="1", EVOLVE_HARDER_DECISIVE_HELP="1")
        got = _run(tmp_path, monkeypatch, lineage, f"decisive-{lineage.__name__}", "easier")
        assert got == ref and got[2] == []
    root, task, now, d = EASIER(tmp_path, "carry")
    monkeypatch.setattr(v2.ts, "size_of", lambda *a, **k: {"solution_lines": 10, "verifier_asserts": 5})
    plain = v2._job_prompt(now, {"solve_sh": "", "test_state_py": ""}, "easier", 0, 12, 600, FMAP)
    carried = v2._job_prompt(now, {"solve_sh": "", "test_state_py": "", "_harder_decisive_help": {"revs": [1]}},
                             "easier", 0, 12, 600, FMAP)
    assert carried == plain


@pytest.mark.parametrize("other,value", [("EVOLVE_HISTORY_HARDER", "1"), ("EVOLVE_HISTORY_OUTCOME_ONLY", "1"),
                                         ("EVOLVE_EASIER_OUTCOME_FACT", "1"),
                                         ("EVOLVE_HARDER_RETRACT_SCAFFOLD", "1"),
                                         ("EVOLVE_HARDER_RETRACT_SCAFFOLD", "start_pre_easier"),
                                         ("EVOLVE_HARDER_HELP_DIFF", "1"),
                                         ("EVOLVE_HARDER_HELP_CHECK", "1")])
def test_conflicting_flags_are_refused(monkeypatch, other, value):
    for env in ({}, {"EVOLVE_NO_HISTORY": "1"}):
        _clean(monkeypatch, EVOLVE_HARDER_DECISIVE_HELP="1", **{other: value}, **env)
        with pytest.raises(ValueError, match="cannot be combined"):
            eo.check_history_flags()
        with pytest.raises(ValueError, match="cannot be combined"):
            eo.harder_decisive_help()
    _clean(monkeypatch, EVOLVE_HARDER_DECISIVE_HELP="1", **{other: value})
    monkeypatch.setattr(sys, "argv", ["evolve_ondella", "--once"])
    with pytest.raises(ValueError, match="cannot be combined"):
        eo.main()


def test_alone_is_accepted(monkeypatch):
    _clean(monkeypatch, EVOLVE_NO_HISTORY="1", EVOLVE_HARDER_DECISIVE_HELP="1")
    eo.check_history_flags()
    assert eo.harder_decisive_help() and ec.harder_decisive_help()
    assert "EVOLVE_HARDER_DECISIVE_HELP" in eo.REWRITER_FLAGS  # the startup flag log line


def test_without_no_history_is_a_noop_with_one_warning(tmp_path, monkeypatch, caplog):
    refs = {}
    for job in ("easier", "harder"):
        _clean(monkeypatch)
        refs[job] = _run(tmp_path, monkeypatch, EASIER, f"ref-{job}", job)
    _clean(monkeypatch, EVOLVE_HARDER_DECISIVE_HELP="1")
    with caplog.at_level(logging.WARNING, logger="evolve"):
        for job in ("easier", "harder"):
            assert _run(tmp_path, monkeypatch, EASIER, f"alone-{job}", job) == refs[job]
        assert not eo.harder_decisive_help() and not ec.harder_decisive_help()
    warnings = [r for r in caplog.records if "EVOLVE_HARDER_DECISIVE_HELP" in r.getMessage()]
    assert len(warnings) == 1


def test_a0_rewriter_warns_once(monkeypatch, caplog):
    _clean(monkeypatch, EVOLVE_NO_HISTORY="1", EVOLVE_HARDER_DECISIVE_HELP="1", EVOLVE_REWRITER="")
    with caplog.at_level(logging.WARNING, logger="evolve"):
        assert eo.harder_decisive_help() and eo.harder_decisive_help()
    warnings = [r for r in caplog.records if "EVOLVE_HARDER_DECISIVE_HELP" in r.getMessage()]
    assert len(warnings) == 1 and "v2new/opus_short" in warnings[0].getMessage()


def test_the_case_rides_on_the_signal():
    # handle() stages traces/decisive and puts the case on the signal; process_one hands it to the task
    # dict and the rewrite record.
    src = inspect.getsource(eo.handle)
    assert "stage_decisive(root, task, rewrite.traces, decisive_steps)" in src
    assert 'd["harder_decisive_help"]' in src and '"files"' in src
    fl = inspect.getsource(feedback_loop.process_one)
    assert 'task["_harder_decisive_help"] = signal["harder_decisive_help"]' in fl
    assert 'rec["harder_decisive_help"] = signal["harder_decisive_help"]' in fl
