# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""One TB-2.1 evaluation, scored the way r4's in-run eval reports it.

    python -m backbone.tinker.eval_summary <eval dir>

Reads ``<eval dir>/trainer/validation_traces/step-0/index.json`` (one row per
trial) and writes ``<eval dir>/summary_r4.json``, printing the same lines:

- strict avg@k: mean reward over every expected trial; an unsubmitted trial is
  shadow-graded but scores 0, and an infra-failed trial counts as a fail (r4's
  headline). pass@k: tasks with at least one passing trial.
- non-strict avg@k: also counts unsubmitted trials whose shadow grade passed.
- the three task counts the workspace asks for (mixed / every trial passed /
  none passed), on the strict rewards.
- finish-reason split and infra-failed trials, with the per-trial agent turns.
"""

from __future__ import annotations

import collections
import json
import re
import statistics
import sys
from pathlib import Path


def main() -> None:
    eval_dir = Path(sys.argv[1])
    report = eval_dir / "trainer/validation_traces/step-0"
    rows = json.loads((report / "index.json").read_text())
    launch = json.loads((eval_dir / "launch.json").read_text()) if (eval_dir / "launch.json").exists() else {}
    env = launch.get("env", {})
    k = int(env.get("SWE_TB2_VAL_K", 5))
    tasks = collections.defaultdict(list)
    for r in rows:
        tasks[r["task"]].append(r)
    n_tasks = int(env.get("SWE_VAL_SAMPLES", len(tasks)))
    expected = n_tasks * k
    strict = {t: [float(r.get("reward") or 0.0) >= 1.0 for r in rs] for t, rs in tasks.items()}
    loose = {t: [float(r.get("reward") or 0.0) >= 1.0 or float(r.get("shadow_reward") or 0.0) >= 1.0
                 for r in rs] for t, rs in tasks.items()}
    n_pass = sum(sum(v) for v in strict.values())
    mixed = sum(1 for v in strict.values() if any(v) and not all(v))
    all_pass = sum(1 for v in strict.values() if v and all(v))
    none_pass = sum(1 for v in strict.values() if not any(v))
    finish = collections.Counter(r.get("finish_reason") for r in rows)
    infra = [r for r in rows if r.get("infra_failed")]
    short = [t for t, rs in tasks.items() if len(rs) != k]
    out = {
        "eval": eval_dir.name,
        "checkpoint": launch.get("checkpoint"),
        "evalset_sha256": launch.get("evalset_sha256"),
        "trials": len(rows),
        "expected_trials": expected,
        "tasks": len(tasks),
        "strict_avg_at_k": n_pass / expected,
        "strict_pass_at_k": sum(1 for v in strict.values() if any(v)) / n_tasks,
        "nonstrict_avg_at_k": sum(sum(v) for v in loose.values()) / expected,
        "nonstrict_pass_at_k": sum(1 for v in loose.values() if any(v)) / n_tasks,
        "num_pass": n_pass,
        "tasks_mixed": mixed,
        "tasks_all_pass": all_pass,
        "tasks_none_pass": none_pass + (n_tasks - len(tasks)),
        "infra_failed": len(infra),
        "infra_failed_by_task": collections.Counter(r["task"] for r in infra),
        "finish_reasons": dict(finish),
        "unsubmitted_shadow_pass": sum(sum(lv) - sum(sv) for lv, sv in zip(loose.values(), strict.values())),
        "tasks_with_missing_trials": short,
        "turns_mean": sum(r.get("turns") or 0 for r in rows) / max(len(rows), 1),
    }
    # Per-turn generation wait (agent loop seconds less the sandbox's own command
    # seconds, per turn) from the rollouter's end-of-trial lines: hitting the time
    # budget is an infrastructure finding and this is the number that explains it.
    waits, budget = [], None
    for m in re.finditer(r"group=-\d+/rollout=\d+: status=\S+ reward=\S+ turns=(\d+) \S+ secs=(\d+) "
                         r"exec_secs=(\d+) \S+ budget=(\d+)", (eval_dir / "stdout.log").read_text(errors="replace")):
        turns, secs, ex, budget = (int(x) for x in m.groups())
        if turns:
            waits.append((secs - ex) / turns)
    if waits:
        q = statistics.quantiles(waits, n=10)
        out["gen_wait_per_turn_sec"] = {"n": len(waits), "mean": statistics.fmean(waits), "median": statistics.median(waits),
                                        "p10": q[0], "p90": q[-1], "agent_budget_sec": budget}
    (eval_dir / "summary_r4.json").write_text(json.dumps(out, indent=1) + "\n")
    print(f"{eval_dir.name}: strict avg@{k} {out['strict_avg_at_k']:.3f} ({n_pass}/{expected}) "
          f"pass@{k} {out['strict_pass_at_k']:.3f} | non-strict avg@{k} {out['nonstrict_avg_at_k']:.3f} "
          f"pass@{k} {out['nonstrict_pass_at_k']:.3f}")
    print(f"tasks: mixed {mixed}, all-pass {all_pass}, none-pass {out['tasks_none_pass']} of {n_tasks}; "
          f"infra-failed trials {len(infra)}; trials {len(rows)}/{expected}")
    print("finish reasons: " + ", ".join(f"{k_}={v}" for k_, v in finish.most_common()))
    if waits:
        g = out["gen_wait_per_turn_sec"]
        print(f"generation wait per turn: median {g['median']:.1f}s mean {g['mean']:.1f}s p90 {g['p90']:.1f}s "
              f"over {g['n']} trials (agent budget {budget}s)")


if __name__ == "__main__":
    main()
