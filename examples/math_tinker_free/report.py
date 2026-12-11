# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Per-step group counts and held-out accuracy, for one or more experiment roots side by side.

    python -m examples.math_tinker_free.report exp/math-fixed exp/math-artrl [--markdown]

For each root it reads the current training (the latest run and the runs it resumed, so a
step a crash interrupted appears once, from the run that completed it) and prints one row per
step: the three group counts (mixed / all solved / all failed), the attempts' finish reasons
(stop / length), and how many trained rows were rewrites. Then the evaluations per step and
set, and the author loop's rewrite outcomes where there are any.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from tmax import layout


def chain(root: layout.Root) -> list[layout.Run]:
    """The latest run and the runs it resumed, oldest first."""
    runs = {r.name: r for r in root.run_dirs()}
    out: list[layout.Run] = []
    run = root.run_dirs()[-1] if runs else None
    while run is not None:
        out.insert(0, run)
        try:
            prev = json.loads(run.launch_json.read_text()).get("resumed_from")
        except (OSError, ValueError):
            prev = None
        run = runs.get(prev) if prev else None
    return out


def load(base: Path) -> dict:
    root = layout.Root(base)
    steps: dict[int, dict] = {}
    evals: dict[tuple[str, int], dict] = {}
    runs = chain(root)
    for run in runs:
        for s in layout.read_jsonl(run.trainer / "steps.jsonl"):
            steps[
                s["step"]
            ] = s  # a later run's record of a step replaces an earlier one
        for e in layout.read_jsonl(run.trainer / "evals.jsonl"):
            evals[(e["eval_set"], e["step"])] = e
    rewrites: Counter = Counter()
    for td in root.evolution.task_dirs():
        for rd in td.rewrite_dirs():
            try:
                m = json.loads(rd.meta.read_text())
            except (OSError, ValueError):
                continue
            rewrites[(m["job"], m["status"], m.get("stage"))] += 1
    return {
        "base": str(base),
        "runs": [r.name for r in runs],
        "steps": steps,
        "evals": evals,
        "rewrites": rewrites,
    }


def _cells(s: dict | None) -> list[str]:
    if s is None:
        return ["", "", "", "", ""]
    f = s.get("finish", {})
    return [
        str(s["mixed"]),
        str(s["all_solved"]),
        str(s["all_failed"]),
        f"{f.get('stop', 0)}/{f.get('length', 0)}",
        str(len(s["rewrites_trained"])),
    ]


def table(rows: list[list[str]], markdown: bool) -> str:
    if markdown:
        out = [
            "| " + " | ".join(rows[0]) + " |",
            "|" + "|".join(" ---: " for _ in rows[0]) + "|",
        ]
        out += ["| " + " | ".join(r) + " |" for r in rows[1:]]
        return "\n".join(out)
    widths = [max(len(r[i]) for r in rows) for i in range(len(rows[0]))]
    return "\n".join("  ".join(c.rjust(w) for c, w in zip(r, widths)) for r in rows)


def report(bases: list[Path], markdown: bool = False) -> str:
    got = [load(b) for b in bases]
    names = [Path(g["base"]).name for g in got]
    out = [f"{n}: runs {', '.join(g['runs']) or 'none'}" for n, g in zip(names, got)]

    head = ["step"]
    for n in names:
        head += [f"{n} mixed", "all solved", "all failed", "stop/length", "rewrites"]
    rows = [head]
    last = max((max(g["steps"], default=-1) for g in got), default=-1)
    for step in range(last + 1):
        row = [str(step)]
        for g in got:
            row += _cells(g["steps"].get(step))
        rows.append(row)
    out += [
        "",
        "Per training step (groups; finish reasons are over all attempts):",
        table(rows, markdown),
    ]

    sets = sorted({k[0] for g in got for k in g["evals"]})
    for name in sets:
        ev_steps = sorted({k[1] for g in got for k in g["evals"] if k[0] == name})
        rows = [
            ["step"]
            + [f"{n} accuracy" for n in names]
            + [f"{n} pass@k" for n in names]
            + [f"{n} stop/length" for n in names]
        ]
        for step in ev_steps:
            es = [g["evals"].get((name, step)) for g in got]
            rows.append(
                [str(step)]
                + [f"{e['accuracy']:.3f}" if e else "" for e in es]
                + [f"{e['pass_at_samples']:.3f}" if e else "" for e in es]
                + [
                    f"{e.get('finish', {}).get('stop', 0)}/{e.get('finish', {}).get('length', 0)}"
                    if e
                    else ""
                    for e in es
                ]
            )
        n_problems = next(
            (e["problems"] for g in got for k, e in g["evals"].items() if k[0] == name),
            0,
        )
        samples = next(
            (e["samples"] for g in got for k, e in g["evals"].items() if k[0] == name),
            0,
        )
        out += [
            "",
            f"Evaluation '{name}' ({n_problems} problems x {samples} samples):",
            table(rows, markdown),
        ]

    for n, g in zip(names, got):
        if g["rewrites"]:
            out += [
                "",
                f"{n} rewrites: "
                + ", ".join(
                    f"{j}/{s}{'/' + st if st else ''}={c}"
                    for (j, s, st), c in sorted(g["rewrites"].items(), key=str)
                ),
            ]
    return "\n".join(out)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("bases", type=Path, nargs="+")
    ap.add_argument("--markdown", action="store_true")
    args = ap.parse_args(argv)
    print(report(args.bases, args.markdown))


if __name__ == "__main__":
    main()
