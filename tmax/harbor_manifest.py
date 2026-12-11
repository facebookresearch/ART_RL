# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Harbor dataset manifests (``dataset.toml``) and the task digests they pin.

A Harbor dataset release lists its tasks in a manifest: one ``[[tasks]]`` entry
per task, naming ``<org>/<task name>`` and the content digest Harbor published
the task at. The task name is the one its ``task.toml`` declares
(``[task].name``), which is usually, not always, its dir name (``task_name``).
``prepare_tb2_1_data --dataset`` builds rows from exactly those tasks and checks
each task dir against its digest with Harbor's own packager.

Harbor is optional here, as everywhere in the row builders: ``harbor_packager``
returns None without it, and the caller decides whether that is an error.

``subset`` writes a manifest of only the tasks found under some task dirs, to
build part of a release with its published digests still checked, e.g. LHTB's
original tasks out of its LHTB 2.0 manifest:

    python -m tmax.harbor_manifest subset \
        <LHTB>/dataset.toml --tasks-root <LHTB>/tasks --out lhtb_original.toml
"""

from __future__ import annotations

import argparse
import json
import tomllib
from pathlib import Path


def load_dataset_manifest(path: str) -> dict[str, str]:
    """``{task name: digest}`` from a Harbor dataset manifest, the org dropped."""
    with open(path, "rb") as f:
        manifest = tomllib.load(f)
    out: dict[str, str] = {}
    for task in manifest.get("tasks") or []:
        name = str(task.get("name") or "").rsplit("/", 1)[-1]
        if not name or not task.get("digest"):
            raise ValueError(f"{path}: a [[tasks]] entry without name or digest: {task}")
        if name in out:
            raise ValueError(f"{path}: {name} is listed twice")
        out[name] = str(task["digest"])
    if not out:
        raise ValueError(f"{path}: no [[tasks]]")
    return out


def task_name(task_dir: str) -> str:
    """The name a manifest lists a task under: its declared ``[task].name``
    without the org, else its dir name (a task.toml with no ``[task]`` table)."""
    path = Path(task_dir) / "task.toml"
    declared = ""
    if path.is_file():
        with path.open("rb") as f:
            declared = str((tomllib.load(f).get("task") or {}).get("name") or "")
    return declared.rsplit("/", 1)[-1] or Path(task_dir).name


def harbor_packager():
    """Harbor's task packager class, or None when Harbor is not installed."""
    try:
        from harbor.publisher.packager import Packager
    except ImportError:
        return None
    return Packager


def task_content_digest(task_dir: str) -> str:
    """Harbor's content digest of a task dir, in the form a manifest lists it.

    Raises RuntimeError when Harbor is not installed."""
    packager = harbor_packager()
    if packager is None:
        raise RuntimeError("checking a task digest needs Harbor (harbor.publisher)")
    digest, _files = packager.compute_content_hash(Path(task_dir))
    return f"sha256:{digest}"


def subset_manifest(path: str, tasks_roots: list[str]) -> str:
    """The text of a manifest listing only the entries of ``path`` whose task is
    a dir directly under one of ``tasks_roots`` (matched by ``task_name``), with
    their published names and digests unchanged."""
    with open(path, "rb") as f:
        manifest = tomllib.load(f)
    present = {
        task_name(str(d))
        for root in tasks_roots
        for d in sorted(Path(root).iterdir())
        if (d / "task.toml").is_file()
    }
    dataset = manifest.get("dataset") or {}
    lines = [
        "[dataset]",
        f"name = {json.dumps(str(dataset.get('name') or ''))}",
        f"description = {json.dumps(f'Subset of {path} under ' + ', '.join(tasks_roots))}",
    ]
    for task in manifest.get("tasks") or []:
        if str(task.get("name") or "").rsplit("/", 1)[-1] in present:
            lines += ["", "[[tasks]]", f"name = {json.dumps(task['name'])}",
                      f"digest = {json.dumps(task['digest'])}"]
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description="Harbor dataset manifest tools.")
    sub = ap.add_subparsers(dest="command", required=True)
    sp = sub.add_parser("subset", help="keep only the tasks found under --tasks-root")
    sp.add_argument("manifest", metavar="DATASET_TOML")
    sp.add_argument("--tasks-root", nargs="+", required=True, metavar="PATH",
                    help="dirs whose child dirs are tasks")
    sp.add_argument("--out", required=True)
    args = ap.parse_args()
    Path(args.out).write_text(subset_manifest(args.manifest, args.tasks_root))
    kept = load_dataset_manifest(args.out)  # also refuses a subset with no task
    print(f"wrote {len(kept)} of {len(load_dataset_manifest(args.manifest))} tasks -> {args.out}")


if __name__ == "__main__":
    main()
