# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""prepare_tb2_1_data on a Terminal-Bench 4.1 release tree.

4.1 keeps 4.0's task ids and row schema. What it adds is a release label
(``--tb-version``) and the Harbor dataset manifests its tree ships: the full set
(``tasks/dataset.toml``) and the CPU-only set (``cpu/dataset.toml``), whose
entries pin each task's published content digest (``harbor_manifest``).
"""

from __future__ import annotations

import json
import os
import sys

import pytest

from tmax import harbor_manifest
from tmax import prepare_tb2_1_data as B
from tests.rl.test_tb4_rows import _BASE_TOML, _task


def _tree(tmp_path, names=("alpha", "beta", "gpu-task")):
    root = tmp_path / "tree"
    tasks = root / "tasks"
    tasks.mkdir(parents=True)
    for name in names:
        _task(tasks, _BASE_TOML.replace("demo-task", name), name=name)
    return root


def _manifest(path, names, *, digest=lambda n: f"sha256:{n}"):
    entries = "".join(
        f'\n[[tasks]]\nname = "terminal-bench/{n}"\ndigest = {json.dumps(digest(n))}\n'
        for n in names
    )
    path.write_text(f'[dataset]\nname = "terminal-bench/x"\n{entries}')
    return str(path)


def _ids(rows):
    return [r["metadata"]["instance_id"] for r in rows]


@pytest.fixture
def published(monkeypatch):
    """Every task dir hashes to the digest ``_manifest`` lists for it, and
    Harbor counts as installed."""
    monkeypatch.setattr(B, "task_content_digest", lambda d: f"sha256:{os.path.basename(d)}")
    monkeypatch.setattr(B, "harbor_packager", lambda: object)


def test_the_manifest_names_task_dirs_and_their_digests(tmp_path):
    path = _manifest(tmp_path / "m.toml", ["a", "b"])
    assert harbor_manifest.load_dataset_manifest(path) == {"a": "sha256:a", "b": "sha256:b"}
    for bad in (
        '[[tasks]]\nname = "x/a"\n',  # no digest
        '[[tasks]]\nname = "x/a"\ndigest = "d"\n[[tasks]]\nname = "y/a"\ndigest = "d"\n',
        '[dataset]\nname = "x"\n',  # no tasks
    ):
        (tmp_path / "bad.toml").write_text(bad)
        with pytest.raises(ValueError):
            harbor_manifest.load_dataset_manifest(str(tmp_path / "bad.toml"))


def test_a_manifest_keeps_its_tasks_and_stamps_their_digests(tmp_path, published):
    root = _tree(tmp_path)
    cpu = _manifest(tmp_path / "cpu.toml", ["beta", "alpha"])
    rows, skipped = B.build_rows(tasks_root=str(root), dataset=cpu)
    assert skipped == {}
    assert _ids(rows) == ["alpha", "beta"]  # tree order, not manifest order
    assert [r["metadata"]["task_digest"] for r in rows] == ["sha256:alpha", "sha256:beta"]
    # Without a manifest nothing changes: every task, no digest.
    rows, _ = B.build_rows(tasks_root=str(root))
    assert _ids(rows) == ["alpha", "beta", "gpu-task"]
    assert not any("task_digest" in r["metadata"] for r in rows)


def test_the_same_task_from_either_manifest_is_the_same_row(tmp_path, published):
    root = _tree(tmp_path)
    full = _manifest(tmp_path / "full.toml", ["alpha", "beta", "gpu-task"])
    cpu = _manifest(tmp_path / "cpu.toml", ["alpha", "beta"])
    full_rows, _ = B.build_rows(tasks_root=str(root), dataset=full, tb_version="4.1")
    cpu_rows, _ = B.build_rows(tasks_root=str(root), dataset=cpu, tb_version="4.1")
    assert cpu_rows == full_rows[:2]


def test_a_listed_task_missing_from_the_tree_is_reported(tmp_path, published):
    root = _tree(tmp_path)
    manifest = _manifest(tmp_path / "m.toml", ["alpha", "gone"])
    rows, skipped = B.build_rows(tasks_root=str(root), dataset=manifest)
    assert _ids(rows) == ["alpha"]
    assert set(skipped) == {"gone"} and "not a task under" in skipped["gone"]


def test_a_task_whose_content_is_not_the_published_digest_is_skipped(tmp_path, monkeypatch):
    root = _tree(tmp_path)
    manifest = _manifest(tmp_path / "m.toml", ["alpha", "beta"])
    monkeypatch.setattr(
        B, "task_content_digest", lambda d: "sha256:alpha" if d.endswith("alpha") else "sha256:edited"
    )
    rows, skipped = B.build_rows(tasks_root=str(root), dataset=manifest)
    assert _ids(rows) == ["alpha"]
    assert "sha256:edited" in skipped["beta"]
    # Unverified, the manifest's digest is stamped as given.
    rows, skipped = B.build_rows(tasks_root=str(root), dataset=manifest, verify_digests=False)
    assert skipped == {}
    assert [r["metadata"]["task_digest"] for r in rows] == ["sha256:alpha", "sha256:beta"]


def test_harbors_own_digest_is_the_one_checked(tmp_path):
    packager = pytest.importorskip("harbor.publisher.packager").Packager
    root = _tree(tmp_path, names=("alpha",))
    digest, _ = packager.compute_content_hash(root / "tasks" / "alpha")
    good = _manifest(tmp_path / "good.toml", ["alpha"], digest=lambda n: f"sha256:{digest}")
    (row,), skipped = B.build_rows(tasks_root=str(root), dataset=good)
    assert skipped == {} and row["metadata"]["task_digest"] == f"sha256:{digest}"
    bad = _manifest(tmp_path / "bad.toml", ["alpha"], digest=lambda n: "sha256:" + "0" * 64)
    rows, skipped = B.build_rows(tasks_root=str(root), dataset=bad)
    assert rows == [] and "is not the" in skipped["alpha"]


def test_tb_version_labels_every_row_and_defaults_to_the_schema(tmp_path):
    root = _tree(tmp_path)
    rows, _ = B.build_rows(tasks_root=str(root), tb_version="4.1")
    assert {r["metadata"]["tb_version"] for r in rows} == {"4.1"}
    rows, _ = B.build_rows(tasks_root=str(root))
    # Without the flag the label is the task's schema_version ("1.2" here), which
    # names no release: the known mislabel of TB4 rows that --tb-version fixes.
    assert {r["metadata"]["tb_version"] for r in rows} == {"1.2"}


def _main(monkeypatch, *argv):
    monkeypatch.setattr(sys, "argv", ["prepare_tb2_1_data", *argv])
    B.main()


def test_main_builds_a_manifest_and_fails_on_a_missing_task(
    tmp_path, monkeypatch, published, capsys
):
    root = _tree(tmp_path)
    cpu = _manifest(tmp_path / "cpu.toml", ["alpha", "beta"])
    out = tmp_path / "cpu.jsonl"
    _main(monkeypatch, "--tasks-root", str(root), "--dataset", cpu, "--tb-version", "4.1",
          "--out", str(out))
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert _ids(rows) == ["alpha", "beta"]
    assert {r["metadata"]["tb_version"] for r in rows} == {"4.1"}
    # An explicit count is still checked.
    with pytest.raises(SystemExit) as exc:
        _main(monkeypatch, "--tasks-root", str(root), "--dataset", cpu, "--expect-tasks", "3",
              "--out", str(tmp_path / "x.jsonl"))
    assert exc.value.code == 1 and "expected 3" in capsys.readouterr().err
    missing = _manifest(tmp_path / "missing.toml", ["alpha", "gone"])
    with pytest.raises(SystemExit) as exc:
        _main(monkeypatch, "--tasks-root", str(root), "--dataset", missing,
              "--out", str(tmp_path / "y.jsonl"))
    assert exc.value.code == 1
    assert "produced no row" in capsys.readouterr().err
    assert not (tmp_path / "y.jsonl").exists()


def test_main_checks_digests_unless_told_not_to(tmp_path, monkeypatch, capsys):
    root = _tree(tmp_path)
    cpu = _manifest(tmp_path / "cpu.toml", ["alpha", "beta"])
    monkeypatch.setattr(B, "harbor_packager", lambda: None)
    with pytest.raises(SystemExit) as exc:
        _main(monkeypatch, "--tasks-root", str(root), "--dataset", cpu, "--out", str(tmp_path / "a"))
    assert exc.value.code == 2 and "--no-verify-digests" in capsys.readouterr().err
    _main(monkeypatch, "--tasks-root", str(root), "--dataset", cpu, "--no-verify-digests",
          "--out", str(tmp_path / "b.jsonl"))
    assert "stamped unchecked" in capsys.readouterr().err
    rows = [json.loads(line) for line in (tmp_path / "b.jsonl").read_text().splitlines()]
    assert [r["metadata"]["task_digest"] for r in rows] == ["sha256:alpha", "sha256:beta"]
    with pytest.raises(SystemExit) as exc:
        _main(monkeypatch, "--tasks-root", str(root), "--no-verify-digests", "--out", str(tmp_path / "c"))
    assert exc.value.code == 2


@pytest.mark.parametrize(
    "extra", [["--dataset", "m.toml"], ["--tb-version", "4.1"], ["--no-verify-digests"]]
)
def test_main_refuses_the_tree_options_on_input_rows(tmp_path, monkeypatch, capsys, extra):
    (row,), _ = B.build_rows(tasks_root=str(_tree(tmp_path, names=("alpha",))))
    rows = tmp_path / "in.jsonl"
    rows.write_text(json.dumps(row) + "\n")
    with pytest.raises(SystemExit) as exc:
        _main(monkeypatch, "--input-jsonl", str(rows), "--verify-runtime", str(tmp_path / "ev"),
              "--out", str(tmp_path / "o"), *extra)
    assert exc.value.code == 2
    assert "apply to a task tree, not --input-jsonl" in capsys.readouterr().err
