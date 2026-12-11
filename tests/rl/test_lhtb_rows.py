# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""prepare_tb2_1_data on a Long-Horizon Terminal-Bench (LHTB) tree.

LHTB 2.0 is a Harbor dataset whose tasks sit in two dirs (``tasks/`` and
``tasks-2.0/``) under one manifest, lists some tasks under a name that is not
their dir name, builds its separate verifiers from ``tests/Dockerfile`` and has
one task graded in its own container that needs a compose sidecar.
"""

from __future__ import annotations

import json
import os
import sys

import pytest

from tmax import prepare_tb2_1_data as B
from tests.rl.test_tb41_rows import _ids, _manifest
from tests.rl.test_tb4_rows import _BASE_TOML, _task

_IN_CONTAINER = _BASE_TOML.replace('environment_mode = "separate"\n', "")


def _named(toml: str, name: str) -> str:
    return toml.replace('name = "terminal-bench/demo-task"', f'name = "org/{name}"')


@pytest.fixture
def published(monkeypatch):
    """Every task dir hashes to the digest ``_manifest`` lists for its name."""
    monkeypatch.setattr(B, "task_content_digest", lambda d: f"sha256:{B.task_name(d)}")
    monkeypatch.setattr(B, "harbor_packager", lambda: object)


def _two_roots(tmp_path):
    old, new = tmp_path / "tasks", tmp_path / "tasks-2.0"
    old.mkdir()
    new.mkdir()
    _task(old, _named(_IN_CONTAINER, "beta"), name="beta")
    _task(old, _named(_IN_CONTAINER, "rush-hour"), name="rush_hour")
    _task(new, _named(_IN_CONTAINER, "alpha__01"), name="alpha__01")
    return str(old), str(new)


def test_tasks_under_several_roots_build_one_set(tmp_path):
    old, new = _two_roots(tmp_path)
    rows, skipped = B.build_rows(tasks_root=[old, new])
    assert skipped == {}
    assert _ids(rows) == ["alpha__01", "beta", "rush_hour"]  # one id order across roots
    assert {r["metadata"]["instance_id"]: r["metadata"]["task_source"] for r in rows} == {
        "alpha__01": new, "beta": old, "rush_hour": old,
    }
    _task(tmp_path / "tasks-2.0", _IN_CONTAINER, name="beta")
    with pytest.raises(SystemExit, match="beta is under both"):
        B.build_rows(tasks_root=[old, new])


def test_a_manifest_lists_a_task_under_its_declared_name(tmp_path, published):
    old, new = _two_roots(tmp_path)
    manifest = _manifest(tmp_path / "dataset.toml", ["alpha__01", "beta", "rush-hour"])
    rows, skipped = B.build_rows(tasks_root=[old, new], dataset=manifest)
    assert skipped == {}
    # The dir stays the task id; the manifest's name finds it and stamps its digest.
    assert {r["metadata"]["instance_id"]: r["metadata"]["task_digest"] for r in rows} == {
        "alpha__01": "sha256:alpha__01", "beta": "sha256:beta", "rush_hour": "sha256:rush-hour",
    }


def test_excluded_tasks_leave_the_set_and_the_manifest(tmp_path, published):
    old, new = _two_roots(tmp_path)
    manifest = _manifest(tmp_path / "dataset.toml", ["alpha__01", "beta", "rush-hour"])
    for exclude in (["rush_hour"], ["rush-hour"]):  # by id or by manifest name
        rows, skipped = B.build_rows(tasks_root=[old, new], dataset=manifest, exclude=exclude)
        assert skipped == {} and _ids(rows) == ["alpha__01", "beta"]
    with pytest.raises(ValueError, match="rush-hour-typo"):
        B.build_rows(tasks_root=[old, new], dataset=manifest, exclude=["rush-hour-typo"])


def test_main_takes_several_roots_and_refuses_an_unknown_exclude(
    tmp_path, monkeypatch, published, capsys
):
    old, new = _two_roots(tmp_path)
    manifest = _manifest(tmp_path / "dataset.toml", ["alpha__01", "beta", "rush-hour"])
    out = tmp_path / "out.jsonl"
    argv = ["prepare_tb2_1_data", "--tasks-root", old, new, "--dataset", manifest]
    monkeypatch.setattr(sys, "argv", [*argv, "--exclude", "beta", "--out", str(out)])
    B.main()
    assert _ids([json.loads(line) for line in out.read_text().splitlines()]) == [
        "alpha__01", "rush_hour",
    ]
    monkeypatch.setattr(sys, "argv", [*argv, "--exclude", "nope", "--out", str(tmp_path / "x")])
    with pytest.raises(SystemExit) as exc:
        B.main()
    assert exc.value.code == 2 and "match no task" in capsys.readouterr().err


def test_a_verifier_environment_without_an_image_is_built_from_tests(tmp_path):
    """Harbor builds a separate verifier from tests/Dockerfile when its
    [verifier.environment] names no docker_image (LHTB's three such tasks)."""
    toml = "\n".join(
        line for line in _BASE_TOML.splitlines() if "demo-verifier" not in line
    )
    root = tmp_path / "tasks"
    root.mkdir()
    task = _task(root, toml)
    (row,), skipped = B.build_rows(tasks_root=str(root))
    assert skipped == {}
    sv = row["metadata"]["tmax"]["separate_verifier"]
    assert "image" not in sv
    assert sv["dockerfile"] == (task / "tests" / "Dockerfile").read_text()
    assert set(sv["build_context"]) == {"Dockerfile", "test.sh"}
    assert (sv["daytona_cpu"], sv["daytona_mem_gb"], sv["daytona_disk_gb"]) == (2, 4, 10)


def test_a_compose_project_on_a_task_graded_in_its_own_container_is_refused(tmp_path):
    """Only a separate-verifier row carries its compose project; any other task
    would run without the services it talks to, so it is refused, not built."""
    root = tmp_path / "tasks"
    root.mkdir()
    _task(root, _IN_CONTAINER, compose="services:\n  main: {}\n  game:\n    image: x\n")
    rows, skipped = B.build_rows(tasks_root=str(root))
    assert rows == []
    assert "graded in its own container" in skipped["demo-task"]
    os.remove(root / "demo-task" / "environment" / "docker-compose.yaml")
    (row,), _ = B.build_rows(tasks_root=str(root))
    assert "compose" not in row["metadata"]


def test_a_manifest_subset_keeps_the_tasks_under_its_roots(tmp_path, monkeypatch, published):
    from tmax import harbor_manifest

    old, new = _two_roots(tmp_path)
    full = _manifest(tmp_path / "dataset.toml", ["alpha__01", "beta", "rush-hour"])
    out = tmp_path / "original.toml"
    monkeypatch.setattr(sys, "argv", ["harbor_manifest", "subset", full, "--tasks-root", old,
                                      "--out", str(out)])
    harbor_manifest.main()
    # Listed under its declared name, with the published digest unchanged.
    assert harbor_manifest.load_dataset_manifest(str(out)) == {
        "beta": "sha256:beta", "rush-hour": "sha256:rush-hour",
    }
    rows, skipped = B.build_rows(tasks_root=old, dataset=str(out))
    assert skipped == {} and _ids(rows) == ["beta", "rush_hour"]
    monkeypatch.setattr(sys, "argv", ["harbor_manifest", "subset", full, "--tasks-root",
                                      str(tmp_path / "empty"), "--out", str(tmp_path / "none.toml")])
    (tmp_path / "empty").mkdir()
    with pytest.raises(ValueError, match="no \\[\\[tasks\\]\\]"):
        harbor_manifest.main()


def test_a_task_without_internet_gets_a_sandbox_without_network(tmp_path):
    """[environment] allow_internet = false blocks the agent's sandbox, graded in
    it or not; the separate verifier keeps its own setting."""
    root = tmp_path / "tasks"
    root.mkdir()
    blocked = _IN_CONTAINER.replace("[environment]\n", "[environment]\nallow_internet = false\n")
    _task(root, blocked, name="offline")
    _task(root, _IN_CONTAINER, name="online")
    sep = _BASE_TOML.replace("[environment]\n", "[environment]\nallow_internet = false\n")
    _task(root, sep, name="offline-separate")
    rows, skipped = B.build_rows(tasks_root=str(root))
    assert skipped == {}
    md = {r["metadata"]["instance_id"]: r["metadata"] for r in rows}
    assert md["offline"]["network_block_all"] is True
    assert "network_block_all" not in md["online"]
    assert md["offline-separate"]["network_block_all"] is True
    assert "network_block_all" not in md["offline-separate"]["tmax"]["separate_verifier"]
    from tmax import harbor_env

    assert harbor_env.boot_kwargs(md["offline"]) == {"sandbox_options": {"network_block_all": True}}
