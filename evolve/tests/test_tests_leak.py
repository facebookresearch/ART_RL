# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""A rewrite whose environment puts a tests/ file into the student's image is
rejected, by path or by content, and only for what it added."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import check_tests_leak as ctl
import evolve_ondella as od
import test_evolve_lineage as tl

TEST_OUTPUTS = "def test_answer():\n    assert open('/app/out').read() == '42'\n"
DOCKERFILE = "FROM python:3.12\nWORKDIR /app\nCOPY files/data.csv /app/data.csv\n"


def _pkg(path: Path, files: dict[str, str]) -> Path:
    base = {
        "instruction.md": "Write 42 to /app/out.\n",
        "environment/Dockerfile": DOCKERFILE,
        "environment/files/data.csv": "a,b\n1,2\n",
        "tests/test.sh": "pytest /tests/test_outputs.py\n",
        "tests/test_outputs.py": TEST_OUTPUTS,
        **files,
    }
    for rel, text in base.items():
        if text is None:
            continue
        (path / rel).parent.mkdir(parents=True, exist_ok=True)
        (path / rel).write_text(text)
    return path


def test_copy_into_tests_is_a_leak(tmp_path):
    orig = _pkg(tmp_path / "r0", {})
    new = _pkg(tmp_path / "new", {
        "environment/files/test_outputs.py": "# the promised test\n" + TEST_OUTPUTS,
        "environment/Dockerfile": DOCKERFILE + "COPY files/test_outputs.py /tests/test_outputs.py\n",
    })
    found = ctl.tests_leak(new, orig)
    assert len(found) == 1 and found[0].startswith("path: environment/Dockerfile: COPY")


def test_files_landing_in_tests_through_a_directory_copy(tmp_path):
    orig = _pkg(tmp_path / "r0", {})
    new = _pkg(tmp_path / "new", {
        "environment/rootfs/tests/notes.txt": "x\n",
        "environment/Dockerfile": DOCKERFILE + "COPY rootfs/ /\n",
    })
    assert ctl.tests_leak(new, orig) == ["path: environment/Dockerfile: COPY rootfs/ /"]


def test_run_writing_into_tests_is_a_leak(tmp_path):
    orig = _pkg(tmp_path / "r0", {})
    for run in (
        "RUN mkdir -p /tests && cp /app/check.py /tests/\n",
        "RUN cat > /tests/test_outputs.py <<'EOF'\nprint(1)\nEOF\n",
    ):
        new = _pkg(tmp_path / "new", {"environment/Dockerfile": DOCKERFILE + run})
        assert ctl.tests_leak(new, orig), run


def test_reading_or_removing_tests_is_not_a_leak(tmp_path):
    orig = _pkg(tmp_path / "r0", {})
    new = _pkg(tmp_path / "new", {"environment/Dockerfile": DOCKERFILE + "RUN rm -rf /tests\n"})
    assert ctl.tests_leak(new, orig) == []


def test_a_copy_by_content_elsewhere_is_a_leak(tmp_path):
    orig = _pkg(tmp_path / "r0", {})
    new = _pkg(tmp_path / "new", {
        "environment/files/check.py": TEST_OUTPUTS,
        "environment/Dockerfile": DOCKERFILE + "COPY files/check.py /app/check.py\n",
    })
    assert ctl.tests_leak(new, orig) == [
        "content: environment/files/check.py is a copy of new/tests/test_outputs.py"
    ]


def test_a_copy_under_seeds_is_a_leak(tmp_path):
    # environment/seeds/* is uploaded to /workspace before the agent runs.
    orig = _pkg(tmp_path / "r0", {})
    new = _pkg(tmp_path / "new", {"environment/seeds/ref.py": TEST_OUTPUTS})
    assert ctl.tests_leak(new, orig) == [
        "content: environment/seeds/ref.py is a copy of new/tests/test_outputs.py"
    ]


def test_a_copy_nothing_ships_is_not_a_leak(tmp_path):
    # The data-science_20260604_003113_005 golden.py case: a file identical to
    # a test that no COPY/ADD names and that is not a seed never reaches the
    # sandbox.
    orig = _pkg(tmp_path / "r0", {})
    new = _pkg(tmp_path / "new", {"environment/files/golden.py": TEST_OUTPUTS})
    assert ctl.tests_leak(new, orig) == []


def test_shipping_a_file_rev0_only_kept_aside_is_a_leak(tmp_path):
    # Identical in rev0 does not excuse it when rev0 never shipped it.
    orig = _pkg(tmp_path / "r0", {"environment/files/golden.py": TEST_OUTPUTS})
    new = _pkg(tmp_path / "new", {
        "environment/files/golden.py": TEST_OUTPUTS,
        "environment/Dockerfile": DOCKERFILE + "COPY files/ /app/files/\n",
    })
    assert ctl.tests_leak(new, orig) == [
        "content: environment/files/golden.py is a copy of new/tests/test_outputs.py"
    ]


# Five EvolveBench2 rewrites: tests/ keeps a reference
# copy of an input the statement hands to the student, and the image ships it.
@pytest.mark.parametrize(
    "shipped, reference, dockerfile_line",
    [
        ("files/ssl/root-ca.crt", "deployment-root-ca.crt", "COPY files/ssl/ /etc/nginx/ssl/"),
        ("files/hybridization_conditions.toml", "hybridization_conditions.toml",
         "COPY files/hybridization_conditions.toml /app/"),
        ("files/itinerary.json", "starter_itinerary.json", "COPY files/itinerary.json /app/itinerary.json"),
        ("files/target.txt", "expected_target.txt", "COPY files/target.txt /app/"),
        ("files/root-ca.crt", "supplied-root-ca.crt",
         "COPY files/root-ca.crt files/server-leaf.crt /etc/nginx/ssl/"),
    ],
)
def test_a_data_file_tests_keep_as_reference_is_not_a_leak(tmp_path, shipped, reference, dockerfile_line):
    data = "-----BEGIN CERTIFICATE-----\nMIIB\n" if shipped.endswith(".crt") else "[window]\nlow = 52\n"
    orig = _pkg(tmp_path / "r0", {})
    new = _pkg(tmp_path / "new", {
        f"environment/{shipped}": data,
        "environment/files/server-leaf.crt": "leaf\n",
        f"tests/{reference}": data,
        "environment/Dockerfile": DOCKERFILE + dockerfile_line + "\n",
    })
    assert ctl.tests_leak(new, orig) == []


@pytest.mark.parametrize("name, text, test_sh", [
    ("conftest.py", "import pytest\n", None),
    ("checks_test.json", "{}\n", None),
    ("pytest.ini", "[pytest]\naddopts = -q\n", None),
    ("cases.toml", "[tool.pytest.ini_options]\naddopts = '-q'\n", None),
    ("run_tests.sh", "pytest -q\n", None),
    ("test.sh", "pytest /tests/test_outputs.py\n", None),
    # Not named like test code, but test.sh runs it.
    ("grade.sh", "echo ok\n", "bash /tests/grade.sh && pytest /tests/test_outputs.py\n"),
    ("check_vm.py", "print(1)\n", "python3 /tests/check_vm.py\n"),
    ("env.sh", "export X=1\n", "source $TEST_DIR/env.sh\npython -m pytest /tests/test_outputs.py\n"),
])
def test_test_code_in_tests_is_matched_by_content(tmp_path, name, text, test_sh):
    orig = _pkg(tmp_path / "r0", {})
    new = _pkg(tmp_path / "new", {
        f"tests/{name}": text,
        **({"tests/test.sh": test_sh} if test_sh else {}),
        "environment/files/copy": text,
        "environment/Dockerfile": DOCKERFILE + "COPY files/copy /app/copy\n",
    })
    assert ctl.tests_leak(new, orig) == [f"content: environment/files/copy is a copy of new/tests/{name}"]


def test_absolute_and_escaping_paths_in_test_sh_are_not_looked_up(tmp_path):
    # An existing absolute path outside tests/ (pytest --ctrf
    # /logs/verifier/ctrf.json) crashed the checker on the machine that had it.
    outside = tmp_path / "logs" / "ctrf.json"
    outside.parent.mkdir()
    outside.write_text(TEST_OUTPUTS)
    orig = _pkg(tmp_path / "r0", {})
    new = _pkg(tmp_path / "new", {
        "tests/test.sh": f"pytest /tests/test_outputs.py --ctrf {outside}\npython3 ../../logs/ctrf.json\n",
        "environment/files/check.py": TEST_OUTPUTS,
    })
    assert ctl.test_code_files(new / "tests") == {new / "tests" / "test.sh", new / "tests" / "test_outputs.py"}
    assert ctl.tests_leak(new, orig) == []


def test_a_helper_module_the_tests_import_is_a_leak(tmp_path):
    helper = "def expected():\n    return '42'\n"
    orig = _pkg(tmp_path / "r0", {})
    new = _pkg(tmp_path / "new", {
        "tests/test_outputs.py": "from grading_helpers import expected\n\n" + TEST_OUTPUTS,
        "tests/grading_helpers.py": helper,
        "environment/files/helpers.py": helper,
        "environment/Dockerfile": DOCKERFILE + "COPY files/helpers.py /app/helpers.py\n",
    })
    assert ctl.tests_leak(new, orig) == [
        "content: environment/files/helpers.py is a copy of new/tests/grading_helpers.py"
    ]


# The seed code the student starts from, kept in tests/ to
# diff the student's result against; neither run nor imported by the grader.
@pytest.mark.parametrize("shipped, reference, text", [
    ("knapsack.py", "original_knapsack.py", "def knapsack(items, cap):\n    return 0\n"),
    ("regex_engine.py", "regex_engine_seed.py", "class Regex:\n    pass\n"),
    ("jit.c", "jit_skeleton.c", "int jit(void) { return 0; }\n"),
])
def test_a_seed_copy_tests_diff_against_is_not_a_leak(tmp_path, shipped, reference, text):
    orig = _pkg(tmp_path / "r0", {})
    new = _pkg(tmp_path / "new", {
        f"environment/files/{shipped}": text,
        f"tests/{reference}": text,
        "tests/test_outputs.py": "import difflib\nSEED = open('/tests/" + reference + "').read()\n" + TEST_OUTPUTS,
        "environment/Dockerfile": DOCKERFILE + f"COPY files/{shipped} /app/{shipped}\n",
    })
    assert ctl.tests_leak(new, orig) == []


def test_a_file_identical_in_rev0_is_not_flagged(tmp_path):
    # The original already ships the file the tests also hold, and already
    # copies it into /tests: neither is the rewrite's doing.
    shared = {
        "environment/files/helper.py": TEST_OUTPUTS,
        "environment/Dockerfile": DOCKERFILE + "COPY files/helper.py /tests/helper.py\n",
    }
    orig = _pkg(tmp_path / "r0", shared)
    new = _pkg(tmp_path / "new", {**shared, "instruction.md": "Write 42.\n"})
    assert ctl.tests_leak(new, orig) == []


def test_a_clean_rewrite_passes(tmp_path):
    orig = _pkg(tmp_path / "r0", {})
    new = _pkg(tmp_path / "new", {
        "instruction.md": "Write 42 to /app/out. Hint: it is 6*7.\n",
        "environment/files/starter.py": "print(6 * 7)\n",
        "environment/Dockerfile": DOCKERFILE + "COPY files/starter.py /app/starter.py\n",
        "tests/test_outputs.py": TEST_OUTPUTS + "\n\ndef test_more():\n    pass\n",
    })
    assert ctl.tests_leak(new, orig) == []


def test_checker_over_a_tree_reads_each_tasks_r0(tmp_path, capsys):
    task = tmp_path / "evolution" / "tasks" / "t1"
    _pkg(task / "r0", {})
    for name, files, status in (
        ("a--easier", {"environment/seeds/check.py": TEST_OUTPUTS}, "accepted"),
        ("b--easier", {}, "rejected"),
    ):
        rw = task / "rewrites" / name
        _pkg(rw / "package", files)
        (rw / "rewrite.json").write_text(json.dumps({"task": "t1", "status": status}))
    assert ctl.main([str(tmp_path), "--json"]) == 1
    rows = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert [(Path(r["rewrite"]).name, r["verdict"]) for r in rows] == [
        ("a--easier", "leak"), ("b--easier", "clean")
    ]
    assert rows[0]["status"] == "accepted"


def test_loop_rejects_a_leaking_rewrite_and_records_why(tmp_path, monkeypatch):
    root = tl._root(tmp_path, monkeypatch)
    seed = root.data / "sources" / "tw-extract" / "tasks" / "tw_a"
    (seed / "tests" / "test_outputs.py").write_text(TEST_OUTPUTS)
    tl._signal(root, direction="easier")
    seen = tl._stub(monkeypatch, simplify={"change": "ship the promised test file"})
    process = od.fb.process_one

    def leak(rewrite, *args, **kwargs):
        result = process(rewrite, *args, **kwargs)
        env = rewrite.package / "environment"
        (env / "files").mkdir(parents=True, exist_ok=True)
        (env / "files" / "test_outputs.py").write_text(TEST_OUTPUTS)
        (env / "Dockerfile").write_text(
            "FROM scratch\nWORKDIR /app\nCOPY files/test_outputs.py /tests/test_outputs.py\n"
        )
        return result

    monkeypatch.setattr(od.fb, "process_one", leak)
    od.run_round(root, workers=1)
    meta = json.loads(seen[0]["rewrite"].meta.read_text())
    assert meta["status"] == "rejected" and meta["stage"] == "tests_leak"
    assert meta["result_rev"] is None
    assert "COPY files/test_outputs.py /tests/test_outputs.py" in meta["reason"]
    assert any(f.startswith("content: environment/files/test_outputs.py") for f in meta["tests_leak"])


def test_loop_accepts_a_clean_rewrite(tmp_path, monkeypatch):
    root = tl._root(tmp_path, monkeypatch)
    tl._signal(root, direction="easier")
    seen = tl._stub(monkeypatch, simplify={"change": "smaller input"})
    od.run_round(root, workers=1)
    meta = json.loads(seen[0]["rewrite"].meta.read_text())
    assert meta["status"] == "accepted" and "tests_leak" not in meta
