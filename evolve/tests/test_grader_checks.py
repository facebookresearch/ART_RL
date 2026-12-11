# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""EVOLVE_GRADER_CHECKS (default off): C1 interpreter, C2 timeouts, C3 machine spec, the gates in
rewriter_v2new (one turn, then not published) and the per-rewrite switch (env or evolution/GRADER_CHECKS)."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import evolve_ondella as eo  # noqa: E402
import grader_checks as gc  # noqa: E402
import rewriter_v2new as v2  # noqa: E402

TEST_SH = """#!/bin/bash
unset PYTEST_ADDOPTS PYTEST_PLUGINS
PATH="/opt/tmax-verifier/bin:$PATH" PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 /opt/tmax-verifier/bin/python -B -P -s -m pytest \
$(cat /opt/tmax-verifier/pytest-plugin-args) --ctrf /logs/verifier/ctrf.json /tests/test_outputs.py -rA
"""
PLAIN_SH = "#!/bin/bash\npython3 -m pytest /tests/test_outputs.py -rA\n"
TOML = """version = "1.0"

[verifier]
timeout_sec = {timeout}

[agent]
timeout_sec = 600.0

[environment]
cpus = {cpus}
memory = "{memory}"
storage = "10G"
"""


def _pkg(root: Path, tests: str = "", *, test_sh: str = TEST_SH, instruction: str = "Do it.\n",
         timeout: float = 120.0, cpus: int = 1, memory: str = "2G", extra: dict | None = None) -> Path:
    (root / "tests").mkdir(parents=True)
    (root / "tests" / "test.sh").write_text(test_sh)
    (root / "tests" / "test_outputs.py").write_text(tests)
    for rel, text in (extra or {}).items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(text)
    (root / "instruction.md").write_text(instruction)
    (root / "task.toml").write_text(TOML.format(timeout=timeout, cpus=cpus, memory=memory))
    return root


# --------------------------------------------------------------------------- switch


def test_switch_env_and_marker(tmp_path, monkeypatch):
    evo = tmp_path / "arm" / "evolution"
    rw = evo / "tasks" / "t1" / "rewrites" / "x--harder"
    rw.mkdir(parents=True)
    monkeypatch.delenv(gc.ENV, raising=False)
    assert not gc.enabled(rw) and not gc.enabled(None)
    (evo / gc.MARKER).write_text("")
    assert gc.enabled(rw) and gc.evolution_dir(rw) == evo
    (evo / gc.MARKER).unlink()
    monkeypatch.setenv(gc.ENV, "1")
    assert gc.enabled(rw) and gc.enabled(None)
    monkeypatch.setenv(gc.ENV, "0")
    assert not gc.enabled(rw)
    monkeypatch.setenv(gc.ENV, "yes")
    with pytest.raises(ValueError):
        gc.enabled(rw)
    assert "EVOLVE_GRADER_CHECKS" in eo.REWRITER_FLAGS


# --------------------------------------------------------------------------- C1

BAD = '''
import os, shutil, subprocess, sys
PY = "python3"
def test_a():
    subprocess.run(["python3", "/app/scheduler.py"], cwd="/tmp")
def test_b():
    subprocess.check_output([sys.executable, "/app/x.py"])
def test_c():
    os.system("python /app/y.py > /tmp/o")
def test_d(tmp_path):
    subprocess.run(f"cd {tmp_path} && python3.11 /app/run.py", shell=True)
def test_e():
    subprocess.run(["bash", "-c", "cd /app && python3 main.py"])
def test_f():
    subprocess.run([PY, "/app/z.py"], env={**os.environ, "PYTHONPATH": "/app"})
def test_g():
    cmd = ["python", "-m", "app"]
    subprocess.run(cmd)
def test_h():
    subprocess.run([shutil.which("python3"), "/app/w.py"])
'''
GOOD = '''
import os, subprocess
STUDENT = {**os.environ, "PATH": "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"}
def test_a():
    subprocess.run(["/usr/local/bin/python3", "/app/scheduler.py"])
def test_b():
    subprocess.run(["python3", "/app/x.py"], env=STUDENT)
def test_c():
    subprocess.run(["bash", "-lc", "python3 /app/x.py"])
def test_d():
    subprocess.run("PATH=/usr/local/bin:/usr/bin python3 /app/x.py", shell=True)
def test_e():
    subprocess.run(["env", "-i", "python3", "/app/x.py"])
def test_f():
    subprocess.run("ls /app && cat /app/out.txt", shell=True)
def test_g():
    subprocess.run(["pip", "show", "requests"])
'''


def test_c1_bare_interpreters_found(tmp_path):
    hits = gc.c1_hits(_pkg(tmp_path / "bad", BAD), None)
    assert len(hits) == 8 and all(h.startswith("C1: tests/test_outputs.py:") for h in hits)
    words = [h.split("`")[1] for h in hits]
    assert words == ["python3", "sys.executable", "python", "python3.11", "python3", "python3", "python", "python3"]
    assert "/opt/tmax-verifier/bin first on PATH" in hits[0] and "/usr/local/bin/python3" in hits[0]


def test_c1_student_environment_resolved_explicitly(tmp_path):
    assert gc.c1_hits(_pkg(tmp_path / "good", GOOD), None) == []
    rewrite_path = 'import os\nos.environ["PATH"] = "/usr/local/bin:/usr/bin:/bin"\n' + BAD
    assert gc.c1_hits(_pkg(tmp_path / "modpath", rewrite_path), None) == []


def test_c1_only_when_the_venv_is_first_on_path(tmp_path):
    assert gc.c1_hits(_pkg(tmp_path / "plain", BAD, test_sh=PLAIN_SH), None) == []
    # no test.sh at all: the verifier bake's layout is assumed
    pkg = _pkg(tmp_path / "nosh", BAD)
    (pkg / "tests" / "test.sh").unlink()
    assert len(gc.c1_hits(pkg, None)) == 8


def test_c1_pip_only_when_the_venv_has_pip(tmp_path):
    src = "import subprocess\ndef test_a():\n    subprocess.run(['pip', 'install', '/app'])\n"
    lock = {"environment/verifier/requirements.lock": "pytest==8.3.4 \\\n    --hash=sha256:00\n"}
    assert gc.c1_hits(_pkg(tmp_path / "a", src, extra=lock), None) == []
    lock = {"environment/verifier/requirements.lock": "pytest==8.3.4\npip==24.0\n"}
    assert len(gc.c1_hits(_pkg(tmp_path / "b", src, extra=lock), None)) == 1


def test_c1_shell_helper_and_parent_count(tmp_path):
    helper = {"tests/run_case.sh": "#!/bin/bash\nset -e\ncd /app\npython3 solve.py \"$1\"\n"}
    pkg = _pkg(tmp_path / "sh", "def test_a():\n    pass\n", extra=helper)
    assert [h.split(" starts")[0] for h in gc.c1_hits(pkg, None)] == ["C1: tests/run_case.sh:4"]
    parent = _pkg(tmp_path / "p", BAD)
    assert gc.c1_hits(_pkg(tmp_path / "same", BAD), parent) == []
    more = BAD + "def test_z():\n    subprocess.run(['python3', 'q.py'])\n"
    assert len(gc.c1_hits(_pkg(tmp_path / "more", more), parent)) == 9


# --------------------------------------------------------------------------- C2

FIVE_BY_60 = '''
import subprocess, pytest
SEEDS = [1, 2, 3, 4, 5]
@pytest.mark.parametrize("seed", SEEDS)
def test_fresh(seed):
    subprocess.run(["/usr/bin/python3", "/app/attack.py", str(seed)], timeout=60)
def test_file():
    assert open("/app/solution.txt").read()
'''


def test_c2_parametrized_runs_overrun_the_verifier(tmp_path):
    hits = gc.c2_hits(_pkg(tmp_path / "a", FIVE_BY_60, timeout=120.0), None)
    assert len(hits) == 1 and hits[0].startswith("C2: the tests allow up to 300 s")
    assert "test_fresh 5 x 60 s" in hits[0] and "timeout_sec = 120" in hits[0]
    assert gc.c2_hits(_pkg(tmp_path / "b", FIVE_BY_60, timeout=400.0), None) == []


def test_c2_loops_helpers_caps_and_waits_not_counted(tmp_path):
    src = '''
import subprocess, time, requests, pytest
TIMEOUT = 2 * 30
def run(args, timeout=TIMEOUT):
    return subprocess.run(["/app/bin"] + args, timeout=timeout)
def test_loop():
    for case in range(4):
        run([str(case)])
    time.sleep(10)
def test_http():
    for _ in range(50):
        requests.get("http://localhost:8080", timeout=10)
@pytest.mark.timeout(30)
def test_capped():
    subprocess.run(["/app/bin"], timeout=600)
'''
    total, items = gc.test_time(_pkg(tmp_path / "a", src))
    assert total == 4 * 60 + 10 + 30
    assert items[0][1].startswith("test_loop 250 s")


def test_c2_parent_overrun_not_held_against_the_rewrite(tmp_path):
    parent = _pkg(tmp_path / "p", FIVE_BY_60, timeout=120.0)
    assert gc.c2_hits(_pkg(tmp_path / "same", FIVE_BY_60, timeout=120.0), parent) == []
    worse = FIVE_BY_60.replace("[1, 2, 3, 4, 5]", "[1, 2, 3, 4, 5, 6]")
    assert gc.c2_hits(_pkg(tmp_path / "worse", worse, timeout=120.0), parent)


def test_c2_repair_raises_only_the_number(tmp_path):
    pkg = _pkg(tmp_path / "a", FIVE_BY_60, timeout=120.0)
    before = (pkg / "task.toml").read_text()
    raised = gc.raise_verifier_timeout(pkg)
    assert raised == {"from": 120.0, "to": 420.0, "tests_allow": 300.0}
    after = (pkg / "task.toml").read_text()
    assert after == before.replace("[verifier]\ntimeout_sec = 120.0", "[verifier]\ntimeout_sec = 420.0")
    assert gc.c2_hits(pkg, None) == [] and gc.raise_verifier_timeout(pkg) is None


# --------------------------------------------------------------------------- C3

MATH = ("It will be graded on 5 such freshly generated instances, one `/usr/bin/python3 /app/attack.py` run per\n"
        "instance on a machine with 1 CPU and 1 GB of RAM. Every run must print a correct message.\n")


def test_c3_stated_machine_against_box_and_toml(tmp_path):
    pkg = _pkg(tmp_path / "a", instruction=MATH, cpus=2, memory="4G")
    hits = gc.c3_hits(pkg, None, {"cpu": 1, "mem_gb": 2})
    assert len(hits) == 2
    assert "'1 CPU'" in hits[0] and "task.toml [environment] declares 2 CPU" in hits[0]
    assert "'1 GB of RAM'" in hits[1] and "has 2 GB" in hits[1] and "declares 4 GB" in hits[1]
    ok = _pkg(tmp_path / "ok", instruction=MATH.replace("1 GB", "2 GB"), cpus=1, memory="2G")
    assert gc.c3_hits(ok, None, {"cpu": 1, "mem_gb": 2}) == []


def test_c3_limits_on_the_solution_are_not_a_machine(tmp_path):
    text = ("Your program must use at most 512 MB of memory on the grading machine.\n"
            "The tool reads a 2 GB file. A single core is fine for the build. Do not exceed 4 cores on the box.\n")
    assert gc.stated_machine(text) == []
    assert [s["text"] for s in gc.stated_machine("The sandbox has 4 vCPUs and memory: 8 GB.\n")] == \
        ["4 vCPUs", "memory: 8 GB"]


def test_c3_inherited_statement_only_against_a_raised_box(tmp_path):
    parent = _pkg(tmp_path / "p", instruction=MATH, cpus=2, memory="4G")
    pkg = _pkg(tmp_path / "a", instruction=MATH + "Also handle n = 60.\n", cpus=2, memory="4G")
    assert gc.c3_hits(pkg, parent, {"cpu": 1, "mem_gb": 1}, {"cpu": 1, "mem_gb": 1}) == []
    raised = gc.c3_hits(pkg, parent, {"cpu": 1, "mem_gb": 2}, {"cpu": 1, "mem_gb": 1})
    assert len(raised) == 1 and "now graded in has 2 GB" in raised[0]


# --------------------------------------------------------------------------- real rewrites

# An EvolveBench bench's arms/ directory holding these two rewrites (TMAX_TEST_EVB_ARMS);
# the tests skip without it.
_ARMS = Path(os.environ.get("TMAX_TEST_EVB_ARMS") or "/nonexistent/evb-arms")
_PF = _ARMS / "c122s60--evb3-S6PF-p1l/evolution/tasks/personal-assistant_20260417_112147_001"
_DF = _ARMS / "c122s60--evb3-S6DF-p1l/evolution/tasks/mathematics_20260418_044216_001"


@pytest.mark.skipif(not (_PF / "r1").is_dir(), reason="real S6PF sample not on this machine")
def test_real_s6pf_interpreter_broken_caught():
    hits = gc.hits(_PF / "r1", _PF / "r0", box={"cpu": 1, "mem_gb": 2})
    assert hits and all(h.startswith("C1:") for h in hits)
    assert gc.hits(_PF / "r0", _PF / "r0", box={"cpu": 1, "mem_gb": 1}) == []


@pytest.mark.skipif(not (_DF / "r1").is_dir(), reason="real S6DF sample not on this machine")
def test_real_s6df_timeout_and_machine_broken_caught():
    hits = gc.hits(_DF / "r1", _DF / "r0", box={"cpu": 1, "mem_gb": 2}, floor={"cpu": 1, "mem_gb": 1})
    assert [h[:2] for h in hits] == ["C2", "C3", "C3"]
    assert "300 s" in hits[0] and "timeout_sec = 120" in hits[0]


# --------------------------------------------------------------------------- gates in rewriter_v2new


def test_gates_sit_where_they_must():
    src = Path(v2.__file__).read_text()
    body = src[src.index("\ndef evolve("):src.index("\ndef resume(")]
    s = body.index('(pkg.parent / "script-gate.json").write_text')
    g = body.index("author, change = _grader_author_gate(")
    p = body.index("# Gate P:")
    hr = body.index("# Gate HR:")
    assert s < g < p < hr  # after the script gate, before the replay gate
    t = body.index('vsession, author = _blind_verifier(rewrite, task, fmap, author, deadline)')
    vg = body.index("_grader_verifier_gate(rewrite, task, seed, fmap, vsession, deadline, record)")
    h = body.index("ec._notify_handoff(handoff, task, pkg, fmap, author_check)")
    rc = body.index("first, author = _reconcile(")
    f = body.index('_grader_final(rewrite, task, seed, record.setdefault("grader_checks", {}))')
    c = body.index("out = ec._collect(task, pkg, fmap)")
    assert t < vg < h < rc < f < c
    assert body.count("if _grader_checks_on(rewrite):") == 3


class _Rewrite:
    def __init__(self, root: Path):
        self.path = root
        self.package = root / "package"


def _fake_session(monkeypatch, fix):
    calls = []

    def resume(rewrite, author, prompt, deadline, *, kind, stage):
        calls.append(prompt)
        fix(rewrite.package)
        return author

    monkeypatch.setattr(v2, "_author_resume", resume)
    monkeypatch.setattr(v2.ec, "_check_verdict", lambda pkg: None)
    monkeypatch.setattr(v2.ec, "_require_checked", lambda pkg: None)
    monkeypatch.setattr(v2.ec, "_last_check", lambda pkg: {"measured": None})
    monkeypatch.setattr(v2, "_read_change", lambda pkg: {"requirements_changed": True})
    monkeypatch.setattr(v2, "_leak", lambda seed, pkg: [])
    return calls


@pytest.mark.parametrize("fixed", [True, False])
def test_author_gate_one_turn_then_not_published(tmp_path, monkeypatch, fixed):
    rw = _Rewrite(tmp_path / "rw")
    _pkg(rw.package, instruction=MATH, cpus=1, memory="1G")
    seed = _pkg(tmp_path / "seed", instruction="Recover the message.\n", cpus=1, memory="1G")

    def fix(pkg):
        if fixed:
            (pkg / "instruction.md").write_text(MATH.replace(" on a machine with 1 CPU and 1 GB of RAM", ""))

    calls = _fake_session(monkeypatch, fix)
    record = {"gates": []}
    task = {"_resources": {"cpu": 1, "mem_gb": 2, "disk_gb": 2, "source": "row"}}
    if fixed:
        v2._grader_author_gate(rw, task, "easier", seed, None, {}, None, record)
        assert record["grader_checks"]["author_after_fix"] == []
    else:
        with pytest.raises(RuntimeError, match="grader checks still fail"):
            v2._grader_author_gate(rw, task, "easier", seed, None, {}, None, record)
    assert len(calls) == 1 and "- C3: instruction.md line 2 states '1 GB of RAM'" in calls[0]
    assert record["gates"] == ["grader_checks"]
    saved = json.loads((rw.path / "grader-checks.json").read_text())
    assert saved["author_first"] and saved["author_first_box"]["mem_gb"] == 2


def test_verifier_gate_turn_and_timeout_repair(tmp_path, monkeypatch):
    rw = _Rewrite(tmp_path / "rw")
    _pkg(rw.package, FIVE_BY_60.replace('"/usr/bin/python3"', '"python3"'), timeout=120.0)
    seed = _pkg(tmp_path / "seed", "def test_a():\n    pass\n")
    calls = []

    def run_verifier(rewrite, prompt, deadline, *, resumes, kind):
        calls.append(prompt)
        t = rewrite.package / "tests" / "test_outputs.py"
        t.write_text(t.read_text().replace('["python3"', '["/usr/local/bin/python3"'))

    monkeypatch.setattr(v2, "_run_verifier", run_verifier)
    monkeypatch.setattr(v2, "_replay_controls", lambda rewrite, vsession, deadline: None)
    monkeypatch.setattr(v2, "_take", lambda vsession, pkg, fmap, task: "tests/test_outputs.py")

    class _V:
        path = tmp_path / "vsession"

    record = {"gates": []}
    v2._grader_verifier_gate(rw, {}, seed, {}, _V(), None, record)
    assert len(calls) == 1 and "`python3`" in calls[0]
    gate = record["grader_checks"]
    assert gate["verifier_after_fix"] == [] and record["gates"] == ["grader_checks_verifier"]
    assert gate["timeout"][0]["raised"] == {"from": 120.0, "to": 420.0, "tests_allow": 300.0}
    assert "timeout_sec = 420.0" in (rw.package / "task.toml").read_text()


def test_final_check_raises_and_switch_off_runs_nothing(tmp_path, monkeypatch):
    rw = _Rewrite(tmp_path / "arm" / "evolution" / "tasks" / "t" / "rewrites" / "x--harder")
    (tmp_path / "arm" / "evolution" / "tasks").mkdir(parents=True, exist_ok=True)
    _pkg(rw.package, BAD)
    seed = _pkg(tmp_path / "seed", "")
    monkeypatch.setattr(v2.ec, "_last_check", lambda pkg: None)
    with pytest.raises(RuntimeError, match="as collected"):
        v2._grader_final(rw, {}, seed, {})
    monkeypatch.delenv(gc.ENV, raising=False)
    assert v2._grader_checks_on(rw) is False
    (tmp_path / "arm" / "evolution" / gc.MARKER).write_text("")
    assert v2._grader_checks_on(rw) is True
