import subprocess


def test_transform_runs_in_its_project():
    r = subprocess.run(["uv", "run", "python", "transform.py"], cwd="/app", capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
