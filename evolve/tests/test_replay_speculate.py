# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""EVOLVE_REPLAY_SPECULATE_RECORDED (default off) starts a rewrite-side final's recorded-timing run together with
its fast replay (daytona_revalidate --speculate-recorded) under the unchanged verdict rule."""

from __future__ import annotations

import asyncio
import json
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import daytona_revalidate as dr  # noqa: E402
import feedback_loop as fb  # noqa: E402
import grader_replay  # noqa: E402
import test_grader_replay_home_wave as hw  # noqa: E402

# ---- daytona_revalidate.probe: speculative vs sequential --------------------------------------------------------

CASES = {
    "fast_passes": ({"ok": True, "stage": "daytona_oracle", "reward": 1.0, "replay": {"fast_used": True}}, None),
    "fast_fails": ({"ok": False, "stage": "daytona_oracle", "reward": 0.0, "solve_exit": 0, "why": "test failed",
                    "replay": {"fast_used": True}},
                   {"ok": False, "stage": "daytona_oracle", "reward": 0.0, "replay": {"fast_used": False}}),
    "recorded_passes": ({"ok": False, "stage": "daytona_oracle", "reward": 0.0, "replay": {"fast_used": True}},
                        {"ok": True, "stage": "daytona_oracle", "reward": 1.0, "replay": {"fast_used": False}}),
    "fast_not_used": ({"ok": False, "stage": "daytona_oracle", "reward": 0.0, "replay": {"fast_used": False}}, None),
}


class FakeProbeOnce:
    """_probe_once double: the fast run (fast unset) and the recorded-timing run (fast=False) return the case's
    results; records start order, which runs were cancelled, and gates the fast run on the slow one having started
    when ``need_overlap``."""

    def __init__(self, fast_result, slow_result, need_overlap=False, fast_raises=False):
        self.fast_result, self.slow_result = fast_result, slow_result
        self.started, self.cancelled = [], []
        self.need_overlap, self.fast_raises = need_overlap, fast_raises

    async def __call__(self, pkg, shortcut, *args, fast=None, **kwargs):
        mode = "slow" if fast is False else "fast"
        self.started.append(mode)
        try:
            if mode == "fast":
                if self.need_overlap:
                    for _ in range(100):
                        if "slow" in self.started:
                            break
                        await asyncio.sleep(0.01)
                    assert "slow" in self.started, "the recorded-timing run did not start beside the fast one"
                await asyncio.sleep(0.02)
                if self.fast_raises:
                    raise RuntimeError("sandbox create failed")
                return dict(self.fast_result)
            await asyncio.sleep(0.05 if self.slow_result is not None else 5)
            return dict(self.slow_result or {"ok": False, "stage": "never-used"})
        except asyncio.CancelledError:
            self.cancelled.append(mode)
            raise


def _run(monkeypatch, case, speculate, **kw):
    fast_result, slow_result = CASES[case]
    fake = FakeProbeOnce(fast_result, slow_result, **kw)
    monkeypatch.setattr(dr, "_probe_once", fake)
    out = asyncio.run(dr.probe(Path("/nonexistent"), None, 900, resources={"cpu": 1}, speculate=speculate))
    return out, fake


@pytest.mark.parametrize("case", sorted(CASES))
def test_speculative_verdict_is_the_sequential_verdict(monkeypatch, case):
    seq, _ = _run(monkeypatch, case, speculate=False)
    spec, fake = _run(monkeypatch, case, speculate=True, need_overlap=True)
    assert spec.pop("speculative") is True
    assert spec == seq
    assert sorted(fake.started) == ["fast", "slow"]


@pytest.mark.parametrize("case", ["fast_passes", "fast_not_used"])
def test_the_recorded_run_is_cancelled_once_the_fast_run_decides(monkeypatch, case):
    out, fake = _run(monkeypatch, case, speculate=True)
    assert fake.cancelled == ["slow"] and out["fast_replay_fallback"] is False


def test_a_fast_run_that_raises_raises_and_cancels_the_other(monkeypatch):
    with pytest.raises(RuntimeError, match="sandbox create failed"):
        _run(monkeypatch, "fast_fails", speculate=True, fast_raises=True)


def test_a_shortcut_probe_is_never_speculated(monkeypatch):
    fake = FakeProbeOnce(*CASES["fast_fails"])
    monkeypatch.setattr(dr, "_probe_once", fake)
    out = asyncio.run(dr.probe(Path("/nonexistent"), "cat /etc/x", 900, speculate=True))
    assert fake.started == ["fast"] and "speculative" not in out


def test_cli_flag_reaches_probe(monkeypatch, tmp_path, capsys):
    seen = {}

    async def fake_probe(pkg, shortcut, *args, speculate=False, **kwargs):
        seen["speculate"] = speculate
        return {"ok": True}

    monkeypatch.setattr(dr, "probe", fake_probe)
    for argv, want in (([str(tmp_path), "--speculate-recorded"], True), ([str(tmp_path)], False)):
        monkeypatch.setattr(sys, "argv", ["daytona_revalidate.py", *argv])
        with pytest.raises(SystemExit):
            dr.main()
        assert seen["speculate"] is want


# ---- feedback_loop.daytona_probe: the flag on the command line ---------------------------------------------------


def test_daytona_probe_passes_the_flag_only_when_asked(monkeypatch, tmp_path):
    env_file = tmp_path / "env"
    env_file.write_text("")
    monkeypatch.setattr(fb, "DAYTONA_ENV_FILE", str(env_file))
    monkeypatch.setattr(fb, "DAYTONA_VENV_PY", sys.executable)
    cmds = []

    def fake_run(cmd, timeout, cancel):
        cmds.append(cmd)
        return subprocess.CompletedProcess(cmd, 0, json.dumps({"ok": True}) + "\n", "")

    monkeypatch.setattr(fb, "_run_probe", fake_run)
    fb.daytona_probe(tmp_path)
    fb.daytona_probe(tmp_path, speculate_recorded=True)
    assert "--speculate-recorded" not in cmds[0] and cmds[1][-1] == "--speculate-recorded"


# ---- grader_replay: rewrite-side finals only ----------------------------------------------------------------------


class KwGrader(hw.Grader):
    def __init__(self):
        super().__init__()
        self.kw = []

    def __call__(self, work, **kwargs):
        out = super().__call__(work, **{k: v for k, v in kwargs.items() if k != "speculate_recorded"})
        self.kw.append((self.calls[-1], kwargs.get("speculate_recorded", "absent")))
        return out


@pytest.mark.parametrize("concurrent", ["0", "1"])
def test_only_rewrite_side_finals_are_speculated(tmp_path, monkeypatch, concurrent):
    monkeypatch.setenv(grader_replay.HOME_CONCURRENT_ENV, concurrent)
    monkeypatch.delenv(grader_replay.HOME_CACHE_ENV, raising=False)
    monkeypatch.delenv(grader_replay.SPECULATE_ENV, raising=False)
    plain = KwGrader()
    base = hw._check(tmp_path / "off", plain)
    assert {flag for _, flag in plain.kw} == {"absent"} and "rewrite_speculated" not in base
    monkeypatch.setenv(grader_replay.SPECULATE_ENV, "1")
    probe = KwGrader()
    out = hw._check(tmp_path / "on", probe)
    assert hw._verdicts(out) == hw._verdicts(base) and out["rewrite_speculated"] is True
    for (side, item), flag in probe.kw:
        assert flag == (True if side == "rewrite" and item.startswith("final") else "absent"), (side, item, flag)
