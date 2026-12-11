# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""daytona_revalidate's CLI gives its sandboxes a cloud-side TTL. A create that
ends BUILD_FAILED is never held by the harness, so nothing deletes it and only
ttl_minutes reaps it; a bake A/B without one left 4,374 such sandboxes."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import daytona_revalidate as dr


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    for k in ("TT_DAYTONA_TTL_MIN", "TT_DAYTONA_CREATE_TIMEOUT", "TMAX_EVAL_TIMEOUT_SEC"):
        monkeypatch.delenv(k, raising=False)


def _run_main(monkeypatch, *argv):
    seen = {}

    async def fake_probe(*a, **kw):
        import os

        seen["ttl"] = os.environ.get("TT_DAYTONA_TTL_MIN")
        return {"ok": True}

    monkeypatch.setattr(dr, "probe", fake_probe)
    monkeypatch.setattr(sys, "argv", ["daytona_revalidate.py", "pkg", *argv])
    with pytest.raises(SystemExit):
        dr.main()
    return seen["ttl"]


def test_default_ttl_outlives_one_probe():
    # boot 900 + solve 900 + verifier 900 = 45 min; twice that plus 30.
    assert dr._probe_ttl_min(900) == 120


def test_ttl_scales_with_budgets(monkeypatch):
    monkeypatch.setenv("TT_DAYTONA_CREATE_TIMEOUT", "1800")
    monkeypatch.setenv("TMAX_EVAL_TIMEOUT_SEC", "1800")
    assert dr._probe_ttl_min(3600) == 2 * 120 + 30


def test_main_sets_ttl_before_probing(monkeypatch):
    assert _run_main(monkeypatch, "--solve-timeout", "900") == "120"


def test_main_keeps_callers_ttl(monkeypatch):
    monkeypatch.setenv("TT_DAYTONA_TTL_MIN", "0")
    assert _run_main(monkeypatch) == "0"
