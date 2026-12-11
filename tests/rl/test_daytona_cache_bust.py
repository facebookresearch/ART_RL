# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""TT_DAYTONA_CACHE_BUST moves a Dockerfile to a fresh Daytona cache key.

Daytona caches a declarative image by its Dockerfile; a broken cache entry fails
every create of that Dockerfile with BUILD_FAILED until it is dropped server-side.
The switch appends a no-op LABEL so the next create builds fresh. Unset, the
Dockerfile sent to Daytona must be byte-identical to before.
"""

from __future__ import annotations

import sys
import types

import pytest

from harness.sandbox import daytona as dt


@pytest.fixture
def captured(monkeypatch):
    seen: dict[str, str] = {}

    class _Image:
        @staticmethod
        def from_dockerfile(path):
            seen["dockerfile"] = path.read_text()
            return "image"

    monkeypatch.setitem(sys.modules, "daytona", types.SimpleNamespace(Image=_Image))
    monkeypatch.delenv("TT_DAYTONA_CACHE_BUST", raising=False)
    monkeypatch.delenv("TT_DAYTONA_CACHE_BUST_TASKS", raising=False)
    return seen


def _build(task: str = "t1") -> None:
    sb = dt.DaytonaSandbox(
        "", dockerfile="FROM debian:bookworm\nRUN true\n", labels={"task": task}
    )
    sb._declarative_image()


def test_unset_leaves_dockerfile_unchanged(captured) -> None:
    _build()
    assert captured["dockerfile"] == "FROM debian:bookworm\nRUN true\n"


def test_token_appends_label(captured, monkeypatch) -> None:
    monkeypatch.setenv("TT_DAYTONA_CACHE_BUST", "20261128a")
    _build()
    assert captured["dockerfile"].splitlines()[-1] == "LABEL tt_cache_bust=20261128a"
    assert captured["dockerfile"].startswith("FROM debian:bookworm\nRUN true\n")


def test_task_list_limits_the_bust(captured, monkeypatch) -> None:
    monkeypatch.setenv("TT_DAYTONA_CACHE_BUST", "x1")
    monkeypatch.setenv("TT_DAYTONA_CACHE_BUST_TASKS", "broken_a, broken_b")
    _build("healthy")
    assert "tt_cache_bust" not in captured["dockerfile"]
    _build("broken_b")
    assert captured["dockerfile"].endswith("LABEL tt_cache_bust=x1\n")


def test_bad_token_rejected(monkeypatch) -> None:
    monkeypatch.setenv("TT_DAYTONA_CACHE_BUST", "a b")
    with pytest.raises(ValueError):
        dt.cache_bust_label("t1")
