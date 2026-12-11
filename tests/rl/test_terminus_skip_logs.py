# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""TMAX_TERMINUS_SKIP_DISCARDED_LOGS: no trajectory dump, no episode files."""

from pathlib import Path
from types import SimpleNamespace

import pytest

terminus = pytest.importorskip("harness.agents.terminus")


def _agent(calls):
    return SimpleNamespace(
        _dump_trajectory=lambda: calls.append("dump"),
        _setup_episode_logging=lambda logging_dir, episode: (logging_dir, episode, "x"),
    )


def test_off_leaves_the_agent_alone(monkeypatch):
    monkeypatch.setattr(terminus, "_SKIP_DISCARDED_LOGS", False)
    calls = []
    agent = _agent(calls)
    terminus._skip_discarded_logs(agent)
    agent._dump_trajectory()
    assert calls == ["dump"]
    assert agent._setup_episode_logging(Path("/tmp"), 3) == (Path("/tmp"), 3, "x")


def test_on_skips_both(monkeypatch):
    monkeypatch.setattr(terminus, "_SKIP_DISCARDED_LOGS", True)
    calls = []
    agent = _agent(calls)
    terminus._skip_discarded_logs(agent)
    agent._dump_trajectory()
    assert calls == []
    assert agent._setup_episode_logging(Path("/tmp"), 3) == (None, None, None)


def test_harbor_still_has_the_patched_methods():
    t2 = pytest.importorskip("harbor.agents.terminus_2.terminus_2")
    cls = t2.Terminus2
    assert callable(getattr(cls, "_dump_trajectory", None))
    # harbor >= 0.22 dropped _setup_episode_logging; _skip_discarded_logs guards
    # it with hasattr(), so verify callability whenever it is present.
    if hasattr(cls, "_setup_episode_logging"):
        assert callable(cls._setup_episode_logging)
