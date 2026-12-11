# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""TT_DAYTONA_API_KEY_FILE: per-step Daytona key reload, no network."""

from __future__ import annotations

import asyncio
import threading
from types import SimpleNamespace

import pytest

from harness.sandbox import daytona as daytona_mod
from harness.sandbox import daytona_key
from harness.sandbox.daytona import DaytonaSandbox
from harness.sandbox.daytona_key import (
    fingerprint,
    KeyFileReader,
    KeyReloader,
)

OLD, NEW = "dtn_old_key_1111", "dtn_new_key_2222"


class _FakeConfig:
    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)


class _FakeClient:
    def __init__(self, cfg):
        self.api_key = cfg.api_key
        self.deleted: list = []

    async def create(self, params, timeout=None):
        return SimpleNamespace(id=f"sb-{self.api_key}")

    async def delete(self, sb):
        self.deleted.append(sb.id)


@pytest.fixture
def fake_sdk(monkeypatch):
    import daytona

    monkeypatch.setattr(daytona, "AsyncDaytona", _FakeClient)
    monkeypatch.setattr(daytona, "DaytonaConfig", _FakeConfig)
    monkeypatch.setattr(daytona_mod, "_SHARED_CLIENT", None)
    monkeypatch.setattr(daytona_mod, "_SHARED_CLIENT_LOCK", None)
    monkeypatch.setattr(daytona_mod, "_TARGET_CLIENTS", {})
    monkeypatch.setattr(daytona_mod, "_API_KEY_OVERRIDE", None)
    monkeypatch.setattr(daytona_mod, "_RETIRED_CLIENTS", [])
    monkeypatch.setenv("DAYTONA_API_KEY", OLD)
    monkeypatch.setenv("TT_DAYTONA_CREATE_RETRIES", "0")
    monkeypatch.setenv("TT_DAYTONA_HEARTBEAT_SEC", "0")
    monkeypatch.delenv("TT_DAYTONA_TTL_MIN", raising=False)
    monkeypatch.delenv(daytona_key.KEY_FILE_ENV, raising=False)


def _write(path, text):
    path.write_text(text)
    return str(path)


def test_unset_env_means_no_reloader(monkeypatch):
    monkeypatch.delenv(daytona_key.KEY_FILE_ENV, raising=False)
    assert KeyReloader.from_env() is None
    monkeypatch.setenv(daytona_key.KEY_FILE_ENV, "  ")
    assert KeyReloader.from_env() is None


def test_unset_creates_use_env_key(fake_sdk):
    async def go():
        a, b = DaytonaSandbox("img"), DaytonaSandbox("img")
        await a.__aenter__()
        await b.__aenter__()
        return a, b

    a, b = asyncio.run(go())
    assert a._client is b._client
    assert a._client.api_key == OLD


def test_swap_new_creates_use_new_key_old_sandbox_keeps_client(fake_sdk):
    async def go():
        old = DaytonaSandbox("img")
        await old.__aenter__()
        assert await daytona_mod.swap_api_key(NEW, step=3)
        assert not await daytona_mod.swap_api_key(NEW, step=4)
        new = DaytonaSandbox("img")
        await new.__aenter__()
        await old._cleanup()
        await new._cleanup()
        return old, new

    old, new = asyncio.run(go())
    assert old._client.api_key == OLD and new._client.api_key == NEW
    assert old._client is not new._client
    # Each sandbox is deleted through the client (account) that created it.
    assert old._client.deleted == [f"sb-{OLD}"]
    assert new._client.deleted == [f"sb-{NEW}"]
    assert daytona_mod._RETIRED_CLIENTS == [old._client]


def test_create_retry_picks_up_swapped_key(fake_sdk, monkeypatch):
    # A create that started under a bad key retries with the key swapped in
    # meanwhile, instead of burning every retry on the client it started with.
    monkeypatch.setenv("TT_DAYTONA_CREATE_RETRIES", "2")

    async def no_sleep(_):
        return None

    calls = []

    async def create(self, params, timeout=None):
        calls.append(self.api_key)
        if self.api_key == OLD:
            await daytona_mod.swap_api_key(NEW, step=5)
            raise RuntimeError("Invalid credentials")
        return SimpleNamespace(id=f"sb-{self.api_key}")

    monkeypatch.setattr(_FakeClient, "create", create)
    monkeypatch.setattr(asyncio, "sleep", no_sleep)

    async def go():
        sb = DaytonaSandbox("img")
        await sb.__aenter__()
        return sb

    sb = asyncio.run(go())
    assert calls == [OLD, NEW]
    assert sb._client.api_key == NEW and sb.sandbox_id == f"sb-{NEW}"


def test_swap_resets_region_clients(fake_sdk):
    async def go():
        a = DaytonaSandbox("img", target="earth")
        await a.__aenter__()
        await daytona_mod.swap_api_key(NEW, step=1)
        b = DaytonaSandbox("img", target="earth")
        await b.__aenter__()
        return a, b

    a, b = asyncio.run(go())
    assert (a._client.api_key, b._client.api_key) == (OLD, NEW)


def test_swap_to_current_env_key_is_noop(fake_sdk):
    assert not asyncio.run(daytona_mod.swap_api_key(OLD, step=1))
    assert daytona_mod._API_KEY_OVERRIDE is None


@pytest.mark.parametrize(
    "content", ["", "   \n", "not_a_key", "dtn_", "dtn_a b", "sk-123\n"]
)
def test_reader_rejects_bad_contents(tmp_path, content):
    assert KeyFileReader(_write(tmp_path / "k", content)).read() is None


def test_reader_strips_and_missing_file(tmp_path):
    assert KeyFileReader(_write(tmp_path / "k", f"  {NEW}\n")).read() == NEW
    assert KeyFileReader(str(tmp_path / "missing")).read() is None


def test_reader_timeout_keeps_key_and_skips_while_hung(monkeypatch, tmp_path):
    release = threading.Event()
    calls = []
    reader = KeyFileReader(_write(tmp_path / "k", NEW), timeout_sec=0.05)

    def hang():
        calls.append(1)
        release.wait(5)
        return NEW

    monkeypatch.setattr(reader, "_read_raw", hang)
    assert reader.read() is None
    assert reader.read() is None  # still hung: no second thread
    assert len(calls) == 1
    release.set()
    reader._hung.join(5)
    assert reader.read() == NEW


def _check(reloader, step, pushes, ok=True):
    async def push(key, s):
        pushes.append((key, s))
        return ok

    asyncio.run(reloader.check(step, push))


def test_reloader_pushes_only_on_change(tmp_path):
    path = tmp_path / "k"
    reloader = KeyReloader(_write(path, OLD), initial_key=OLD)
    pushes: list = []
    _check(reloader, 1, pushes)
    assert pushes == []
    path.write_text(NEW)
    _check(reloader, 2, pushes)
    _check(reloader, 3, pushes)
    assert pushes == [(NEW, 2)]
    assert reloader.fp == fingerprint(NEW)


def test_reloader_bad_file_keeps_key(tmp_path):
    path = tmp_path / "k"
    reloader = KeyReloader(_write(path, NEW), initial_key=OLD)
    pushes: list = []
    _check(reloader, 1, pushes)
    for bad in ("", "garbage", "  "):
        path.write_text(bad)
        _check(reloader, 2, pushes)
    path.unlink()
    _check(reloader, 3, pushes)
    assert pushes == [(NEW, 1)] and reloader.key == NEW


def test_reloader_retries_failed_push(tmp_path):
    reloader = KeyReloader(_write(tmp_path / "k", NEW), initial_key=OLD)
    pushes: list = []
    _check(reloader, 1, pushes, ok=False)
    (tmp_path / "k").unlink()  # retry needs no successful read
    _check(reloader, 2, pushes)
    _check(reloader, 3, pushes)
    assert pushes == [(NEW, 1), (NEW, 2)]


def test_fingerprint_hides_key():
    assert NEW not in fingerprint(NEW) and len(fingerprint(NEW)) == 8
    assert fingerprint(None) == "none"


def test_controller_push_reaches_every_worker(fake_sdk):
    from backbone.torchtitan.rl.actors.worker_pool import WorkerSlot
    from backbone.torchtitan.rl.controller import Controller

    got = []

    class _Endpoint:
        def __init__(self, name, fail=False):
            self.name, self.fail = name, fail

        async def call(self, key, *, step):
            if self.fail:
                raise RuntimeError("boom")
            got.append((self.name, key, step))

    def actor(name, fail=False):
        return SimpleNamespace(set_daytona_key=_Endpoint(name, fail))

    respawning = object.__new__(WorkerSlot)
    respawning.current = lambda: None
    live_slot = object.__new__(WorkerSlot)
    live_slot.current = lambda: actor("slot")

    controller = object.__new__(Controller)
    controller.config = SimpleNamespace(rollout_worker_ping_timeout_sec=5)
    controller._rollout_workers = [actor("w0"), live_slot]
    controller._eval_rollout_workers = [actor("eval0")]
    assert asyncio.run(controller._push_daytona_key(NEW, 7))
    assert sorted(got) == [("eval0", NEW, 7), ("slot", NEW, 7), ("w0", NEW, 7)]
    assert daytona_mod._API_KEY_OVERRIDE == NEW  # the controller's own process

    controller._eval_rollout_workers = [respawning]
    assert not asyncio.run(controller._push_daytona_key(NEW, 8))
    controller._eval_rollout_workers = [actor("bad", fail=True)]
    assert not asyncio.run(controller._push_daytona_key(NEW, 9))


def test_controller_step_hook_is_noop_when_unset():
    from backbone.torchtitan.rl.controller import Controller

    controller = object.__new__(Controller)
    controller._maybe_reload_daytona_key(1)
    assert controller._daytona_key_task is None
