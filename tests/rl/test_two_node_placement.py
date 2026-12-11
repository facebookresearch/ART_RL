# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Roles placed on a shared host mesh draw disjoint GPUs.

With caller-provided host meshes every role used to get its own GPU allocator
starting at GPU 0, so seven generators and an eval generator placed on one
remote node would all have been pinned to GPU 0.
"""

from __future__ import annotations

import os

import pytest

from backbone.torchtitan.rl import train


class _FakeHostMesh:
    """One host; records each spawn's bootstrap so the test can run it."""

    def __init__(self, name: str) -> None:
        self.name = name
        self.spawns: list[tuple[dict, object]] = []

    def __len__(self) -> int:
        return 1

    def spawn_procs(self, *, per_host, bootstrap):
        self.spawns.append((per_host, bootstrap))
        return (self.name, per_host["gpus"], bootstrap)


def _visible_devices(bootstrap, monkeypatch) -> str:
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "unset")
    bootstrap()
    return os.environ["CUDA_VISIBLE_DEVICES"]


@pytest.fixture(autouse=True)
def _no_gpu_env(monkeypatch):
    monkeypatch.delenv("RL_GPUS", raising=False)
    monkeypatch.delenv("RL_GPU_OFFSET", raising=False)


def test_generators_on_one_host_get_disjoint_gpus(monkeypatch):
    trainer_host, generator_host = _FakeHostMesh("t"), _FakeHostMesh("g")
    trainer, generators, evals = train.spawn_proc_mesh(
        8,
        1,
        train.HostMeshes(
            trainer=trainer_host,
            generators=[generator_host] * 7,
            gpus_per_node=8,
            eval_generators=[generator_host],
        ),
        num_generators=7,
        num_eval_generators=1,
        per_eval_generator_world_size=1,
    )
    assert _visible_devices(trainer[2], monkeypatch) == "0,1,2,3,4,5,6,7"
    gen_gpus = [_visible_devices(g[2], monkeypatch) for g in generators]
    eval_gpus = [_visible_devices(e[2], monkeypatch) for e in evals]
    assert gen_gpus + eval_gpus == [str(i) for i in range(8)]


def test_overcommitting_a_shared_host_is_refused():
    host = _FakeHostMesh("g")
    with pytest.raises(RuntimeError, match="Requested"):
        train.spawn_proc_mesh(
            1,
            1,
            train.HostMeshes(
                trainer=_FakeHostMesh("t"),
                generators=[host] * 9,
                gpus_per_node=8,
            ),
            num_generators=9,
        )


def test_generator_on_trainer_host_shares_the_trainers_gpus(monkeypatch):
    """num_generators_on_trainer_host: the last generator is spawned on the
    trainer's host mesh and gets the trainer's GPUs, not a disjoint slice."""
    trainer_host = _FakeHostMesh("t")
    hosts = [_FakeHostMesh(f"g{i}") for i in range(3)]
    trainer, generators, _ = train.spawn_proc_mesh(
        8,
        8,
        train.HostMeshes(
            trainer=trainer_host, generators=[*hosts, trainer_host], gpus_per_node=8
        ),
        num_generators=4,
        num_generators_on_trainer_host=1,
    )
    all8 = "0,1,2,3,4,5,6,7"
    assert _visible_devices(trainer[2], monkeypatch) == all8
    assert [g[0] for g in generators] == ["g0", "g1", "g2", "t"]
    assert [_visible_devices(g[2], monkeypatch) for g in generators] == [all8] * 4


def test_generator_on_trainer_host_must_be_given_the_trainers_mesh():
    trainer_host = _FakeHostMesh("t")
    with pytest.raises(ValueError, match="trainer's host mesh"):
        train.spawn_proc_mesh(
            8,
            8,
            train.HostMeshes(
                trainer=trainer_host,
                generators=[_FakeHostMesh("g0"), _FakeHostMesh("g1")],
                gpus_per_node=8,
            ),
            num_generators=2,
            num_generators_on_trainer_host=1,
        )


def test_single_node_generator_on_trainer_gpus(monkeypatch):
    """Without host meshes: trainer on GPUs 0-1, one generator on 2-3 and one
    sharing the trainer's 0-1."""
    host = _FakeHostMesh("local")
    monkeypatch.setattr(train, "this_host", lambda: host)
    trainer, generators, _ = train.spawn_proc_mesh(
        2, 2, num_generators=2, num_generators_on_trainer_host=1
    )
    assert _visible_devices(trainer[2], monkeypatch) == "0,1"
    assert [_visible_devices(g[2], monkeypatch) for g in generators] == ["2,3", "0,1"]


def test_flag_off_keeps_every_generator_on_its_own_gpus(monkeypatch):
    host = _FakeHostMesh("local")
    monkeypatch.setattr(train, "this_host", lambda: host)
    trainer, generators, _ = train.spawn_proc_mesh(2, 2, num_generators=2)
    assert _visible_devices(trainer[2], monkeypatch) == "0,1"
    assert [_visible_devices(g[2], monkeypatch) for g in generators] == ["2,3", "4,5"]


def test_trainer_host_generators_on_free_gpus(monkeypatch):
    """share=False: a 1-GPU trainer and seven 1-GPU generators on one host take
    disjoint GPUs; remote generators keep their own hosts."""
    trainer_host = _FakeHostMesh("t")
    remote = _FakeHostMesh("g")
    trainer, generators, _ = train.spawn_proc_mesh(
        1,
        1,
        train.HostMeshes(
            trainer=trainer_host,
            generators=[remote] * 8 + [trainer_host] * 7,
            gpus_per_node=8,
        ),
        num_generators=15,
        num_generators_on_trainer_host=7,
        trainer_host_generators_share_gpus=False,
    )
    assert _visible_devices(trainer[2], monkeypatch) == "0"
    on_trainer = [
        _visible_devices(g[2], monkeypatch) for g in generators if g[0] == "t"
    ]
    on_remote = [_visible_devices(g[2], monkeypatch) for g in generators if g[0] == "g"]
    assert on_trainer == [str(i) for i in range(1, 8)]
    assert on_remote == [str(i) for i in range(8)]


def test_trainer_host_generators_free_gpus_refuses_overcommit():
    trainer_host = _FakeHostMesh("t")
    with pytest.raises(RuntimeError, match="Requested"):
        train.spawn_proc_mesh(
            1,
            1,
            train.HostMeshes(
                trainer=trainer_host, generators=[trainer_host] * 8, gpus_per_node=8
            ),
            num_generators=8,
            num_generators_on_trainer_host=8,
            trainer_host_generators_share_gpus=False,
        )


def _clear_attach_env(monkeypatch) -> None:
    for var in (
        "RL_TRAINER_HOST_ADDRS",
        "RL_TRAINER_HOST_ADDR",
        "RL_GENERATOR_HOST_ADDRS",
        "RL_GENERATOR_HOST_ADDR",
        "RL_EVAL_GENERATOR_HOST_ADDRS",
        "RL_EVAL_GENERATOR_HOST_ADDR",
        "RL_GPUS_PER_NODE",
        "RL_MONARCH_TRANSPORT",
        "SWE_PACKED_GPU_ORDINAL_FIX",
    ):
        monkeypatch.delenv(var, raising=False)


class _MultiFakeHostMesh(_FakeHostMesh):
    """HostMesh fake carrying its worker list so len(host_mesh) == node count."""

    def __init__(self, name: str, workers: list[str]) -> None:
        super().__init__(name)
        self.workers = list(workers)

    def __len__(self) -> int:
        return len(self.workers)


def _patch_monarch_attach(monkeypatch):
    import sys
    import types

    calls: list[tuple[str, list[str]]] = []
    transports: list[object] = []

    class _FakeTransport:
        TcpWithHostname = "TcpWithHostname"
        TcpWithIP = "TcpWithIP"

    def _attach(*, name: str, ca: str, workers: list[str]):
        assert ca == "trust_all_connections"
        calls.append((name, list(workers)))
        return _MultiFakeHostMesh(name, workers)

    def _configure(**kwargs):
        if "default_transport" in kwargs:
            transports.append(kwargs["default_transport"])

    monarch_mod = types.ModuleType("monarch")
    actor_mod = types.ModuleType("monarch.actor")
    actor_mod.attach_to_workers = _attach
    actor_mod.ChannelTransport = _FakeTransport
    config_mod = types.ModuleType("monarch.config")
    config_mod.configure = _configure
    monkeypatch.setitem(sys.modules, "monarch", monarch_mod)
    monkeypatch.setitem(sys.modules, "monarch.actor", actor_mod)
    monkeypatch.setitem(sys.modules, "monarch.config", config_mod)
    return calls, transports


def test_attached_host_meshes_unset_returns_none(monkeypatch):
    _clear_attach_env(monkeypatch)
    assert train._attached_host_meshes(num_generators=4, num_eval_generators=1) is None


def test_attached_host_meshes_missing_generator_addrs_raises(monkeypatch):
    _clear_attach_env(monkeypatch)
    monkeypatch.setenv("RL_TRAINER_HOST_ADDR", "tcp://t0:22222")
    with pytest.raises(ValueError, match="RL_GENERATOR_HOST_ADDRS"):
        train._attached_host_meshes(num_generators=4, num_eval_generators=0)


def test_attached_host_meshes_two_node_shared_eval(monkeypatch):
    _clear_attach_env(monkeypatch)
    calls, transports = _patch_monarch_attach(monkeypatch)
    monkeypatch.setenv("RL_TRAINER_HOST_ADDR", "tcp://t0:22222")
    monkeypatch.setenv("RL_GENERATOR_HOST_ADDR", "tcp://g0:22222")

    meshes = train._attached_host_meshes(
        num_generators=7,
        num_eval_generators=1,
        trainer_world_size=8,
        per_generator_world_size=1,
        per_eval_generator_world_size=1,
    )
    assert meshes is not None
    assert transports == ["TcpWithHostname"]
    assert len(calls) == 2  # trainer + 1 shared generator/eval host
    assert meshes.eval_generators[0] is meshes.generators[0]

    trainer, generators, evals = train.spawn_proc_mesh(
        8,
        1,
        meshes,
        num_generators=7,
        num_eval_generators=1,
        per_eval_generator_world_size=1,
    )
    assert _visible_devices(trainer[2], monkeypatch) == "0,1,2,3,4,5,6,7"
    gen_gpus = [_visible_devices(g[2], monkeypatch) for g in generators]
    eval_gpus = [_visible_devices(e[2], monkeypatch) for e in evals]
    assert gen_gpus + eval_gpus == [str(i) for i in range(8)]


def test_attached_host_meshes_16_node_9b_layout(monkeypatch):
    """3 trainer hosts (HSDP 3x8) + 8 generator hosts (64 x 1-GPU) + 4 eval hosts (32 x 1-GPU)."""
    _clear_attach_env(monkeypatch)
    calls, _ = _patch_monarch_attach(monkeypatch)
    monkeypatch.setenv(
        "RL_TRAINER_HOST_ADDRS",
        ",".join(f"tcp://t{i}:22222" for i in range(3)),
    )
    monkeypatch.setenv(
        "RL_GENERATOR_HOST_ADDRS",
        ",".join(f"tcp://g{i}:22222" for i in range(8)),
    )
    monkeypatch.setenv(
        "RL_EVAL_GENERATOR_HOST_ADDRS",
        ",".join(f"tcp://e{i}:22222" for i in range(4)),
    )
    monkeypatch.setenv("SWE_PACKED_GPU_ORDINAL_FIX", "1")

    meshes = train._attached_host_meshes(
        num_generators=64,
        num_eval_generators=32,
        trainer_world_size=24,
        per_generator_world_size=1,
        per_eval_generator_world_size=1,
    )
    assert meshes is not None
    assert len(meshes.trainer) == 3
    assert len(meshes.generators) == 64
    assert len(meshes.eval_generators) == 32
    assert len(calls) == 1 + 8 + 4  # 1 trainer mesh + 8 gen hosts + 4 eval hosts

    trainer, generators, evals = train.spawn_proc_mesh(
        24,
        1,
        meshes,
        num_generators=64,
        num_eval_generators=32,
        per_eval_generator_world_size=1,
    )
    assert trainer[1] == 8  # 8 GPUs per trainer node across 3 nodes
    assert _visible_devices(trainer[2], monkeypatch) == "0,1,2,3,4,5,6,7"

    # Every generator host has exactly 8 single-GPU generators taking physical ordinals 0..7.
    by_gen_host: dict[str, list[str]] = {}
    for host_name, gpus, boot in generators:
        assert gpus == 1
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "unset")
        monkeypatch.delenv("RL_GPU_INDEX", raising=False)
        boot()
        assert "CUDA_VISIBLE_DEVICES" not in os.environ
        assert os.environ["CUDA_DEVICE_ORDER"] == "PCI_BUS_ID"
        by_gen_host.setdefault(host_name, []).append(os.environ["RL_GPU_INDEX"])
    assert len(by_gen_host) == 8
    assert all(sorted(v) == [str(i) for i in range(8)] for v in by_gen_host.values())

    by_eval_host: dict[str, list[str]] = {}
    for host_name, gpus, boot in evals:
        assert gpus == 1
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "unset")
        monkeypatch.delenv("RL_GPU_INDEX", raising=False)
        boot()
        assert "CUDA_VISIBLE_DEVICES" not in os.environ
        assert os.environ["CUDA_DEVICE_ORDER"] == "PCI_BUS_ID"
        by_eval_host.setdefault(host_name, []).append(os.environ["RL_GPU_INDEX"])
    assert len(by_eval_host) == 4
    assert all(sorted(v) == [str(i) for i in range(8)] for v in by_eval_host.values())


def test_attached_host_meshes_multi_node_generator(monkeypatch):
    """Generators wider than one node (e.g. 16-GPU engine on 2 x 8-GPU hosts)."""
    _clear_attach_env(monkeypatch)
    _patch_monarch_attach(monkeypatch)
    monkeypatch.setenv("RL_TRAINER_HOST_ADDRS", "tcp://t0:22222,tcp://t1:22222")
    monkeypatch.setenv(
        "RL_GENERATOR_HOST_ADDRS",
        "tcp://g0:22222,tcp://g1:22222,tcp://g2:22222,tcp://g3:22222",
    )

    meshes = train._attached_host_meshes(
        num_generators=2,
        num_eval_generators=0,
        trainer_world_size=16,
        per_generator_world_size=16,
    )
    assert meshes is not None
    assert [m.workers for m in meshes.generators] == [
        ["tcp://g0:22222", "tcp://g1:22222"],
        ["tcp://g2:22222", "tcp://g3:22222"],
    ]


def test_attached_host_meshes_trainer_host_generators_last(monkeypatch):
    _clear_attach_env(monkeypatch)
    _patch_monarch_attach(monkeypatch)
    monkeypatch.setenv("RL_TRAINER_HOST_ADDR", "tcp://a:1")
    monkeypatch.setenv("RL_GENERATOR_HOST_ADDR", "tcp://b:1")
    meshes = train._attached_host_meshes(
        num_generators=3,
        num_eval_generators=0,
        num_generators_on_trainer_host=1,
        per_generator_world_size=4,
    )
    assert meshes is not None
    assert [m.name for m in meshes.generators] == [
        "generator_host",
        "generator_host",
        "trainer_host",
    ]


def test_attached_host_meshes_refuses_gpu_overcommit(monkeypatch):
    _clear_attach_env(monkeypatch)
    _patch_monarch_attach(monkeypatch)
    monkeypatch.setenv("RL_TRAINER_HOST_ADDR", "tcp://t0:22222")
    monkeypatch.setenv("RL_GENERATOR_HOST_ADDR", "tcp://g0:22222")
    with pytest.raises(ValueError, match="not enough GPUs"):
        train._attached_host_meshes(
            num_generators=9,
            num_eval_generators=0,
            per_generator_world_size=1,
        )


def test_monarch_worker_resolve_address(monkeypatch):
    import importlib.util
    from pathlib import Path

    worker_path = (
        Path(__file__).resolve().parents[2] / "tmax" / "runbook" / "monarch_worker.py"
    )
    spec = importlib.util.spec_from_file_location("monarch_worker", worker_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    monkeypatch.delenv("RL_MONARCH_ADVERTISE_HOST", raising=False)
    monkeypatch.setenv("SLURMD_NODENAME", "gpu-node-07")
    host, addr = mod.resolve_address("tcp://{host}:22222")
    assert host == "gpu-node-07"
    assert addr == "tcp://gpu-node-07:22222"


def test_launch_slurm_dry_run_2_node_and_16_node():
    import subprocess
    from pathlib import Path

    repo_root = Path(__file__).resolve().parents[2]
    script = repo_root / "tmax" / "runbook" / "launch_slurm.sh"

    # 2-node smoke: 1 trainer (8 GPUs) + 1 generator node (7 gen + 1 eval shared)
    env_2 = {
        **os.environ,
        "SLURM_JOB_NODELIST": "gpu[01-02]",
        "RL_CONTROLLER_NODE": "0",
        "SWE_DP_SHARD": "8",
        "SWE_DP_REPLICATE": "1",
        "SWE_NUM_GENERATORS": "7",
        "SWE_GEN_DP": "1",
        "SWE_NUM_EVAL_GENERATORS": "1",
        "SWE_EVAL_GEN_DP": "1",
    }
    res2 = subprocess.run(
        ["bash", str(script), "--dry-run"],
        env=env_2,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "RL_TRAINER_HOST_ADDRS=tcp://gpu01:22222" in res2.stdout
    assert "RL_GENERATOR_HOST_ADDRS=tcp://gpu02:22222" in res2.stdout
    assert "RL_EVAL_GENERATOR_HOST_ADDRS=" not in res2.stdout

    # 16-node 9B layout: 1 controller + 3 trainer (HSDP 3x8) + 8 gen (64x1) + 4 eval (32x1)
    env_16 = {
        **os.environ,
        "SLURM_JOB_NODELIST": "h100-[00-15]",
        "RL_CONTROLLER_NODE": "1",
        "SWE_DP_SHARD": "8",
        "SWE_DP_REPLICATE": "3",
        "SWE_NUM_GENERATORS": "64",
        "SWE_GEN_DP": "1",
        "SWE_NUM_EVAL_GENERATORS": "32",
        "SWE_EVAL_GEN_DP": "1",
    }
    res16 = subprocess.run(
        ["bash", str(script), "--dry-run"],
        env=env_16,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "controller=h100-00 trainer=3 generator=8 eval=4" in res16.stdout
    assert (
        "RL_TRAINER_HOST_ADDRS=tcp://h100-01:22222,tcp://h100-02:22222,tcp://h100-03:22222"
        in res16.stdout
    )
    assert (
        "RL_EVAL_GENERATOR_HOST_ADDRS=tcp://h100-12:22222,tcp://h100-13:22222,tcp://h100-14:22222,tcp://h100-15:22222"
        in res16.stdout
    )


def test_attached_host_meshes_refuses_generator_on_multi_host_trainer(monkeypatch):
    """A host in a multi-host trainer mesh and a generator mesh gets two GPU
    allocators that both start at GPU 0."""
    _clear_attach_env(monkeypatch)
    _patch_monarch_attach(monkeypatch)
    monkeypatch.setenv("RL_TRAINER_HOST_ADDRS", "tcp://t0:1,tcp://t1:1")
    monkeypatch.setenv("RL_GENERATOR_HOST_ADDRS", "tcp://t0:1,tcp://g0:1")
    with pytest.raises(ValueError, match="multi-host"):
        train._attached_host_meshes(
            num_generators=4, trainer_world_size=8, per_generator_world_size=1
        )


def test_configure_monarch_runtime_uses_valid_keys(monkeypatch):
    """Every env knob launch_slurm.sh exports maps to a real Monarch config key."""
    import sys
    import types

    seen: dict[str, str] = {}
    valid = {
        "message_delivery_timeout",
        "host_spawn_ready_timeout",
        "supervision_watchdog_timeout",
        "mesh_attach_config_timeout",
        "get_proc_state_max_idle",
        "get_actor_state_max_idle",
        "mesh_orphan_timeout",
        "mesh_proc_spawn_max_idle",
    }

    def _configure(**kwargs):
        for k, v in kwargs.items():
            if k not in valid:
                raise ValueError(f"invalid configuration key: `{k}`")
            seen[k] = v

    config_mod = types.ModuleType("monarch.config")
    config_mod.configure = _configure
    monkeypatch.setitem(sys.modules, "monarch.config", config_mod)
    for name, val in (
        ("MONARCH_MESH_ATTACH_CONFIG_TIMEOUT", "180s"),
        ("MONARCH_PROC_STATE_IDLE_TIMEOUT", "1000s"),
        ("MONARCH_ACTOR_STATE_IDLE_TIMEOUT", "1001s"),
        ("MONARCH_MESH_ORPHAN_TIMEOUT", "24h"),
        ("MONARCH_MESH_PROC_SPAWN_MAX_IDLE", "23h"),
    ):
        monkeypatch.setenv(name, val)
    train._configure_monarch_runtime()
    assert seen["mesh_attach_config_timeout"] == "180s"
    assert seen["get_proc_state_max_idle"] == "1000s"
    assert seen["get_actor_state_max_idle"] == "1001s"
    assert seen["mesh_orphan_timeout"] == "24h"
    assert seen["mesh_proc_spawn_max_idle"] == "23h"


def _slurm_env(**extra):
    env = {
        **os.environ,
        "SLURM_JOB_NODELIST": "gpu[01-02]",
        "SWE_DP_SHARD": "8",
        "SWE_NUM_GENERATORS": "7",
        "SWE_GEN_DP": "1",
        "SWE_NUM_EVAL_GENERATORS": "1",
        "SWE_EVAL_GEN_DP": "1",
        **extra,
    }
    for key in ("TRL_BASE", "TRL_RUN_DIR", "ART_RL_FIXED_TASKS"):
        if key not in extra:
            env.pop(key, None)
    return env


def test_launch_slurm_refuses_to_run_without_a_root():
    """Without TRL_RUN_DIR the trainer writes no signals: evolution would be
    off without a word, so a launch with no root stops before any worker."""
    import subprocess
    from pathlib import Path

    script = Path(__file__).resolve().parents[2] / "tmax/runbook/launch_slurm.sh"
    res = subprocess.run(
        ["bash", str(script)], env=_slurm_env(), capture_output=True, text=True
    )
    assert res.returncode == 2
    assert "ART_RL_FIXED_TASKS=1" in res.stderr


def test_launch_slurm_puts_the_run_under_the_root(tmp_path):
    import subprocess
    from pathlib import Path

    script = Path(__file__).resolve().parents[2] / "tmax/runbook/launch_slurm.sh"
    (tmp_path / "data/mix").mkdir(parents=True)
    (tmp_path / "data/mix/live.jsonl").write_text("{}\n")
    res = subprocess.run(
        ["bash", str(script), "--dry-run"],
        env=_slurm_env(TRL_BASE=str(tmp_path)),
        capture_output=True,
        text=True,
        check=True,
    )
    assert f"TRL_RUN_DIR={tmp_path}/runs/tmax-slurm--" in res.stdout
    assert f"--dump_folder {tmp_path}/runs/tmax-slurm--" in res.stdout
    res = subprocess.run(
        ["bash", str(script), "--dry-run"],
        env=_slurm_env(ART_RL_FIXED_TASKS="1"),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "TRL_RUN_DIR=<unset: fixed-task RL" in res.stdout
