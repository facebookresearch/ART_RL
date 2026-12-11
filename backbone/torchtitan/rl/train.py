# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""
RL training loop using Monarch Actors.

This demonstrates:
1. Distributed actor architecture with VLLMGenerator (vLLM) and PolicyTrainer (TorchTitan)
   running on separate GPU meshes
2. Weight synchronization across meshes via TorchStore: the trainer publishes its
   model state dict and the generator pulls it into its own parallelism layout,
   with direct GPU-to-GPU RDMA transfer when available
3. Envs driven rollouts; reward and advantage computation live inline
   in the controller.

Command to run:
python3 -m backbone.torchtitan.rl.train \
    --module backbone.torchtitan.rl.examples.alphabet_sort --config rl_grpo_qwen3_0_6b_varlen \
    --hf_assets_path=<path_to_model_checkpoint>
"""

import asyncio
import logging
import os
import signal
import threading
from collections.abc import Callable
from dataclasses import dataclass, field

# must run before torch import. Set it as early as possible to avoid other
# imports transitively importing torch.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
# Monarch < 0.7 reads this setting during import and keeps async actor endpoints
# concurrent (#3832). 0.7 removed it; there the actors get the same behavior from
# @concurrent_endpoint (actors/monarch_compat.py).
os.environ["MONARCH_ACTOR_QUEUE_DISPATCH"] = "0"

from monarch.actor import HostMesh, ProcMesh, this_host

from torchtitan.config import ConfigManager, ParallelismConfig
from torchtitan.observability import structured_logger as sl

from backbone.torchtitan.rl.controller import Controller
from backbone.torchtitan.rl.models.vllm_registry import InferenceParallelismConfig


logger = logging.getLogger(__name__)


class PerHostProvisioner:
    """Allocates non-overlapping GPU ranges within a single host.

    On the same host, the trainer and generator run on separate GPU
    meshes (e.g. GPUs 0-3 for training, GPUs 4-7 for generation). Each
    call to `allocate(n)` reserves the next *n* GPUs and returns a
    bootstrap callable that sets `CUDA_VISIBLE_DEVICES` before CUDA
    initializes in the spawned process, ensuring each mesh only sees its
    own devices.
    """

    def __init__(self, total_gpus: int = 8):
        self.total_gpus = total_gpus
        self.next_gpu = 0
        # RL_GPUS names the physical devices this run may use, in order. Each mesh
        # takes its slice of that list by position, so the set need not be
        # contiguous -- the GPUs are all-to-all NVLinked and nothing here requires
        # adjacency. Order is the placement: the trainer allocates first, then one
        # generator per entry. Unset -> RL_GPU_OFFSET applies instead.
        self.devices = [d for d in os.environ.get("RL_GPUS", "").split(",") if d]
        if self.devices and len(self.devices) < total_gpus:
            raise ValueError(
                f"RL_GPUS lists {len(self.devices)} device(s) but this run needs "
                f"{total_gpus}. List every GPU the run may use."
            )

    @property
    def available(self) -> int:
        return self.total_gpus - self.next_gpu

    def allocate(
        self, num_gpus: int, *, physical_ordinal: bool = False
    ) -> Callable[[], None]:
        """``physical_ordinal`` (single GPU only): leave every GPU visible and pass
        the assigned physical index as ``RL_GPU_INDEX`` instead of narrowing
        ``CUDA_VISIBLE_DEVICES``, so the process's CUDA ordinal equals the
        physical GPU. Monarch builds before 2026-08 pick the RDMA NIC for GPU
        memory by treating the ordinal as the physical index."""
        if num_gpus > self.available:
            raise RuntimeError(
                f"Requested {num_gpus} GPUs but only {self.available} "
                f"available (total={self.total_gpus}, allocated={self.next_gpu})"
            )
        gpu_ids = list(range(self.next_gpu, self.next_gpu + num_gpus))
        self.next_gpu += num_gpus

        devices = self.devices

        if physical_ordinal and num_gpus != 1:
            raise ValueError("physical_ordinal applies to single-GPU meshes only")

        def _bootstrap():
            # RL_GPUS wins when set and is used verbatim, which is what lets a run
            # take a non-contiguous subset. Otherwise RL_GPU_OFFSET lets a local run
            # use a GPU subset of a shared host that does not start at absolute
            # index 0 (e.g. GPUs 0-3 busy -> offset=4). Default 0 = unchanged.
            if devices:
                visible = [devices[g] for g in gpu_ids]
            else:
                offset = int(os.environ.get("RL_GPU_OFFSET", "0"))
                visible = [str(g + offset) for g in gpu_ids]
            if physical_ordinal:
                if not visible[0].isdigit():
                    raise ValueError(
                        f"physical_ordinal needs a numeric GPU index, got {visible[0]!r}"
                    )
                os.environ.pop("CUDA_VISIBLE_DEVICES", None)
                os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
                os.environ["RL_GPU_INDEX"] = visible[0]
            else:
                os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(visible)
            # TODO: Remove once Monarch/PyTorch fixes concurrent import during
            # unpickling. Messages can reference torch and TorchStore's storage
            # volume, so load both here, before concurrent unpickling starts.
            import torch  # noqa: F401
            import torchstore.storage_volume  # noqa: F401

        return _bootstrap


@dataclass
class HostMeshes:
    trainer: HostMesh
    generators: list[HostMesh]
    gpus_per_node: int
    eval_generators: list[HostMesh] = field(default_factory=list)
    """Hosts for generators dedicated to validation. Held out of the training
    generator pool so a validation pass never competes with rollout collection."""


def _compute_trainer_world_size(p: ParallelismConfig) -> int:
    """Compute world size from all parallel dimensions."""
    dp_shard = max(p.data_parallel_shard_degree, 1)
    return (
        p.data_parallel_replicate_degree
        * dp_shard
        * p.tensor_parallel_degree
        * p.pipeline_parallel_degree
        * p.context_parallel_degree
    )


def _compute_generator_world_size(p: InferenceParallelismConfig) -> int:
    """Number of GPU processes for one generator (vLLM) instance."""
    return p.data_parallel_degree * p.tensor_parallel_degree


def _spawn_proc_mesh(
    host_mesh: HostMesh,
    role_world_size: int,
    gpus_per_node: int,
    *,
    role: str,
    provisioners: dict[object, PerHostProvisioner],
    provisioner_key: object = None,
) -> ProcMesh:
    """Spawn one role's proc mesh on ``host_mesh``, splitting ``role_world_size``
    evenly across the mesh's hosts.

    ``provisioners`` holds one GPU allocator per host mesh object, shared by every
    role spawned on it, so several roles placed on the same hosts (e.g. seven
    generators and an eval generator on one remote node) take disjoint GPUs
    instead of each starting again at GPU 0. ``provisioner_key`` names another
    allocator than the host mesh's own: a generator that shares the trainer's GPUs
    (``num_generators_on_trainer_host``) starts again at GPU 0 on purpose.
    """
    nodes = len(host_mesh)
    assert role_world_size % nodes == 0, (
        f"{role} world size ({role_world_size}) must be evenly divisible by its "
        f"host count ({nodes})"
    )
    role_gpus_per_node = role_world_size // nodes
    key = id(host_mesh) if provisioner_key is None else provisioner_key
    if key not in provisioners:
        provisioners[key] = PerHostProvisioner(total_gpus=gpus_per_node)
    provisioner = provisioners[key]
    # SWE_PACKED_GPU_ORDINAL_FIX=1: single-GPU generators keep their physical CUDA
    # ordinal (see PerHostProvisioner.allocate) so RDMA uses each GPU's own NIC.
    physical_ordinal = (
        os.environ.get("SWE_PACKED_GPU_ORDINAL_FIX", "0") == "1"
        and role in ("generator", "eval_generator")
        and role_gpus_per_node == 1
    )
    return host_mesh.spawn_procs(
        per_host={"gpus": role_gpus_per_node},
        bootstrap=provisioner.allocate(
            role_gpus_per_node, physical_ordinal=physical_ordinal
        ),
    )


def spawn_proc_mesh(
    trainer_world_size: int,
    per_generator_world_size: int,
    host_meshes: HostMeshes | None = None,
    *,
    num_generators: int = 1,
    num_eval_generators: int = 0,
    per_eval_generator_world_size: int | None = None,
    num_generators_on_trainer_host: int = 0,
    trainer_host_generators_share_gpus: bool = True,
) -> tuple[ProcMesh, list[ProcMesh], list[ProcMesh]]:
    """Spawn the trainer, generator, and eval-generator proc meshes.

    Args:
        trainer_world_size: Number of GPU procs to spawn for the trainer.
        per_generator_world_size: Number of GPU procs to spawn for each generator.
        host_meshes: Caller-provided trainer/generator host meshes. When
            provided, each role is spawned on its provided host mesh. None means
            both roles are spawned on ``this_host()`` by using non-overlapping
            GPU ranges.
        num_generators: Number of generator proc meshes to spawn.
        num_eval_generators: Number of generator proc meshes reserved for
            validation. Each stays out of the training router, so a validation
            pass runs on its own GPUs.
        per_eval_generator_world_size: GPU procs for each eval generator. None
            sizes them like a training generator. A dedicated eval generator is
            idle between passes, so a smaller one (1 GPU) buys the validation
            curve without taking a training generator's worth of the box.
        num_generators_on_trainer_host: The last this many generators run on the
            trainer's GPUs (from GPU 0 of the trainer's hosts) instead of GPUs of
            their own; with ``host_meshes`` the caller passes the trainer's host
            mesh for them. Only for a 0-step run (``Controller.Config``).
        trainer_host_generators_share_gpus: False gives those generators GPUs of
            the trainer's hosts the trainer does not use (e.g. a 1-GPU trainer and
            seven 1-GPU generators on one host) instead of the trainer's own.

    Returns:
        The ``(trainer_mesh, generator_meshes, eval_generator_meshes)`` proc meshes.
    """
    if per_eval_generator_world_size is None:
        per_eval_generator_world_size = per_generator_world_size
    if not 0 <= num_generators_on_trainer_host <= num_generators:
        raise ValueError(
            f"num_generators_on_trainer_host={num_generators_on_trainer_host} is not "
            f"between 0 and num_generators={num_generators}"
        )
    share = bool(num_generators_on_trainer_host) and trainer_host_generators_share_gpus
    if share and per_generator_world_size > trainer_world_size:
        raise ValueError(
            f"a generator of {per_generator_world_size} GPUs cannot share a trainer "
            f"of {trainer_world_size}"
        )
    num_own_gpu_generators = num_generators - (
        num_generators_on_trainer_host if share else 0
    )
    total_generator_gpus = (
        num_own_gpu_generators * per_generator_world_size
        + num_eval_generators * per_eval_generator_world_size
    )
    total_gpus = trainer_world_size + total_generator_gpus
    logger.info(
        f"{num_generators} generator(s) * {per_generator_world_size} GPUs + "
        f"{num_eval_generators} eval generator(s) * "
        f"{per_eval_generator_world_size} GPUs + "
        f"{trainer_world_size} trainer GPUs = {total_gpus} total"
        + (
            f" ({num_generators_on_trainer_host} generator(s) on the trainer's "
            f"{'GPUs' if share else 'hosts'})"
            if num_generators_on_trainer_host
            else ""
        )
    )

    if host_meshes is not None:
        trainer_host_mesh = host_meshes.trainer
        generator_host_meshes = host_meshes.generators
        eval_generator_host_meshes = host_meshes.eval_generators
        gpus_per_node = host_meshes.gpus_per_node

        assert len(generator_host_meshes) == num_generators, (
            f"expected {num_generators} generator host mesh(es), "
            f"got {len(generator_host_meshes)}"
        )
        assert len(eval_generator_host_meshes) == num_eval_generators, (
            f"expected {num_eval_generators} eval generator host mesh(es), "
            f"got {len(eval_generator_host_meshes)}"
        )

        shared = generator_host_meshes[
            num_generators - num_generators_on_trainer_host :
        ]
        if any(mesh is not trainer_host_mesh for mesh in shared):
            raise ValueError(
                f"the last {num_generators_on_trainer_host} generator host mesh(es) "
                "must be the trainer's host mesh (num_generators_on_trainer_host)"
            )
        provisioners: dict[object, PerHostProvisioner] = {}
        trainer_mesh = _spawn_proc_mesh(
            trainer_host_mesh,
            trainer_world_size,
            gpus_per_node,
            role="trainer",
            provisioners=provisioners,
        )
        generator_meshes = [
            _spawn_proc_mesh(
                gen_host_mesh,
                per_generator_world_size,
                gpus_per_node,
                role="generator",
                provisioners=provisioners,
                provisioner_key=(
                    ("shares_trainer_gpus", id(gen_host_mesh))
                    if share and index >= num_own_gpu_generators
                    else None
                ),
            )
            for index, gen_host_mesh in enumerate(generator_host_meshes)
        ]
        eval_generator_meshes = [
            _spawn_proc_mesh(
                gen_host_mesh,
                per_eval_generator_world_size,
                gpus_per_node,
                role="eval_generator",
                provisioners=provisioners,
            )
            for gen_host_mesh in eval_generator_host_meshes
        ]
    else:
        # Single-node mode: partition GPUs on this_host() via
        # CUDA_VISIBLE_DEVICES
        host_mesh = this_host()
        provisioner = PerHostProvisioner(total_gpus=total_gpus)
        trainer_mesh = host_mesh.spawn_procs(
            per_host={"gpus": trainer_world_size},
            bootstrap=provisioner.allocate(trainer_world_size),
        )
        generator_meshes = [
            host_mesh.spawn_procs(
                per_host={"gpus": per_generator_world_size},
                bootstrap=provisioner.allocate(per_generator_world_size),
            )
            for _ in range(num_own_gpu_generators)
        ]
        # The trainer allocated first from GPU 0, so a fresh allocator hands
        # these generators the trainer's GPUs.
        for _ in range(num_generators_on_trainer_host if share else 0):
            generator_meshes.append(
                host_mesh.spawn_procs(
                    per_host={"gpus": per_generator_world_size},
                    bootstrap=PerHostProvisioner(total_gpus=total_gpus).allocate(
                        per_generator_world_size
                    ),
                )
            )
        eval_generator_meshes = [
            host_mesh.spawn_procs(
                per_host={"gpus": per_eval_generator_world_size},
                bootstrap=provisioner.allocate(per_eval_generator_world_size),
            )
            for _ in range(num_eval_generators)
        ]

    return trainer_mesh, generator_meshes, eval_generator_meshes


def _parse_host_addrs(plural_env: str, singular_env: str) -> list[str]:
    """Read a comma-separated list of Monarch worker addresses from env."""
    raw_plural = os.environ.get(plural_env, "").strip()
    raw_singular = os.environ.get(singular_env, "").strip()
    if raw_plural and raw_singular and raw_plural != raw_singular:
        raise ValueError(
            f"set either {plural_env} or {singular_env}, not both with different values"
        )
    raw = raw_plural or raw_singular
    return [item.strip() for item in raw.split(",") if item.strip()]


def _attached_host_meshes(
    *,
    num_generators: int,
    num_eval_generators: int = 0,
    num_generators_on_trainer_host: int = 0,
    trainer_world_size: int | None = None,
    per_generator_world_size: int = 1,
    per_eval_generator_world_size: int | None = None,
) -> HostMeshes | None:
    """N-node placement over pre-started Monarch workers (e.g. Slurm / TCP).

    Off unless at least one of ``RL_TRAINER_HOST_ADDRS``, ``RL_GENERATOR_HOST_ADDRS``,
    or ``RL_EVAL_GENERATOR_HOST_ADDRS`` (or their singular ``*_ADDR`` aliases) is
    set to comma-separated Monarch worker addresses (``tcp://<host>:<port>`` from
    ``tmax/runbook/monarch_worker.py``). When unset, returns ``None`` so
    ``spawn_proc_mesh`` runs single-node on ``this_host()``.

    Supports arbitrary N-node topologies:
    - Trainer spans ``len(RL_TRAINER_HOST_ADDRS)`` nodes as one multi-host mesh
      (e.g. 1 node for FSDP-8, 3 nodes for HSDP 3x8).
    - Generators with ``per_generator_world_size <= RL_GPUS_PER_NODE`` are balanced
      across ``RL_GENERATOR_HOST_ADDRS`` reusing each node's ``HostMesh`` so
      ``spawn_proc_mesh`` hands packed engines disjoint GPUs (e.g. 64 x 1-GPU
      generators across 8 hosts). Generators wider than one node receive disjoint
      multi-node chunks.
    - Eval generators use ``RL_EVAL_GENERATOR_HOST_ADDRS`` when set, otherwise share
      remaining GPU capacity on ``RL_GENERATOR_HOST_ADDRS``.
    """
    trainer_addrs = _parse_host_addrs("RL_TRAINER_HOST_ADDRS", "RL_TRAINER_HOST_ADDR")
    generator_addrs = _parse_host_addrs(
        "RL_GENERATOR_HOST_ADDRS", "RL_GENERATOR_HOST_ADDR"
    )
    eval_addrs = _parse_host_addrs(
        "RL_EVAL_GENERATOR_HOST_ADDRS", "RL_EVAL_GENERATOR_HOST_ADDR"
    )
    if not trainer_addrs and not generator_addrs and not eval_addrs:
        return None
    if not trainer_addrs:
        raise ValueError(
            "RL_TRAINER_HOST_ADDRS (or RL_TRAINER_HOST_ADDR) must be set for "
            "multi-node placement"
        )
    num_remote_generators = num_generators - num_generators_on_trainer_host
    if num_remote_generators > 0 and not generator_addrs:
        raise ValueError(
            "set both RL_TRAINER_HOST_ADDRS and RL_GENERATOR_HOST_ADDRS "
            "(or singular *_ADDR) when placing remote generators"
        )
    if num_eval_generators > 0 and not eval_addrs and not generator_addrs:
        raise ValueError(
            "RL_EVAL_GENERATOR_HOST_ADDRS or RL_GENERATOR_HOST_ADDRS must be set "
            "when placing remote eval generators"
        )

    gpus_per_node = int(os.environ.get("RL_GPUS_PER_NODE", "8"))
    if gpus_per_node <= 0:
        raise ValueError(f"RL_GPUS_PER_NODE must be positive, got {gpus_per_node}")

    trainer_addrs = list(dict.fromkeys(trainer_addrs))
    generator_addrs = list(dict.fromkeys(generator_addrs))
    eval_addrs = list(dict.fromkeys(eval_addrs))

    if trainer_world_size is not None:
        if trainer_world_size % len(trainer_addrs) != 0:
            raise ValueError(
                f"trainer world size ({trainer_world_size}) must be evenly divisible "
                f"by trainer host count ({len(trainer_addrs)})"
            )
        if trainer_world_size // len(trainer_addrs) > gpus_per_node:
            raise ValueError(
                f"trainer requires {trainer_world_size // len(trainer_addrs)} "
                f"GPUs/node across {len(trainer_addrs)} host(s), exceeding "
                f"RL_GPUS_PER_NODE={gpus_per_node}"
            )

    from monarch.actor import attach_to_workers, ChannelTransport
    from monarch.config import configure

    transport = os.environ.get("RL_MONARCH_TRANSPORT", "tcp").strip().lower()
    if transport in ("tcp", "tcp_with_hostname"):
        # Remote workers must dial back to this controller; the default local
        # abstract unix socket does not cross node boundaries.
        configure(default_transport=ChannelTransport.TcpWithHostname)
    elif transport == "tcp_with_ip":
        configure(default_transport=ChannelTransport.TcpWithIP)
    elif transport not in ("auto", "default", ""):
        raise ValueError(
            f"unsupported RL_MONARCH_TRANSPORT={transport!r} "
            "(expected tcp, tcp_with_hostname, tcp_with_ip, or auto)"
        )

    # A worker attached into two different host meshes (e.g. a multi-host trainer
    # mesh and a single-host generator mesh) would get two GPU allocators that
    # both start at GPU 0, so roles sharing such a host would collide.
    multi_host_trainer = set(trainer_addrs) if len(trainer_addrs) > 1 else set()
    for pool_name, pool in (
        ("RL_GENERATOR_HOST_ADDRS", generator_addrs),
        ("RL_EVAL_GENERATOR_HOST_ADDRS", eval_addrs),
    ):
        overlap = multi_host_trainer.intersection(pool)
        if overlap:
            raise ValueError(
                f"{pool_name} shares {sorted(overlap)} with a multi-host "
                "RL_TRAINER_HOST_ADDRS; roles on those hosts would draw "
                "overlapping GPUs. Give generators their own hosts."
            )

    attached_by_key: dict[tuple[str, ...], HostMesh] = {}
    used_gpus: dict[str, int] = {}

    def _attach(name: str, workers: list[str]) -> HostMesh:
        key = tuple(workers)
        if key not in attached_by_key:
            attached_by_key[key] = attach_to_workers(
                name=name, ca="trust_all_connections", workers=list(workers)
            )
        return attached_by_key[key]

    trainer_host = _attach(
        "trainer_host" if len(trainer_addrs) == 1 else "trainer_hosts", trainer_addrs
    )
    if trainer_world_size is not None:
        per_host_trainer = trainer_world_size // len(trainer_addrs)
        for addr in trainer_addrs:
            used_gpus[addr] = used_gpus.get(addr, 0) + per_host_trainer

    def _assign(
        role_name: str, count: int, role_world_size: int, pool_addrs: list[str]
    ) -> list[HostMesh]:
        if count == 0:
            return []
        if role_world_size <= gpus_per_node:
            assigned: list[HostMesh] = []
            for _ in range(count):
                best_idx = None
                best_used = gpus_per_node + 1
                for idx, addr in enumerate(pool_addrs):
                    used = used_gpus.get(addr, 0)
                    if used + role_world_size <= gpus_per_node and used < best_used:
                        best_used = used
                        best_idx = idx
                if best_idx is None:
                    raise ValueError(
                        f"not enough GPUs across {len(pool_addrs)} {role_name} "
                        f"host(s) (RL_GPUS_PER_NODE={gpus_per_node}) for "
                        f"{count} x {role_world_size}-GPU {role_name}(s)"
                    )
                addr = pool_addrs[best_idx]
                used_gpus[addr] = used_gpus.get(addr, 0) + role_world_size
                mesh_name = (
                    f"{role_name}_host"
                    if len(pool_addrs) == 1
                    else f"{role_name}_host_{best_idx}"
                )
                assigned.append(_attach(mesh_name, [addr]))
            return assigned

        if role_world_size % gpus_per_node != 0:
            raise ValueError(
                f"{role_name} world size ({role_world_size}) exceeds "
                f"RL_GPUS_PER_NODE={gpus_per_node} and is not divisible by it"
            )
        nodes_each = role_world_size // gpus_per_node
        free_addrs = [a for a in pool_addrs if used_gpus.get(a, 0) == 0]
        if len(free_addrs) < count * nodes_each:
            raise ValueError(
                f"{count} x {role_world_size}-GPU {role_name}(s) need "
                f"{count * nodes_each} free host(s) (RL_GPUS_PER_NODE={gpus_per_node}), "
                f"but only {len(free_addrs)} available"
            )
        assigned = []
        for idx in range(count):
            chunk = free_addrs[idx * nodes_each : (idx + 1) * nodes_each]
            for addr in chunk:
                used_gpus[addr] = gpus_per_node
            assigned.append(_attach(f"{role_name}_hosts_{idx}", chunk))
        return assigned

    generator_meshes = _assign(
        "generator", num_remote_generators, per_generator_world_size, generator_addrs
    )
    if num_generators_on_trainer_host:
        generator_meshes.extend([trainer_host] * num_generators_on_trainer_host)

    eval_ws = (
        per_generator_world_size
        if per_eval_generator_world_size is None
        else per_eval_generator_world_size
    )
    eval_pool = eval_addrs if eval_addrs else generator_addrs
    eval_meshes = _assign("eval_generator", num_eval_generators, eval_ws, eval_pool)

    logger.info(
        "Multi-node placement: trainer on %d host(s), %d generator(s) across %d host(s), "
        "%d eval generator(s) across %d host(s) (RL_GPUS_PER_NODE=%d)",
        len(trainer_addrs),
        num_generators,
        len(generator_addrs),
        num_eval_generators,
        len(eval_pool) if num_eval_generators else 0,
        gpus_per_node,
    )
    return HostMeshes(
        trainer=trainer_host,
        generators=generator_meshes,
        gpus_per_node=gpus_per_node,
        eval_generators=eval_meshes,
    )


def _configure_monarch_runtime() -> None:
    """Raise Monarch's actor-runtime deadlines to survive a large multi-host RL run.

    Defaults, not just for our cluster: on a controller driving many generator meshes
    at high rollout concurrency, the controller<->generator message channels congest and
    Monarch's default deadlines fire, so HEALTHY generators get declared dead and the
    whole job takes a global-fatal cascade. Raising these tolerates the backlog. Each is
    env-overridable so a run can tune or disable it; humantime strings ("300s").

      - message_delivery_timeout: the deadline that fires on channel backlog ("timed out
        reaching controller ... for mesh"); the biggest lever for the false-death crash.
      - host_spawn_ready_timeout: startup deadline for a slow host to bootstrap its procs.
      - supervision_watchdog_timeout: liveness stream watchdog over slow-but-healthy ops
        (e.g. a cold sandbox build), so a blocked-not-dead worker is not reaped.
    """
    try:
        from monarch.config import configure
    except Exception:
        return
    kwargs = {
        "message_delivery_timeout": os.environ.get(
            "MONARCH_MESSAGE_DELIVERY_TIMEOUT", "300s"
        ),
        "host_spawn_ready_timeout": os.environ.get(
            "MONARCH_HOST_SPAWN_READY_TIMEOUT", "180s"
        ),
        "supervision_watchdog_timeout": os.environ.get(
            "MONARCH_SUPERVISION_WATCHDOG_TIMEOUT", "600s"
        ),
    }
    try:
        configure(**kwargs)
        logger.info("Monarch runtime timeouts configured: %s", kwargs)
    except Exception as e:
        # A Monarch API change here must never block training; the defaults only add
        # robustness. Log and continue with Monarch's own defaults.
        logger.warning("configure_monarch skipped (%s): %s", type(e).__name__, e)

    # Monarch has no ``proc_state_idle_timeout`` / ``actor_state_idle_timeout``
    # keys; the state-query idle deadlines are ``get_*_state_max_idle``.
    for env_names, cfg_key in (
        (("MONARCH_MESH_ATTACH_CONFIG_TIMEOUT",), "mesh_attach_config_timeout"),
        (
            ("MONARCH_GET_PROC_STATE_MAX_IDLE", "MONARCH_PROC_STATE_IDLE_TIMEOUT"),
            "get_proc_state_max_idle",
        ),
        (
            ("MONARCH_GET_ACTOR_STATE_MAX_IDLE", "MONARCH_ACTOR_STATE_IDLE_TIMEOUT"),
            "get_actor_state_max_idle",
        ),
        (("MONARCH_MESH_ORPHAN_TIMEOUT",), "mesh_orphan_timeout"),
        (("MONARCH_MESH_PROC_SPAWN_MAX_IDLE",), "mesh_proc_spawn_max_idle"),
    ):
        val = next((v for n in env_names if (v := os.environ.get(n, "").strip())), "")
        if not val:
            continue
        try:
            configure(**{cfg_key: val})
            logger.info("Monarch runtime option configured: %s=%s", cfg_key, val)
        except Exception as e:
            logger.warning(
                "configure_monarch skipped %s (%s): %s",
                cfg_key,
                type(e).__name__,
                e,
            )


# A run that is killed from outside currently looks exactly like a run that
# finished: the controller catches the interrupt, closes cleanly, and exits 0, so
# systemd's Restart=on-failure never fires and nothing records who sent the
# signal. The two helpers below fix both halves of that.
_FORENSIC_SIGNALS = (signal.SIGINT, signal.SIGTERM)


def _describe_sender(pid: int) -> str:
    """Best-effort identity of whoever sent us a signal.

    The sender is usually already gone -- the shell behind a `pkill` exits
    immediately -- so every read here is allowed to fail; the bare pid is still
    worth having.
    """
    if pid <= 0:
        return "pid=0 (kernel, or a sender the kernel did not name)"
    bits = [f"pid={pid}"]
    try:
        with open(f"/proc/{pid}/cmdline", "rb") as f:
            cmd = f.read().replace(b"\0", b" ").decode(errors="replace").strip()
        bits.append(f"cmd={cmd or '<exited>'}")
    except OSError:
        bits.append("cmd=<exited>")
    try:
        with open(f"/proc/{pid}/status") as f:
            for line in f:
                if line.startswith(("Uid:", "PPid:", "Name:")):
                    k, v = line.split(":", 1)
                    bits.append(
                        f"{k.lower()}={v.split()[0] if k != 'Name' else v.strip()}"
                    )
    except OSError:
        pass
    return " ".join(bits)


def _install_signal_forensics(on_signal) -> None:
    """Record the sender of SIGINT/SIGTERM, then start a graceful shutdown.

    A Python signal handler is called with (signum, frame) and never learns who
    signalled us. ``sigwaitinfo`` does carry si_pid, but only delivers signals
    that are blocked, so the mask has to go up first -- and a blocked mask is
    inherited across both fork and exec. Call this only AFTER the actor procs
    have been spawned, or every child inherits a SIGTERM it cannot be stopped
    with.
    """
    signal.pthread_sigmask(signal.SIG_BLOCK, _FORENSIC_SIGNALS)
    # Anything we fork from here (vLLM engine procs, dataloader workers) gets the
    # default disposition back.
    os.register_at_fork(
        after_in_child=lambda: signal.pthread_sigmask(
            signal.SIG_UNBLOCK, _FORENSIC_SIGNALS
        )
    )

    def _wait() -> None:
        while True:
            try:
                info = signal.sigwaitinfo(_FORENSIC_SIGNALS)
            except InterruptedError:
                continue
            name = signal.Signals(info.si_signo).name
            who = _describe_sender(info.si_pid)
            logger.error("KILLED BY %s sent from %s", name, who)
            on_signal(info.si_signo, who)
            return

    threading.Thread(target=_wait, name="signal-forensics", daemon=True).start()


# Set once ``Controller.run`` returns; teardown errors after it are not failures.
_TRAINING_COMPLETED = threading.Event()


async def main():
    config = ConfigManager().parse_args()
    if not isinstance(config, Controller.Config):
        raise SystemExit(
            f"--module resolved to {type(config).__module__}.{type(config).__qualname__}, not this RL "
            "engine's Controller.Config; name the config module in full, e.g. "
            "--module backbone.torchtitan.rl.examples.alphabet_sort or --module backbone.torchtitan.tmax"
        )
    _configure_monarch_runtime()
    sl.init_structured_logger(
        source="rl_controller",
        output_dir=config.dump_folder,
        rank=0,
        enable=config.trainer.debug.enable_structured_logging,
    )
    sl.log_trace_instant("structured_logger_started")

    rl_trainer: Controller = config.build()
    killed: dict = {}
    try:
        trainer_world_size = _compute_trainer_world_size(config.trainer.parallelism)
        per_generator_world_size = _compute_generator_world_size(
            config.generator.parallelism
        )
        per_eval_generator_world_size = _compute_generator_world_size(
            config.eval_generator_parallelism()
        )
        trainer_mesh, generator_meshes, eval_generator_meshes = spawn_proc_mesh(
            trainer_world_size,
            per_generator_world_size,
            host_meshes=_attached_host_meshes(
                num_generators=config.num_generators,
                num_eval_generators=config.num_eval_generators,
                num_generators_on_trainer_host=config.num_generators_on_trainer_host,
                trainer_world_size=trainer_world_size,
                per_generator_world_size=per_generator_world_size,
                per_eval_generator_world_size=per_eval_generator_world_size,
            ),
            trainer_host_generators_share_gpus=config.trainer_host_generators_share_gpus,
            num_generators=config.num_generators,
            num_eval_generators=config.num_eval_generators,
            num_generators_on_trainer_host=config.num_generators_on_trainer_host,
            per_eval_generator_world_size=per_eval_generator_world_size,
        )
        # The child procs exist now, so blocking these signals here no longer
        # leaks a mask into them.
        loop = asyncio.get_running_loop()
        this_task = asyncio.current_task()
        try:
            _install_signal_forensics(
                lambda signo, who: (
                    killed.update(signo=signo, who=who),
                    loop.call_soon_threadsafe(this_task.cancel),
                )
            )
        except Exception as e:  # never let forensics cost us a run
            logger.warning("signal forensics unavailable (%s): %s", type(e).__name__, e)
        await rl_trainer.setup_async(
            trainer_mesh=trainer_mesh,
            generator_meshes=generator_meshes,
            eval_generator_meshes=eval_generator_meshes,
        )
        await rl_trainer.run()
        _TRAINING_COMPLETED.set()
    except (KeyboardInterrupt, asyncio.CancelledError):
        logger.info("Interrupted; attempting graceful shutdown...")
    finally:
        # Tearing down remote meshes can surface as a supervision event
        # (KeyboardInterrupt / CancelledError) once generators stop. After a
        # completed run every result is persisted, so that must not turn the exit
        # code into a failure.
        try:
            await rl_trainer.close()
        except BaseException as e:  # noqa: B036 -- intentionally broad on teardown
            if not _TRAINING_COMPLETED.is_set():
                raise
            logger.warning(f"Ignoring teardown error after completed training: {e!r}")

    if killed:
        # Exit non-zero so being killed is distinguishable from finishing:
        # Restart=on-failure cannot bring back a run that exits 0. A deliberate
        # `systemctl stop` still will not be restarted -- systemd suppresses that
        # regardless of the exit status.
        logger.error(
            "Exiting %d after %s from %s",
            128 + killed["signo"],
            signal.Signals(killed["signo"]).name,
            killed["who"],
        )
        raise SystemExit(128 + killed["signo"])


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        # A supervision event from a mesh stopping during teardown can still be
        # delivered after main() returns.
        if not _TRAINING_COMPLETED.is_set():
            raise
        logger.warning("Ignoring KeyboardInterrupt after completed training")
