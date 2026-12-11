# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Serve this node to a Monarch RL controller until the controller exits.

Started once per remote node by ``launch_slurm.sh`` (or any cluster launcher)
after the run's full environment is exported, so spawned trainer/generator
processes inherit that environment::

    python tmax/runbook/monarch_worker.py tcp://<host>:<port>

If the address contains ``{host}``, it is replaced with this node's hostname
(``RL_MONARCH_ADVERTISE_HOST``, ``SLURMD_NODENAME``, or ``socket.getfqdn()``).
``HOSTNAME`` is also refreshed to the local node's name so ``sbatch --export=ALL``
cannot leak the submitting node's ``HOSTNAME`` into TorchStore's same-host check.
"""

from __future__ import annotations

import os
import socket
import sys


def resolve_address(raw: str) -> tuple[str, str]:
    """Return ``(node_hostname, resolved_address)`` for this worker."""
    local_host = (
        os.environ.get("RL_MONARCH_ADVERTISE_HOST", "").strip()
        or os.environ.get("SLURMD_NODENAME", "").strip()
        or socket.getfqdn()
    )
    return local_host, raw.replace("{host}", local_host)


def main(argv: list[str] | None = None) -> None:
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 1:
        raise SystemExit("usage: python monarch_worker.py tcp://<host-or-{host}>:<port>")
    local_host, address = resolve_address(args[0])
    # TorchStore compares HOSTNAME to decide local POSIX shm vs cross-node RDMA.
    os.environ["HOSTNAME"] = local_host

    from monarch.actor import run_worker_loop_forever

    run_worker_loop_forever(ca="trust_all_connections", address=address)


if __name__ == "__main__":
    main()
