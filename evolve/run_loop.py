#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Public entry point for the ART-RL task evolution loop.

Thin wrapper around ``evolve_ondella.main()`` (kept intact for backward
compatibility with existing scripts and tests).

Usage:
    python evolve/run_loop.py --once --dry --limit 1
    art-rl evolve --once --dry --limit 1
"""

from __future__ import annotations

from pathlib import Path
import sys


def _ensure_evolve_on_path() -> None:
    """Ensure ``evolve/`` (and the checkout root) are importable."""
    evolve_dir = Path(__file__).resolve().parent
    repo_root = evolve_dir.parent
    for path in (str(repo_root), str(evolve_dir)):
        if path not in sys.path:
            sys.path.insert(0, path)


def main() -> None:
    """Delegate directly to ``evolve_ondella.main()``."""
    _ensure_evolve_on_path()
    import evolve_ondella

    evolve_ondella.main()


if __name__ == "__main__":
    main()
