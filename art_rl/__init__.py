# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""ART-RL: terminal-agent RL with an evolving task set."""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version

from art_rl.sdk import ArtRL

try:
    __version__ = version("art-rl")
except PackageNotFoundError:
    __version__ = "0.1.0"

__all__ = ["ArtRL", "__version__"]
