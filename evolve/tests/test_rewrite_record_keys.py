# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""handle() copies a fixed list of keys from the in-memory record into rewrite.json.
The record-only checks (EVOLVE_PUBLISH_WEAK_AUDIT, EVOLVE_PEER_OVERLAP) must be on it,
or their verdicts never reach disk."""

from __future__ import annotations

import inspect
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import evolve_ondella as eo  # noqa: E402


def test_record_only_checks_reach_rewrite_json():
    src = inspect.getsource(eo.handle)
    copied = src[src.index('"test_removal",'): src.index("if key in rec:")]
    for key in ("publish_weak_audit", "peer_overlap"):
        assert f'"{key}",' in copied, key
