# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import subprocess


def test_transform_runs_in_its_project():
    r = subprocess.run(["uv", "run", "python", "transform.py"], cwd="/app", capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
