# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import subprocess


def test_service_serves_the_uppercased_file():
    r = subprocess.run(["curl", "-s", "http://localhost:8080/output.txt"], capture_output=True, text=True)
    assert r.stdout == "HELLO\nWORLD\n"
