# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# Sourced. Units for a root are train-<suffix> and evolve-<suffix>: its basename
# plus 8 hex digits of its resolved path, so roots sharing a basename never collide.
art_rl_unit_suffix() {
    local root
    root=$(realpath -m "$1")
    printf '%s-%s' "$(basename "$root")" "$(printf '%s' "$root" | sha256sum | cut -c1-8)"
}
