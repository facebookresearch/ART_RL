# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# Sourced, not run. The systemd user units for an experiment root are named
# train-<suffix> and evolve-<suffix>. The basename alone is not unique (roots
# laid out as <run>/root all end in "root"), so the suffix adds 8 hex digits of
# the root's resolved path: two roots never share a unit, and the same root
# always maps to the same one.
art_rl_unit_suffix() {
    local root
    root=$(realpath -m "$1")
    printf '%s-%s' "$(basename "$root")" "$(printf '%s' "$root" | sha256sum | cut -c1-8)"
}
