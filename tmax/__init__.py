# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""The tmax task environment: grading, the on-disk layout shared by the trainer and the
evolve loop, rollout records and the data builders. Nothing here imports the training
backbone; the trainer-side glue (dataset, rollouter, config registry) lives in
``backbone.torchtitan.tmax``."""
