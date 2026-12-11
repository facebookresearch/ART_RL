# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Unpickling for controller snapshots, checkpointed training data and resume journals.

Before the release layout this RL engine lived at ``torchtitan.experiments.rl``.
Everything read back from a checkpoint or a journal goes through this module,
which refuses classes from that legacy package with a clear error instead of
attempting to bind to old paths. It also works as ``torch.load(..., pickle_module=legacy_pickle)``.
"""

from __future__ import annotations

import io
import pickle

LEGACY_PACKAGE = "torchtitan.experiments.rl"
_MESSAGE = (
    "written before the release layout: it names {name} from {module}; "
    "start a fresh run (pre-layout checkpoints and resume journals cannot be resumed)"
)


class Unpickler(pickle.Unpickler):
    def find_class(self, module: str, name: str):
        if module == LEGACY_PACKAGE or module.startswith(LEGACY_PACKAGE + "."):
            raise pickle.UnpicklingError(_MESSAGE.format(name=name, module=module))
        return super().find_class(module, name)


def load(file, **kwargs):
    return Unpickler(file, **kwargs).load()


def loads(data: bytes, **kwargs):
    return Unpickler(io.BytesIO(data), **kwargs).load()
