# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Replace the holder note in a lock file. Stdlib only: ./sandbox imports it."""

from __future__ import annotations

import errno
import os

_FTRUNCATE_UNSUPPORTED = {errno.EOPNOTSUPP, errno.ENOTSUP, errno.EINVAL, errno.ENOSYS}


def write_note(fd: int, text: str) -> None:
    """Overwrite the file with ``text``. Where ftruncate is refused (some FUSE
    mounts), pad with spaces over the old note instead; readers strip it."""
    data = text.encode()
    try:
        os.ftruncate(fd, 0)
    except OSError as e:
        if e.errno not in _FTRUNCATE_UNSUPPORTED:
            raise
        data = data.ljust(os.fstat(fd).st_size, b" ")
    os.pwrite(fd, data, 0)
