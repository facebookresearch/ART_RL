# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

FROM python:3.11-slim

WORKDIR /app
RUN pip install --no-cache-dir pytest==8.4.1
RUN printf 'hello\nworld\n' > /app/input.txt
