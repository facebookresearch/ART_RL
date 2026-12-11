# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

FROM python:3.13-slim-bookworm

WORKDIR /app
COPY files/ /app/
RUN printf 'hello\nworld\n' > /app/input.txt
