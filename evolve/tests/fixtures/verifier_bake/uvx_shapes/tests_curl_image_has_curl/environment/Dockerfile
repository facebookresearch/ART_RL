# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

FROM ubuntu:24.04

WORKDIR /app
RUN apt-get update && apt-get install -y curl python3
RUN printf 'hello\nworld\n' > /app/input.txt
