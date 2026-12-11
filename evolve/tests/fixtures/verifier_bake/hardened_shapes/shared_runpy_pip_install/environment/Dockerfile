# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

FROM registry.example.com/tb2-verifier-base:v1

# The base image carries /opt/verifier, a venv with pytest that the solver may use as well.
WORKDIR /app
RUN printf 'hello\nworld\n' > /app/input.txt
