# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""The evolution flow a trainer reads each step: ``EvolutionMetrics`` is a ``StepObserver``, and
``step_metrics`` (what the TorchTitan controller calls) is empty outside an experiment root.
tests/rl/test_reward_observer.py covers ``step_metrics`` inside one, through the controller."""

import inspect
import logging
from types import SimpleNamespace

from tmax import evolution_metrics as em


def test_evolution_metrics_is_a_step_observer():
    assert issubclass(em.EvolutionMetrics, em.StepObserver)
    assert inspect.signature(em.EvolutionMetrics.poll) == inspect.signature(em.StepObserver.poll)


def test_step_metrics_outside_an_experiment_root_is_empty(monkeypatch):
    monkeypatch.delenv("TRL_BASE", raising=False)
    owner = SimpleNamespace(config=SimpleNamespace(metrics=SimpleNamespace(enable_wandb=False)))
    assert em.step_metrics(owner, 3, log=logging.getLogger("test")) == []
    assert not hasattr(owner, "_evolution_flow")
