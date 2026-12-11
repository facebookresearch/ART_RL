# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""The 9B recipe's DPPO loss and batch weighting, as Tinker data.

``losses/dppo.py`` computes, per token, the unclipped ``-A * ratio`` with the
total-variation trust-region mask (delta 0.1, ratio cap off) and divides the
batch sum by the loss denominator ``D``. The batcher's ``prompt_mean`` first
rescales each group's advantages by ``D / (G * T_g)``. Both are reproduced
here: ``batch_to_data`` runs the batcher's own ``_scale_to_prompt_mean`` with
``D`` counting every valid token of the batch (zero-advantage samples
included, then skipped from what is sent), and folds the ``/ D`` into the
per-token coefficient, so the per-datum losses Tinker sums are exactly the
recipe's batch loss.
"""

from __future__ import annotations

import numpy as np
import torch

from backbone.torchtitan.rl.components.batcher import Batcher

# losses/dppo.py
_MAX_LOG_RATIO = 10.0
_MIN_LOGPROB_FOR_PROB = -30.0


def dppo_tv(logprobs, old_logprobs, coef, loss_mask):
    """Per-datum DPPO (TV, delta 0.1, no ratio cap); ``coef`` = scaled advantage / D."""
    log_ratio = torch.clamp(logprobs - old_logprobs, -_MAX_LOG_RATIO, _MAX_LOG_RATIO)
    ratio = torch.exp(log_ratio)
    token_loss = -(coef * ratio)
    mu = torch.exp(torch.clamp(old_logprobs, _MIN_LOGPROB_FOR_PROB, 0.0))
    pi = torch.exp(torch.clamp(logprobs.detach(), _MIN_LOGPROB_FOR_PROB, 0.0))
    outside = torch.abs(mu - pi) > 0.1
    r = ratio.detach()
    bad_high = (coef > 0) & (r > 1.0) & outside
    bad_low = (coef < 0) & (r < 1.0) & outside
    keep = 1.0 - (bad_high | bad_low).float()
    loss = (token_loss * keep * loss_mask).sum()
    kept = (keep * loss_mask).sum()
    return loss, {"custom/dppo_kept_tokens:sum": kept, "custom/dppo_tokens:sum": loss_mask.sum()}


DPPO_INPUT_RANKS = {"logprobs": 1, "old_logprobs": 1, "coef": 1, "loss_mask": 1}


def batch_to_data(tinker, samples):
    """TrainingSamples of one step -> (Datums with a nonzero advantage, D, stats)."""
    denominator = sum(sum(s.loss_mask[1:]) for s in samples)
    nonzero = [s for s in samples if any(s.advantage[1:])]
    scaled, _ = Batcher._scale_to_prompt_mean(nonzero, denominator)
    data, sent_tokens = [], 0
    for s in scaled:
        tokens = list(s.token_ids)
        mask = [1.0 if m else 0.0 for m in s.loss_mask[1:]]
        old = [float(x) if m else 0.0 for x, m in zip(s.logprobs[1:], s.loss_mask[1:])]
        # A non-finite generator logprob has no old-policy reference: dppo.py drops it.
        mask = [m if abs(o) != float("inf") and o == o else 0.0 for m, o in zip(mask, old)]
        old = [o if abs(o) != float("inf") and o == o else 0.0 for o in old]
        coef = [a / denominator if m else 0.0 for a, m in zip(s.advantage[1:], mask)]
        data.append(
            tinker.Datum(
                model_input=tinker.ModelInput.from_ints(tokens[:-1]),
                loss_fn_inputs={
                    "target_tokens": tinker.TensorData.from_numpy(np.asarray(tokens[1:], dtype=np.int64)),
                    "old_logprobs": tinker.TensorData.from_numpy(np.asarray(old, dtype=np.float32)),
                    "coef": tinker.TensorData.from_numpy(np.asarray(coef, dtype=np.float32)),
                    "loss_mask": tinker.TensorData.from_numpy(np.asarray(mask, dtype=np.float32)),
                },
            )
        )
        sent_tokens += len(tokens) - 1
    stats = {
        "samples": len(samples),
        "samples_sent": len(data),
        "zero_advantage_samples_skipped": len(samples) - len(data),
        "loss_denominator_tokens": denominator,
        "train_tokens_sent": sent_tokens,
    }
    return data, denominator, stats
