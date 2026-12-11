# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Pre-flight for the Tinker backbone, runnable on CPU-only / macOS hosts.

    python -m backbone.tinker.check_env [--tinker]

Without ``--tinker``: imports the SDK (from the active env or ``TINKER_SITE``),
builds the CPU-only recipe exactly as ``train.py`` does and prints the values it
will run with, builds the renderer (defaulting ``TRL_MODEL`` to ``--base-model``
when unset), and traces the DPPO loss locally. With ``--tinker`` (needs
``TINKER_API_KEY``): asks the service which models it serves and the base model's
context, samples one short completion from the base model, and reports whether
the sampled tokens end in a renderer stop token (the adapter's turn bridging
depends on it) and what the billing API answers. Nothing is trained.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tinker", action="store_true")
    ap.add_argument("--base-model", default="Qwen/Qwen3.5-9B")
    args = ap.parse_args()
    site = os.environ.get("TINKER_SITE")
    if site and site not in sys.path:
        sys.path.append(site)
    import tinker
    from importlib.metadata import version

    from backbone.tinker import loss as loss_mod
    from backbone.tinker.recipe import build_tmax_9b_tinker_recipe
    from backbone.tinker.train import _adam, _check_recipe

    print("tinker", version("tinker"), tinker.__file__)
    os.environ.setdefault("SWE_PROMPT_DATA", "/dev/null")
    config = build_tmax_9b_tinker_recipe()
    tokenizer_path = os.environ.get("TRL_MODEL") or args.base_model
    renderer = config.renderer.build(tokenizer_path=tokenizer_path)
    print(json.dumps(_check_recipe(config, config.rollouter.max_context_tokens, 65536), indent=1))
    print("adam", _adam(config, 0.0))
    stops = list(renderer.get_stop_token_ids())
    print("renderer", type(renderer).__name__, "stop ids", stops)
    from tinker.lib.public_interfaces.custom_loss import trace_loss

    trace_loss(loss_mod.dppo_tv, loss_mod.DPPO_INPUT_RANKS, "local")
    print("dppo loss traces")
    if not args.tinker:
        return
    service = tinker.ServiceClient(user_metadata={"run": "preflight"})
    caps = service.get_server_capabilities()
    names = [m.model_name for m in caps.supported_models]
    print("served:", [n for n in names if "Qwen3.5" in n])
    print("capabilities for base:", [m for m in caps.supported_models if m.model_name == args.base_model])
    sampler = await service.create_sampling_client(base_model=args.base_model)
    prompt = renderer.render_ids([{"role": "user", "content": "Say hi in one word."}], add_generation_prompt=True) \
        if hasattr(renderer, "render_ids") else None
    if prompt is None:
        raise SystemExit("renderer has no render_ids")
    resp = await sampler.sample(
        prompt=tinker.ModelInput.from_ints(list(prompt)), num_samples=1,
        sampling_params=tinker.SamplingParams(max_tokens=512, temperature=1.0, top_p=1.0, stop=stops))
    seq = resp.sequences[0]
    print("sampled", len(seq.tokens), "stop_reason", seq.stop_reason, "last ids", seq.tokens[-3:],
          "ends_in_stop", bool(seq.tokens) and seq.tokens[-1] in stops,
          "logprobs", len(seq.logprobs))
    # The training path: one sampled completion as a one-sample batch with
    # advantage +1, through the DPPO custom loss on a throwaway LoRA client.
    from backbone.torchtitan.rl.types import RolloutTurnID, TrainingSample

    training = await service.create_lora_training_client(base_model=args.base_model, rank=32)
    dppo = await service.create_custom_loss(loss_mod.dppo_tv, loss_mod.DPPO_INPUT_RANKS)
    tokens = list(prompt) + list(seq.tokens)
    n_prompt = len(prompt)
    sample = TrainingSample(
        rollout_id=RolloutTurnID(group_id=0, rollout_id=0, turn_id=0),
        min_policy_version=0,
        max_policy_version=0,
        token_ids=tokens,
        loss_mask=[False] * n_prompt + [True] * len(seq.tokens),
        logprobs=[0.0] * n_prompt + list(seq.logprobs),
        advantage=[0.0] * n_prompt + [1.0] * len(seq.tokens),
    )
    data, denom, stats = loss_mod.batch_to_data(tinker, [sample])
    out = await training.forward_backward_custom(data, dppo)
    print("forward_backward_custom: loss", out.loss if hasattr(out, "loss") else None,
          "metrics", out.metrics, "stats", stats, "server_side", dppo.loss_id is not None)
    print("expected loss at ratio 1 with every token kept: -1 * tokens/denom =",
          -len(seq.tokens) / denom)
    try:
        import datetime as dt

        now = dt.datetime.now(dt.timezone.utc).replace(minute=0, second=0, microsecond=0)
        usage = tinker.AdminClient().get_billing_usage(now - dt.timedelta(hours=24), now + dt.timedelta(hours=1)).result()
        print("billing ok:", len(usage.data), "events in 24h, usd",
              round(sum(e.estimated_cost_usd or 0 for e in usage.data), 4))
    except Exception as e:  # noqa: BLE001
        print("billing unavailable:", type(e).__name__, str(e)[:300])


if __name__ == "__main__":
    asyncio.run(main())
