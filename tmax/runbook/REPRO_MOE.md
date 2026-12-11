# The 35B-A3B and 122B-A10B MoE ART-RL recipes

Two recipes record the paper's MoE ART-RL runs in the same format as
[`recipes/qwen35_9b.env`](recipes/qwen35_9b.env):

| | Qwen3.5-35B-A3B | Qwen3.5-122B-A10B |
|---|---|---|
| Recipe | [`recipes/qwen35_35b_a3b.env`](recipes/qwen35_35b_a3b.env) | [`recipes/qwen35_122b_a10b.env`](recipes/qwen35_122b_a10b.env) |
| Model | `Qwen/Qwen3.5-35B-A3B` | `Qwen/Qwen3.5-122B-A10B` |
| Steps (paper) | 300 | 200 *(limited compute budget)* |
| Seed data, eval set | 1,247-task seed mix, TB-2.1 (89 x 5) | 1,247-task seed mix, TB-2.1 (89 x 5) |
| LR, rollout time budget | `1.5e-6`, `2400 s` | `1e-6`, `3000 s` |
| Rewriter | `opus_short` + TMEM, harder history, publish audit | `opus_short` + TMEM, full history, harder cross-check & script gate, easier time path, publish audit |
| Cluster layout (8 x H100 80 GB) | 16 hosts: controller, trainer FSDP-32 (4), 32 engines DP-1 x TP-2 x EP-2 (8), eval DP-8 x EP-8 (3) | 26 hosts: controller, trainer FSDP-48 x TP-2 x EP-8 (12), generator DP-4 x TP-2 x EP-8 (10), eval same shape (3) |
| Median step time | ~6.7 min | ~9.4 min |

Both runs used `32 groups x 12 rollouts` with off-policy 5, DPPO with
`prompt_mean`, Terminus-2 with 150 turns and 90K context, and Terminal-Bench 2.1
(`89 tasks x 5`) every 25 steps at 220K context. Data preparation and API key
setup (`DAYTONA_API_KEY`, `ANTHROPIC_API_KEY`, `OPENAI_API_KEY`) are the same
as in [REPRO_9B.md](REPRO_9B.md).

## What is needed to launch MoE runs directly

`start.sh` and `launch_9b.sh` target a single host with the 9B controller config
(`--config rl_grpo_qwen3_5_9b_tmax`). To launch the 35B-A3B or 122B-A10B recipes
on a multi-node cluster:

- **Controller configs.** Start from `rl_grpo_qwen3_5_9b_tmax` and swap the model
  spec and parallelism:
  - model spec: `model_registry("35B-A3B" | "122B-A10B", attn_backend="varlen",
    moe_comm_backend="standard", converters=[LMHeadCastConverter.Config()])`
    with max sequence length set to `SWE_TMAX_CONTEXT`;
  - trainer: 35B uses FSDP-32 (TP=1, EP=1, SP off); 122B uses FSDP
    `SWE_122B_DP_SHARD` (48) x TP-2 (+SP) x EP-8;
  - generator: `vllm_native` with `vllm_skip_mm_profiling=True`. On 35B the
    engine shape is `SWE_35B_GEN_DP/TP/EP` (1/2/2); on 122B it is
    DP-(8 / `SWE_122B_GEN_TP`) x TP-`SWE_122B_GEN_TP` (2) x EP-8;
  - 122B only: enable `spread_pad_token_ids=True` on the batcher so pad-only
    rows do not concentrate on one EP rank at 90K context.

  All underlying primitives are already in this repository: Qwen3.5 MoE model
  registry entries, `LMHeadCastConverter`, batcher `spread_pad_token_ids`, eval
  engine shape (`SWE_EVAL_GEN_TP` / `SWE_EVAL_GEN_EP`), trainer memory switches
  (`SWE_LEAN_NORMS`, `SWE_MOE_EXPERT_RECOMPUTE`), and partial weight pulls
  (`SWE_NATIVE_EP_PARTIAL_PULL`, `SWE_NATIVE_TP_PARTIAL_PULL`).
- **Multi-node launcher**: use [`launch_slurm.sh`](launch_slurm.sh) /
  [`monarch_worker.py`](monarch_worker.py) with the node layout listed in each
  recipe, after preparing the root and starting the evolve loop exactly as in
  [REPRO_9B.md, multi-node launch](REPRO_9B.md#multi-node-launch-slurm--monarch-tcp)
  (steps 1-3): `launch_slurm.sh` puts each run under `$TRL_BASE/runs/` so the
  trainer's signals reach the loop, and refuses to start without a root.
- **Optional fused-MoE kernel configs**: point `VLLM_TUNED_CONFIG_FOLDER` at
  GPU-tuned kernel configs (throughput only; not shipped here). Neither run used
  DeepEP beyond `moe_comm_backend="standard"`.

## Evaluation notes

See the paper and the [README Results](../../README.md#results) for Terminal-Bench
2.1 curves across 35B-A3B (300 steps) and 122B-A10B (200 steps due to limited
compute resources). During training, use `rollout_reward/avg_train_reward` (not
`rollout_reward/mean`) to track the live training curve.
