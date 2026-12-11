# SWE R2E coding-agent RL with a pluggable harness (Claude Code)

Post-train a Qwen model on R2E-Gym SWE tasks where the rollout is driven by an
**unmodified agentic CLI harness** (Claude Code first) running inside a cloud
sandbox (Daytona). Every model turn the agent makes is captured as on-policy
training data, graded by the R2E hidden tests, and fed to GRPO.

This is the TorchTitan analogue of THUDM/slime's `examples/coding_agent_rl`
(a virtual actor + reverse-proxy pattern).

## How a rollout works

```
RLTrainer (controller, one asyncio loop)
  SWER2ERollouter.run_group_rollouts(generate_fn, sample, group_size=K)
    AnthropicAdapter  <- one HTTP server (127.0.0.1:SHIM_PORT) backed by generate_fn
    per sibling (K):
      boot_agent_sandbox(image)         Daytona sandbox + install node22 + claude
      run_claude_code(... adapter_url)  claude -p, ANTHROPIC_BASE_URL -> adapter
         claude (in sandbox) --HTTP--> DaytonaBridge (fs file-relay) --> AnthropicAdapter
            adapter: render_ids / bridge_to_next_turn (TITO) -> generate_fn -> Completion
            adapter records CapturedTurn(prompt_ids, completion_ids, logprobs) per turn
      git_diff(tracked_only)            capture the agent's patch
      evaluate_r2e(image, diff, r2e)    fresh sandbox: apply diff, run hidden tests
      finish_session -> CapturedTurns -> RolloutTurns (reward on last turn env_rewards)
  score (RewardR2E) -> advantage (GRPO) -> rollout_to_episodes -> Batcher -> backward
```

The key seam is `harness/anthropic_adapter.py`: it speaks the agent's Anthropic
Messages wire format, but renders/generates with TorchTitan's own
`renderers.Renderer` + `generate_fn`. Because it reuses prior turns' exact sampled
tokens via `bridge_to_next_turn` (Token-In-Token-Out), each turn's prompt exactly
extends `prev_prompt + prev_completion`, so a whole multi-turn trajectory packs
into ONE training episode (assistant tokens trained, prompt/tool-result tokens
masked). A Claude Code auto-compaction breaks the prefix and opens a new episode
branch, exactly as `rollout_to_episodes` expects.

Swapping Claude Code for another CLI agent (Codex/OpenCode/...) is a new run
command (point its provider base URL at the adapter); the adapter, sandbox,
grading, and training path are agent-agnostic.

## Layout

`harness/` (shared, agent-agnostic) is split along three orthogonal axes -- WHERE
code runs, HOW the model is served, WHICH agent runs -- a container-resource /
wire-proxy / per-agent split:

- `harness/sandbox/`: `base.py` (the `Sandbox` contract + `make_sandbox` factory),
  `daytona.py` (backend), `bridge.py` (Daytona fs file-relay).
- `harness/adapters/`: `anthropic.py` (token-capturing Anthropic Messages
  endpoint). Add an `openai.py` for Codex/OpenCode -- the token capture is shared.
- `harness/agents/`: `claude_code.py` (install toolchain + run `claude -p` +
  capture diff). Add a sibling per new CLI agent.

So a new CLI agent = a new `agents/` runner (+ reuse/extend an `adapters/` wire
module); a new sandbox provider = a new `sandbox/` backend.

- `examples/swe_r2e/` (this folder): `data.py` (R2E JSONL dataset), `grading.py`
  (R2E test-pass scoring), `rubric.py`, `rollouter.py`, `config_registry.py`,
  `env.py` (placeholder).

## Configs

`config_registry.py` keeps `rl_grpo_qwen3_1_7b_swe_r2e` (the 2-GPU smoke: 1 task x
2 samples -> one GRPO step), `rl_grpo_qwen3_32b_swe_r2e` (the FSDP-8 baseline) and
`rl_grpo_qwen3_5_9b_swe_r2e`. The tmax recipe builds on them:
`rl_grpo_qwen3_5_9b_tmax` starts from `rl_grpo_qwen3_5_9b_swe_r2e`, which starts
from the 32B and 1.7B configs. Training on R2E itself is not maintained here.

Every sandbox gets a cloud-side auto-delete TTL (``TT_DAYTONA_AUTO_STOP_MIN`` /
``AUTO_DELETE_MIN``) so an orphan self-reaps even if the job is SIGKILL'd (e.g.
cluster preemption) and never runs its cleanup.

## Knobs that matter

| Var | Why |
| --- | --- |
| model `max_seq_len` (config) | == vLLM `max_model_len`. Claude Code's system + tool-schema prompt is 15k+ tokens; the qwen3 spec default 4096 truncates it to an empty generation. The configs raise it to 24576 via `_set_max_seq_len`. |
| `SWE_MAX_CONTEXT_LEN` | Adapter per-turn budget; must stay under `max_seq_len` with room for one generation. |
| `seq_len` (batcher) | Must exceed a full episode (`SWE_MAX_CONTEXT_LEN` + a turn's gen) or the episode is dropped during packing. |
| `global_batch_size` | `num_tokens_target = global_batch_size * seq_len`; the controller boots rollout groups until met. Keep small for a smoke (1) so it runs ONE group. |
| `SWE_CLAUDE_EXTRA_ARGS` | Disallows `Task`/`Agent` sub-agents (they run in separate git worktrees whose edits `git_diff` can't see -> reward-always-0) and useless headless tools. |
