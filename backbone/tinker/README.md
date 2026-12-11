# backbone/tinker

The Tinker backbone: the same tasks, agent, sandboxes, grading and evolve loop as
`backbone/torchtitan/`, with Tinker as the generator and the trainer (LoRA on
Qwen3.5-9B). `train.py` builds `TMaxRollouter` from the CPU-only 9B recipe in
`backbone/tinker/recipe.py` (mirroring `rl_grpo_qwen3_5_9b_tmax` in
`backbone/torchtitan/tmax/config_registry.py` without importing `vllm`,
`monarch`, or `torchstore`), samples through Tinker (`generate.py`), trains with
the recipe's DPPO loss and `prompt_mean` weighting as a Tinker custom loss
(`loss.py`), saves a training state after every step (`--resume-from` continues
a run) and meters its own Tinker spend. Its docstring describes the loop and the
run directory.

## CPU-only setup (macOS & Linux, no GPUs required)

`backbone/tinker/` is fully decoupled from Linux/CUDA-only cluster wheels
(`vllm`, `monarch`, `torchstore`). Install the lightweight Tinker extra from the
repository root:

```bash
uv pip install -e ".[tinker]"
```

### Pre-flight check (`art-rl tinker check`)

Verify the Tinker SDK, CPU-only recipe, renderer, and local DPPO loss trace
offline (zero API calls, no local weights needed; `TRL_MODEL` defaults to
`--base-model` when unset):

```bash
art-rl tinker check
# equivalent: python -m backbone.tinker.check_env
```

To also verify live service capabilities, sampling, stop tokens, custom loss
forward/backward, and billing access (requires `TINKER_API_KEY`):

```bash
export TINKER_API_KEY=...
art-rl tinker check --tinker
```

### Closed-loop cloud RL smoke (`art-rl tinker smoke`)

`smoke_alphabet_sort.py` runs an end-to-end LoRA RL loop on Tinker cloud
(`Qwen/Qwen3.5-9B`) over `art-rl`'s real `AlphabetSortRollouter`,
`RendererConfig(name="qwen3_5", enable_thinking=False)`, `TrainingSampleBuilder`,
`TinkerGenerateFn`, `SpendMeter`, and `dppo_tv` — with no GPUs and no Daytona
sandboxes required:

```bash
# Offline zero-cost check (verifies imports, dataset, renderer, and DPPO trace):
art-rl tinker smoke --dry-run

# Live 6-step LoRA RL closed loop (~$0.50 with hard spend cap):
export TINKER_API_KEY=...
art-rl tinker smoke --steps 6 --budget-usd 5.0
```

## Files

| file | what |
|---|---|
| `recipe.py` | CPU-only Qwen3.5-9B tmax recipe matching `rl_grpo_qwen3_5_9b_tmax` without GPU wheels |
| `train.py` | the full tmax + evolve Tinker trainer |
| `smoke_alphabet_sort.py` | standalone E2E Tinker cloud LoRA RL smoke on `alphabet_sort` (`--dry-run` supported) |
| `generate.py` | `TinkerGenerateFn` (`GenerateFn` adapter) and `SpendMeter` |
| `loss.py` | DPPO TV custom loss (`dppo_tv`) and `prompt_mean` batch conversion (`batch_to_data`) |
| `check_env.py` | pre-flight: SDK, recipe, renderer, and DPPO loss offline; `--tinker` also checks the service |
| `billing.py` | what Tinker's billing API reports since a time |
| `run_smoke.sh` | starts `train.py` as a systemd user unit from a run env file |
| `smoke.env`, `e100.env` | run env files: the evolve smoke (a fixed 32-task subset) and the evolve-only 100-step run |
| `resume_on_done.sh`, `spend_guard.sh` | resume a run up to its `--max-steps`; stop a unit at a spend ceiling |
| `export_hf.py` | a training state as a merged Hugging Face directory, for TB-2.1 evaluation |
| `eval_summary.py` | scores one TB-2.1 evaluation directory |

## Production tmax runs & evaluation

Before a full tmax run, replace every `/absolute/path/to/...` in the run env
file and in the profile it names (`tmax/runbook/profiles/example-tinker-r4.env`
or `example-tinker-e100.env`, which hold `TRL_BASE` and `TRL_TT` only;
everything else comes from the run env file). Among them are `TINKER_SITE`
(optional external Tinker SDK directory if not installed via `.[tinker]`) and
`TINKER_SECRET_FILE` (an env file with `TINKER_API_KEY`). Every Tinker call is
billed to that key.

To evaluate a saved state: `export_hf.py all` merges it into a Hugging Face
directory, `tmax/runbook/eval.sh --model <that directory>` runs TB-2.1 on it, and
`eval_summary.py <eval dir>` scores the result.
