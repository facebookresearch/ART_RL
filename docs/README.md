# ART-RL Documentation Hub

Central index of guides, contracts, dataset pipelines, and runbooks across the `art-rl` repository.

> **New here?** Start with the [Quick start](../README.md#quick-start) (`uv pip install -e ".[dev]"`, `art-rl info`, `art-rl test smoke`, and the ~3-minute Tinker cloud RL smoke test).

---

## Getting Started

| Document | What it covers |
| --- | --- |
| [`README.md`](../README.md) | Overview, Terminal-Bench 2.1 results, architecture figure, 60-second install, `art-rl` CLI, and Tinker/evolve quickstarts |
| [`tmax/EVOLVE_QUICKSTART.md`](../tmax/EVOLVE_QUICKSTART.md) | End-to-end walkthrough of training alongside the asynchronous evolve loop over one `$TRL_BASE` root |
| [`tmax/runbook/REPRO_9B.md`](../tmax/runbook/REPRO_9B.md) | Reproducing the 9B ART-RL paper run (`repro_9b.sh`) and multi-node Slurm/Monarch TCP launch (`launch_slurm.sh`) |
| [`tmax/runbook/REPRO_MOE.md`](../tmax/runbook/REPRO_MOE.md) | Paper recipes and reference TB-2.1 curves for Qwen3.5-35B-A3B and Qwen3.5-122B-A10B ART-RL runs |
| [`tmax/README_TERMINALWORLD.md`](../tmax/README_TERMINALWORLD.md) | Standalone open-source entry point (`art-rl train` / `backbone.torchtitan.rl.train`) with nothing pre-provisioned |
| [`tmax/GOAL.md`](../tmax/GOAL.md) | Experimental-integrity rules and evaluation standard behind the ART-RL results |

---

## Architecture & Contracts

| Document | What it covers |
| --- | --- |
| [`docs/INTERFACES.md`](INTERFACES.md) | Public cross-package contracts (`__all__`), one-way import layering (`evolve` &rarr; `tmax` &rarr; `harness`), and seam contract tests |
| [`tmax/LAYOUT.md`](../tmax/LAYOUT.md) | On-disk `$TRL_BASE` contract between trainer and evolve loop: mix versions, zero-variance signals, rewrites, and rollout records |
| [`harness/README.md`](../harness/README.md) | Per-task sandboxes (Daytona, Harbor compose), registered agent loops (Terminus-2, mini-SWE-agent, OpenHands, Claude Code), and `harness.generation` |
| [`backbone/README.md`](../backbone/README.md) | Overview of the two trainer backbones (`backbone/torchtitan/` with vendored `core/`, and `backbone/tinker/`) |
| [`tmax/README.md`](../tmax/README.md) | Main reference for tmax recipes, environment knobs, grading semantics, and logged metrics |

---

## Task Evolution & Datasets

| Document | What it covers |
| --- | --- |
| [`evolve/README.md`](../evolve/README.md) | Online task-rewriting loop (`evolve/run_loop.py`), verification/audit checks, and task-package utilities |
| [`tmax/TASK_EVOLUTION.md`](../tmax/TASK_EVOLUTION.md) | Trainer-side zero-variance signal emission (`0/k` and `k/k`) and how it integrates with rollout batches |
| [`tmax/EVOLVE_LOOP.md`](../tmax/EVOLVE_LOOP.md) | Full lifecycle of one task through rewriting, decoupled verification, probing, simplification, and mix publication |
| [`tmax/README_SEED_DATA.md`](../tmax/README_SEED_DATA.md) | Harbor seed task-tree layout, quality filters, and `prepare_rts_data.py` |
| [`evolve/DATA_RELEASES.md`](../evolve/DATA_RELEASES.md) | Building, verifying, and fetching hash-pinned data releases (`evolve/data_release.py`) |
| [`tmax/SANDBOX_SIZING.md`](../tmax/SANDBOX_SIZING.md) | Deriving per-task Daytona CPU, memory, and disk allocations from measured resource peaks |
| [`evolve/RUNBOOK.md`](../evolve/RUNBOOK.md) | Operating the continuous online evolution systemd service and monitoring its outputs |
| [`evolve/CLAUDE.md`](../evolve/CLAUDE.md) | Engineering design principles and decision boundaries for `evolve/` |

---

## Training Backbones & Examples

| Document | What it covers |
| --- | --- |
| [`backbone/tinker/README.md`](../backbone/tinker/README.md) | CPU/macOS-compatible Tinker cloud LoRA RL backbone: `art-rl tinker check`, `art-rl tinker smoke` (`alphabet_sort`), full training, billing, and HF export |
| [`examples/math_tinker_free/README.md`](../examples/math_tinker_free/README.md) | ART-RL on math for $0 on Tinker's free tier (Inkling 2 Mini LoRA): trainer, task-author loop with blind-solve verification, measured throughput and base rates, Fixed-task RL comparison |
| [`backbone/torchtitan/rl/README.md`](../backbone/torchtitan/rl/README.md) | TorchTitan + vLLM + Monarch RL engine overview and component architecture |
| [`tmax/runbook/README.md`](../tmax/runbook/README.md) | Provisioned-host entry point (`start.sh`, `launch_9b.sh`, `eval.sh`), host profiles, and W&amp;B accuracy observer |
| [`tmax/runbook/RUNBOOK.md`](../tmax/runbook/RUNBOOK.md) | Bringing up the full Linux/CUDA 13.0 GPU stack from scratch, complete env-var reference, and debugging guide |
| [`backbone/torchtitan/rl/examples/swe_r2e/README.md`](../backbone/torchtitan/rl/examples/swe_r2e/README.md) | SWE R2E coding-agent RL example with pluggable CLI harnesses (Claude Code) and Daytona sandboxes ([`RECIPE.md`](../backbone/torchtitan/rl/examples/swe_r2e/RECIPE.md)) |
| [`backbone/torchtitan/rl/examples/search_r1/README.md`](../backbone/torchtitan/rl/examples/search_r1/README.md) | Search-R1 multi-turn retrieval-augmented GRPO example |
| [`backbone/torchtitan/rl/observability/metrics/README.md`](../backbone/torchtitan/rl/observability/metrics/README.md) | RL trainer observability metrics reference |

---

## Contributing, Security & Agent Maps

| Document | What it covers |
| --- | --- |
| [`CONTRIBUTING.md`](../CONTRIBUTING.md) | Local dev setup (`uv pip install -e ".[dev]"`), `art-rl test`, lint/pre-commit rules, PR checklist, and `_HARNESS_FILES` stability |
| [`SECURITY.md`](../SECURITY.md) | Private vulnerability reporting, untrusted-agent sandbox boundaries, API key handling, and rewriter/verifier prompt-injection boundaries |
| [`CLAUDE.md`](../CLAUDE.md) | Concise repository map, import layering rule, CLI commands, and do-not-touch guardrails for coding agents |
| [`llms.txt`](../llms.txt) | Compact LLM-readable index of packages, entry points, and documentation paths |
