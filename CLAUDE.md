# art-rl, for an agent arriving cold

RL for terminal agents, with a task set that a second process rewrites while the run trains. The
[README](README.md) has the figures and quickstart, and [`docs/README.md`](docs/README.md) indexes
every doc; this file is the map and the rules.

## Where the code is

| | |
|---|---|
| `art_rl/` | the torch-free Python SDK (`from art_rl import ArtRL` in `sdk.py`) and unified CLI (`cli.py` -> `art-rl info`, `test`, `tinker`, `evolve`, `eval`, `train`, `prepare-tb2`) |
| `evolve/` | the rewrite loop: `run_loop.py` (public CLI entry point, delegating to `evolve_ondella.py`, which remains intact as a backward-compatible alias), `evolve_codex.py` (one rewrite session), `agents/` (the rewriting agents' prompts) |
| `tmax/` | the task: `grading.py`, `layout.py` (+ [`LAYOUT.md`](tmax/LAYOUT.md), the on-disk contract), the `prepare_*_data.py` builders, and the launchers in `tmax/runbook/` |
| `harness/` | `sandbox/` (one container per task), `agents/` (the agent loops), `adapters/` (model wire proxies), and `generation.py` (the shared generation contract; imports nothing else here at run time, with lazy `harness/__init__.py`) |
| `backbone/torchtitan/` | the RL engine (`rl/`), the trainer-side tmax glue (`tmax/`: `config_registry.py` with the recipes, `rollouter.py`, `data.py`, `env.py`, `rubric.py`), and the self-contained vendored TorchTitan core (`core/`). Not to be confused with the top-level `tmax/` |
| `backbone/tinker/` | CPU/macOS-compatible Tinker cloud LoRA trainer (`recipe.py`, `train.py`, `smoke_alphabet_sort.py`, `check_env.py`, `billing.py`, `export_hf.py`; no `vllm`/`monarch`/`torchstore` needed) |
| `examples/math_tinker_free/` | ART-RL on math on Tinker's free tier: its own trainer and task-author loop over `tmax.layout`, reusing `backbone/tinker`'s loss and spend meter; run as `python -m examples.math_tinker_free.<tool>` from the root (`.[math]` extra); tests beside it |
| `tests/rl/` | the engine, CLI/packaging, Tinker CPU-import, and harness tests; `evolve/tests/`, `tmax/test_*.py` are beside their code |

## The one rule about imports

`evolve` → `tmax` → `harness`, one way, and none of those three imports a backbone at run time
(`harness.generation` imports nothing else from this repository at run time, and
`harness/__init__.py` loads subpackages lazily). A backbone may import all three (the TorchTitan
one does; the Tinker one imports `tmax` and reaches `harness` through it).
[`tests/rl/test_layering.py`](tests/rl/test_layering.py) forbids any new `tmax` → `evolve`
import, any `harness` → `tmax`/`evolve` import, any internal run-time import in
`harness.generation`, and any new run-time import of a backbone from `harness`, `tmax` or
`evolve`. Imports down the chain, and type-only imports under `TYPE_CHECKING`, are fine. The
contracts to import across a boundary are in [`docs/INTERFACES.md`](docs/INTERFACES.md) — import
those, not whatever module happens to hold the function today.

## Install & commands that actually run something

Install editable on Python 3.12+ (macOS or Linux CPU). This wires `art_rl`, `backbone`,
`harness`, `tmax`, **and** vendored `torchtitan` (`backbone/torchtitan/core/torchtitan`)
automatically — **zero manual `PYTHONPATH` needed**:

```bash
uv pip install -e ".[dev]"                                # core + CPU tests + `art-rl` CLI
uv pip install -e ".[tinker]"                             # optional: CPU/macOS Tinker cloud LoRA RL
uv pip install -e ".[evolve]"                             # optional: standalone evolve loop deps
uv pip install -e ".[math]"                               # optional: examples/math_tinker_free (Tinker free tier)
```

The full Linux `x86_64` / CUDA 13.0 GPU TorchTitan environment (`vllm`, `monarch`, `torchstore`)
remains isolated in `tmax/runbook/pyproject.toml` + `tmax/runbook/uv.lock` (`uv sync --project tmax/runbook`).

```bash
art-rl info                                               # checkout, vendored torchtitan, extras, key status
art-rl test [smoke|rl|evolve|tmax|examples|core|all]      # CPU pytest suites (default: rl; no GPU/keys)
art-rl tinker check --tinker                              # pre-flight Tinker SDK, DPPO loss, and service
art-rl tinker smoke --steps 6 --budget-usd 5              # ~6-step Qwen3.5-9B LoRA RL on alphabet_sort (--dry-run offline)
art-rl evolve --once --dry --limit 1                      # dry-run one round via evolve/run_loop.py against $TRL_BASE
art-rl prepare-tb2 --out JSONL                            # build the 89-task TB2.1 eval set
art-rl eval --out DIR --data JSONL --model DIR            # TB2.1 eval via tmax/runbook/eval.sh (try --dry-run)
art-rl train ...                                          # TorchTitan RL trainer (needs tmax/runbook GPU env)
```

Provisioned-host shell launchers (read profiles under `tmax/runbook/profiles/`):

```bash
TRL_PROFILE=<name> tmax/runbook/launch_9b.sh              # TorchTitan 9B trainer (--dry-run lays a run out)
TRL_PROFILE=<name> TRL_BASE=<root> SYNTH_ENV_FILE=<env> TT_DAYTONA_CPU=1 TT_DAYTONA_MEM_GB=2 \
    TT_DAYTONA_DISK_GB=2 evolve/restart_evolve.sh         # evolve loop as a systemd user unit
TINKER_ENV_FILE=<run env> backbone/tinker/run_smoke.sh <rank> <lr> <budget-usd>   # Tinker terminal-agent unit
```

Each entry point refuses to start with a message naming what is missing, so run one and read it.
`backbone/tinker/` runs CPU-only / on macOS (cloud LoRA RL; `art-rl tinker smoke` needs only
`TINKER_API_KEY`, and `--dry-run` works offline). TorchTitan training and TB2.1 eval need GPUs
(`tmax/runbook/` env) and `DAYTONA_API_KEY`; live rewriting in `evolve/` needs `DAYTONA_API_KEY`
and a rewriter model (`SYNTH_ENV_FILE`). CPU tests (`art-rl test`) need none of these and match
[`.github/workflows/unit_test_cpu.yaml`](.github/workflows/unit_test_cpu.yaml).

## Do not touch

- **`backbone/torchtitan/core/`** is the vendored TorchTitan core (customized for Qwen3.5 GDN,
  FSDP/weight broadcast, and checkpoint conversion, and excluded from root lint hooks). Keep
  core model/distributed edits intentional and run `art-rl test core` when touching it.
- **The nine files hashed into the sandbox reuse digest** (`_HARNESS_FILES` in
  `evolve/agent_sandbox.py`): `agent_sandbox.py`, `daytona_revalidate.py`,
  `terminus_validation.py`, `pack_to_dataset.py`, `recorded_solution.py`, and tmax's
  `grading.py`, `integrity_baseline.py`, `prepare_rts_data.py`, `prepare_tmax_data.py`. Editing
  any of them changes the digest and invalidates every cached sandbox result, so a rewrite that
  only moves code there costs real compute. This is why a few imports point the "wrong" way.
- **The rewriting agents' prompts** (`evolve/agents/`, and any setting that changes them) should
  only be changed after empirical evaluation against the current prompt: see
  [`evolve/CLAUDE.md`](evolve/CLAUDE.md), which states the design principles and decision boundaries.
- **Recipes and defaults** in `backbone/torchtitan/tmax/config_registry.py` decide what a run
  does; changing a value there changes every run's behaviour, not just yours.

## Conventions

- Keep a change's blast radius visible: one concern per commit, and say in the message what you
  verified rather than what you intended.
- Behaviour-preserving refactors keep old import paths working (re-export), including pickled
  class paths: resume journals and reuse caches read class names off disk.
- Prefer adding a test beside the code it covers over adding a new top-level directory.
- `pre-commit` runs on every pull request over the changed files (`.github/workflows/lint.yaml`),
  and its hooks rewrite files (trailing whitespace, end-of-file, the license header on new `.py`
  files) and refuse a commit straight onto `main`. Run `pre-commit run --files <changed>` before
  pushing. See [`CONTRIBUTING.md`](CONTRIBUTING.md) and [`SECURITY.md`](SECURITY.md).
