# Contributing to ART-RL

Thanks for your interest in contributing to **ART-RL**. This guide covers local
setup, testing, linting, architectural invariants, and pull request conventions.

## Development Setup

Install the repository in editable mode (Python 3.12+ recommended; `torchtitan`
is wired automatically, so no manual `PYTHONPATH` is needed):

```bash
uv pip install -e ".[dev]"
```

Optional extras for specific workflows:

- Tinker cloud RL (CPU / macOS compatible): `uv pip install -e ".[tinker]"`
- Standalone evolve loop: `uv pip install -e ".[evolve]"`
- Full Linux / CUDA GPU cluster environment: isolated in `tmax/runbook/pyproject.toml` and `tmax/runbook/uv.lock`

Verify your environment with:

```bash
art-rl info
```

## Running Tests

A fast zero-`torch` sanity check runs directly under `uv pip install -e ".[dev]"`:

```bash
art-rl test smoke
```

Full CPU unit test suites require no GPUs and no external API keys, and match
[`.github/workflows/unit_test_cpu.yaml`](.github/workflows/unit_test_cpu.yaml):

```bash
# Run all full CPU test suites
art-rl test all

# Or run a specific suite (default when omitted: rl)
art-rl test rl
art-rl test evolve
art-rl test tmax
art-rl test core
```

## Linting & Formatting

Pull requests run [`.github/workflows/lint.yaml`](.github/workflows/lint.yaml)
via `pre-commit` over modified files. Before pushing, run:

```bash
flake8 <changed-py-files>
pre-commit run --files <changed-files>
```

Key checks configured in [`.pre-commit-config.yaml`](.pre-commit-config.yaml) and
[`pyproject.toml`](pyproject.toml):

- `flake8` (with `flake8-bugbear`, `pep8-naming`, `torchfix`), `ufmt` (`black` + `usort`), and `pydoclint`
- `trailing-whitespace`, `end-of-file-fixer`, `codespell`, and license header insertion on new `.py` files
- `no-commit-to-branch` (always work on a feature branch rather than committing directly to `main`)

## Repository Invariants

Please keep these constraints in mind when modifying code:

1. **One-way package layering:** Dependencies flow `evolve` -> `tmax` -> `harness`.
   None of these three packages may import a backbone at runtime (enforced by
   [`tests/rl/test_layering.py`](tests/rl/test_layering.py)). Import across
   boundaries using the documented contracts in
   [`docs/INTERFACES.md`](docs/INTERFACES.md).
2. **Keep `_HARNESS_FILES` digest-stable:** The nine files listed in
   `_HARNESS_FILES` in [`evolve/agent_sandbox.py`](evolve/agent_sandbox.py)
   (`agent_sandbox.py`, `daytona_revalidate.py`, `terminus_validation.py`,
   `pack_to_dataset.py`, `recorded_solution.py`, `tmax/grading.py`,
   `tmax/integrity_baseline.py`, `tmax/prepare_rts_data.py`, and
   `tmax/prepare_tmax_data.py`) are hashed into the sandbox reuse digest. Do not
   edit them for purely cosmetic refactors — any change invalidates cached
   sandbox validation results. Only modify them when intentionally changing
   harness semantics, and note the change in your PR description.
3. **Empirically gated rewriter prompt changes:** Changes to prompts under
   `evolve/agents/` (or settings that alter them) should only be adopted after
   controlled empirical evaluation against the mainline prompt. See
   [`evolve/CLAUDE.md`](evolve/CLAUDE.md) for the full design principles.
4. **Vendored TorchTitan core:** Keep edits under `backbone/torchtitan/core/`
   intentional and run its unit suite (`art-rl test core`) whenever touching it.
5. **Backward-compatible refactors:** Preserve existing import paths (via
   re-exports) when refactoring, since resume journals and reuse caches may
   reference recorded paths.

## Pull Request Conventions

- Branch off `main` and keep each PR focused on a single concern.
- Add or update tests alongside the code you change.
- Keep documentation (`README.md`, `docs/`, runbooks) in sync when CLI commands,
  flags, or interfaces change.
- Report the exact verification commands you ran in the PR description.
- Never include API keys, tokens, or internal host paths in commits or PR logs.

## Issues & Security

- Use the [Bug Report](.github/ISSUE_TEMPLATE/bug.yml) or
  [Feature Request](.github/ISSUE_TEMPLATE/feature_request.yml) issue templates
  for public issues.
- For security vulnerabilities, follow [`SECURITY.md`](SECURITY.md) instead of
  opening a public issue.
- By contributing, you agree that your contributions will be licensed under the
  BSD 3-Clause License in [`LICENSE`](LICENSE).
