# Interfaces

The contracts between the packages of this repository. Each row's module declares its public
surface in `__all__`, which [`tests/rl/test_public_interfaces.py`](../tests/rl/test_public_interfaces.py)
checks; other modules are implementation, even where another package imports them today. Where a contract has several implementations (sandboxes, generate functions, agent
harnesses, rollouters), [`tests/rl/test_seam_contracts.py`](../tests/rl/test_seam_contracts.py)
and [`test_rollout_source.py`](../tests/rl/test_rollout_source.py) hold them to the same
assertions: the sandbox backends and the four views of one, the four generate functions, every
agent harness, and every rollouter.

| contract | import from | names |
|---|---|---|
| generation: a rollout asks a model for one completion | `harness.generation` (re-exported by the backbone modules that defined it before; `harness/__init__.py` is lazy so importing it loads no sandbox/agent runtime) | `GenerateFn`, `Completion`, `SamplingConfig`, `SamplerTopK` |
| trainer and rollouter: what a trainer drives | `backbone.torchtitan.rl.rollout.rollouter` | `RolloutSource` (satisfied by `Rollouter` and its subclasses, such as `TMaxRollouter`; the tmax student-try controller and the Tinker trainer also use `TMaxRollouter`-only members) |
| sandbox: where commands run | `harness.sandbox.base` | `Sandbox`, `ExecResult`, `make_sandbox` |
| agent harnesses: registry | `harness.agents.spec` | `AgentTask`, `AgentRun`, `AgentFn`, `register_agent`, `get_agent` |
| harnesses a tmax rollout may use | `tmax.harnesses` | `HarnessSpec`, `HARNESSES`, `resolve_harness` |
| on-disk contract between trainer and loop | `tmax.layout` ([`tmax/LAYOUT.md`](../tmax/LAYOUT.md)) | `Root`, `Run`, `Evolution`, `MixDir`, `RewriteDir` |
| evolution flow a trainer reads each step | `tmax.evolution_metrics` | `StepObserver`, `EvolutionMetrics`, `step_metrics` |
| the CLI agent that runs a rewrite session (`EVOLVE_AGENT`) | `evolve/rewriter_agent.py`; the registry is `evolve_codex.REWRITER_AGENTS` | `RewriterAgent` (satisfied by `evolve_codex.CodexAgent` and `ClaudeCodeAgent`; add one with `evolve_codex.register_rewriter_agent`) |

## Which way imports run

`evolve` → `tmax` → `harness`, and none of those three imports a backbone module at run time;
`harness.generation` imports nothing else from this repository at run time. A backbone may
import all three: the TorchTitan backbone does, and the Tinker backbone imports `tmax` and
reaches the harness through it.

[`tests/rl/test_layering.py`](../tests/rl/test_layering.py) reads flat imports (`import
pack_to_dataset`, the way the evolve scripts reach their siblings) as well as dotted ones, and
enforces that layering: no `tmax` → `evolve` import outside the three it pins, no `harness` →
`tmax`/`evolve` import, no internal run-time import from `harness.generation`, and no run-time
import of a backbone from `harness`, `tmax` or `evolve`. Of the three pinned `tmax` → `evolve`
imports, two sit in files hashed into the sandbox reuse digest; the third is a release tool
(`tmax/new_root.py`) driving evolve's packaging. Two offline runbook tools also call core
TorchTitan's checkpoint-conversion script
(`backbone/torchtitan/core/scripts/checkpoint_conversion/convert_to_hf.py`), and are pinned the
same way.

The repository's own layout table is in the [README](../README.md#layout).
