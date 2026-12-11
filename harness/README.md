# harness: where a rollout actually runs

One container per task and the agent loop that drives it, for any trainer and any task set:

| | |
|---|---|
| `sandbox/` | the `Sandbox` contract and its factory (`base.py`), the Daytona backend (`daytona.py`), Harbor compose environments (`compose.py`), and the file-relay that lets an in-sandbox agent reach the on-box adapter (`bridge.py`) |
| `agents/` | one module per agent loop, each registering itself under a name (`spec.py`). Six are registered: `terminus`, `miniswe`, `claude_code_terminal` and `openhands` are the four a tmax rollout may run (`tmax/harnesses.py`), and `claude_code` and `host_loop` serve the `swe_r2e` example. The in-image ones register through `installed.py` |
| `adapters/` | HTTP endpoints that serve the policy being trained to an external CLI agent in its own API dialect, capturing every turn as on-policy tokens (`anthropic.py`) |
| `generation.py` | the shared generation contract (`GenerateFn`, `Completion`, `SamplingConfig`, `SamplerTopK`); imports nothing else from this repository at run time, and `harness/__init__.py` loads subpackages lazily so importing `harness.generation` pulls in no sandbox SDK or agent runtime |
| `turn_spool.py`, `controller_profile.py` | opt-in observation: per-turn files for streaming validation, and where the controller's event loop spends a turn |

Who depends on whom: `tmax` rollouts and the TorchTitan backbone import this package, through
`harness.sandbox.base`, `harness.agents.spec`, and `harness.generation` (the Tinker backbone
reaches it through `tmax`). It imports neither `tmax` nor `evolve`, and no backbone module at run
time, so a task set or a trainer can be replaced without touching it. The contracts are in
[`docs/INTERFACES.md`](../docs/INTERFACES.md).
