# backbone: the trainers

Two trainers run the same tasks, agent, sandboxes, grading and evolve loop:

| | |
|---|---|
| `torchtitan/` | the reference backbone: the RL engine (`rl/`), the trainer glue and recipes for these tasks (`tmax/`, including `config_registry.py`), and the self-contained vendored TorchTitan core (`core/`) |
| `tinker/` | the same recipe with Tinker as generator and LoRA trainer: [`tinker/README.md`](tinker/README.md) |

Who depends on whom: a backbone may import `evolve`, `tmax` and `harness`, and none of those
imports a backbone at run time. The TorchTitan backbone imports all three; the Tinker backbone
imports `tmax` and reaches `harness` and its generation contract (`harness.generation`) through
it. A trainer drives a rollouter through `RolloutSource` and hands it a `GenerateFn`, so a
different trainer needs no change in the task set or the harness; the contracts are in
[`docs/INTERFACES.md`](../docs/INTERFACES.md).

[`torchtitan/rl/README.md`](torchtitan/rl/README.md) describes TorchTitan RL's own development
environment; this repository installs the locked one instead, as the
[root README](../README.md#install) says.

`torchtitan/core/` is directly vendored in this repository (no git submodules or patch scripts):
put `$PWD:$PWD/backbone/torchtitan/core` on `PYTHONPATH` to import both this repository's
packages and core `torchtitan`.
