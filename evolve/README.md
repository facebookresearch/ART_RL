# evolution: the online task-rewriting loop

The tooling that rewrites training tasks while a run trains, and the tools that
measure and package what it produces:

| | |
|---|---|
| `run_loop.py`, `restart_evolve.sh` | the online evolution loop: reads the zero-variance signals a run writes, rewrites those tasks harder or easier, publishes a new version of the mix. Operating it: [`RUNBOOK.md`](RUNBOOK.md) |
| `preprocessing.py`, `seeds.json` | task preprocessing pipeline: [`PREPROCESSING.md`](PREPROCESSING.md) |
| `derive_sizing.py` | per-task sandbox sizing from measured peaks |
| `agents/` | the prompts the rewriting agents run under |
| `tests/` | CPU tests for all of the above |

Who decides what inside the loop is in [`CLAUDE.md`](CLAUDE.md).
