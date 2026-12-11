# Math on Tinker's free tier

ART-RL on math word problems, runnable for $0 with only a `TINKER_API_KEY`. The policy is
Inkling 2 Mini, trained with LoRA on Tinker's free tier
(`thinkingmachines/Inkling-2-Mini:peft:65536:free`: free training and sampling, 64K context,
subject to rate limits; a prepaid Tinker account needs a positive balance to use it). Every
script refuses a model ID that does not end in `:free`.

The example runs the same loop as the terminal-agent setup, on a task that needs no sandbox:

- **Trainer** (`train.py`): group RL. Each step it takes the next `--groups` problems from the
  live training mix, samples `--k` attempts of each, grades them, and takes one optimizer step
  with the TorchTitan recipe's DPPO loss (`backbone/tinker/loss.py`) on advantage
  `reward - group mean`. A group whose attempts all passed or all failed has zero advantage;
  the trainer writes a signal for it and trains on the other groups.
- **Task author** (`author.py`): a separate process. It turns each signal into a rewrite
  (harder after all-solved, easier after all-failed), checks the rewrite with blind solves,
  and publishes a new mix version that the trainer reads at its next step. The trainer never
  waits on it.
- **Fixed-task RL** is the same trainer with no author running, on a mix that never changes.

Both processes talk only through files under one experiment root, in the repository's own
layout ([`tmax/LAYOUT.md`](../../tmax/LAYOUT.md), through `tmax.layout`): the trainer writes
`runs/<run>/signals/` and `runs/<run>/rollouts/`, the author writes `evolution/` and publishes
with `layout.write_mix`, and the trainer re-reads `data/mix/live.jsonl` whenever its version
moves.

## Install

From the repository root (Python 3.12+):

```bash
uv venv --python 3.12 && source .venv/bin/activate
uv pip install -e ".[math]"      # the tinker extra + tml-renderers (Inkling's chat format) + math-verify
```

Run every command below from the repository root (`python -m examples.math_tinker_free.<tool>`).

## Commands

Run ART-RL in one line (auto-prepares the experiment root on first launch, runs the trainer and asynchronous task author together, and stops the author when training finishes):

```bash
export TINKER_API_KEY=...
bash examples/math_tinker_free/run.sh --smoke                  # 6-step smoke on 16 MATH level-5 problems (~25 min)
bash examples/math_tinker_free/run.sh --steps 50               # 50-step run on 128 DeepMath-103K problems (add --detach for background)
python -m examples.math_tinker_free.report exp/math-artrl      # print accuracy, group counts, and rewrite stats anytime
```

Offline checks (no key, no Tinker call):

```bash
python -m pytest examples/math_tinker_free                       # grader, signal -> rewrite -> verify -> publish, mix re-read
bash examples/math_tinker_free/run.sh --dry-run                  # prepare root if missing, then dry-run trainer and author
```

To reproduce the side-by-side ART-RL vs. Fixed-task RL comparison from `pool.json`, `run_comparison.sh` starts both trainers and the author loop on the ART-RL root, restarts any process that crashes (the trainers with `--resume`), and stops the author once ART-RL's training is done:

```bash
python -m examples.math_tinker_free.prepare roots exp/math-artrl exp/math-fixed
bash examples/math_tinker_free/run_comparison.sh --detach --steps 50 --seed 0
python -m examples.math_tinker_free.report exp/math-fixed exp/math-artrl      # any time, side by side
```

Logs go to `logs/math_tinker_free/compare/`. The trainer's defaults are 50 steps of 16
problems x 8 attempts, LoRA rank 32, learning rate 4e-5, a 32768-token completion limit, and
a held-out evaluation (4 samples per problem) every 10 steps; `run_comparison.sh` adds the
reference set (AIME 2024 + 2025), scored before the first step and after the last.

**Resuming.** After every step the trainer saves the Tinker training state (weights and Adam
moments) and `trainer/state.json` (the step, the state's path, the serving order of the mix).
`train.py --resume` continues the root's unfinished run from there in a new run directory with
`resumed_from` in its `launch.json`, so a crash loses at most the step in flight; `report.py`
reads a run and the runs it resumed as one. A training state of this model is about 4.4 GB of
Tinker checkpoint storage, so a run keeps only its two newest states (older ones are deleted,
and each carries a TTL); on the free storage plan an organization may hold up to 100 GB or 100
checkpoints.

To use another task author, point the author loop at any OpenAI-compatible endpoint; the
blind solves stay on the free-tier base model:

```bash
python -m examples.math_tinker_free.author --base exp/math-artrl --author openai \
    --openai-base-url https://api.example.com/v1 --openai-model <model> --openai-key-env <ENV_VAR>
```

## What each step records

`report.py` prints, per training step, the three group counts: **mixed** (some attempts passed;
these carry the gradient), **all solved** and **all failed** (zero advantage); the attempts'
finish reasons (**stop**: the model ended its answer, **length**: cut off at the token limit);
and how many trained rows were rewrites (`rev` > 0). Then the accuracy (avg@4), pass@4 and
finish reasons of each evaluation.
The sources are `runs/<run>/trainer/steps.jsonl` and `trainer/evals.jsonl`; the trainer also
logs every mix reload to `trainer/mix_versions.jsonl`.

The author loop records every rewrite at
`evolution/tasks/<task>/rewrites/<stamp>--<harder|easier>/rewrite.json`: the signal, the input
problem and answer, every try (the new problem, the author's answer and one-line change, the
blind solvers' answers, how many agreed, the verdict), the result revision and the mix version
it entered. The author's and the solvers' prompts and outputs sit beside it under `sessions/`.
`evolution/tasks/<task>/lineage.jsonl` holds the `rewrite` and `fold` events (which revision
came from which, and in which mix version), `evolution/ledger.jsonl` one line per signal, and
`evolution/status.json` the running counts.

## Tasks, grading and rewrites

A task is one problem with a reference final answer. The prompt asks for the answer in
`\boxed{}`; the reward is 1 when the last `\boxed{...}` of the attempt's visible answer (not its
thinking) matches the reference after normalization, or when
[math-verify](https://github.com/huggingface/Math-Verify) finds the two equivalent (`1/2`,
`\frac12` and `0.5` match). An attempt with no boxed answer, including one cut off at the
token limit, scores 0.

The default author is the frozen base model, sampled through the same free-tier ID, so the
example needs one key. After an all-solved group it is asked for a problem that needs every
step of the original plus at least one genuinely different step (not bigger numbers), and is
shown one passing solution; after an all-failed group, for the same problem with a hint or
split into its first part, leaving the core skill to the solver, and is shown the failing
final answers. Either way it states the new reference answer.

**Verification.** Eight blind solves (`--verify-n 8`) sample the frozen base model on the new
problem alone: they never see the author's answer or the original. The rewrite is accepted
when at least three agree with the author (`--verify-m 3`); a harder rewrite also needs at
least one solve to miss, since all eight agreeing means the problem is still too easy to give
the policy a gradient. A rejected rewrite is retried once with the reason stated.

Why 3 of 8: a wrong stated answer would need three independent solves to land on the same
wrong value, which is rare for numeric answers, while a correct problem the base model solves
a third of the time still passes with probability 0.53 (at a half, 0.86). A higher bar would
throw away exactly the harder problems ART-RL needs. The solvers share the author's weights,
so an error both make systematically can pass; an independent author (`--author openai`)
removes that.

## Measured on the free tier

**Throughput** (`throughput.py`, 8 completions of a MATH level-5 problem per request, 8192
max tokens; no request failed at any level, and since the SDK retries a throttled request, a limit shows up as tokens/s that stop growing):

| requests in flight | completion tokens/s | completions/min | median latency (s) |
| ---: | ---: | ---: | ---: |
| 1 | 529 | 5.3 | 91 |
| 8 | 1,714 | 31 | 84 |
| 32 | 3,509 | 83 | 38 |
| 64 | 4,179 | 114 | 23 |

Throughput grows little past 32 requests, so the trainer defaults to 16 in flight and the author
loop to 8, which leaves room for both runs of a comparison on one key.

**Base rates** (`base_rate.py`, k = 8 samples per problem, 8192 max tokens): the share of
problems that would be all-failed, mixed and all-solved groups.

| set | problems | all failed | mixed | all solved | mean accuracy | truncated |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| MATH level 5 | 64 | 6% | 17% | 77% | 88% | 10% |
| OlympiadBench (text-only, English, competition) | 64 | 19% | 19% | 62% | 74% | 24% |
| AIME 1983-2023 | 64 | 12% | 38% | 50% | 74% | 24% |
| DeepMath-103K, difficulty 6.5-7.5 | 64 | 22% | 31% | 47% | 64% | 14% |
| DeepMath-103K, difficulty 8-10 | 64 | 30% | 45% | 25% | 52% | 27% |
| AIME 2024 | 30 | 20% | 43% | 37% | 62% | 38% |
| AIME 2025 | 30 | 33% | 30% | 37% | 53% | 46% |

"Truncated" is the share of completions that hit the token limit, and a truncated completion
scores 0: at 8192 tokens nearly every AIME failure is one. The same problems at a 32768-token
limit (`--max-tokens 32768`):

| set | problems | all failed | mixed | all solved | mean accuracy | truncated | mean tokens |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| DeepMath-103K, difficulty 8-10 | 64 | 23% | 44% | 33% | 60% | 9% | 7,812 |
| AIME 2024 | 30 | 3% | 10% | 87% | 92% | 6% | 8,637 |
| AIME 2025 | 30 | 3% | 27% | 70% | 87% | 12% | 10,977 |

MATH level 5 is too easy for this model to leave room above it, and at the 32768-token limit so
are AIME 2024 and 2025; at 8192 tokens AIME mostly measures finishing within the limit.
DeepMath difficulty 8-10 keeps large shares at both ends at either limit.

**The pool** (`pool.json`, written by `prepare.py pool`): one shuffle of DeepMath-103K
difficulty 8-10, the first 128 problems for training and the next 64 held out, so the two are
disjoint; AIME 2024 + 2025 (60 problems) is a reference set. The training pool measured at
the run's limit (`base_rate.py --pool examples/math_tinker_free/pool.json --max-tokens 32768`,
k = 8):

| pool | problems | all failed | mixed | all solved | mean accuracy | truncated | mean tokens |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| training, 32768 tokens | 128 | 29% (37) | 36% (46) | 35% (45) | 57% | 10% | 8,673 |

At this limit the free tier served the 1,024 completions of that measurement (8.9M completion
tokens) in 18 minutes, about 8,100 tokens/s with 32 requests in flight: long completions keep
more sequences decoding at once than the 8192-token throughput test above.

## Fixed-task RL vs ART-RL

Both arms ran from the same pool, seed 0 and settings: 50 steps of 16 problems x 8 attempts,
a 32768-token limit, LoRA rank 32, learning rate 4e-5; held-out evaluation (64 problems x 4
samples) every 10 steps, the AIME reference set (60 x 4) before the first and after the last
step. The only difference is the author loop on the ART-RL root. Both ran at once on one key
through `run_comparison.sh`: 10.0 hours wall clock, a mean of 9.5 minutes per training step in
each arm, no process restarted, $0 spent.

**Held-out accuracy** (avg@4 over 64 DeepMath difficulty 8-10 problems disjoint from the pool;
the difference is paired by problem, with a 95% bootstrap interval over problems):

| step | Fixed-task RL | ART-RL | ART-RL minus Fixed |
| ---: | ---: | ---: | ---: |
| 0 | 0.484 | 0.531 | +0.047 [-0.004, +0.098] |
| 10 | 0.559 | 0.539 | -0.020 [-0.062, +0.023] |
| 20 | 0.578 | 0.586 | +0.008 [-0.027, +0.043] |
| 30 | 0.594 | 0.621 | +0.027 [-0.020, +0.074] |
| 40 | 0.606 | 0.660 | +0.055 [+0.004, +0.113] |
| 50 | 0.641 | 0.644 | +0.004 [-0.047, +0.059] |

At step 0 the two arms have the same weights, so their +0.047 apart is the noise of one
evaluation. The reference set is saturated for both: AIME 2024 + 2025 went from 0.883 to 0.883
(Fixed) and from 0.879 to 0.900 (ART-RL).

**Training groups per step** (mean of 16 groups, by 10-step window; "length" is the mean number
of the 128 attempts per step cut off at the limit):

| steps | Fixed mixed / all solved / all failed | ART-RL mixed / all solved / all failed | ART-RL rewritten rows trained | length, Fixed / ART-RL |
| --- | --- | --- | ---: | --- |
| 0-9 | 6.4 / 5.8 / 3.8 | 6.9 / 6.2 / 2.9 | 1.1 | 10.5 / 10.4 |
| 10-19 | 6.7 / 6.8 / 2.5 | 7.5 / 8.0 / 0.5 | 5.7 | 9.8 / 6.9 |
| 20-29 | 4.9 / 8.4 / 2.7 | 8.0 / 7.8 / 0.2 | 7.9 | 10.2 / 6.1 |
| 30-39 | 4.4 / 8.5 / 3.1 | 6.7 / 9.2 / 0.1 | 9.4 | 12.2 / 5.7 |
| 40-49 | 4.3 / 9.2 / 2.5 | 7.2 / 8.7 / 0.1 | 10.3 | 10.7 / 5.9 |

Over the 800 groups of each run: Fixed 267 mixed, 387 all solved, 146 all failed; ART-RL 363
mixed, 399 all solved, 38 all failed. `report.py exp/math-fixed exp/math-artrl` prints every
step of both runs side by side.

**Rewrites.** The author loop accepted 149 rewrites (116 harder, 33 easier) and rejected 153:
115 harder rewrites that all eight blind solves got right, 32 whose answer too few solves
reached, 6 that broke the reply format. The trainer trained 344 groups on rewritten rows; 176 of
them came out all solved: the "not harder" check runs on the base model, and the policy had
improved past it.

**Reading.** Both arms improved on the held-out set: Fixed by +0.156 [+0.078, +0.238] from step 0
to step 50 and ART-RL by +0.113 [+0.023, +0.203]. The difference between the arms is within
noise. Five of the six paired differences have intervals that include zero, and the difference
between two evaluations of identical weights at step 0 (+0.047) is nearly as large as the
largest later one (+0.055 at step 40). Pooling steps 30-50 gives ART-RL +0.029 [-0.004,
+0.066]: a lean, not an established gain. What did change clearly is the training signal.
ART-RL kept about 7 of 16 groups mixed (with a gradient) through the run, while Fixed fell to
4.3-4.9 after step 20, and ART-RL all but removed all-failed groups: 36% more gradient-carrying
groups in all. Those counts are over different problems, since ART-RL's mix changes (its easier
rewrites are what removed the all-failed groups), and its attempts were cut off at the limit
about 40% less often after step 10 (6.2 against 10.7 of 128 attempts per step), which suggests the rewritten rows take less reasoning to
answer. Telling the arms apart on held-out accuracy would take a larger held-out set or more
samples per problem, more steps, or several seeds per arm.
