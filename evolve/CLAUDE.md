# evolve/: Design Principles & Decision Boundaries

## Scope and decision boundaries

- **Invariant principles:** The principles below define the non-negotiable constraints of the `evolve/` rewrite loop. Changing any of them requires an explicit maintainer design decision, even if the change looks like an implementation detail.
- **Empirical tuning inside the loop:** Within those principles, contributors decide how best to meet them — prompt wording for rewriting agents, candidate settings and thresholds, acceptance checks, and mechanism details (for example, how an easier rewrite structures scaffolding or how a harder rewrite's new requirement reaches the grader).
- **Decision criterion:** Choices inside the loop are decided empirically by whether they improve rewrite quality and help the policy progressively solve harder terminal tasks. Report the measurements and decisions alongside any proposed change.

## Principles

1. **Zero extra rollouter load.**
   The rewrite loop must not increase the rollouter's load — neither the number of student rollouts nor rollout latency. A rewrite's difficulty is read exclusively from the rollouts that RL training already performs. Pre-publication calibration, policy canaries, hint probes, or send-back mechanisms that consume extra student attempts outside normal training groups are out of scope before being tested, regardless of potential score gains. Teacher-side compute is unconstrained by this rule: more teacher compute, additional rewrite rounds, or a non-student solver that does not go through the rollouter are all allowed.

2. **One rewrite per task per round.**
   The rewrite loop iteratively adapts tasks across rounds with strictly one rewrite per task per round: each round rewrites a task once, observes the policy's normal training rollouts, and appends the result to that task's history for subsequent rounds.

3. **WEAK-guard adoption criteria.**
   A candidate rewriter change is adopted either when it places more tasks in band than the mainline baseline (without regressing WEAK rate) or when it loses nothing in band (no fewer tasks in band) while clearly reducing the WEAK share (where an easier rewrite leaks or hands over a task's core step). For example, the WEAK guard tied the baseline on tasks in band over three rounds while cutting the WEAK share from 23% to 13% and was adopted on that basis.

4. **Empirically gated prompt changes.**
   Every change to what the author, verifier, or probe agents are told — including any configuration flag or setting that adds or replaces prompt text — enters a live training run only after beating the current mainline prompt in controlled evaluation. Observational checks that only record telemetry and modify no prompts are outside this gate.

5. **Prompt-first fixes, with checks as fallback.**
   When a rewriting agent exhibits unwanted behavior (for example, writing a grader's concrete input and expected output into a harder task's instruction), diagnose the root cause first — inspect the agent's notes, session trace, and the prompt wording that led there — and fix the prompt instruction. Add an acceptance check as a fallback backstop for failure modes that prompting alone cannot reliably prevent.

6. **Retain unchanged tasks in training.**
   A task whose consecutive rewrites in one direction leave it unchanged (still all-fail after several easier rewrites, or still all-pass after several harder ones) is not retired, paused, or removed from training. It continues to be sampled normally; training compute spent on zero-signal tasks is not filtered out by retiring them.
