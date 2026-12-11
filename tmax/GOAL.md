# Experimental Integrity Specification

Demonstrate that online task evolution (the rewrite pipeline) enables a policy to
reach a new state of the art on Terminal-Bench 2 from a fixed seed dataset.

## Core Claim & Evaluation Criteria

On the exact same seed dataset and training recipe, enabling the rewrite loop
must produce clearly stronger Terminal-Bench 2 results than leaving it off, and
the best evolved run must beat the strongest published result for a model of the
same size. Evaluate every run, ablation, and data change by whether it adds
clean evidence for this claim or confounds the comparison.

## Rules Protecting the Comparison

- **Immutable seed data:** Evolve outputs never modify the seed dataset.
- **Controlled static-vs-evolve pairs:** A static-vs-evolve pair differs only in
  whether the rewrite loop is enabled. Container image, training recipe, data
  release, and evaluation set (TB2.1, 89 tasks x k=5) are identical.
- **Empirically gated prompts:** A rewriter prompt change enters training only
  after beating the mainline prompt in controlled evaluation.
