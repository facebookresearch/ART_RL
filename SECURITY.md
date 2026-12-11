# Security Policy

## Reporting a Vulnerability

Please **do not** open public GitHub issues or pull requests for security
vulnerabilities.

Instead, report vulnerabilities privately through
[GitHub Private Vulnerability Reporting](https://github.com/facebookresearch/ART_RL/security/advisories/new)
for `facebookresearch/ART_RL`.

Please include:

- Affected component or file path
- Minimal reproduction steps or proof of concept
- Expected security impact (e.g., sandbox escape, secret exposure, prompt injection, verifier bypass)

Maintainers will acknowledge receipt promptly, coordinate remediation, and work
with you on disclosure once a fix is ready.

## Threat Model & Security Boundaries

ART-RL runs agentic RL rollouts and automated task-rewriting agents that
generate and execute code. Deployments should uphold four security boundaries:

### 1. Untrusted Agent Execution in Sandboxes

Policies under training and evaluation execute arbitrary shell commands. Always
isolate agent rollouts, oracle replays, and verifiers inside ephemeral
**Daytona sandboxes** (or equivalent container isolation) with explicit
resource and lifetime caps (`TT_DAYTONA_CPU`, `TT_DAYTONA_MEM_GB`,
`TT_DAYTONA_DISK_GB`, `TT_DAYTONA_TTL_MIN`). Never execute untrusted rollout
commands directly on training hosts, and never mount host Docker sockets,
checkpoint directories, or credential files into task sandboxes.

### 2. Secrets & Credential Isolation

Never commit credentials or paste them into logs, issue reports, task packages,
or checked-in environment templates such as `tmax/runbook/rltrain.env`. Keep
all secrets strictly outside Git — including:

- `TINKER_API_KEY`
- `DAYTONA_API_KEY`
- `ANTHROPIC_API_KEY`
- `OPENAI_API_KEY`
- `WANDB_API_KEY`
- Hugging Face tokens (`HF_TOKEN` or `--token-file` paths)

Supply credentials via shell environment variables or `chmod 600` local env
files stored outside the repository checkout.

### 3. Prompt-Injection & Verifier-Leakage Boundaries

In the evolve loop, rewriter and verifier coding agents inspect untrusted
rollout traces, task instructions, and container logs while also accessing
reference solutions and test scripts:

- Treat rollout outputs and external task content as untrusted inputs; do not
  expose production secrets, unrelated host directories, or unrestricted write
  credentials to rewriter agent sessions.
- Keep student-facing task packages strictly separated from hidden grading
  tests, verifier scripts, and reference solutions; validate every rewritten
  task package in an isolated sandbox before publishing it to the live mix.

### 4. Dataset & Artifact Provenance

Pin upstream seed datasets to full 40-character Hugging Face commit SHAs and
verify release manifests and SHA256 digests with `evolve/data_release.py`
before starting training runs.
