## Summary

<!-- Briefly explain what this PR changes and why. -->

## Related Issues

<!-- e.g., Fixes #123 -->

## Type of Change

- [ ] Bug fix
- [ ] New feature
- [ ] Refactor / cleanup
- [ ] Documentation
- [ ] CI / tooling

## Verification

<!-- List the exact commands you ran and their results (e.g., `art-rl test`, `flake8`, `pre-commit`). -->

```bash
# Example:
# art-rl test rl
# flake8 <changed-files>
```

## Checklist

- [ ] `art-rl test` (or the relevant `pytest` suites) passes locally
- [ ] `flake8` / `pre-commit` passes on all modified files
- [ ] Documentation (`README.md`, `docs/`, runbooks) is updated if CLI, config, or behavior changed
- [ ] No secrets, API keys, tokens, or internal host paths are included
- [ ] `_HARNESS_FILES` in `evolve/agent_sandbox.py` were not modified unintentionally (if modified, explain why in Summary)
