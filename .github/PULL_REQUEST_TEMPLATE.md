## What this changes

<!-- One or two sentences. Link the issue: Fixes #... -->

## How I tested it

<!-- Commands you ran, and the hardware (GPU or CPU). -->

- [ ] `pytest tests/ -q` passes
- [ ] `ruff check .` and `ruff format --check .` pass
- [ ] New behaviour in `tools/`, `handoff/`, `session/` or `pipeline/` has a test that failed before this change

## Project rules (AGENTS.md)

- [ ] Synthetic data only; no real customer data
- [ ] No hardcoded prices, rates or vehicle details
- [ ] The AI disclosure, consent before storage and the path to a human still work
- [ ] No biometric capture and no pressure tactics
