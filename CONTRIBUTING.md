# Contributing to Raddhe

Thanks for helping. Raddhe is a local AI avatar that talks, listens, and hands over to a human. Bug reports, docs fixes, new languages and new avatar or speech back ends are all welcome.

## Ground rules

Read [AGENTS.md](AGENTS.md) before you change code. Its nine rules apply to every pull request, whether a person or a coding agent wrote it:

- Synthetic data only. Never commit real customer conversations, names, phone numbers or recordings.
- No hardcoded prices, rates or vehicle details. They come from `tools/`.
- The assistant always says it is an AI and never claims to be human.
- Consent is recorded before anything is stored.
- No face or voice enrollment, and no biometric capture of any kind.
- No pressure tactics (fake urgency, invented scarcity) in prompts or copy.
- A path to a human is always offered.

A PR that breaks one of these is closed, however good the rest of it is.

## Set up

```bash
git clone https://github.com/enigmahacker/Raddhe.git && cd Raddhe
bash scripts/setup_linux.sh
```

You need Linux and Python 3.11. A GPU helps but isn't required for most work. See the [README](README.md) for the full setup and for running it on a cloud GPU.

## Making a change

1. Open an issue first for anything bigger than a small fix, so we can agree on the approach before you spend time on it.
2. Fork, then branch from `main`: `git checkout -b fix/short-description`.
3. **Write the test first.** Changes to `tools/`, `handoff/`, `session/` and `pipeline/` need a test that fails before your change and passes after it.
4. Keep the change small and focused. One topic per PR.
5. Before you push:

   ```bash
   .venv/bin/python -m pytest tests/ -q
   .venv/bin/ruff check . && .venv/bin/ruff format --check .
   ```

6. Open the pull request and fill in the template. Say what you tested and on which hardware.

## Things we will not merge

- Loosening `tools/pricing_guardrail.py`, or skipping, deleting or weakening a test to get it green.
- New dependencies without a reason in the PR. Add them to `requirements.txt` with a pinned version.
- Code that calls a hosted model or a cloud API by default. Raddhe runs locally; optional back ends are fine behind a flag.
- Changes to the readiness threshold or weights in `config/handoff.json` without discussion in an issue first.

## Good places to start

Look for issues labelled [`good first issue`](https://github.com/enigmahacker/Raddhe/labels/good%20first%20issue) and [`help wanted`](https://github.com/enigmahacker/Raddhe/labels/help%20wanted), or pick something from the [roadmap](ROADMAP.md).

## Commit messages

Use the [Conventional Commits](https://www.conventionalcommits.org) style: `fix(stt): skip empty segments`, `feat(tts): add Hindi voice`, `docs: clarify GPU setup`.

## Licence

By contributing, you agree that your contribution is licensed under the [Apache-2.0 licence](LICENSE).

## Code of conduct

Everyone taking part follows the [Code of Conduct](CODE_OF_CONDUCT.md).
