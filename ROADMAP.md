# Roadmap

Ideas we'd like help with. Open an issue to pick one up so two people don't build the same thing.

## Languages and voices

- **Hindi and other Indian languages.** Whisper already transcribes Hindi; the work is a Kokoro (or other local) Hindi voice, a translated greeting with the AI disclosure, and guardrail patterns for Hindi number words and pressure phrases.
- **More voices per language**, chosen in config.
- **Numbers read as words** for plain counts in Spanish ("5 asientos"), not only prices and years.

## Speed

- **Streaming speech**: start speaking the first sentence while the rest is still being synthesized.
- **Streaming transcription** with partial results, so the reply starts sooner.
- Benchmarks on common GPUs (T4, L4, A10G, RTX 4090) in the README.

## Avatar

- More avatar back ends behind one interface, for example other open lip-sync models.
- A closed-mouth default portrait, so the lip-sync rests naturally.

## Integrations

- A real inventory provider example (CSV or SQLite) behind `tools/inventory_provider.py`.
- A CRM example behind `handoff/router.py`'s `HandoffTarget`.
- Other domains than car sales: the tools, prompt and guardrail are the parts to swap.

## Developer experience

- A Dockerfile and a one-click cloud template.
- A `pyproject.toml` package with a `raddhe` command.
- Tests that run in CI without downloading the speech models.
- A short demo video or GIF for the README.
