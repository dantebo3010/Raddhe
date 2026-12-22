# AGENTS.md

Instructions for coding agents working in this repository. Read this before making changes.

## What this project is
Raddhe is an AI avatar with a voice: a local, conversational sales assistant for a car dealership demo. A visitor talks to it in the browser. It answers inventory and pricing questions from tool data only, never from the model's memory, and hands the visitor to a human sales rep on request. Everything runs on one Linux machine: Ollama for the language model, faster-whisper for speech-to-text, Kokoro for speech, and optionally talkinghead for a lip-synced photo avatar. The inventory is synthetic.

## Setup
- Target: Linux (Ubuntu or Debian), Python 3.11. An NVIDIA GPU is recommended; the CPU works, slowly.
- One-time setup: `bash scripts/setup_linux.sh` (add `--with-avatar` for the lip-sync weights).
- Install dependencies from `requirements.txt` only. Don't add packages without noting them in that file.
- Ollama must be running on `localhost:11434`. Models: `qwen2.5:14b-instruct` (default), `qwen2.5:7b-instruct` (faster alternative).

## Commands
- Run tests: `pytest tests/`
- Lint: `ruff check .`
- Format: `ruff format .`
- Run a scenario: `python -m tests.harness --scenario <name>`
- Run the demo: `python -m pipeline.web_demo --browser-mic`

## Rules that must not be broken
1. No real customer data in the repo, fixtures, logs, or test output. Use synthetic data only.
2. Never hardcode prices, rates, incentives, or vehicle details. All such values come from `tools/`. If a tool returns nothing, the bot must say it can't confirm the figure.
3. Every session must disclose that the assistant is an AI and must not claim to be human.
4. Consent must be recorded (with timestamp) before any audio, video, or personal data is stored.
5. Do not add face or voice enrollment or any biometric capture.
6. No pressure tactics in generated copy or prompts: no fake urgency or invented scarcity.
7. Every session must offer a path to a human at any point.
8. Secrets go in `.env` only. `.env` stays git-ignored. Never print or commit keys.
9. Don't change the readiness threshold or weights in `config/` without asking. They are provisional.

## Code conventions
- Type hints on public functions. Run `ruff` before reporting a task done.
- One tool per file in `tools/`, each with typed input and output schemas.
- Any reply containing a number is checked against the latest tool result. Mismatches are rejected and regenerated.
- Write tests first for `tools/`, `handoff/`, `session/` and `pipeline/`. Don't change these modules without passing `pytest tests/`.
- Never loosen `tools/pricing_guardrail.py` or weaken a test to get green.

## Do not do these without asking
- Connect to a real inventory, DMS, or CRM system.
- Deploy anything, or point the model client at anything other than local Ollama.
- Install packages or models beyond those listed above.
- Add languages beyond English and Spanish.
- Change `AGENTS.md` itself.

## When blocked
If an open decision blocks the task, stop and report what's missing instead of choosing a default. Include the exact error for any failed command.
