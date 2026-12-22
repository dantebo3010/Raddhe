# Raddhe

**Made by Berkelium-AI.** India's first video chat AI, open-sourced.

[![CI](https://github.com/enigmahacker/Raddhe/actions/workflows/ci.yml/badge.svg)](https://github.com/enigmahacker/Raddhe/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org)
[![Runs locally](https://img.shields.io/badge/runs-100%25%20local-green.svg)](#requirements)
[![PRs welcome](https://img.shields.io/badge/PRs-welcome-brightgreen.svg)](CONTRIBUTING.md)

If Raddhe is useful to you, please give it a ⭐. It helps other people find it.

Raddhe is an AI avatar with a voice. You talk to it in the browser, it answers out loud, and when you ask for a person it rings a human sales rep, steps aside and connects the two of you in a browser call.

The example use is a car dealership sales assistant with a small synthetic inventory. It runs fully locally on one Linux machine. No cloud APIs: the language model, speech recognition and speech synthesis all run on your own GPU (or CPU).

## What it does

- **Talks and listens.** Push-to-talk in the browser. Speech is transcribed by [faster-whisper](https://github.com/SYSTRAN/faster-whisper) (Whisper large-v3-turbo), answered by a local model through [Ollama](https://ollama.com), and spoken by [Kokoro](https://huggingface.co/hexgrad/Kokoro-82M).
- **Shows a face.** A drawn character whose mouth follows its voice, or, with `--photo`, an AI-generated portrait lip-synced by [talkinghead](https://github.com/Ampixa/talkinghead).
- **Never invents numbers.** Prices, mileage and rates come only from tool calls. Every reply that contains a figure is checked against the tool results; a mismatch is rejected and regenerated, and if it can't be verified the assistant says so.
- **Is honest about being an AI.** Every conversation opens by saying it is an AI and that you can ask for a human at any time. Replies that claim to be human, or use pressure tactics like fake urgency, are blocked.
- **Hands over to a person.** "Talk to a human" rings a sales desk at `/rep`. The rep sees a summary of the conversation, and the transcript only if the visitor agreed to share it. On accept, the AI leaves and the rep and visitor talk over WebRTC, page to page.
- **Forgets.** Each page load is a fresh conversation. Closing the tab prints a structured summary (no transcript text) to the server log and deletes the conversation.
- **English and Spanish.** The visitor picks a language on the start card.

## Requirements

- Linux (Ubuntu or Debian), Python 3.11.
- An NVIDIA GPU is recommended (about 12 GB of VRAM for the default 14B model plus Whisper). It works on CPU, slowly.
- Disk: about 15 GB for the models.

## Quick start

```bash
git clone <this repo> raddhe && cd raddhe
bash scripts/setup_linux.sh            # add --with-avatar for the lip-sync weights
.venv/bin/python -m pipeline.web_demo --browser-mic
```

Open `http://127.0.0.1:8765` and click **Start in English**. The browser asks for the microphone once. Tap the mic (or press Space) to talk, and tap again to send.

With the lip-synced avatar:

```bash
.venv/bin/python -m pipeline.web_demo --browser-mic --photo path/to/portrait.jpg
```

Use a front-facing, AI-generated or properly licensed portrait with a closed mouth. Don't use a real person's photo without their consent.

## Running on a cloud GPU (Lightning AI Studio)

1. Create a Studio with a GPU (an L4 or better is plenty) and open its terminal.
2. Python 3.11 is required. If `python3.11` is missing: `conda create -y -n raddhe python=3.11 && conda activate raddhe`, then run the setup with `PYTHON=python bash scripts/setup_linux.sh`.
3. Start the demo with `--browser-mic`. The server has no microphone, so the page records from yours and sends each turn to the server.
4. Reach the page from your own computer through an SSH tunnel, so it stays on `127.0.0.1` and every page works (visitor, rep desk and call room):

   ```bash
   ssh -L 8765:localhost:8765 <your studio's SSH address>
   ```

   Then open `http://127.0.0.1:8765` on your computer. Browsers allow the microphone on `127.0.0.1`.

The server refuses requests whose `Host` isn't `127.0.0.1` or `localhost`, to stop DNS rebinding. To share only the visitor page through a public https URL (for example a Cloudflare quick tunnel), add `--public-host <that hostname>`. On that host the rep desk and call room return 404.

If faster-whisper can't find cuDNN on the GPU, point it at the libraries that came with PyTorch:

```bash
export LD_LIBRARY_PATH=$(.venv/bin/python -c "import os, nvidia.cublas.lib, nvidia.cudnn.lib; print(os.path.dirname(nvidia.cublas.lib.__file__) + ':' + os.path.dirname(nvidia.cudnn.lib.__file__))")
```

## Sales rep desk

1. Create the one employee account: `.venv/bin/python -m pipeline.rep_auth`. It writes a scrypt hash to `.env` (git-ignored), never the password.
2. Restart the demo and open `http://127.0.0.1:8765/rep`. Click **Go on duty** so the browser allows the ring sound.
3. Forgot the password: `.venv/bin/python -m pipeline.rep_auth --reset-password` on the server.

## Using it in a video meeting

To let Raddhe join a meeting, route the meeting's audio through PulseAudio or PipeWire virtual devices:

```bash
pactl load-module module-null-sink sink_name=meet_sink   # set the meeting's speaker to meet_sink
PULSE_SOURCE=meet_sink.monitor .venv/bin/python -m pipeline.web_demo --input-device pulse
```

Then share the dashboard tab with its audio in the meeting.

## Development

```bash
.venv/bin/python -m pytest tests/ -q          # unit and integration tests
.venv/bin/ruff check . && .venv/bin/ruff format --check .
.venv/bin/python -m tests.harness --list       # offline conversation scenarios
.venv/bin/python -m tests.harness --scenario multiturn --live   # the same against Ollama
.venv/bin/python -m pipeline.live_demo        # terminal push-to-talk, server microphone
```

Project layout:

| Folder | What it does |
|---|---|
| `pipeline/` | The voice loop, the Ollama tool-calling client, the web dashboard, the rep desk, sign-in and call room. |
| `stt/` | Silero VAD, then faster-whisper. |
| `tts/` | Kokoro, one sentence at a time, after the guardrail. Spanish figures are spoken as words. |
| `tools/` | Inventory search, pricing lookup, human handoff, and the pricing guardrail. `inventory_provider.py` is where a real inventory would plug in. |
| `session/` | Session state, consent and the AI disclosure. |
| `handoff/` | Readiness scoring and the CRM seam. |
| `avatar/` | The "AI" label check for avatar frames. |

## Contributing

Contributions are welcome: bug fixes, docs, new languages (Hindi is high on the list), faster streaming, and new avatar or speech back ends. Start with [CONTRIBUTING.md](CONTRIBUTING.md) and the [roadmap](ROADMAP.md), or pick an issue labelled `good first issue`.

Contributors and coding agents: read [AGENTS.md](AGENTS.md) first. Its rules (synthetic data only, no hardcoded prices, always disclose the AI, consent before storing anything, no biometrics, no pressure tactics, a human always available) are not negotiable.

- [Code of Conduct](CODE_OF_CONDUCT.md)
- [Security policy](SECURITY.md): report vulnerabilities privately, not in issues
- [Changelog](CHANGELOG.md)

## License

[Apache-2.0](LICENSE). The models and libraries it downloads have their own licenses; check them before any commercial use.

---

Made with care by **Berkelium-AI**, India.
