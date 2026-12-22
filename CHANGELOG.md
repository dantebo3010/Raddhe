# Changelog

All notable changes are listed here. The format follows [Keep a Changelog](https://keepachangelog.com).

## [Unreleased]

### Added
- Contributor guide, code of conduct, security policy, roadmap, issue and pull request templates, and a lint workflow.

## [0.1.0] - 2026-12-22

First public release.

### Added
- Browser dashboard with push-to-talk, a drawn avatar or a talkinghead lip-synced portrait (`--photo`).
- Speech-to-text with Silero VAD and faster-whisper; speech with Kokoro, one sentence at a time.
- Local tool-calling with Ollama: inventory search, pricing lookup, human handoff.
- Pricing guardrail: every figure in a reply must come from a tool result.
- AI disclosure on every conversation, and blocking of human claims and pressure phrases.
- Sales rep desk with sign-in, ringing handoff, conversation summary, consented transcript, and a WebRTC call room.
- English and Spanish conversations.
- `--browser-mic` for servers without a microphone, and `--public-host` for a visitor-only tunnel.
- Linux setup script.
