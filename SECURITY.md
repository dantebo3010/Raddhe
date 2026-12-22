# Security policy

## Reporting a vulnerability

Please don't open a public issue for a security problem. Report it privately: on the repository's **Security** tab, choose **Report a vulnerability**. Include what you found, how to reproduce it, and what an attacker could do with it.

You should get an answer within a week. Once a fix is released, we credit you unless you'd rather stay anonymous.

## What counts

Security issues in Raddhe include, for example:

- Ways to reach the rep desk, call room or another visitor's conversation without the right sign-in or visitor cookie.
- Bypasses of the Host and Origin checks (DNS rebinding) or of `--public-host`'s visitor-only limit.
- Ways to make the assistant state a price or figure that no tool returned, or claim to be human, past the guardrail.
- Anything that stores audio, video or a transcript without recorded consent.
- Leaks of `.env` secrets or the rep password hash.

## Supported versions

Only the latest `main` is supported.

## Deployment note

Raddhe is a demo that listens on `127.0.0.1` by default and has one rep account. Don't expose it to the internet without your own review, TLS and access controls.
