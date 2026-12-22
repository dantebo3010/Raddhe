"""Employee sign-in for the sales-rep desk, plus the rep's name and photo shown to visitors.

One employee account for the demo, kept in .env (git-ignored, rule 8):
REP_USERNAME, REP_PASSWORD_HASH (scrypt, never the password), REP_DISPLAY_NAME and an optional
REP_PHOTO path (keep the picture out of git, e.g. under avatar/assets/). Set them with:

    .venv/bin/python -m pipeline.rep_auth                    # first setup
    .venv/bin/python -m pipeline.rep_auth --reset-password   # forgot password: new one only

Shell access to the server is the proof for a reset: the demo has no email to send a reset link.
A signed-in rep can also change the password on the desk (current password required).
Sessions live in memory and expire after 8 hours. Every five wrong passwords lock sign-in,
for a minute at first and twice as long each time after, up to an hour.
"""

from __future__ import annotations

import argparse
import getpass
import hashlib
import hmac
import os
import secrets
import threading
import time
from collections.abc import Callable
from pathlib import Path

from dotenv import dotenv_values, set_key

from config.loader import DEFAULT_ENV_PATH

SESSION_COOKIE = "rep_session"
SESSION_TTL = 8 * 3600
MAX_FAILURES = 5
LOCKOUT_SECONDS = 60
MAX_LOCKOUT_SECONDS = 3600
MIN_PASSWORD = 10
PHOTO_TYPES = {
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".webp": "image/webp",
}
_SCRYPT = {"n": 2**14, "r": 8, "p": 1, "dklen": 32}


def hash_password(password: str, *, salt: bytes | None = None) -> str:
    salt = salt or secrets.token_bytes(16)
    digest = hashlib.scrypt(password.encode(), salt=salt, **_SCRYPT)
    return f"scrypt:{salt.hex()}:{digest.hex()}"  # ":" not "$": .env tools expand "$"


def verify_password(password: str, stored: str) -> bool:
    try:
        scheme, salt, digest = stored.split(":")
        if scheme != "scrypt":
            return False
        candidate = hashlib.scrypt(password.encode(), salt=bytes.fromhex(salt), **_SCRYPT)
    except ValueError:
        return False
    return hmac.compare_digest(candidate.hex(), digest)


class RepAuth:
    """The one employee account, its signed-in sessions and the sign-in lockout."""

    def __init__(
        self,
        username: str | None,
        password_hash: str | None,
        *,
        display_name: str | None = None,
        photo: str | None = None,
        clock: Callable[[], float] = time.monotonic,
        env_path: Path | None = None,
    ) -> None:
        self.username = (username or "").strip()
        self._hash = (password_hash or "").strip()
        self.display_name = (display_name or "").strip() or "Sales representative"
        self.photo = Path(photo).expanduser() if photo else None
        self._clock = clock
        self._env_path = env_path  # where a changed password is saved; None: memory only
        self._lock = threading.Lock()
        self._sessions: dict[str, float] = {}  # token -> expiry
        self._failures = 0
        self._locked_until = 0.0

    @classmethod
    def from_env(cls, env_path: Path = DEFAULT_ENV_PATH) -> RepAuth:
        values = {**dotenv_values(env_path), **os.environ}
        return cls(
            values.get("REP_USERNAME"),
            values.get("REP_PASSWORD_HASH"),
            display_name=values.get("REP_DISPLAY_NAME"),
            photo=values.get("REP_PHOTO"),
            env_path=env_path,
        )

    @property
    def configured(self) -> bool:
        return bool(self.username and self._hash)

    def locked(self) -> bool:
        with self._lock:
            return self._clock() < self._locked_until

    def _fail(self) -> None:
        """Count a wrong password; every MAX_FAILURES-th locks, twice as long each round."""
        self._failures += 1  # never reset by a lockout, only by a right password
        if self._failures % MAX_FAILURES == 0:
            rounds = self._failures // MAX_FAILURES
            wait = min(LOCKOUT_SECONDS * 2 ** (rounds - 1), MAX_LOCKOUT_SECONDS)
            self._locked_until = self._clock() + wait

    def login(self, username: str, password: str) -> str | None:
        """Return a new session token, or None for a wrong login, lockout or no account."""
        # One attempt at a time, lockout check included: parallel tries can't slip past it.
        with self._lock:
            if not self.configured or self._clock() < self._locked_until:
                return None
            # Check both every time, so a wrong username takes as long as a wrong password.
            ok_user = hmac.compare_digest(username.strip().encode(), self.username.encode())
            ok_password = verify_password(password, self._hash)
            if not (ok_user and ok_password):
                self._fail()
                return None
            self._failures = 0
            token = secrets.token_urlsafe(32)
            self._sessions[token] = self._clock() + SESSION_TTL
            return token

    def change_password(self, token: str | None, current: str, new: str) -> str | None:
        """Change the password for a signed-in rep; return a reason it was refused, or None.

        Other signed-in sessions end; this one stays. The new hash is saved to .env.
        """
        if len(new) < MIN_PASSWORD:
            return f"The new password needs at least {MIN_PASSWORD} characters."
        if not self.check(token):
            return "Your session ended. Sign in again."
        with self._lock:
            if self._clock() < self._locked_until:
                return "Too many tries. Wait, then try again."
            if not verify_password(current, self._hash):
                self._fail()
                return "The current password is wrong."
            self._hash = hash_password(new)
            self._failures = 0
            self._sessions = {token: self._sessions[token]} if token in self._sessions else {}
            if self._env_path is not None:
                set_key(self._env_path, "REP_PASSWORD_HASH", self._hash)
        return None

    def check(self, token: str | None) -> bool:
        if not token:
            return False
        with self._lock:
            expiry = self._sessions.get(token)
            if expiry is None:
                return False
            if self._clock() >= expiry:
                del self._sessions[token]
                return False
            return True

    def logout(self, token: str | None) -> None:
        with self._lock:
            self._sessions.pop(token or "", None)

    def photo_file(self) -> tuple[bytes, str] | None:
        """The rep's picture for the visitor's page, if one is set and readable."""
        if self.photo is None or self.photo.suffix.lower() not in PHOTO_TYPES:
            return None
        try:
            return self.photo.read_bytes(), PHOTO_TYPES[self.photo.suffix.lower()]
        except OSError:
            return None


def ask_new_password() -> str | None:
    password = getpass.getpass(f"New password (at least {MIN_PASSWORD} characters): ")
    if len(password) < MIN_PASSWORD:
        print("Too short; nothing saved.")
        return None
    if getpass.getpass("New password again: ") != password:
        print("The passwords didn't match; nothing saved.")
        return None
    return password


def reset_password(env_path: Path = DEFAULT_ENV_PATH) -> int:
    """Forgot password: set a new one, keep the username, name and photo."""
    username = dotenv_values(env_path).get("REP_USERNAME") if env_path.exists() else None
    if not username:
        print("No rep account yet: run .venv/bin/python -m pipeline.rep_auth to create one.")
        return 1
    print(f"Reset the password for rep account {username!r}. Saved to .env only.")
    password = ask_new_password()
    if password is None:
        return 1
    set_key(env_path, "REP_PASSWORD_HASH", hash_password(password))
    print("Saved. Restart the demo; anyone signed in on the desk has to sign in again.")
    return 0


def main(env_path: Path = DEFAULT_ENV_PATH, argv: list[str] | None = None) -> int:
    """Ask for the employee's sign-in, name and photo; save them to .env (never echoed)."""
    parser = argparse.ArgumentParser(description="Set up the sales-rep sign-in for the demo.")
    parser.add_argument(
        "--reset-password", action="store_true", help="Forgot password: set a new one only."
    )
    if parser.parse_args([] if argv is None else argv).reset_password:
        return reset_password(env_path)
    print("Set the sales-rep sign-in for the demo. Saved to .env only (git-ignored).")
    username = input("Username: ").strip()
    if not username:
        print("No username given; nothing saved.")
        return 1
    password = ask_new_password()
    if password is None:
        return 1
    name = input("Name shown to visitors (e.g. Jordan Lee): ").strip() or username
    photo = input("Photo path, optional (.jpg/.png/.webp, keep it out of git): ").strip()
    if photo and Path(photo).expanduser().suffix.lower() not in PHOTO_TYPES:
        print("That photo isn't a .jpg, .png or .webp; nothing saved.")
        return 1
    env_path.touch(exist_ok=True)
    set_key(env_path, "REP_USERNAME", username)
    set_key(env_path, "REP_PASSWORD_HASH", hash_password(password))
    set_key(env_path, "REP_DISPLAY_NAME", name)
    set_key(env_path, "REP_PHOTO", photo)
    print("Saved. Restart the demo, then sign in at http://127.0.0.1:8765/rep")
    return 0


if __name__ == "__main__":
    import sys

    raise SystemExit(main(argv=sys.argv[1:]))
