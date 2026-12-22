"""Employee sign-in for the rep desk: hashed password, lockout, expiring sessions."""

from __future__ import annotations

import threading

from pipeline import rep_auth
from pipeline.rep_auth import (
    LOCKOUT_SECONDS,
    MAX_FAILURES,
    SESSION_TTL,
    RepAuth,
    hash_password,
    verify_password,
)

PASSWORD = "synthetic-test-pass"  # test-only


class Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


def make(clock=None):
    return RepAuth("rep1", hash_password(PASSWORD), clock=clock or Clock())


def test_hash_never_holds_the_password_and_verifies():
    stored = hash_password(PASSWORD)
    assert PASSWORD not in stored and stored.startswith("scrypt:")
    assert verify_password(PASSWORD, stored)
    assert not verify_password("wrong-password", stored)
    assert hash_password(PASSWORD) != stored  # salted
    assert not verify_password(PASSWORD, "garbage") and not verify_password(PASSWORD, "md5:aa:bb")


def test_login_gives_a_session_that_expires_and_ends_on_logout():
    clock = Clock()
    auth = make(clock)
    assert auth.login("rep1", "wrong-password") is None
    assert auth.login("someone", PASSWORD) is None
    token = auth.login(" rep1 ", PASSWORD)
    assert token and auth.check(token) and not auth.check("forged") and not auth.check(None)

    clock.now += SESSION_TTL
    assert not auth.check(token)

    token = auth.login("rep1", PASSWORD)
    auth.logout(token)
    assert not auth.check(token)


def test_repeated_wrong_passwords_lock_sign_in_for_a_while():
    clock = Clock()
    auth = make(clock)
    for _ in range(MAX_FAILURES):
        assert auth.login("rep1", "wrong-password") is None
    assert auth.locked()
    assert auth.login("rep1", PASSWORD) is None  # even the right password waits
    clock.now += LOCKOUT_SECONDS
    assert auth.login("rep1", PASSWORD)


def test_no_account_means_no_sign_in():
    auth = RepAuth(None, None)
    assert not auth.configured and auth.login("", "") is None
    assert auth.display_name == "Sales representative"


def test_photo_only_for_image_files(tmp_path):
    good = tmp_path / "rep.png"
    good.write_bytes(b"png")
    assert RepAuth("r", "h", photo=str(good)).photo_file() == (b"png", "image/png")
    assert RepAuth("r", "h", photo=str(tmp_path / "notes.txt")).photo_file() is None
    assert RepAuth("r", "h", photo=str(tmp_path / "missing.jpg")).photo_file() is None


def test_setup_saves_a_hash_to_env_not_the_password(tmp_path, monkeypatch):
    from dotenv import dotenv_values

    from pipeline import rep_auth

    env = tmp_path / ".env"
    answers = iter(["rep1", "Jordan Lee", ""])
    monkeypatch.setattr("builtins.input", lambda _: next(answers))
    monkeypatch.setattr(rep_auth.getpass, "getpass", lambda _: PASSWORD)

    assert rep_auth.main(env) == 0
    saved = dotenv_values(env)
    assert PASSWORD not in env.read_text()
    assert saved["REP_USERNAME"] == "rep1" and saved["REP_DISPLAY_NAME"] == "Jordan Lee"
    assert RepAuth.from_env(env).login("rep1", PASSWORD)


def test_lockouts_grow_and_only_a_right_password_resets_them():
    clock = Clock()
    auth = make(clock)
    for _ in range(MAX_FAILURES):
        auth.login("rep1", "wrong-password")
    clock.now += LOCKOUT_SECONDS
    for _ in range(MAX_FAILURES):
        auth.login("rep1", "wrong-password")
    clock.now += LOCKOUT_SECONDS
    assert auth.locked()  # second round waits twice as long
    clock.now += LOCKOUT_SECONDS
    assert auth.login("rep1", PASSWORD)


def test_parallel_guesses_cannot_slip_past_the_lockout(monkeypatch):
    auth = make()
    checked = []
    real = rep_auth.verify_password
    monkeypatch.setattr(
        rep_auth, "verify_password", lambda pw, stored: checked.append(pw) or real(pw, stored)
    )
    threads = [threading.Thread(target=auth.login, args=("rep1", f"guess-{i}")) for i in range(25)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    assert len(checked) == MAX_FAILURES  # the rest were refused before any password check


def test_change_password_needs_the_current_one_and_ends_other_sessions(tmp_path):
    from dotenv import dotenv_values

    env = tmp_path / ".env"
    auth = RepAuth("rep1", hash_password(PASSWORD), env_path=env)
    mine, other = auth.login("rep1", PASSWORD), auth.login("rep1", PASSWORD)

    assert auth.change_password(mine, PASSWORD, "short") == (
        "The new password needs at least 10 characters."
    )
    assert auth.change_password("forged", PASSWORD, "a-new-test-pass").startswith("Your session")
    assert auth.change_password(mine, "wrong-password", "a-new-test-pass") == (
        "The current password is wrong."
    )
    assert auth.change_password(mine, PASSWORD, "a-new-test-pass") is None

    assert auth.check(mine) and not auth.check(other)
    assert auth.login("rep1", PASSWORD) is None and auth.login("rep1", "a-new-test-pass")
    saved = dotenv_values(env)["REP_PASSWORD_HASH"]
    assert "a-new-test-pass" not in env.read_text() and verify_password("a-new-test-pass", saved)


def test_forgot_password_reset_keeps_the_account_and_sets_a_new_password(tmp_path, monkeypatch):
    from dotenv import dotenv_values, set_key

    env = tmp_path / ".env"
    assert rep_auth.main(env, ["--reset-password"]) == 1  # no account yet: nothing to reset

    env.touch()
    for key, value in (("REP_USERNAME", "rep1"), ("REP_DISPLAY_NAME", "Jordan Lee")):
        set_key(env, key, value)
    set_key(env, "REP_PASSWORD_HASH", hash_password(PASSWORD))
    monkeypatch.setattr(rep_auth.getpass, "getpass", lambda _: "a-new-test-pass")

    assert rep_auth.main(env, ["--reset-password"]) == 0
    saved = dotenv_values(env)
    assert saved["REP_USERNAME"] == "rep1" and saved["REP_DISPLAY_NAME"] == "Jordan Lee"
    assert RepAuth.from_env(env).login("rep1", "a-new-test-pass")
    assert RepAuth.from_env(env).login("rep1", PASSWORD) is None
