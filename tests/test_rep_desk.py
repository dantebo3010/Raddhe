"""Local sales-rep desk: tickets ring until answered and are deleted when closed."""

from __future__ import annotations

import pytest

from pipeline.rep_desk import RepDesk


def test_ticket_rings_until_answered_then_is_deleted_on_close():
    desk = RepDesk()
    ticket = desk.dispatch({"session_id": "demo-abc12345", "trigger": "explicit_human_request"})

    assert desk.ticket_for("demo-abc12345") == {"id": ticket, "status": "ringing"}
    desk.answer(ticket, "accepted")
    desk.answer(ticket, "declined")  # a second click can't change an answered call
    assert desk.ticket_for("demo-abc12345")["status"] == "accepted"

    desk.close(ticket)
    assert desk.snapshot() == [] and desk.ticket_for("demo-abc12345") is None


def test_snapshot_is_a_copy():
    desk = RepDesk()
    desk.dispatch({"session_id": "demo-abc12345", "qualification_summary": {"vehicles": []}})
    desk.snapshot()[0]["payload"]["qualification_summary"]["vehicles"].append("x")
    assert desk.snapshot()[0]["payload"]["qualification_summary"]["vehicles"] == []


def test_unknown_answer_or_ticket_is_refused():
    desk = RepDesk()
    ticket = desk.dispatch({"session_id": "demo-abc12345"})
    with pytest.raises(ValueError):
        desk.answer(ticket, "ignored")
    with pytest.raises(KeyError):
        desk.answer("DESK-9999", "accepted")
