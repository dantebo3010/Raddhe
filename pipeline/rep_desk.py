"""Local sales-rep desk for the demo: handoff tickets ring on /rep until answered.

Stands in for a rep queue until a real CRM is connected. Tickets live in
memory only and are deleted when the rep closes them or the demo stops. The transcript is inside
a ticket only when the visitor agreed to share it (rule 4); otherwise the rep sees facts only.

Once accepted, the rep's page calls the visitor's page over WebRTC (built into Chrome). This
desk only relays the two pages' connection offers; the audio goes page to page, never stored.
"""

from __future__ import annotations

import copy
import secrets
import threading
from datetime import UTC, datetime
from typing import Any

ANSWERS = ("accepted", "declined")
SIDES = ("rep", "visitor")
CALL_MESSAGES = ("offer", "answer", "bye")
MAX_SDP = 32_000  # a session description is a few KB; refuse anything far bigger


class RepDesk:
    """HandoffTarget that keeps tickets for the rep page instead of sending them to a CRM."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._tickets: dict[str, dict[str, Any]] = {}
        self._count = 0

    def dispatch(self, payload: dict[str, Any]) -> str:
        with self._lock:
            self._count += 1
            ticket_id = f"DESK-{secrets.token_hex(6)}"  # unguessable: it names the call
            self._tickets[ticket_id] = {
                "id": ticket_id,
                "status": "ringing",
                "received_at_utc": datetime.now(UTC).isoformat(),
                "payload": copy.deepcopy(payload),
                "inbox": {side: [] for side in SIDES},  # call setup messages, per receiver
            }
        return ticket_id

    def answer(self, ticket_id: str, status: str) -> str:
        """Record the rep's answer; return the visitor's session id."""
        if status not in ANSWERS:
            raise ValueError(f"unknown answer {status!r}")
        with self._lock:
            ticket = self._tickets[ticket_id]  # KeyError: unknown or closed ticket
            if ticket["status"] == "ringing":
                ticket["status"] = status
            return ticket["payload"].get("session_id", "")

    def send(self, ticket_id: str, sender: str, message: Any) -> None:
        """Relay one call-setup message to the other side of an accepted ticket."""
        if sender not in SIDES:
            raise ValueError(f"unknown side {sender!r}")
        if not isinstance(message, dict) or message.get("type") not in CALL_MESSAGES:
            raise ValueError("not a call message")
        sdp = message.get("sdp", "")
        if not isinstance(sdp, str) or len(sdp) > MAX_SDP:
            raise ValueError("bad session description")
        with self._lock:
            ticket = self._tickets[ticket_id]
            if ticket["status"] != "accepted":
                raise ValueError("the rep has not accepted this call")
            receiver = SIDES[1 - SIDES.index(sender)]
            ticket["inbox"][receiver].append({"type": message["type"], "sdp": sdp})

    def receive(self, ticket_id: str, side: str) -> list[dict[str, str]]:
        """Take the messages waiting for one side (each is delivered once)."""
        if side not in SIDES:
            raise ValueError(f"unknown side {side!r}")
        with self._lock:
            inbox = self._tickets[ticket_id]["inbox"]
            waiting, inbox[side] = inbox[side], []
            return waiting

    def close(self, ticket_id: str) -> None:
        """The rep is done with it: delete the ticket and the summary it carries."""
        with self._lock:
            del self._tickets[ticket_id]

    def ticket_for(self, session_id: str) -> dict[str, str] | None:
        """Newest ticket id and status for one visitor session, for the visitor's page."""
        with self._lock:
            for ticket in reversed(self._tickets.values()):
                if ticket["payload"].get("session_id") == session_id:
                    return {"id": ticket["id"], "status": ticket["status"]}
        return None

    def snapshot(self) -> list[dict[str, Any]]:
        with self._lock:
            return [
                {k: copy.deepcopy(v) for k, v in t.items() if k != "inbox"}
                for t in self._tickets.values()
            ]
