"""Consent gate, append-only audit log, and anti-biometric/PII safeguards."""

from __future__ import annotations

import json
import re
import shutil
from collections.abc import Callable, Mapping
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field, field_validator

DEFAULT_AUDIT_DIR = Path(__file__).resolve().parent.parent / "audit" / "logs"

_UNSET: Any = object()
_SESSION_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")

FORBIDDEN_BIOMETRIC_KEYS: frozenset[str] = frozenset(
    {
        "voiceprint",
        "voice_id",
        "voice_embedding",
        "speaker_embedding",
        "speaker_vector",
        "face_embedding",
        "faceprint",
        "face_landmarks",
        "facial_landmarks",
        "facial_encoding",
        "biometric",
        "biometric_id",
        "iris_scan",
        "embedding",
    }
)

_PROHIBITED_PII_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),  # SSN pattern
)

_SCOPE_MAP: dict[str, frozenset[str]] = {
    "audio": frozenset({"audio"}),
    "video": frozenset({"video"}),
    "contact": frozenset({"contact", "personal_data"}),
    "transcript": frozenset({"transcript", "personal_data"}),
    "personal_data": frozenset({"personal_data", "contact", "transcript"}),
}


class ConsentRequiredError(PermissionError):
    """Raised when storing audio, video, or personal data without active consent."""


class BiometricCaptureForbiddenError(ValueError):
    """Raised on any attempt to collect, process, or store biometric identifiers."""


class ProhibitedPIIError(ValueError):
    """Raised when prohibited high-risk PII (e.g., SSN) is supplied."""


class ConsentStatus(StrEnum):
    """Lifecycle states for visitor media/data consent."""

    PENDING = "pending"
    GRANTED = "granted"
    DECLINED = "declined"
    REVOKED = "revoked"


class ConsentRecord(BaseModel):
    """Timestamped visitor consent record owned by ConsentGate."""

    session_id: str
    status: ConsentStatus = ConsentStatus.PENDING
    scope: tuple[str, ...] = Field(default_factory=tuple)
    recorded_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    granted_at: datetime | None = None
    reason: str | None = None

    @field_validator("recorded_at")
    @classmethod
    def validate_recorded_at_utc(cls, value: datetime) -> datetime:
        if value is None or value.tzinfo != UTC:
            raise ValueError("Consent record requires a timezone-aware UTC timestamp.")
        return value

    @field_validator("granted_at")
    @classmethod
    def validate_granted_at_utc(cls, value: datetime | None) -> datetime | None:
        if value is not None and value.tzinfo != UTC:
            raise ValueError("Consent granted_at requires a timezone-aware UTC timestamp.")
        return value

    @property
    def granted(self) -> bool:
        return self.status == ConsentStatus.GRANTED


def validate_session_id(session_id: str) -> str:
    """Reject empty or path-traversal session IDs."""
    if not _SESSION_ID_RE.match(session_id):
        raise ValueError(
            "session_id must be 1-64 characters matching [A-Za-z0-9_-] without path separators."
        )
    return session_id


def assert_no_biometrics(payload: Any) -> None:
    """Reject any biometric artifact name or nested key unconditionally (Rule 5)."""
    if isinstance(payload, str):
        normalized = payload.strip().lower()
        for term in FORBIDDEN_BIOMETRIC_KEYS:
            if term in normalized:
                raise BiometricCaptureForbiddenError(
                    f"Biometric capture is strictly prohibited: '{payload}'."
                )
        return

    if isinstance(payload, Mapping):
        for key, value in payload.items():
            assert_no_biometrics(str(key))
            assert_no_biometrics(value)
        return

    if isinstance(payload, (list, tuple, set, frozenset)):
        for item in payload:
            assert_no_biometrics(item)


def assert_no_prohibited_pii(payload: Any) -> None:
    """Reject prohibited sensitive identifiers such as SSNs."""
    if isinstance(payload, str):
        for pattern in _PROHIBITED_PII_PATTERNS:
            if pattern.search(payload):
                raise ProhibitedPIIError("Prohibited sensitive PII pattern detected.")
        return

    if isinstance(payload, Mapping):
        for value in payload.values():
            assert_no_prohibited_pii(value)
        return

    if isinstance(payload, (list, tuple, set, frozenset)):
        for item in payload:
            assert_no_prohibited_pii(item)


class ConsentGate:
    """Enforces timestamped, scoped consent before storage and logs non-PII audit events."""

    def __init__(
        self,
        session_id: str,
        log_dir: Path | None = None,
        on_revoke: Callable[[], None] | None = None,
        media_dir: Path | None = None,
    ) -> None:
        self.session_id = validate_session_id(session_id)
        self.log_dir = log_dir or DEFAULT_AUDIT_DIR
        self.media_dir = media_dir
        self._on_revoke = on_revoke
        self.record = ConsentRecord(session_id=self.session_id, status=ConsentStatus.PENDING)

    def bind_revoke_callback(self, callback: Callable[[], None]) -> None:
        """Register a session callback invoked to scrub personal data upon withdrawal."""
        self._on_revoke = callback

    def session_media_dir(self) -> Path:
        """Return the only directory where this session may store media files."""
        if self.media_dir is None:
            raise ValueError("ConsentGate has no media_dir; media storage is disabled.")
        return self.media_dir.resolve() / self.session_id

    def _audit_log_path(self) -> Path:
        base_dir = self.log_dir.resolve()
        candidate = (base_dir / f"{self.session_id}.consent.jsonl").resolve()
        if candidate.parent != base_dir:
            raise ValueError("Resolved consent audit path escapes log_dir.")
        return candidate

    def _append_audit_event(self, event: str, record: ConsentRecord) -> None:
        self.log_dir.mkdir(parents=True, exist_ok=True)
        log_path = self._audit_log_path()
        entry = {
            "event": event,
            "session_id": record.session_id,
            "status": record.status.value,
            "scope": list(record.scope),
            "timestamp": record.recorded_at.isoformat(),
            "granted_at": record.granted_at.isoformat() if record.granted_at else None,
            "reason": record.reason,
        }
        with log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(entry) + "\n")

    def record_consent(
        self,
        *,
        granted: bool,
        scope: list[str] | tuple[str, ...] = (),
        reason: str | None = None,
        timestamp: datetime | None = _UNSET,
    ) -> ConsentRecord:
        """Record the initial visitor consent decision once with a UTC timestamp."""
        if self.record.status != ConsentStatus.PENDING:
            raise ValueError("Consent has already been recorded for this session.")

        if timestamp is _UNSET:
            now_utc = datetime.now(UTC)
        elif timestamp is None or not isinstance(timestamp, datetime) or timestamp.tzinfo != UTC:
            raise ValueError("Consent record requires a timezone-aware UTC timestamp.")
        else:
            now_utc = timestamp

        normalized_scope = tuple(s.strip().lower() for s in scope if s.strip())
        for item in normalized_scope:
            assert_no_biometrics(item)
        if reason is not None:
            assert_no_biometrics(reason)
            assert_no_prohibited_pii(reason)

        status = ConsentStatus.GRANTED if granted else ConsentStatus.DECLINED
        self.record = ConsentRecord(
            session_id=self.session_id,
            status=status,
            scope=normalized_scope if granted else (),
            recorded_at=now_utc,
            granted_at=now_utc if granted else None,
            reason=reason,
        )
        event_name = "consent_granted" if granted else "consent_declined"
        self._append_audit_event(event_name, self.record)
        return self.record

    def revoke_consent(self, *, reason: str | None = None) -> ConsentRecord:
        """Revoke consent mid-session and trigger scrubbing of persisted personal state."""
        if reason is not None:
            assert_no_biometrics(reason)
            assert_no_prohibited_pii(reason)

        now_utc = datetime.now(UTC)
        self.record = ConsentRecord(
            session_id=self.session_id,
            status=ConsentStatus.REVOKED,
            scope=(),
            recorded_at=now_utc,
            granted_at=None,
            reason=reason,
        )
        self._append_audit_event("consent_revoked", self.record)
        try:
            if self._on_revoke is not None:
                self._on_revoke()
        finally:
            self.delete_session_media()
        return self.record

    def delete_session_media(self) -> None:
        """Delete this session's media directory; failures raise so media is never kept silently."""
        if self.media_dir is not None and self.session_media_dir().exists():
            shutil.rmtree(self.session_media_dir())

    def is_granted(self) -> bool:
        """Return True only when consent is currently granted with a valid UTC timestamp."""
        return (
            self.record.status == ConsentStatus.GRANTED
            and self.record.granted_at is not None
            and self.record.granted_at.tzinfo == UTC
        )

    def is_scope_allowed(self, artifact_type: str) -> bool:
        """Return True when consent is active and explicitly covers artifact_type."""
        if not self.is_granted():
            return False
        accepted = _SCOPE_MAP.get(artifact_type.strip().lower(), frozenset({artifact_type.lower()}))
        return any(item in accepted for item in self.record.scope)

    def require_storage_consent(self, artifact_type: str) -> datetime:
        """Verify biometrics are excluded, scope matches, and timestamp precedes storage."""
        assert_no_biometrics(artifact_type)
        if not self.is_granted():
            raise ConsentRequiredError(
                f"Cannot store '{artifact_type}' without active recorded consent."
            )
        if not self.is_scope_allowed(artifact_type):
            raise ConsentRequiredError(
                f"Active consent scope {list(self.record.scope)} does not permit '{artifact_type}'."
            )
        now_utc = datetime.now(UTC)
        assert self.record.granted_at is not None
        if now_utc < self.record.granted_at:
            raise ConsentRequiredError("Storage timestamp cannot precede consent timestamp.")
        return now_utc
