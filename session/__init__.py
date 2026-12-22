"""Session state and consent management package."""

from session.consent import (
    BiometricCaptureForbiddenError,
    ConsentGate,
    ConsentRecord,
    ConsentRequiredError,
    ConsentStatus,
    ProhibitedPIIError,
    assert_no_biometrics,
    assert_no_prohibited_pii,
)
from session.state import (
    BudgetState,
    SessionState,
    VehicleInterest,
    validate_ai_identity_reply,
)

__all__ = [
    "BiometricCaptureForbiddenError",
    "BudgetState",
    "ConsentGate",
    "ConsentRecord",
    "ConsentRequiredError",
    "ConsentStatus",
    "ProhibitedPIIError",
    "SessionState",
    "VehicleInterest",
    "assert_no_biometrics",
    "assert_no_prohibited_pii",
    "validate_ai_identity_reply",
]
