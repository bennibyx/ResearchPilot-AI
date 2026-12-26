"""Provider-independent interface for semantic evidence verification."""

from typing import Protocol

from researchpilot.research.semantic_verification import (
    SemanticVerification,
    SemanticVerificationRequest,
)


class SemanticVerifier(Protocol):
    """Contract for providers that assess claim-to-evidence support."""

    def verify(
        self,
        request: SemanticVerificationRequest,
    ) -> SemanticVerification:
        """Return a structured verdict for one isolated observation."""
        ...
