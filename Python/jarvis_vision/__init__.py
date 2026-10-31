"""JARVIS vision: scene understanding and live monitoring/verification."""
from .domains import DOMAINS, Domain, LegoDomain, get_domain, lego_piece
from .models import (
    SCHEMA_VERSION,
    BuildSpec,
    Entity,
    EntityError,
    ErrorType,
    SceneState,
    Status,
    StepSpec,
    VerificationResult,
)
from .pipeline import MonitorPipeline
from .verifier import VerifierConfig, verify

__all__ = [
    "SCHEMA_VERSION", "BuildSpec", "Entity", "EntityError", "ErrorType", "SceneState",
    "Status", "StepSpec", "VerificationResult", "MonitorPipeline", "VerifierConfig", "verify",
    "Domain", "LegoDomain", "DOMAINS", "get_domain", "lego_piece",
]
