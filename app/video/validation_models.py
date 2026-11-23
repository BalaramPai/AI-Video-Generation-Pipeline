from __future__ import annotations

import math
from datetime import datetime, timezone
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, field_validator


ValidationMode = Literal["manual", "deterministic", "ai", "both"]
ValidationStatus = Literal[
    "validated",
    "validated_with_warnings",
    "requires_review",
    "failed_validation",
    "not_validated",
]
ValidationSeverity = Literal["INFO", "WARNING", "ERROR", "CRITICAL"]
ValidationReviewStatus = Literal[
    "pending",
    "approved",
    "dismissed",
    "intentional",
    "resolved",
]
RegenerationAction = Literal[
    "none",
    "review",
    "regenerate_reference",
    "regenerate_video",
    "regenerate_both",
]


class ValidationModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ValidationEvidenceImage(ValidationModel):
    sample_id: str = Field(default_factory=lambda: f"evidence_{uuid4().hex}")
    role: str = Field(min_length=1, max_length=160)
    source_kind: Literal["video_frame", "image"]
    source_path: str
    source_sha256: str = Field(min_length=64, max_length=64)
    timestamp_seconds: float | None = Field(default=None, ge=0)
    frame_number: int | None = Field(default=None, ge=0)
    sampling_configuration: dict[str, Any] = Field(default_factory=dict)
    image_path: str
    sha256: str = Field(min_length=64, max_length=64)
    width: int = Field(gt=0)
    height: int = Field(gt=0)

    @field_validator("timestamp_seconds")
    @classmethod
    def finite_timestamp(cls, value: float | None) -> float | None:
        if value is not None and not math.isfinite(value):
            raise ValueError("Evidence timestamps must be finite.")
        return value


class ValidationReviewEvent(ValidationModel):
    decision: ValidationReviewStatus
    reviewer: str = Field(min_length=1, max_length=120)
    reason: str = Field(min_length=1, max_length=1000)
    decided_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc)
    )


class ValidationRecommendation(ValidationModel):
    action: RegenerationAction = "review"
    reason: str = ""
    affected_downstream_scene_ids: tuple[str, ...] = ()
    request_status: Literal["not_requested", "requested"] = "not_requested"
    requested_by: str | None = None
    requested_at: datetime | None = None


class ValidationFinding(ValidationModel):
    finding_id: str = Field(default_factory=lambda: f"finding_{uuid4().hex}")
    validation_id: str
    run_id: str
    scene_id: str
    object_id: str | None = None
    category: str = Field(min_length=1, max_length=80)
    source: Literal["deterministic", "ai"]
    expected_condition: str = Field(default="", max_length=1000)
    observed_condition: str = Field(min_length=1, max_length=1500)
    evidence_frame_ids: tuple[str, ...] = ()
    evidence_image_role: str | None = None
    timestamp_seconds: float | None = Field(default=None, ge=0)
    frame_number: int | None = Field(default=None, ge=0)
    confidence: float | None = Field(default=None, ge=0, le=1)
    severity: ValidationSeverity
    explanation: str = Field(min_length=1, max_length=2000)
    recommended_action: RegenerationAction = "review"
    affected_downstream_scene_ids: tuple[str, ...] = ()
    review_status: ValidationReviewStatus = "pending"
    reviewed_by: str | None = None
    review_history: tuple[ValidationReviewEvent, ...] = ()
    recommendation: ValidationRecommendation = Field(
        default_factory=ValidationRecommendation
    )

    @field_validator("timestamp_seconds", "confidence")
    @classmethod
    def finite_measurements(cls, value: float | None) -> float | None:
        if value is not None and not math.isfinite(value):
            raise ValueError("Validation measurements must be finite.")
        return value


class SceneValidationResult(ValidationModel):
    scene_id: str
    status: ValidationStatus
    finding_ids: tuple[str, ...] = ()
    sampled_frame_ids: tuple[str, ...] = ()
    skipped_checks: tuple[str, ...] = ()


class RunValidationResult(ValidationModel):
    validation_id: str = Field(default_factory=lambda: f"validation_{uuid4().hex}")
    run_id: str
    mode: ValidationMode
    status: ValidationStatus
    created_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc)
    )
    configuration: dict[str, Any] = Field(default_factory=dict)
    analyzer_provider: str | None = None
    analyzer_model: str | None = None
    scenes: dict[str, SceneValidationResult]
    findings: tuple[ValidationFinding, ...] = ()
    sampled_frames: tuple[ValidationEvidenceImage, ...] = ()
    error: str | None = None
