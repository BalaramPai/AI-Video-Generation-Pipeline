from __future__ import annotations

import math
from datetime import datetime, timezone
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


AnnotationType = Literal[
    "label",
    "arrow",
    "leader_line",
    "point",
    "marker",
    "bounding_box",
    "highlight",
    "numbered_callout",
]
AnnotationSource = Literal[
    "manual",
    "ai_generated",
    "imported",
    "system_generated",
]
ApprovalStatus = Literal["pending", "approved", "rejected"]
AssetType = Literal[
    "reference_image",
    "generated_image",
    "video_clip",
    "blender_model",
    "character",
    "object",
    "audio",
    "scene_asset",
    "other",
]
ObjectType = Literal[
    "character",
    "prop",
    "blender_object",
    "location",
    "generic",
]
VisionIdentityAssessment = Literal[
    "new_object",
    "likely_existing",
    "visually_similar",
    "uncertain",
]
IdentityAssessment = Literal[
    "new_object",
    "likely_existing",
    "visually_similar",
    "uncertain",
    "confirmed_existing",
]


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class NormalizedPoint(StrictModel):
    x: float = Field(ge=0, le=1)
    y: float = Field(ge=0, le=1)

    @field_validator("x", "y")
    @classmethod
    def finite_coordinate(cls, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError("Coordinates must be finite.")
        return value


class NormalizedBoundingBox(StrictModel):
    x: float = Field(ge=0, le=1)
    y: float = Field(ge=0, le=1)
    width: float = Field(gt=0, le=1)
    height: float = Field(gt=0, le=1)

    @field_validator("x", "y", "width", "height")
    @classmethod
    def finite_component(cls, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError("Bounding-box coordinates must be finite.")
        return value

    @model_validator(mode="after")
    def remains_inside_image(self) -> NormalizedBoundingBox:
        if self.x + self.width > 1 or self.y + self.height > 1:
            raise ValueError(
                "Bounding boxes must fit inside normalized image coordinates."
            )
        return self


class AnnotationStyle(StrictModel):
    line_color: str = "#FFD43B"
    text_color: str = "#FFFFFF"
    label_background: str = "#202020"
    line_width: int = Field(default=3, ge=1, le=20)
    font_size: int = Field(default=18, ge=8, le=96)
    arrowhead: bool = True
    fill_color: str = "#FFD43B40"

    @field_validator("line_color", "text_color", "label_background", "fill_color")
    @classmethod
    def valid_color(cls, value: str) -> str:
        normalized = value.strip()
        if len(normalized) not in {7, 9} or not normalized.startswith("#"):
            raise ValueError("Colors must use #RRGGBB or #RRGGBBAA format.")
        try:
            int(normalized[1:], 16)
        except ValueError as exc:
            raise ValueError("Colors must use hexadecimal digits.") from exc
        return normalized.upper()


class SuggestedRelationship(StrictModel):
    relation_type: str = Field(min_length=1, max_length=80)
    target_object_id: str | None = None
    target_label: str | None = None
    confidence: float = Field(ge=0, le=1)
    evidence: str = Field(default="", max_length=500)

    @model_validator(mode="after")
    def has_one_target(self) -> SuggestedRelationship:
        if (self.target_object_id is None) == (self.target_label is None):
            raise ValueError(
                "A suggested relationship must identify exactly one target."
            )
        return self


class VisualObjectSuggestion(StrictModel):
    label: str = Field(min_length=1, max_length=160)
    description: str = Field(default="", max_length=1000)
    object_category: str = Field(min_length=1, max_length=80)
    proposed_object_id: str | None = None
    identity_assessment: VisionIdentityAssessment = "uncertain"
    annotation_type: AnnotationType = "label"
    anchor_coordinates: NormalizedPoint | None = None
    label_coordinates: NormalizedPoint | None = None
    bounding_box: NormalizedBoundingBox | None = None
    confidence: float = Field(ge=0, le=1)
    evidence: str = Field(min_length=1, max_length=1000)
    suggested_relationships: tuple[SuggestedRelationship, ...] = ()

    @field_validator("label", "object_category", "evidence")
    @classmethod
    def non_blank_text(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Vision suggestion text must not be blank.")
        return value.strip()

    @field_validator("proposed_object_id")
    @classmethod
    def non_blank_proposed_id(cls, value: str | None) -> str | None:
        if value is not None and not value.strip():
            raise ValueError("Proposed object IDs must not be blank.")
        return value

    @model_validator(mode="after")
    def validate_identity_claim(self) -> VisualObjectSuggestion:
        if (
            self.identity_assessment == "likely_existing"
            and self.proposed_object_id is None
        ):
            raise ValueError(
                "A likely-existing match must identify its proposed object ID."
            )
        if (
            self.identity_assessment == "new_object"
            and self.proposed_object_id is not None
        ):
            raise ValueError(
                "A new-object suggestion cannot propose an existing object ID."
            )
        if (
            self.annotation_type == "bounding_box"
            and self.bounding_box is None
        ):
            raise ValueError(
                "Bounding-box suggestions require a bounding_box."
            )
        return self


class VisualAnalysisResult(StrictModel):
    image_hash: str = Field(min_length=64, max_length=64)
    provider: str = Field(min_length=1, max_length=80)
    model: str = Field(min_length=1, max_length=120)
    summary: str = Field(default="", max_length=2000)
    objects: tuple[VisualObjectSuggestion, ...] = Field(max_length=100)

    @field_validator("image_hash")
    @classmethod
    def valid_image_hash(cls, value: str) -> str:
        if any(character not in "0123456789abcdef" for character in value):
            raise ValueError("Image hashes must be lowercase SHA-256 hex.")
        return value


class VisualConsistencyFinding(StrictModel):
    category: Literal[
        "appearance_change",
        "missing_object",
        "possible_duplicate",
        "position_change",
        "style_change",
        "other",
    ]
    description: str = Field(min_length=1, max_length=1000)
    object_id: str | None = None
    confidence: float = Field(ge=0, le=1)
    evidence: str = Field(min_length=1, max_length=1000)
    suggestion_only: Literal[True] = True


class VisualComparisonResult(StrictModel):
    first_image_hash: str = Field(min_length=64, max_length=64)
    second_image_hash: str = Field(min_length=64, max_length=64)
    provider: str = Field(min_length=1, max_length=80)
    model: str = Field(min_length=1, max_length=120)
    summary: str = Field(default="", max_length=2000)
    findings: tuple[VisualConsistencyFinding, ...] = Field(max_length=100)

    @field_validator("first_image_hash", "second_image_hash")
    @classmethod
    def valid_image_hashes(cls, value: str) -> str:
        if any(character not in "0123456789abcdef" for character in value):
            raise ValueError("Image hashes must be lowercase SHA-256 hex.")
        return value


class VisualValidationObservation(StrictModel):
    category: Literal[
        "object_presence",
        "unexpected_object",
        "identity_mismatch",
        "appearance_change",
        "position_change",
        "orientation_change",
        "scene_state",
        "composition",
        "continuity",
        "other",
    ]
    object_id: str | None = None
    expected_condition: str = Field(default="", max_length=500)
    observed_condition: str = Field(min_length=1, max_length=1000)
    evidence_image_role: str = Field(min_length=1, max_length=120)
    timestamp_seconds: float | None = Field(default=None, ge=0)
    confidence: float = Field(ge=0, le=1)
    severity: Literal["INFO", "WARNING", "ERROR", "CRITICAL"] = "WARNING"
    explanation: str = Field(min_length=1, max_length=1000)
    recommended_action: Literal[
        "none",
        "review",
        "regenerate_reference",
        "regenerate_video",
        "regenerate_both",
    ] = "review"
    suggestion_only: Literal[True] = True

    @field_validator("timestamp_seconds", "confidence")
    @classmethod
    def finite_measurements(cls, value: float | None) -> float | None:
        if value is not None and not math.isfinite(value):
            raise ValueError("Validation measurements must be finite.")
        return value


class VisualValidationAnalysisResult(StrictModel):
    provider: str = Field(min_length=1, max_length=80)
    model: str = Field(min_length=1, max_length=120)
    summary: str = Field(default="", max_length=2000)
    findings: tuple[VisualValidationObservation, ...] = Field(max_length=100)


class VisualAnnotation(StrictModel):
    annotation_id: str = Field(default_factory=lambda: f"ann_{uuid4().hex}")
    asset_id: str
    asset_version: int | None = Field(default=None, ge=1)
    project_id: str
    scene_id: str | None = None
    object_id: str | None = None
    proposed_object_id: str | None = None
    object_category: str | None = None
    identity_assessment: IdentityAssessment | None = None
    label: str = Field(min_length=1, max_length=160)
    description: str = Field(default="", max_length=1000)
    evidence: str = Field(default="", max_length=1000)
    suggested_relationships: tuple[SuggestedRelationship, ...] = ()
    annotation_type: AnnotationType = "label"
    anchor_coordinates: NormalizedPoint | None = None
    label_coordinates: NormalizedPoint | None = None
    bounding_box: NormalizedBoundingBox | None = None
    leader_line: tuple[NormalizedPoint, ...] = ()
    coordinate_system: Literal["normalized"] = "normalized"
    style: AnnotationStyle = Field(default_factory=AnnotationStyle)
    source: AnnotationSource = "manual"
    analyzer_provider: str | None = None
    analyzer_model: str | None = None
    analysis_image_hash: str | None = Field(
        default=None,
        min_length=64,
        max_length=64,
    )
    confidence: float | None = Field(default=None, ge=0, le=1)
    approval_status: ApprovalStatus = "pending"
    reviewed_by: str | None = None
    reviewed_at: datetime | None = None
    version: int = Field(default=1, ge=1)
    created_at: datetime = Field(default_factory=utc_now)
    updated_at: datetime = Field(default_factory=utc_now)

    @field_validator("confidence")
    @classmethod
    def finite_confidence(cls, value: float | None) -> float | None:
        if value is not None and not math.isfinite(value):
            raise ValueError("Confidence must be finite.")
        return value

    @field_validator(
        "annotation_id",
        "asset_id",
        "project_id",
        "object_id",
        "proposed_object_id",
        "analyzer_provider",
        "analyzer_model",
        "reviewed_by",
    )
    @classmethod
    def non_empty_identifiers(cls, value: str | None) -> str | None:
        if value is not None and not value.strip():
            raise ValueError("Identifiers must not be empty.")
        return value

    @field_validator("label")
    @classmethod
    def non_blank_label(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Annotation labels must not be blank.")
        return value.strip()

    @model_validator(mode="after")
    def approved_annotation_has_anchor(self) -> VisualAnnotation:
        if self.approval_status == "approved" and not any(
            (
                self.anchor_coordinates,
                self.label_coordinates,
                self.bounding_box,
                self.leader_line,
            )
        ):
            raise ValueError(
                "An approved visual annotation must have image coordinates."
            )
        if self.annotation_type == "bounding_box" and self.bounding_box is None:
            raise ValueError(
                "Bounding-box annotations require a bounding_box."
            )
        return self

    @property
    def is_renderable(self) -> bool:
        return any(
            (
                self.anchor_coordinates,
                self.label_coordinates,
                self.bounding_box,
                self.leader_line,
            )
        )


class AssetRelationship(StrictModel):
    relation_type: str = Field(min_length=1, max_length=80)
    target_asset_id: str
    object_id: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class AssetVersion(StrictModel):
    asset_id: str = Field(default_factory=lambda: f"asset_{uuid4().hex}")
    project_id: str
    scene_ids: tuple[str, ...] = ()
    asset_type: AssetType
    name: str = Field(min_length=1, max_length=200)
    description: str = ""
    labels: tuple[str, ...] = ()
    tags: tuple[str, ...] = ()
    file_location: str | None = None
    content_hash: str | None = None
    version: int = Field(default=1, ge=1)
    generation_backend: str | None = None
    approval_status: ApprovalStatus = "pending"
    relationships: tuple[AssetRelationship, ...] = ()
    object_ids: tuple[str, ...] = ()
    logical_key: str | None = None
    is_stale: bool = False
    created_at: datetime = Field(default_factory=utc_now)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("asset_id", "project_id", "name")
    @classmethod
    def non_blank_field(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Asset identifiers and names must not be blank.")
        return value.strip()

    @field_validator("file_location")
    @classmethod
    def normalize_file_location(cls, value: str | None) -> str | None:
        return value.strip() if value is not None else None


class RegisteredObject(StrictModel):
    object_id: str
    project_id: str
    name: str = Field(min_length=1, max_length=200)
    description: str = ""
    object_type: ObjectType = "generic"
    aliases: tuple[str, ...] = ()
    tags: tuple[str, ...] = ()
    scene_ids: tuple[str, ...] = ()
    visual_specification: dict[str, Any] = Field(default_factory=dict)
    source: Literal["manual", "storyboard", "blender", "imported"] = "manual"
    status: Literal["active", "merged"] = "active"
    merged_into: str | None = None
    version: int = Field(default=1, ge=1)
    created_at: datetime = Field(default_factory=utc_now)
    updated_at: datetime = Field(default_factory=utc_now)

    @field_validator("object_id", "project_id", "name")
    @classmethod
    def non_blank_field(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Object identifiers and names must not be blank.")
        return value.strip()

    @model_validator(mode="after")
    def validate_merge_state(self) -> RegisteredObject:
        if self.status == "merged" and not self.merged_into:
            raise ValueError("Merged objects must identify their target object.")
        if self.status == "active" and self.merged_into is not None:
            raise ValueError("Active objects cannot have a merge target.")
        if self.merged_into == self.object_id:
            raise ValueError("An object cannot be merged into itself.")
        return self

