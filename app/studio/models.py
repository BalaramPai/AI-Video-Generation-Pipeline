from __future__ import annotations

from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class StudioModel(BaseModel):
    # Persisted documents tolerate unknown keys so newer files stay readable.
    model_config = ConfigDict(extra="ignore")


class ClipStatus(str, Enum):
    PENDING = "pending"
    GENERATING = "generating"
    GENERATED = "generated"
    APPROVED = "approved"
    NEEDS_CHANGES = "needs_changes"
    FAILED = "failed"


class GenerationStatus(str, Enum):
    QUEUED = "queued"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    INTERRUPTED = "interrupted"
    CANCELLED = "cancelled"


ACTIVE_GENERATION_STATUSES = frozenset(
    {GenerationStatus.QUEUED, GenerationStatus.RUNNING}
)


class ApprovalStatus(str, Enum):
    PENDING = "pending"
    APPROVED = "approved"
    REJECTED = "rejected"
    INVALIDATED = "invalidated"


class BackendSelection(StudioModel):
    mode: Literal["auto", "manual"] = "auto"
    backend_id: str | None = None
    # Runway model for the "runway" backend; None = recommended model.
    model_id: str | None = None


class ReferenceImage(StudioModel):
    path: str
    sha256: str
    filename: str
    width: int
    height: int
    uploaded_at: str


class ClipFlag(StudioModel):
    code: str
    message: str
    raised_at: str
    source_clip_id: str | None = None


class Generation(StudioModel):
    generation_id: str
    number: int
    request_id: str | None = None
    backend: str
    backend_mode: Literal["auto", "manual"] = "manual"
    provider_label: str = ""
    model: str | None = None
    mock: bool = False
    status: GenerationStatus = GenerationStatus.QUEUED
    prompt: str | None = None
    prompt_override: str | None = None
    settings: dict[str, Any] = Field(default_factory=dict)
    clip_fingerprint: str = ""
    created_at: str
    started_at: str | None = None
    finished_at: str | None = None
    workflow_id: str | None = None
    run_directory: str | None = None
    output_path: str | None = None
    output_sha256: str | None = None
    thumbnail_path: str | None = None
    media: dict[str, Any] | None = None
    error: str | None = None
    error_code: str | None = None
    approval_status: ApprovalStatus = ApprovalStatus.PENDING
    approval_decided_at: str | None = None
    approval_note: str = ""
    layers: list[dict[str, Any]] = Field(default_factory=list)
    validation: dict[str, Any] | None = None
    # Deterministic frame analysis of the produced clip (studio.quality).
    quality: dict[str, Any] | None = None
    cost: dict[str, Any] | None = None
    first_frame_source: str | None = None
    end_frame_used: bool = False
    continuity_source_generation_id: str | None = None
    paid_provider_confirmed: bool = False
    progress: dict[str, Any] = Field(default_factory=dict)
    events: list[dict[str, Any]] = Field(default_factory=list)


class Clip(StudioModel):
    clip_id: str
    scene_id: str
    name: str
    kind: Literal["original", "split", "merged"] = "original"
    source_scene_ids: list[str] = Field(default_factory=list)
    parent_clip_ids: list[str] = Field(default_factory=list)
    scene: dict[str, Any]
    scene_planning: dict[str, Any] = Field(default_factory=dict)
    original_scene: dict[str, Any] | None = None
    original_scene_planning: dict[str, Any] | None = None
    backend_selection: BackendSelection = Field(
        default_factory=BackendSelection
    )
    settings: dict[str, Any] = Field(default_factory=dict)
    reference_image: ReferenceImage | None = None
    # The approved end-state key frame. Sent as the last frame only to models
    # whose API accepts one (and only unless settings["use_end_frame"] is
    # False); for other models it is a review aid.
    end_frame_image: ReferenceImage | None = None
    flags: list[ClipFlag] = Field(default_factory=list)
    status: ClipStatus = ClipStatus.PENDING
    status_reason: str = ""
    generations: list[Generation] = Field(default_factory=list)
    approved_generation_id: str | None = None
    content_revision: int = 1
    updated_at: str = ""


class AudioAsset(StudioModel):
    path: str
    filename: str
    sha256: str
    duration_seconds: float
    codec: str | None = None
    uploaded_at: str


class ProjectAudio(StudioModel):
    music: AudioAsset | None = None
    voiceover: AudioAsset | None = None
    settings: dict[str, Any] = Field(default_factory=dict)


class CompilationRecord(StudioModel):
    compilation_id: str
    number: int
    status: Literal["queued", "running", "completed", "failed", "interrupted"] = (
        "queued"
    )
    created_at: str
    started_at: str | None = None
    finished_at: str | None = None
    clip_inputs: list[dict[str, Any]] = Field(default_factory=list)
    audio_inputs: dict[str, Any] = Field(default_factory=dict)
    directory: str | None = None
    output_path: str | None = None
    output_sha256: str | None = None
    report_path: str | None = None
    report: dict[str, Any] | None = None
    error: str | None = None
    stale: bool = False
    stale_reason: str = ""


class StoryboardInfo(StudioModel):
    source_filename: str
    sha256: str
    size_bytes: int
    uploaded_at: str
    title: str
    description: str
    video_type: str | None = None
    aspect_ratio: str
    visual_style: str
    declared_duration_seconds: int
    scene_count: int
    warnings: list[dict[str, Any]] = Field(default_factory=list)


REFERENCE_ACTIVE_STATUSES = frozenset({"queued", "running"})


class ReferenceVersion(StudioModel):
    """One immutable image in a reference slot's history."""

    version_id: str
    number: int
    request_id: str | None = None
    source: Literal["generated", "uploaded", "chained"] = "generated"
    provider: str
    provider_label: str = ""
    mock: bool = False
    status: Literal[
        "queued", "running", "completed", "failed", "interrupted", "cancelled"
    ] = "queued"
    prompt: str | None = None
    negative_prompt: str | None = None
    settings: dict[str, Any] = Field(default_factory=dict)
    created_at: str
    started_at: str | None = None
    finished_at: str | None = None
    path: str | None = None
    sha256: str | None = None
    width: int | None = None
    height: int | None = None
    filename: str | None = None
    error: str | None = None
    cost: dict[str, Any] | None = None
    paid_provider_confirmed: bool = False
    # Hash of the clip's scene content when the version was requested, so a
    # later breakdown edit can be shown as "scene changed since".
    scene_hash: str | None = None


class ReferenceSlot(StudioModel):
    """A visual reference the production needs, planned from storyboard data.

    ``first_frame`` slots feed the clip's existing first-frame input once a
    version is approved. ``end_state`` and ``subject`` slots are review and
    continuity aids; the current video integrations do not accept them.
    """

    slot_id: str
    kind: Literal["scene", "subject"]
    role: Literal["first_frame", "end_state", "subject"]
    clip_id: str | None = None
    scene_id: str | None = None
    subject_type: Literal["character", "prop", "location"] | None = None
    subject_id: str | None = None
    label: str
    purpose: str = ""
    required: bool = False
    related_clip_ids: list[str] = Field(default_factory=list)
    prompt_override: str | None = None
    negative_prompt_override: str | None = None
    provider: str | None = None
    versions: list[ReferenceVersion] = Field(default_factory=list)
    approved_version_id: str | None = None
    approved_at: str | None = None
    skipped: bool = False
    skip_reason: str = ""
    archived: bool = False
    archived_reason: str = ""
    created_at: str


class Project(StudioModel):
    schema_version: int = 1
    project_id: str
    name: str
    created_at: str
    updated_at: str
    revision: int = 0
    storyboard: StoryboardInfo | None = None
    # Everything from the storyboard except the scene list; scenes live in
    # ``clips`` once a breakdown exists.
    storyboard_shell: dict[str, Any] = Field(default_factory=dict)
    clips: list[Clip] = Field(default_factory=list)
    archived_clips: list[Clip] = Field(default_factory=list)
    compilations: list[CompilationRecord] = Field(default_factory=list)
    reference_slots: list[ReferenceSlot] = Field(default_factory=list)
    audio: ProjectAudio = Field(default_factory=ProjectAudio)
    history: list[dict[str, Any]] = Field(default_factory=list)
