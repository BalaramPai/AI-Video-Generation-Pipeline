from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from app.video.scene_spec import SceneSpecification


class WorkflowStatus(str, Enum):
    CREATED = "CREATED"
    PLANNING = "PLANNING"
    REFERENCES_PENDING = "REFERENCES_PENDING"
    AWAITING_APPROVAL = "AWAITING_APPROVAL"
    READY = "READY"
    EXECUTING = "EXECUTING"
    VALIDATING = "VALIDATING"
    REQUIRES_REVIEW = "REQUIRES_REVIEW"
    REGENERATION_REQUESTED = "REGENERATION_REQUESTED"
    COMPOSING = "COMPOSING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"


class SceneWorkflowStatus(str, Enum):
    PENDING = "PENDING"
    READY = "READY"
    EXECUTING = "EXECUTING"
    VALIDATING = "VALIDATING"
    REQUIRES_REVIEW = "REQUIRES_REVIEW"
    REGENERATION_REQUESTED = "REGENERATION_REQUESTED"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"
    SKIPPED = "SKIPPED"


class WorkflowModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class WorkflowEvent(WorkflowModel):
    status: WorkflowStatus
    timestamp: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc)
    )
    actor: str = "system"
    reason: str = ""


class SceneWorkflowEvent(WorkflowModel):
    status: SceneWorkflowStatus
    timestamp: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc)
    )
    reason: str = ""
    attempt: int = 0


class WorkflowApproval(WorkflowModel):
    status: str = "pending"
    reviewer: str | None = None
    reason: str | None = None
    decided_at: datetime | None = None


class WorkflowIssue(WorkflowModel):
    severity: str
    code: str
    message: str
    scene_id: str | None = None
    action_id: str | None = None
    entity_id: str | None = None
    unsupported_requirements: list[str] = Field(default_factory=list)


class WorkflowLayerPlan(WorkflowModel):
    layer_id: str
    layer_type: str
    role: str
    backend_id: str
    backend_capabilities: list[str] = Field(default_factory=list)
    backend_reason: str
    backend_alternatives: list[str] = Field(default_factory=list)
    cost_estimate: dict[str, Any] = Field(default_factory=dict)
    z_order: int
    start_time_seconds: float
    end_time_seconds: float | None = None
    duration_seconds: float | None = None
    resolution: tuple[int, int] | None = None
    source_uri: str | None = None
    input_references: list[str] = Field(default_factory=list)
    dependencies: list[str] = Field(default_factory=list)
    expected_output: str | None = None


class WorkflowScenePlan(WorkflowModel):
    scene_id: str
    backend_id: str | None = None
    backend_capabilities: list[str] = Field(default_factory=list)
    required_capabilities: list[str] = Field(default_factory=list)
    backend_reason: str = ""
    backend_alternatives: list[str] = Field(default_factory=list)
    auxiliary_routes: dict[str, Any] = Field(default_factory=dict)
    unsupported_requirements: list[str] = Field(default_factory=list)
    cost_estimate: dict[str, Any] = Field(default_factory=dict)
    production_requirements: dict[str, Any] = Field(default_factory=dict)
    reference_assets: list[dict[str, Any]] = Field(default_factory=list)
    object_ids: list[str] = Field(default_factory=list)
    dependencies: list[str] = Field(default_factory=list)
    expected_outputs: list[str] = Field(default_factory=list)
    validation_steps: list[str] = Field(default_factory=list)
    approval_requirements: list[str] = Field(default_factory=list)
    estimated_steps: list[str] = Field(default_factory=list)
    configuration: dict[str, Any] = Field(default_factory=dict)
    scene_specification: SceneSpecification | None = None
    layers: list[WorkflowLayerPlan] = Field(default_factory=list)
    issues: list[WorkflowIssue] = Field(default_factory=list)


class WorkflowPlan(WorkflowModel):
    created_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc)
    )
    storyboard_sha256: str
    storyboard_path: str
    output_root: str
    run_directory: str
    video_provider: str
    image_provider: str
    backend_catalog: list[dict[str, Any]] = Field(default_factory=list)
    scenes: list[WorkflowScenePlan]
    preflight_issues: list[WorkflowIssue] = Field(default_factory=list)
    approval_requirements: list[str] = Field(default_factory=list)
    connectivity_checks: dict[str, str] = Field(default_factory=dict)
    can_execute: bool = False


class WorkflowState(WorkflowModel):
    schema_version: int = 1
    workflow_id: str
    run_id: str
    status: WorkflowStatus = WorkflowStatus.CREATED
    storyboard_snapshot: str
    storyboard_sha256: str
    output_root: str
    run_directory: str | None = None
    state_path: str
    plan: WorkflowPlan
    plan_approval: WorkflowApproval = Field(default_factory=WorkflowApproval)
    final_approval: WorkflowApproval = Field(default_factory=WorkflowApproval)
    scene_states: dict[str, SceneWorkflowStatus]
    scene_history: dict[str, list[SceneWorkflowEvent]]
    history: list[WorkflowEvent] = Field(default_factory=list)
    policy: dict[str, Any] = Field(default_factory=dict)
    error: str | None = None
    cancellation_requested: bool = False
    report_path: str | None = None


class WorkflowRunOverview(WorkflowModel):
    run_id: str
    workflow_status: WorkflowStatus | None = None
    workflow: dict[str, Any] | None = None
    manifest_status: str | None = None
    scenes: list[dict[str, Any]]
    references: list[dict[str, Any]]
    annotations: dict[str, int]
    validation: dict[str, Any]
    regeneration_requests: list[dict[str, Any]]
    costs: dict[str, Any]
    failures: list[dict[str, Any]]
    final_composition: dict[str, Any] | None = None
