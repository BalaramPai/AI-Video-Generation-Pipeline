from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any
from uuid import uuid4

from app.video.pipeline import _write_run_manifest
from app.workflow.models import (
    SceneWorkflowEvent,
    SceneWorkflowStatus,
    WorkflowEvent,
    WorkflowState,
    WorkflowStatus,
)


_WORKFLOW_TRANSITIONS: dict[WorkflowStatus, frozenset[WorkflowStatus]] = {
    WorkflowStatus.CREATED: frozenset(
        {WorkflowStatus.PLANNING, WorkflowStatus.CANCELLED}
    ),
    WorkflowStatus.PLANNING: frozenset(
        {
            WorkflowStatus.REFERENCES_PENDING,
            WorkflowStatus.AWAITING_APPROVAL,
            WorkflowStatus.READY,
            WorkflowStatus.FAILED,
            WorkflowStatus.CANCELLED,
        }
    ),
    WorkflowStatus.REFERENCES_PENDING: frozenset(
        {
            WorkflowStatus.AWAITING_APPROVAL,
            WorkflowStatus.READY,
            WorkflowStatus.FAILED,
            WorkflowStatus.CANCELLED,
        }
    ),
    WorkflowStatus.AWAITING_APPROVAL: frozenset(
        {WorkflowStatus.READY, WorkflowStatus.FAILED, WorkflowStatus.CANCELLED}
    ),
    WorkflowStatus.READY: frozenset(
        {
            WorkflowStatus.EXECUTING,
            WorkflowStatus.REGENERATION_REQUESTED,
            WorkflowStatus.CANCELLED,
        }
    ),
    WorkflowStatus.EXECUTING: frozenset(
        {
            WorkflowStatus.VALIDATING,
            WorkflowStatus.REQUIRES_REVIEW,
            WorkflowStatus.COMPOSING,
            WorkflowStatus.COMPLETED,
            WorkflowStatus.FAILED,
            WorkflowStatus.CANCELLED,
        }
    ),
    WorkflowStatus.VALIDATING: frozenset(
        {
            WorkflowStatus.REQUIRES_REVIEW,
            WorkflowStatus.COMPOSING,
            WorkflowStatus.FAILED,
            WorkflowStatus.CANCELLED,
        }
    ),
    WorkflowStatus.REQUIRES_REVIEW: frozenset(
        {
            WorkflowStatus.REGENERATION_REQUESTED,
            WorkflowStatus.COMPOSING,
            WorkflowStatus.READY,
            WorkflowStatus.COMPLETED,
            WorkflowStatus.FAILED,
            WorkflowStatus.CANCELLED,
        }
    ),
    WorkflowStatus.REGENERATION_REQUESTED: frozenset(
        {
            WorkflowStatus.READY,
            WorkflowStatus.EXECUTING,
            WorkflowStatus.FAILED,
            WorkflowStatus.CANCELLED,
        }
    ),
    WorkflowStatus.COMPOSING: frozenset(
        {
            WorkflowStatus.COMPLETED,
            WorkflowStatus.REQUIRES_REVIEW,
            WorkflowStatus.FAILED,
            WorkflowStatus.CANCELLED,
        }
    ),
    WorkflowStatus.COMPLETED: frozenset(
        {WorkflowStatus.REGENERATION_REQUESTED}
    ),
    WorkflowStatus.FAILED: frozenset(
        {
            WorkflowStatus.READY,
            WorkflowStatus.REGENERATION_REQUESTED,
            WorkflowStatus.CANCELLED,
        }
    ),
    WorkflowStatus.CANCELLED: frozenset(
        {WorkflowStatus.READY}
    ),
}

_SCENE_TRANSITIONS: dict[
    SceneWorkflowStatus,
    frozenset[SceneWorkflowStatus],
] = {
    SceneWorkflowStatus.PENDING: frozenset(
        {
            SceneWorkflowStatus.READY,
            SceneWorkflowStatus.EXECUTING,
            SceneWorkflowStatus.CANCELLED,
            SceneWorkflowStatus.SKIPPED,
        }
    ),
    SceneWorkflowStatus.READY: frozenset(
        {SceneWorkflowStatus.EXECUTING, SceneWorkflowStatus.CANCELLED}
    ),
    SceneWorkflowStatus.EXECUTING: frozenset(
        {
            SceneWorkflowStatus.VALIDATING,
            SceneWorkflowStatus.COMPLETED,
            SceneWorkflowStatus.FAILED,
            SceneWorkflowStatus.CANCELLED,
        }
    ),
    SceneWorkflowStatus.VALIDATING: frozenset(
        {
            SceneWorkflowStatus.COMPLETED,
            SceneWorkflowStatus.REQUIRES_REVIEW,
            SceneWorkflowStatus.FAILED,
            SceneWorkflowStatus.CANCELLED,
        }
    ),
    SceneWorkflowStatus.REQUIRES_REVIEW: frozenset(
        {
            SceneWorkflowStatus.REGENERATION_REQUESTED,
            SceneWorkflowStatus.READY,
            SceneWorkflowStatus.COMPLETED,
            SceneWorkflowStatus.CANCELLED,
        }
    ),
    SceneWorkflowStatus.REGENERATION_REQUESTED: frozenset(
        {
            SceneWorkflowStatus.READY,
            SceneWorkflowStatus.EXECUTING,
            SceneWorkflowStatus.FAILED,
        }
    ),
    SceneWorkflowStatus.COMPLETED: frozenset(
        {
            SceneWorkflowStatus.REGENERATION_REQUESTED,
            SceneWorkflowStatus.REQUIRES_REVIEW,
            SceneWorkflowStatus.SKIPPED,
        }
    ),
    SceneWorkflowStatus.FAILED: frozenset(
        {
            SceneWorkflowStatus.READY,
            SceneWorkflowStatus.EXECUTING,
            SceneWorkflowStatus.CANCELLED,
        }
    ),
    SceneWorkflowStatus.CANCELLED: frozenset(
        {SceneWorkflowStatus.READY}
    ),
    SceneWorkflowStatus.SKIPPED: frozenset(),
}


def new_workflow_id() -> str:
    return f"workflow_{uuid4().hex}"


def transition_workflow(
    state: WorkflowState,
    target: WorkflowStatus,
    *,
    actor: str = "system",
    reason: str = "",
) -> None:
    if target == state.status:
        return
    if target not in _WORKFLOW_TRANSITIONS[state.status]:
        raise ValueError(
            f"Invalid workflow transition {state.status.value} -> "
            f"{target.value}."
        )
    state.status = target
    state.history.append(
        WorkflowEvent(
            status=target,
            actor=actor,
            reason=reason,
        )
    )


def transition_scene(
    state: WorkflowState,
    scene_id: str,
    target: SceneWorkflowStatus,
    *,
    reason: str = "",
) -> None:
    current = state.scene_states.get(scene_id)
    if current is None:
        raise ValueError(f"Unknown workflow scene {scene_id!r}.")
    if target == current:
        return
    if target not in _SCENE_TRANSITIONS[current]:
        raise ValueError(
            f"Invalid scene transition for {scene_id}: "
            f"{current.value} -> {target.value}."
        )
    state.scene_states[scene_id] = target
    history = state.scene_history.setdefault(scene_id, [])
    history.append(
        SceneWorkflowEvent(
            status=target,
            reason=reason,
            attempt=sum(
                item.status == SceneWorkflowStatus.EXECUTING
                for item in history
            )
            + (1 if target == SceneWorkflowStatus.EXECUTING else 0),
        )
    )


def workflow_state_path(output_root: str | Path, workflow_id: str) -> Path:
    if not re.fullmatch(r"workflow_[A-Za-z0-9_-]+", workflow_id):
        raise ValueError("Invalid workflow ID.")
    return (
        Path(output_root).expanduser().resolve()
        / "workflows"
        / workflow_id
        / "workflow.json"
    )


def save_workflow_state(state: WorkflowState) -> None:
    state_path = Path(state.state_path).expanduser().resolve()
    _write_run_manifest(
        state_path,
        state.model_dump(mode="json"),
    )


def load_workflow_state(
    output_root: str | Path,
    workflow_id: str,
) -> WorkflowState:
    path = workflow_state_path(output_root, workflow_id)
    if not path.is_file():
        raise FileNotFoundError(f"Workflow state was not found: {path}")
    try:
        raw: Any = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Workflow state is invalid JSON: {path}") from exc
    return WorkflowState.model_validate(raw)


def store_storyboard_snapshot(
    output_root: str | Path,
    workflow_id: str,
    storyboard_json: str,
) -> Path:
    path = workflow_state_path(output_root, workflow_id).parent / "storyboard.json"
    path.parent.mkdir(parents=True, exist_ok=False)
    with path.open("x", encoding="utf-8", newline="\n") as snapshot:
        snapshot.write(storyboard_json)
    return path
