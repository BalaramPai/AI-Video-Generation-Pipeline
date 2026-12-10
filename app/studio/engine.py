"""Adapter between studio clips and the existing workflow engine.

Each generation attempt is one ordinary workflow (plan -> approve -> execute)
over a single-scene storyboard, written into its own directory inside the
project workspace. Nothing here routes, renders, validates or composes video
itself: those steps are the existing ``WorkflowCoordinator`` pipeline.
"""
from __future__ import annotations

import json
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from app.storyboard.models import Storyboard
from app.studio.errors import StudioError
from app.video.pipeline import CompositionApprovalRequired
from app.workflow.models import WorkflowPlan, WorkflowStatus
from app.workflow.orchestrator import WorkflowCoordinator
from app.workflow.state import (
    load_workflow_state,
    save_workflow_state,
    transition_scene,
    transition_workflow,
)


EventSink = Callable[[str, dict[str, Any]], None]
_NOOP: EventSink = lambda _event, _data: None

_IMAGE_ISSUE_MARKERS = ("image generation", "Stable Diffusion")


class EngineBlocked(StudioError):
    def __init__(self, message: str, issues: list[dict[str, Any]]) -> None:
        super().__init__(
            "generation_blocked",
            message,
            status=422,
            details={"issues": issues},
        )


@dataclass
class EngineRequest:
    storyboard: Storyboard
    scene_id: str
    # ``None`` leaves routing to the storyboard's own layer/route plan.
    backend_id: str | None
    generation_dir: Path
    reference_image: Path | None = None
    allow_provider_calls: bool = False
    approve_initial_frame: bool = False
    # False when a reference, rendered or continuity frame is the first frame,
    # so an image-generation prompt is never compiled or length-checked.
    image_prompts_required: bool = True
    on_event: EventSink = _NOOP
    resume_workflow_id: str | None = None


@dataclass
class EngineResult:
    workflow_id: str
    run_directory: Path
    video_path: Path
    manifest: dict[str, Any]
    plan: dict[str, Any]
    scene_record: dict[str, Any]
    validation: dict[str, Any] | None = None
    validation_requires_review: bool = False
    warnings: list[str] = field(default_factory=list)


class _ObservedCoordinator(WorkflowCoordinator):
    """Coordinator that reports the pipeline's own stage checkpoints."""

    def __init__(self, *args: Any, sink: EventSink = _NOOP, **kwargs: Any):
        super().__init__(*args, **kwargs)
        self._sink = sink

    def _phase_callback(self, state, event, scene_id):  # noqa: ANN001
        super()._phase_callback(state, event, scene_id)
        self._sink(event, {"scene_id": scene_id})


def summarize_plan(plan: WorkflowPlan, scene_id: str) -> dict[str, Any]:
    scene_plan = next(
        (item for item in plan.scenes if item.scene_id == scene_id), None
    )
    issues = [
        {
            "severity": issue.severity,
            "code": issue.code,
            "message": issue.message,
            "unsupported_requirements": list(issue.unsupported_requirements),
        }
        for issue in plan.preflight_issues
        if issue.scene_id in (None, scene_id)
        or str(issue.scene_id).startswith(f"{scene_id}/")
    ]
    summary: dict[str, Any] = {
        "can_execute": plan.can_execute,
        "issues": issues,
        "backend_catalog": [
            {
                "backend_id": item.get("backend_id"),
                "backend_type": item.get("backend_type"),
                "available": item.get("available", True),
                "unavailable_reason": item.get("unavailable_reason"),
            }
            for item in plan.backend_catalog
        ],
        "approval_requirements": list(plan.approval_requirements),
        "video_provider_setting": plan.video_provider,
        "image_provider_setting": plan.image_provider,
    }
    if scene_plan is None:
        summary.update(backend_id=None, layers=[])
        return summary
    requirements = scene_plan.production_requirements
    summary.update(
        backend_id=scene_plan.backend_id,
        backend_reason=scene_plan.backend_reason,
        backend_alternatives=list(scene_plan.backend_alternatives),
        required_capabilities=list(scene_plan.required_capabilities),
        unsupported_requirements=list(scene_plan.unsupported_requirements),
        cost_estimate=dict(scene_plan.cost_estimate),
        image_generation=requirements.get("image_generation", {}),
        video_generation=requirements.get("video_generation", {}),
        render=requirements.get("render", {}),
        hybrid=requirements.get("hybrid_composition", {}),
        layers=[
            {
                "layer_id": layer.layer_id,
                "layer_type": layer.layer_type,
                "role": layer.role,
                "backend_id": layer.backend_id,
                "backend_reason": layer.backend_reason,
                "required_capabilities": list(layer.backend_capabilities),
                "input_references": list(layer.input_references),
                "dependencies": list(layer.dependencies),
                "start_time_seconds": layer.start_time_seconds,
                "end_time_seconds": layer.end_time_seconds,
                "cost_estimate": dict(layer.cost_estimate),
                "source_uri": layer.source_uri,
            }
            for layer in scene_plan.layers
        ],
    )
    return summary


class WorkflowEngine:
    def __init__(self, *, validation_mode: str | None = "deterministic"):
        self.validation_mode = validation_mode

    # -- offline planning --------------------------------------------------

    def preview_plan(
        self,
        storyboard: Storyboard,
        scene_id: str,
        *,
        backend_id: str | None,
        first_frame_is_supplied: bool,
    ) -> dict[str, Any]:
        """Plan without writing to the project or contacting any provider."""
        with tempfile.TemporaryDirectory(prefix="studio-plan-") as scratch:
            coordinator = WorkflowCoordinator(scratch)
            state = coordinator.plan(
                storyboard,
                backend_overrides=(
                    {scene_id: backend_id} if backend_id else None
                ),
                policy={
                    "validation_mode": self.validation_mode,
                    "image_prompts_required": not first_frame_is_supplied,
                },
            )
            summary = summarize_plan(state.plan, scene_id)
        if first_frame_is_supplied:
            # A supplied first frame replaces the image-generation step, so
            # image-provider findings do not apply to this clip.
            summary["issues"] = [
                issue
                for issue in summary["issues"]
                if not (
                    issue["code"] in {"missing_credential", "missing_dependency"}
                    and any(m in issue["message"] for m in _IMAGE_ISSUE_MARKERS)
                )
            ]
            summary["can_execute"] = not any(
                issue["severity"] == "error" for issue in summary["issues"]
            )
        return summary

    # -- execution -----------------------------------------------------------

    def run(self, request: EngineRequest) -> EngineResult:
        sink = request.on_event
        request.generation_dir.mkdir(parents=True, exist_ok=True)
        coordinator = _ObservedCoordinator(
            request.generation_dir, sink=sink
        )
        if request.resume_workflow_id:
            workflow_id = request.resume_workflow_id
            self._prepare_resume(coordinator, workflow_id)
            sink("resuming", {"workflow_id": workflow_id})
        else:
            workflow_id = self._plan_and_approve(request, coordinator)
        state = coordinator.load(workflow_id)
        validation_requires_review = False
        warnings: list[str] = []
        try:
            output = coordinator.execute(
                workflow_id,
                allow_provider_calls=request.allow_provider_calls,
                initial_image_approval_callback=(
                    (lambda _scene, _path: True)
                    if request.approve_initial_frame
                    else None
                ),
                paid_image_approval_callback=(
                    lambda *_args: request.allow_provider_calls
                ),
                resume=bool(request.resume_workflow_id),
                validation_mode=self.validation_mode,
            )
        except CompositionApprovalRequired as exc:
            validation_requires_review = True
            warnings.append(str(exc))
            output = None
        run_directory = Path(
            coordinator.load(workflow_id).run_directory or state.plan.run_directory
        )
        manifest = json.loads(
            (run_directory / "generation_manifest.json").read_text(
                encoding="utf-8"
            )
        )
        record = manifest["scenes"][request.scene_id]
        video = record.get("active_video_path") or record.get(
            "returned_video_clip"
        )
        if record.get("status") != "completed" or not video:
            raise StudioError(
                "generation_incomplete",
                "The workflow finished without recording a completed clip "
                f"(scene status: {record.get('status')}).",
                status=500,
            )
        video_path = Path(video)
        if not video_path.is_file():
            raise StudioError(
                "artifact_missing",
                f"The workflow recorded a clip that does not exist: {video_path}",
                status=500,
            )
        del output
        return EngineResult(
            workflow_id=workflow_id,
            run_directory=run_directory,
            video_path=video_path,
            manifest=manifest,
            plan=summarize_plan(state.plan, request.scene_id),
            scene_record=record,
            validation=manifest.get("validation"),
            validation_requires_review=validation_requires_review,
            warnings=warnings,
        )

    def _plan_and_approve(
        self,
        request: EngineRequest,
        coordinator: WorkflowCoordinator,
    ) -> str:
        reference_run: Path | None = None
        if request.reference_image is not None:
            from app.video.reference_pipeline import (
                prepare_scene_reference_run,
            )

            reference_run = prepare_scene_reference_run(
                request.storyboard,
                output_dir=request.generation_dir / "reference",
                imported_reference_images={
                    request.scene_id: request.reference_image
                },
                image_review_callback=lambda _scene, _path: True,
                image_prompts_required=False,
            )
        state = coordinator.plan(
            request.storyboard,
            backend_overrides=(
                {request.scene_id: request.backend_id}
                if request.backend_id
                else None
            ),
            reference_run_directory=reference_run,
            policy={
                "validation_mode": self.validation_mode,
                "image_prompts_required": request.image_prompts_required,
            },
        )
        request.on_event("planned", {"workflow_id": state.workflow_id})
        if not state.plan.can_execute:
            issues = [
                {
                    "severity": issue.severity,
                    "code": issue.code,
                    "message": issue.message,
                }
                for issue in state.plan.preflight_issues
                if issue.severity == "error"
            ]
            raise EngineBlocked(
                "The workflow plan has blocking issues: "
                + "; ".join(item["message"] for item in issues[:3]),
                issues,
            )
        coordinator.approve_plan(
            state.workflow_id,
            reviewer="studio-user",
            reason="Explicit Generate action in the studio UI.",
        )
        return state.workflow_id

    def _prepare_resume(
        self,
        coordinator: WorkflowCoordinator,
        workflow_id: str,
    ) -> None:
        state = coordinator.load(workflow_id)
        if state.status in {
            WorkflowStatus.EXECUTING,
            WorkflowStatus.VALIDATING,
            WorkflowStatus.COMPOSING,
        }:
            for scene_id, status in list(state.scene_states.items()):
                if status.value in {"EXECUTING", "VALIDATING"}:
                    transition_scene(
                        state,
                        scene_id,
                        type(status).FAILED,
                        reason="Interrupted before the studio restarted.",
                    )
            transition_workflow(
                state,
                WorkflowStatus.FAILED,
                reason="Interrupted before the studio restarted.",
            )
            save_workflow_state(state)

    def cancel(self, generation_dir: Path, workflow_id: str) -> None:
        WorkflowCoordinator(generation_dir).cancel(
            workflow_id, reason="Cancelled from the studio."
        )

    def interrupted_state(
        self,
        generation_dir: Path,
        workflow_id: str,
    ) -> WorkflowStatus | None:
        try:
            return load_workflow_state(generation_dir, workflow_id).status
        except (FileNotFoundError, ValueError):
            return None
