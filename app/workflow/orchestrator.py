from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import shutil
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Literal, Mapping, Sequence

from app.assets.registry import AssetRegistry
from app.video.model_context import resolve_runway_model
from app.config import (
    CONTINUITY_IMAGE_MODE,
    GEMINI_API_KEY,
    IMAGE_PROVIDER,
    OPENAI_API_KEY,
    RUNWAY_API_SECRET,
    RUNWAY_MODEL,
    VIDEO_PROVIDER,
    VISION_PROVIDER,
)
from app.storyboard.io import load_storyboard_file
from app.storyboard.models import Storyboard
from app.video.backends import create_backend_registry
from app.video.backends.base import BackendCapabilities
from app.video.composer import get_ffmpeg, get_ffprobe
from app.video.pipeline import (
    CompositionApprovalRequired,
    PreflightValidationError,
    _write_run_manifest,
    generate_video_from_storyboard,
    preflight_storyboard,
)
from app.video.planning import SceneExecutionPlan, plan_scene
from app.video.providers.base import VideoGenerationCancelled
from app.video.reference_pipeline import (
    load_approved_scene_references,
)
from app.video.validation import (
    request_validation_regeneration,
)
from app.workflow.budget import (
    BudgetLimitExceeded,
    BudgetManager,
    BudgetPolicy,
    summarize_costs,
)
from app.workflow.models import (
    SceneWorkflowStatus,
    WorkflowEvent,
    WorkflowApproval,
    WorkflowIssue,
    WorkflowLayerPlan,
    WorkflowPlan,
    WorkflowScenePlan,
    WorkflowState,
    WorkflowStatus,
    WorkflowRunOverview,
)
from app.workflow.state import (
    load_workflow_state,
    new_workflow_id,
    save_workflow_state,
    store_storyboard_snapshot,
    transition_scene,
    transition_workflow,
    workflow_state_path,
)


WorkflowCheckpoint = Callable[[str, str | None], None]
PaidRequestGuard = Callable[[str, str, str, bool], None]
ValidationMode = Literal["deterministic", "ai", "both"]
_VALIDATION_MODES = frozenset({"deterministic", "ai", "both"})
ValidationApproval = Callable[[Mapping[str, Any]], bool]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _existing_project_id(
    registry: AssetRegistry,
    storyboard: Storyboard,
) -> str | None:
    configured = storyboard.genre_config.get("project_id")
    if isinstance(configured, str) and configured.strip():
        return configured.strip()
    for project_id, record in registry.document()["projects"].items():
        if (
            isinstance(record, Mapping)
            and record.get("name") == storyboard.project.title
        ):
            return str(project_id)
    return None


def _issue(
    severity: str,
    code: str,
    message: str,
    scene_id: str | None = None,
    *,
    action_id: str | None = None,
    entity_id: str | None = None,
    unsupported_requirements: Sequence[str] = (),
) -> WorkflowIssue:
    return WorkflowIssue(
        severity=severity,
        code=code,
        message=message,
        scene_id=scene_id,
        action_id=action_id,
        entity_id=entity_id,
        unsupported_requirements=list(unsupported_requirements),
    )


def _unsupported_requirements(message: str) -> list[str]:
    for marker in (
        "lacks required capabilities: ",
        "missing capabilities include ",
    ):
        if marker not in message:
            continue
        values = message.split(marker, 1)[1].split(".", 1)[0]
        return [value.strip() for value in values.split(",") if value.strip()]
    if "cannot execute this scene's duration/output format" in message:
        return ["duration, resolution, or output format constraints"]
    if "is unavailable:" in message:
        return ["selected backend availability"]
    return []


def _cost_estimate(backend_id: str | None) -> dict[str, Any]:
    if backend_id in {"runway", "veo", "image:grok"}:
        return {
            "status": "not_available_preflight",
            "estimated_amount": None,
            "unit": None,
            "source": (
                "The provider capability catalog does not expose a "
                "pre-execution estimate."
            ),
        }
    return {
        "status": "provider_credits_not_applicable",
        "estimated_amount": None,
        "unit": None,
        "source": "No hosted provider request is planned for this backend.",
    }


def _write_probe(directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    descriptor, name = tempfile.mkstemp(
        prefix=".workflow-preflight-",
        suffix=".tmp",
        dir=directory,
    )
    os.close(descriptor)
    Path(name).unlink()


def _required_scene_capabilities(
    storyboard: Storyboard,
    scene_id: str,
) -> list[str]:
    planning = storyboard.genre_config.get("scene_planning", {})
    scene_config = planning.get(scene_id, {}) if isinstance(planning, Mapping) else {}
    required = (
        scene_config.get("required_capabilities", ("video.render",))
        if isinstance(scene_config, Mapping)
        else ("video.render",)
    )
    return sorted(set(required)) if isinstance(required, (list, tuple)) else []


def _validate_references(
    storyboard: Storyboard,
    reference_run_directory: str | Path | None,
) -> dict[str, dict[str, Any]]:
    if reference_run_directory is None:
        return {}
    return load_approved_scene_references(
        storyboard,
        reference_run_directory,
    )


def _backend_issue(
    backend: BackendCapabilities | None,
    backend_id: str | None,
    scene_id: str,
) -> WorkflowIssue | None:
    if backend is None:
        return _issue(
            "error",
            "backend_unavailable",
            f"No executable backend satisfies the requirements for {scene_id}.",
            scene_id,
        )
    if not backend.available:
        return _issue(
            "error",
            "backend_unavailable",
            backend.unavailable_reason or f"Backend {backend_id!r} is unavailable.",
            scene_id,
        )
    return None


def _credentials_issues(
    scene_id: str,
    backend_id: str | None,
    *,
    needs_image_provider: bool,
) -> list[WorkflowIssue]:
    issues = []
    if backend_id == "runway" and not RUNWAY_API_SECRET:
        issues.append(
            _issue(
                "error",
                "missing_credential",
                "RUNWAYML_API_SECRET is required for the selected video backend.",
                scene_id,
            )
        )
    if backend_id == "veo" and not GEMINI_API_KEY:
        issues.append(
            _issue(
                "error",
                "missing_credential",
                "GEMINI_API_KEY is required for the selected video backend.",
                scene_id,
            )
        )
    if needs_image_provider and IMAGE_PROVIDER == "grok" and not RUNWAY_API_SECRET:
        issues.append(
            _issue(
                "error",
                "missing_credential",
                "RUNWAYML_API_SECRET is required for Grok image generation.",
                scene_id,
            )
        )
    if needs_image_provider and IMAGE_PROVIDER == "stable_diffusion":
        missing_modules = [
            name
            for name in ("diffusers", "torch", "transformers")
            if importlib.util.find_spec(name) is None
        ]
        if missing_modules:
            issues.append(
                _issue(
                    "error",
                    "missing_dependency",
                    "Stable Diffusion dependencies are unavailable: "
                    + ", ".join(missing_modules),
                    scene_id,
                )
            )
    return issues


def _preflight_issues(
    storyboard: Storyboard,
    output_root: Path,
    registry: AssetRegistry,
    backend_registry,
    plans: Sequence[SceneExecutionPlan | None],
    *,
    require_approved_references: bool,
    reference_records: Mapping[str, Mapping[str, Any]],
    validation_mode: str | None,
    image_prompts_required: bool = True,
) -> list[WorkflowIssue]:
    issues: list[WorkflowIssue] = []
    try:
        if image_prompts_required:
            preflight_storyboard(storyboard)
        else:
            preflight_storyboard(storyboard, image_prompts_required=False)
    except PreflightValidationError as exc:
        for error in exc.storyboard_errors:
            issues.append(_issue("error", "storyboard_invalid", error))
        for error in exc.prompt_errors:
            issues.append(
                _issue(
                    "error",
                    "prompt_invalid",
                    str(error),
                    getattr(error, "scene_id", None),
                )
            )
        for error in exc.other_errors:
            issues.append(_issue("error", "configuration_invalid", error))
    try:
        _write_probe(output_root)
    except OSError as exc:
        issues.append(
            _issue(
                "error",
                "output_not_writable",
                f"Output root is not writable: {type(exc).__name__}: {exc}",
            )
        )
    try:
        get_ffmpeg()
        get_ffprobe()
    except (OSError, RuntimeError) as exc:
        issues.append(
            _issue(
                "error",
                "media_tools_unavailable",
                str(exc),
            )
        )
    if validation_mode in {"ai", "both"}:
        if VISION_PROVIDER == "manual":
            issues.append(
                _issue(
                    "error",
                    "vision_provider_unavailable",
                    "AI visual validation requires a configured VISION_PROVIDER.",
                )
            )
        elif VISION_PROVIDER == "openai" and not OPENAI_API_KEY:
            issues.append(
                _issue(
                    "error",
                    "missing_credential",
                    "OPENAI_API_KEY is required for the selected vision provider.",
                )
            )
        elif VISION_PROVIDER != "openai":
            issues.append(
                _issue(
                    "error",
                    "vision_provider_unavailable",
                    f"Vision provider {VISION_PROVIDER!r} is not registered.",
                )
            )

    project_id = _existing_project_id(registry, storyboard)
    backend_by_id = {
        item.backend_id: item for item in backend_registry.list()
    }
    for index, (scene, plan) in enumerate(zip(storyboard.scenes, plans)):
        if plan is not None and plan.scene_specification is not None:
            for compilation_issue in plan.scene_specification.issues:
                issues.append(
                    _issue(
                        compilation_issue.severity,
                        compilation_issue.code,
                        compilation_issue.message,
                        scene.id,
                        action_id=compilation_issue.action_id,
                        entity_id=compilation_issue.entity_id,
                    )
                )
        if plan is None:
            issues.append(
                _issue(
                    "error",
                    "planning_failed",
                    f"No execution route could be selected for {scene.id}.",
                    scene.id,
                )
            )
            continue
        if plan.auxiliary_routes and not plan.layer_routes:
            groups = ", ".join(sorted(plan.auxiliary_routes))
            issues.append(
                _issue(
                    "error",
                    "unsupported_composite_backend_plan",
                    "Capability groups route to additional backends but do "
                    "not define executable layer inputs, timing, dependencies, "
                    "or composition. Replace them with explicit Scene IR "
                    f"layers before execution. Groups: {groups}.",
                    scene.id,
                    unsupported_requirements=[
                        "executable_layer_specifications"
                    ],
                )
            )
        backend_id = plan.backend_route.backend_id
        if (
            backend_id == "blender"
            and plan.backend_configuration.get("blender") is None
        ):
            from app.video.blender_scene_adapter import (
                blender_specification_from_scene,
            )

            try:
                if plan.scene_specification is None:
                    raise ValueError(
                        "No backend-neutral scene specification was compiled."
                    )
                blender_specification_from_scene(plan.scene_specification)
            except (OSError, ValueError) as exc:
                issues.append(
                    _issue(
                        "error",
                        "blender_scene_spec_incomplete",
                        str(exc),
                        scene.id,
                    )
                )
        backend = backend_by_id.get(backend_id)
        unavailable = _backend_issue(backend, backend_id, scene.id)
        if unavailable is not None:
            issues.append(unavailable)
        base_layer = next(
            (
                item
                for item in (
                    plan.scene_specification.layers
                    if plan.scene_specification is not None
                    else ()
                )
                if item.role.casefold() == "base"
            ),
            None,
        )
        uses_generated_image = (
            index == 0
            and backend_id != "blender"
            and scene.id not in reference_records
            and not (
                base_layer is not None
                and base_layer.source_uri is not None
            )
        )
        issues.extend(
            _credentials_issues(
                scene.id,
                backend_id,
                needs_image_provider=uses_generated_image,
            )
        )
        for layer in (
            plan.scene_specification.layers
            if plan.scene_specification is not None
            else ()
        ):
            layer_route = plan.layer_routes[layer.layer_id]
            descriptor = backend_by_id.get(layer_route.backend_id)
            unavailable = _backend_issue(
                descriptor,
                layer_route.backend_id,
                f"{scene.id}/{layer.layer_id}",
            )
            if unavailable is not None:
                issues.append(unavailable)
            if layer.source_uri is not None:
                source_path = Path(layer.source_uri).expanduser()
                if not source_path.is_file():
                    issues.append(
                        _issue(
                            "error",
                            "layer_input_missing",
                            f"Layer {layer.layer_id!r} source was not found: "
                            f"{source_path}.",
                            scene.id,
                        )
                    )
            for reference in layer.input_references:
                if not Path(reference).expanduser().is_file():
                    issues.append(
                        _issue(
                            "error",
                            "layer_reference_missing",
                            f"Layer {layer.layer_id!r} input reference was "
                            f"not found: {reference}.",
                            scene.id,
                        )
                    )
            if (
                layer_route.backend_id == "blender"
                and layer.role.casefold() == "overlay"
                and plan.scene_specification is not None
            ):
                from app.video.layer_execution import (
                    blender_specification_for_layer,
                )

                try:
                    blender_specification_for_layer(
                        plan.scene_specification,
                        layer,
                    ).validate()
                except (OSError, ValueError) as exc:
                    issues.append(
                        _issue(
                            "error",
                            "blender_layer_invalid",
                            str(exc),
                            scene.id,
                        )
                    )
        if require_approved_references and scene.id not in reference_records:
            issues.append(
                _issue(
                    "warning",
                    "reference_approval_pending",
                    "An approved scene reference is required before execution.",
                    scene.id,
                )
            )
        annotations = (
            registry.search_annotations(
                project_id=project_id,
                scene_id=scene.id,
            )
            if project_id
            else []
        )
        pending = [
            item
            for item in annotations
            if item.get("approval_status") == "pending"
        ]
        if pending:
            issues.append(
                _issue(
                    "warning",
                    "annotations_pending",
                    f"{len(pending)} annotation suggestion(s) remain pending.",
                    scene.id,
                )
            )
    return issues


def _scene_plan(
    storyboard: Storyboard,
    scene_index: int,
    plan: SceneExecutionPlan | None,
    output_directory: Path,
    registry: AssetRegistry,
    project_id: str | None,
    reference_records: Mapping[str, Mapping[str, Any]],
    policy: Mapping[str, Any],
    issues: Sequence[WorkflowIssue],
) -> WorkflowScenePlan:
    scene = storyboard.scenes[scene_index]
    scene_issues = [item for item in issues if item.scene_id == scene.id]
    backend_id = plan.backend_route.backend_id if plan else None
    backend_caps = (
        list(plan.backend_route.capabilities_used) if plan else []
    )
    references = []
    if scene.id in reference_records:
        reference = reference_records[scene.id]
        references.append(
            {
                "path": str(reference["path"]),
                "sha256": reference["sha256"],
                "version": reference["version"],
                "approval_status": "approved",
            }
        )
    elif project_id:
        references.extend(
            {
                "asset_id": item["asset_id"],
                "path": item.get("file_location"),
                "sha256": item.get("sha256"),
                "approval_status": item.get("approval_status"),
            }
            for item in registry.search_assets(
                project_id=project_id,
                scene_id=scene.id,
                asset_type="reference_image",
            )
        )
    object_ids = list(plan.object_ids) if plan else []
    dependencies = (
        [scene.previous_scene_id]
        if scene.previous_scene_id is not None
        else []
    )
    scene_number = scene_index + 1
    expected_outputs = [
        str(output_directory / f"scene_{scene_number:03d}.mp4"),
        str(output_directory / f"scene_{scene_number:03d}_first_frame.png"),
    ]
    if policy.get("validation_mode"):
        expected_outputs.append(
            str(output_directory / "visual_validation_report_vNNN.md")
        )
    layer_plans = []
    if plan is not None and plan.scene_specification is not None:
        for layer in plan.scene_specification.layers:
            route = plan.layer_routes[layer.layer_id]
            suffix = ".mov" if route.backend_id == "blender" and layer.role == "overlay" else ".mp4"
            layer_output = (
                layer.source_uri
                if layer.source_uri is not None
                else str(
                    output_directory
                    / f"scene_{scene_number:03d}_layer_{layer.layer_id}{suffix}"
                )
            )
            layer_plans.append(
                WorkflowLayerPlan(
                    layer_id=layer.layer_id,
                    layer_type=layer.layer_type,
                    role=layer.role,
                    backend_id=route.backend_id,
                    backend_capabilities=list(route.capabilities_used),
                    backend_reason=route.reason,
                    backend_alternatives=list(route.alternatives),
                    cost_estimate=_cost_estimate(route.backend_id),
                    z_order=layer.z_order,
                    start_time_seconds=layer.start_time_seconds,
                    end_time_seconds=layer.end_time_seconds,
                    duration_seconds=layer.duration_seconds,
                    resolution=layer.resolution or plan.scene_specification.resolution,
                    source_uri=layer.source_uri,
                    input_references=list(layer.input_references),
                    dependencies=list(layer.dependencies),
                    expected_output=layer_output,
                )
            )
            expected_outputs.append(layer_output)
        if layer_plans:
            expected_outputs.append(
                str(output_directory / f"scene_{scene_number:03d}.mp4")
            )
    approval_requirements = []
    if policy.get("require_plan_approval", True):
        approval_requirements.append("Execution plan approval")
    if policy.get("require_approved_references", False):
        approval_requirements.append("Approved scene reference")
    if policy.get("require_approved_annotations", False):
        approval_requirements.append("Approved annotations and object context")
    if storyboard.video_type == "machine_animation" and scene_index == 0:
        approval_requirements.append("Initial-frame human approval")
    steps = [
        "Validate storyboard and compile scene specifications and prompts",
        "Resolve approved scene/object context",
        f"Execute {backend_id or 'unresolved'} backend",
        "Probe and normalize scene output",
    ]
    for layer in layer_plans:
        steps.append(
            f"Execute layer {layer.layer_id} with {layer.backend_id}: "
            f"{layer.backend_reason}"
        )
    if layer_plans:
        steps.append("Alpha-compose layers and normalize the final scene clip")
    if index_has_previous(scene_index):
        steps.insert(2, "Extract and select predecessor ending frame")
    if policy.get("validation_mode"):
        steps.append(f"Run {policy['validation_mode']} validation")
    base_layer = (
        next(
            (
                layer
                for layer in plan.scene_specification.layers
                if layer.role.casefold() == "base"
            ),
            None,
        )
        if plan is not None and plan.scene_specification is not None
        else None
    )
    if base_layer is not None and base_layer.source_uri is not None:
        image_input_mode = "local_media"
        image_provider = None
    elif scene.id in reference_records:
        image_input_mode = "approved_scene_reference"
        image_provider = None
    elif backend_id == "blender":
        image_input_mode = "blender_rendered_frame"
        image_provider = None
    elif scene_index > 0 and CONTINUITY_IMAGE_MODE == "previous_frame":
        image_input_mode = "predecessor_frame_copy"
        image_provider = None
    elif scene_index > 0:
        image_input_mode = "predecessor_frame_img2img"
        image_provider = "stable_diffusion"
    else:
        image_input_mode = "image_provider"
        image_provider = IMAGE_PROVIDER
    estimated_cost = (
        _cost_estimate(plan.backend_route.backend_id)
        if plan is not None
        else {
            "status": "unavailable_route",
            "estimated_amount": None,
            "unit": None,
            "source": "No executable backend route was selected.",
        }
    )
    unsupported_requirements = sorted(
        {
            requirement
            for item in scene_issues
            for requirement in item.unsupported_requirements
        }
    )
    production_requirements = {
        "image_generation": {
            "required": image_input_mode
            in {"image_provider", "predecessor_frame_img2img"},
            "provider": image_provider,
            "input_mode": image_input_mode,
            "cost_estimate": (
                _cost_estimate("image:grok")
                if image_provider == "grok"
                else _cost_estimate(None)
                if image_provider == "stable_diffusion"
                else {
                    "status": "not_applicable",
                    "estimated_amount": None,
                    "unit": None,
                }
            ),
        },
        "video_generation": {
            "required": plan is not None,
            "backend": backend_id,
            "duration_seconds": scene.duration_seconds,
            "aspect_ratio": (
                plan.aspect_ratio if plan is not None else storyboard.project.aspect_ratio
            ),
            "required_capabilities": (
                list(plan.backend_route.required_capabilities)
                if plan is not None
                else []
            ),
        },
        "render": (
            {
                "resolution": list(plan.scene_specification.resolution),
                "frame_rate": plan.scene_specification.frame_rate,
                "backend": backend_id,
            }
            if plan is not None and plan.scene_specification is not None
            else {}
        ),
        "hybrid_composition": {
            "required": bool(layer_plans),
            "layers": [item.layer_id for item in layer_plans],
            "final_scene_output": (
                str(output_directory / f"scene_{scene_number:03d}.mp4")
                if layer_plans
                else None
            ),
        },
        "continuity": {
            "predecessor_scene_id": scene.previous_scene_id,
            "input": (
                scene.previous_scene_id
                if scene.previous_scene_id is not None
                and image_input_mode not in {"local_media", "approved_scene_reference"}
                else None
            ),
            "image_mode": (
                CONTINUITY_IMAGE_MODE
                if scene.previous_scene_id is not None
                else None
            ),
        },
        "asset_dependencies": object_ids,
        "resource_estimate": {
            "status": "not_calculated",
            "cpu_seconds": None,
            "peak_memory_bytes": None,
        },
        "cost_estimate": estimated_cost,
    }
    return WorkflowScenePlan(
        scene_id=scene.id,
        backend_id=backend_id,
        backend_capabilities=backend_caps,
        required_capabilities=(
            list(plan.backend_route.required_capabilities)
            if plan
            else _required_scene_capabilities(storyboard, scene.id)
        ),
        backend_reason=plan.backend_route.reason if plan is not None else "",
        backend_alternatives=(
            list(plan.backend_route.alternatives) if plan is not None else []
        ),
        auxiliary_routes=(
            {
                group: route.to_dict()
                for group, route in plan.auxiliary_routes.items()
            }
            if plan is not None
            else {}
        ),
        unsupported_requirements=unsupported_requirements,
        cost_estimate=estimated_cost,
        production_requirements=production_requirements,
        reference_assets=references,
        object_ids=object_ids,
        dependencies=dependencies,
        expected_outputs=expected_outputs,
        validation_steps=[
            "Verify media/hash/duration/dimensions/dependencies",
            "Review sampled continuity frames"
            if policy.get("validation_mode") in {"ai", "both"}
            else "Check deterministic metadata",
        ],
        approval_requirements=approval_requirements,
        estimated_steps=steps,
        configuration=(dict(plan.backend_configuration) if plan else {}),
        scene_specification=(
            plan.scene_specification if plan is not None else None
        ),
        layers=layer_plans,
        issues=scene_issues,
    )


def index_has_previous(index: int) -> bool:
    return index > 0


def _workflow_digest(state: WorkflowState) -> dict[str, Any]:
    return {
        "workflow_id": state.workflow_id,
        "run_id": state.run_id,
        "status": state.status.value,
        "run_directory": state.run_directory,
        "history": [
            item.model_dump(mode="json") for item in state.history
        ],
        "scene_states": {
            key: value.value for key, value in state.scene_states.items()
        },
        "scene_history": {
            key: [item.model_dump(mode="json") for item in values]
            for key, values in state.scene_history.items()
        },
        "plan_approval": state.plan_approval.model_dump(mode="json"),
        "final_approval": state.final_approval.model_dump(mode="json"),
        "requires_final_approval": bool(
            state.policy.get("require_final_approval")
        ),
        "error": state.error,
    }


class WorkflowCoordinator:
    def __init__(
        self,
        output_root: str | Path = "outputs",
        *,
        registry: AssetRegistry | None = None,
        backend_registry_factory: Callable[..., Any] = create_backend_registry,
    ) -> None:
        self.output_root = Path(output_root).expanduser().resolve()
        self.registry = registry or AssetRegistry()
        self.backend_registry_factory = backend_registry_factory

    def plan(
        self,
        storyboard: Storyboard,
        *,
        storyboard_path: str | Path | None = None,
        backend_overrides: Mapping[str, str] | None = None,
        reference_run_directory: str | Path | None = None,
        policy: Mapping[str, Any] | None = None,
        budget_policy: BudgetPolicy | None = None,
        auto_approve_plan: bool = False,
    ) -> WorkflowState:
        selected_policy = {
            "require_plan_approval": True,
            "require_approved_references": False,
            "require_approved_annotations": False,
            "require_validation_review_before_composition": True,
            "require_final_approval": False,
            "validation_mode": "deterministic",
            **dict(policy or {}),
        }
        selected_validation_mode = selected_policy.get("validation_mode")
        if (
            selected_validation_mode is not None
            and selected_validation_mode not in _VALIDATION_MODES
        ):
            raise ValueError(
                "Workflow validation mode must be deterministic, ai, both, "
                "or None."
            )
        selected_policy["backend_overrides"] = dict(backend_overrides or {})
        if budget_policy is not None:
            selected_policy["budget"] = budget_policy.model_dump(mode="json")
        self.output_root.mkdir(parents=True, exist_ok=True)
        workflow_id = new_workflow_id()
        state_path = workflow_state_path(self.output_root, workflow_id)
        snapshot_path = store_storyboard_snapshot(
            self.output_root,
            workflow_id,
            storyboard.model_dump_json(indent=2),
        )
        storyboard_hash = _sha256(snapshot_path)
        run_id = (
            "run_"
            + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
            + "_"
            + workflow_id.rsplit("_", 1)[-1][:8]
        )
        run_directory = self.output_root / run_id
        try:
            reference_records = _validate_references(
                storyboard,
                reference_run_directory,
            )
            backend_registry = self.backend_registry_factory(
                include_blender=True,
                runway_model=resolve_runway_model(RUNWAY_MODEL),
            )
            project_id = _existing_project_id(self.registry, storyboard)
            plans: list[SceneExecutionPlan | None] = []
            planning_errors: list[WorkflowIssue] = []
            for scene in storyboard.scenes:
                try:
                    plans.append(
                        plan_scene(
                            storyboard,
                            scene,
                            backend_registry,
                            preferred_backend=(backend_overrides or {}).get(
                                scene.id
                            ),
                            default_backend=VIDEO_PROVIDER,
                            strict_preference=scene.id
                            in (backend_overrides or {}),
                        )
                    )
                except ValueError as exc:
                    plans.append(None)
                    planning_errors.append(
                        _issue(
                            "error",
                            "planning_failed",
                            str(exc),
                            scene.id,
                            unsupported_requirements=_unsupported_requirements(
                                str(exc)
                            ),
                        )
                    )
            issues = planning_errors + _preflight_issues(
                storyboard,
                self.output_root,
                self.registry,
                backend_registry,
                plans,
                require_approved_references=bool(
                    selected_policy["require_approved_references"]
                ),
                reference_records=reference_records,
                validation_mode=selected_policy.get("validation_mode"),
                image_prompts_required=bool(
                    selected_policy.get("image_prompts_required", True)
                ),
            )
            scene_plans = [
                _scene_plan(
                    storyboard,
                    index,
                    plan,
                    run_directory,
                    self.registry,
                    project_id,
                    reference_records,
                    selected_policy,
                    issues,
                )
                for index, plan in enumerate(plans)
            ]
            approval_requirements = sorted(
                {
                    item
                    for scene_plan in scene_plans
                    for item in scene_plan.approval_requirements
                }
            )
            if selected_policy["require_final_approval"]:
                approval_requirements.append("Final composition approval")
            can_execute = not any(
                item.severity == "error"
                for item in issues
            )
            workflow_plan = WorkflowPlan(
                storyboard_sha256=storyboard_hash,
                storyboard_path=(
                    str(Path(storyboard_path).expanduser().resolve())
                    if storyboard_path is not None
                    else str(snapshot_path)
                ),
                output_root=str(self.output_root),
                run_directory=str(run_directory),
                video_provider=VIDEO_PROVIDER,
                image_provider=IMAGE_PROVIDER,
                backend_catalog=[
                    item.to_dict() for item in backend_registry.list()
                ],
                scenes=scene_plans,
                preflight_issues=issues,
                approval_requirements=approval_requirements,
                connectivity_checks={
                    "provider_connectivity": "not_performed",
                    "paid_provider_requests": "not_performed",
                    "reason": (
                        "Ordinary workflow planning is offline and checks "
                        "configuration only."
                    ),
                },
                can_execute=can_execute,
            )
        except Exception:
            shutil.rmtree(snapshot_path.parent, ignore_errors=False)
            raise

        state = WorkflowState(
            workflow_id=workflow_id,
            run_id=run_id,
            storyboard_snapshot=str(snapshot_path),
            storyboard_sha256=storyboard_hash,
            output_root=str(self.output_root),
            state_path=str(state_path),
            plan=workflow_plan,
            scene_states={
                scene.id: SceneWorkflowStatus.PENDING
                for scene in storyboard.scenes
            },
            scene_history={scene.id: [] for scene in storyboard.scenes},
            policy=selected_policy,
            history=[
                WorkflowEvent(
                    status=WorkflowStatus.CREATED,
                    reason="Workflow plan created.",
                )
            ],
        )
        transition_workflow(
            state,
            WorkflowStatus.PLANNING,
            reason="Dry-run planning and configuration preflight started.",
        )
        if (
            workflow_plan.can_execute
            and
            selected_policy["require_plan_approval"]
            and auto_approve_plan
        ):
            state.plan_approval = WorkflowApproval(
                status="approved",
                reviewer="automatic policy",
                reason="Automatic plan approval was explicitly enabled.",
                decided_at=datetime.now(timezone.utc),
            )
        if not workflow_plan.can_execute:
            transition_workflow(
                state,
                WorkflowStatus.FAILED,
                reason="Dry-run found blocking configuration issues.",
            )
        elif (
            selected_policy["require_approved_references"]
            and not reference_records
        ):
            transition_workflow(
                state,
                WorkflowStatus.REFERENCES_PENDING,
                reason="Approved scene references are required.",
            )
        elif (
            selected_policy["require_plan_approval"]
            and not auto_approve_plan
        ):
            transition_workflow(
                state,
                WorkflowStatus.AWAITING_APPROVAL,
                reason="Execution plan requires human approval.",
            )
        else:
            transition_workflow(
                state,
                WorkflowStatus.READY,
                reason="Plan is ready for execution.",
            )
        if reference_run_directory is not None:
            state.policy["reference_run_directory"] = str(
                Path(reference_run_directory).expanduser().resolve()
            )
        save_workflow_state(state)
        return state

    def plan_file(
        self,
        storyboard_path: str | Path,
        **options: Any,
    ) -> WorkflowState:
        path = Path(storyboard_path).expanduser().resolve()
        return self.plan(
            load_storyboard_file(path),
            storyboard_path=path,
            **options,
        )

    def load(self, workflow_id: str) -> WorkflowState:
        return load_workflow_state(self.output_root, workflow_id)

    def approve_plan(
        self,
        workflow_id: str,
        *,
        reviewer: str,
        reason: str,
        approve: bool = True,
    ) -> WorkflowState:
        state = self.load(workflow_id)
        if state.status != WorkflowStatus.AWAITING_APPROVAL:
            raise ValueError(
                f"Workflow {workflow_id} is not awaiting plan approval."
            )
        if not reviewer.strip() or not reason.strip():
            raise ValueError("Reviewer and approval reason are required.")
        state.plan_approval = WorkflowApproval(
            status="approved" if approve else "rejected",
            reviewer=reviewer.strip(),
            reason=reason.strip(),
            decided_at=datetime.now(timezone.utc),
        )
        if approve:
            for scene_id, scene_status in list(state.scene_states.items()):
                if scene_status == SceneWorkflowStatus.REQUIRES_REVIEW:
                    transition_scene(
                        state,
                        scene_id,
                        SceneWorkflowStatus.COMPLETED,
                        reason="Final composition was approved.",
                    )
            transition_workflow(
                state,
                WorkflowStatus.READY,
                actor=reviewer,
                reason=reason,
            )
        else:
            transition_workflow(
                state,
                WorkflowStatus.FAILED,
                actor=reviewer,
                reason="Execution plan rejected: " + reason,
            )
            state.error = "Execution plan was rejected."
        save_workflow_state(state)
        return state

    def attach_approved_references(
        self,
        workflow_id: str,
        reference_run_directory: str | Path,
    ) -> WorkflowState:
        state = self.load(workflow_id)
        storyboard = load_storyboard_file(state.storyboard_snapshot)
        references = load_approved_scene_references(
            storyboard,
            reference_run_directory,
        )
        expected_scenes = {scene.id for scene in storyboard.scenes}
        if set(references) != expected_scenes:
            raise ValueError("Reference run does not approve every scene.")
        state.policy["reference_run_directory"] = str(
            Path(reference_run_directory).expanduser().resolve()
        )
        for scene_plan in state.plan.scenes:
            reference = references[scene_plan.scene_id]
            scene_plan.reference_assets = [
                {
                    "path": str(reference["path"]),
                    "sha256": reference["sha256"],
                    "version": reference["version"],
                    "approval_status": "approved",
                }
            ]
        if state.status != WorkflowStatus.REFERENCES_PENDING:
            raise ValueError(
                "Workflow is not waiting for scene references."
            )
        next_status = (
            WorkflowStatus.AWAITING_APPROVAL
            if state.policy.get("require_plan_approval")
            and state.plan_approval.status != "approved"
            else WorkflowStatus.READY
        )
        transition_workflow(
            state,
            next_status,
            reason="All scene references are approved.",
        )
        save_workflow_state(state)
        return state

    def _manifest(self, state: WorkflowState) -> dict[str, Any] | None:
        if not state.run_directory:
            return None
        manifest_path = Path(state.run_directory) / "generation_manifest.json"
        if not manifest_path.is_file():
            return None
        try:
            value = json.loads(manifest_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ValueError(f"Run manifest is invalid: {manifest_path}") from exc
        if not isinstance(value, dict):
            raise ValueError("Run manifest must be a JSON object.")
        return value

    def _sync_manifest(self, state: WorkflowState) -> None:
        manifest = self._manifest(state)
        if manifest is None:
            return
        manifest["workflow"] = _workflow_digest(state)
        _write_run_manifest(
            Path(state.run_directory) / "generation_manifest.json",
            manifest,
        )

    def _phase_callback(
        self,
        state: WorkflowState,
        event: str,
        scene_id: str | None,
    ) -> None:
        if event == "scene_started" and scene_id:
            current = state.scene_states[scene_id]
            if current in {
                SceneWorkflowStatus.PENDING,
                SceneWorkflowStatus.READY,
                SceneWorkflowStatus.FAILED,
            }:
                transition_scene(
                    state,
                    scene_id,
                    SceneWorkflowStatus.EXECUTING,
                    reason="Existing pipeline started this scene.",
                )
        elif event == "scene_completed" and scene_id:
            current = state.scene_states[scene_id]
            if current == SceneWorkflowStatus.EXECUTING:
                transition_scene(
                    state,
                    scene_id,
                    SceneWorkflowStatus.COMPLETED,
                    reason="Existing pipeline recorded the output as completed.",
                )
        elif event == "validation_started":
            if state.status == WorkflowStatus.EXECUTING:
                transition_workflow(
                    state,
                    WorkflowStatus.VALIDATING,
                    reason="Scene outputs are entering validation.",
                )
        elif event == "composition_started":
            if state.status in {
                WorkflowStatus.EXECUTING,
                WorkflowStatus.VALIDATING,
            }:
                transition_workflow(
                    state,
                    WorkflowStatus.COMPOSING,
                    reason="All required validations passed approval.",
                )
        persisted_state = self.load(state.workflow_id)
        if (
            persisted_state.cancellation_requested
            and state.status not in {
                WorkflowStatus.CANCELLED,
                WorkflowStatus.COMPLETED,
            }
        ):
            state.cancellation_requested = True
            transition_workflow(
                state,
                WorkflowStatus.CANCELLED,
                actor="user",
                reason="Cancellation was requested during execution.",
            )
        save_workflow_state(state)
        self._sync_manifest(state)

    def _cancelled(self, state: WorkflowState) -> bool:
        return self.load(state.workflow_id).cancellation_requested

    def execute(
        self,
        workflow_id: str,
        *,
        allow_provider_calls: bool = False,
        image_review_callback: Callable[..., bool] | None = None,
        initial_image_approval_callback: Callable[..., bool] | None = None,
        paid_image_approval_callback: Callable[..., bool] | None = None,
        auto_approve_validation: bool = False,
        auto_approve_final: bool = False,
        resume: bool = False,
        validation_mode: ValidationMode | None = None,
        review_continuity_callback: Callable[
            [Any, Any, Path], bool
        ] | None = None,
    ) -> Path:
        state = self.load(workflow_id)
        if state.status == WorkflowStatus.COMPLETED:
            manifest = self._manifest(state)
            composition = manifest.get("final_composition") if manifest else None
            if isinstance(composition, Mapping) and composition.get("path"):
                return Path(str(composition["path"]))
            raise ValueError("Completed workflow has no recorded composition.")
        if state.status not in {
            WorkflowStatus.READY,
            WorkflowStatus.FAILED,
            WorkflowStatus.CANCELLED,
            WorkflowStatus.REGENERATION_REQUESTED,
            WorkflowStatus.REQUIRES_REVIEW,
        }:
            raise ValueError(
                f"Workflow cannot execute from state {state.status.value}."
            )
        if not state.plan.can_execute:
            raise ValueError("Workflow plan contains blocking preflight issues.")
        if state.plan_approval.status == "rejected":
            raise ValueError("A rejected workflow plan cannot be executed.")
        if state.final_approval.status == "rejected":
            raise ValueError(
                "The final composition was explicitly rejected. Create a "
                "new workflow to make a revised production attempt."
            )
        if (
            state.policy.get("require_plan_approval", True)
            and state.plan_approval.status != "approved"
        ):
            raise ValueError("Execution plan has not been approved.")
        if (
            state.policy.get("require_approved_references")
            and not state.policy.get("reference_run_directory")
        ):
            raise ValueError("Approved scene references are still required.")
        paid_backends = {
            item.backend_id
            for item in state.plan.scenes
            if item.backend_id in {"runway", "veo"}
        }
        if (
            IMAGE_PROVIDER == "grok"
            and state.plan.scenes
            and state.plan.scenes[0].backend_id != "blender"
            and not state.plan.scenes[0].reference_assets
        ):
            paid_backends.add("grok")
        if paid_backends and not allow_provider_calls:
            raise ValueError(
                "This workflow includes paid-provider steps. Re-run execute "
                "with --allow-provider-calls after reviewing the plan."
            )

        storyboard = load_storyboard_file(state.storyboard_snapshot)
        if state.run_directory and Path(state.run_directory).exists() and not resume:
            raise ValueError(
                "This workflow already has a run directory. Use explicit "
                "resume to preserve completed outputs and continue safely."
            )
        if Path(state.plan.run_directory).exists() and not resume:
            raise ValueError(
                "The planned run directory already exists. Use explicit "
                "resume; a new generation directory will not overwrite it."
            )
        if state.policy.get("require_approved_annotations"):
            project_id = _existing_project_id(self.registry, storyboard)
            for scene in storyboard.scenes:
                unapproved = [
                    item
                    for item in self.registry.search_annotations(
                        project_id=project_id,
                        scene_id=scene.id,
                    )
                    if item.get("approval_status") != "approved"
                ] if project_id else []
                if unapproved:
                    raise ValueError(
                        f"Scene {scene.id} has {len(unapproved)} annotation "
                        "suggestion(s) that are not approved."
                    )
        selected_validation_mode = (
            validation_mode
            if validation_mode is not None
            else state.policy.get("validation_mode")
        )
        if (
            selected_validation_mode is not None
            and selected_validation_mode not in _VALIDATION_MODES
        ):
            raise ValueError(
                "Workflow validation mode must be deterministic, ai, both, "
                "or None."
            )
        manifest = self._manifest(state) or {}
        budget_config = state.policy.get("budget", {})
        budget_policy = BudgetPolicy.model_validate(
            budget_config if isinstance(budget_config, Mapping) else {}
        )
        existing_scenes = manifest.get("scenes", {})
        if resume and isinstance(existing_scenes, Mapping):
            for scene in storyboard.scenes:
                record = existing_scenes.get(scene.id)
                if isinstance(record, Mapping) and record.get("status") == "completed":
                    if state.scene_states[scene.id] == SceneWorkflowStatus.PENDING:
                        transition_scene(
                            state,
                            scene.id,
                            SceneWorkflowStatus.SKIPPED,
                            reason="Existing completed output will be reused.",
                        )

        if state.status in {
            WorkflowStatus.FAILED,
            WorkflowStatus.CANCELLED,
            WorkflowStatus.REQUIRES_REVIEW,
            WorkflowStatus.REGENERATION_REQUESTED,
        }:
            transition_workflow(
                state,
                WorkflowStatus.READY,
                reason="Explicit resume/retry requested.",
            )
        state.cancellation_requested = False
        transition_workflow(
            state,
            WorkflowStatus.EXECUTING,
            reason="User explicitly started workflow execution.",
        )
        state.error = None
        state.run_directory = str(
            Path(state.plan.run_directory).resolve()
        )
        resume_directory: Path | None = None
        if resume:
            candidate = Path(
                state.run_directory or state.plan.run_directory
            ).resolve()
            if candidate.exists():
                manifest_path = candidate / "generation_manifest.json"
                if not manifest_path.is_file():
                    raise ValueError(
                        "Cannot resume an existing run directory without a "
                        f"generation manifest: {candidate}"
                    )
                resume_directory = candidate
        save_workflow_state(state)
        phase = lambda event, scene_id=None: self._phase_callback(
            state,
            event,
            scene_id,
        )

        def cancellation_check() -> bool:
            return self._cancelled(state)

        def paid_request_guard(
            scene_id: str,
            provider: str,
            operation: str,
            is_new_request: bool,
        ) -> None:
            if not allow_provider_calls:
                raise PermissionError(
                    "Paid provider execution was not explicitly approved."
                )
            current_manifest = self._manifest(state) or {}
            current_budget = BudgetManager(current_manifest, budget_policy)
            try:
                current_budget.authorize_request(
                    scene_id=scene_id,
                    provider=provider,
                    estimated_cost=None,
                    is_new_request=is_new_request,
                )
            except BudgetLimitExceeded:
                raise
            domain = f"{provider.strip().lower()}:credits"
            budget_limited = (
                domain in budget_policy.run_limits
                or domain
                in budget_policy.scene_limits.get(scene_id, {})
            )
            if budget_limited and not budget_policy.hard_limits:
                warnings = state.policy.setdefault("budget_warnings", [])
                if isinstance(warnings, list):
                    warnings.append(
                        f"Cost estimate unavailable before {provider} "
                        f"{operation} request for {scene_id}; configured "
                        "budget is advisory and this request was allowed."
                    )
                    save_workflow_state(state)
            if cancellation_check():
                raise VideoGenerationCancelled(provider=provider)

        def validation_approval(
            validation_state: Mapping[str, Any],
        ) -> bool:
            if not state.policy.get(
                "require_validation_review_before_composition",
                True,
            ):
                return True
            findings = validation_state.get("findings", [])
            latest_id = validation_state.get("latest_validation_id")
            latest_findings = [
                item
                for item in findings
                if isinstance(item, Mapping)
                and item.get("validation_id") == latest_id
            ]
            if not latest_findings:
                return validation_state.get("status") in {
                    "validated",
                    "validated_with_warnings",
                }
            if any(
                item.get("review_status") in {"pending", "rejected"}
                for item in latest_findings
            ):
                return False
            if auto_approve_validation:
                return True
            return all(
                item.get("review_status") in {
                    "approved",
                    "dismissed",
                    "intentional",
                    "resolved",
                }
                for item in latest_findings
            )

        try:
            result = generate_video_from_storyboard(
                storyboard,
                output_dir=self.output_root,
                run_id=None if resume_directory is not None else state.run_id,
                resume_run_dir=resume_directory,
                scene_reference_run_dir=state.policy.get(
                    "reference_run_directory"
                ),
                backend_overrides=state.policy.get("backend_overrides"),
                image_review_callback=image_review_callback,
                initial_image_approval_callback=(
                    initial_image_approval_callback
                ),
                image_generation_approval_callback=paid_image_approval_callback,
                continuity_review_callback=review_continuity_callback,
                pre_composition_validation_mode=(
                    selected_validation_mode
                ),
                before_paid_request=paid_request_guard,
                workflow_checkpoint=phase,
                cancellation_check=cancellation_check,
                validation_approval_callback=validation_approval,
                image_prompts_required=bool(
                    state.policy.get("image_prompts_required", True)
                ),
            )
        except Exception as exc:
            state.error = f"{type(exc).__name__}: {exc}"
            if isinstance(exc, VideoGenerationCancelled) or cancellation_check():
                state.cancellation_requested = True
                if state.status not in {
                    WorkflowStatus.CANCELLED,
                    WorkflowStatus.COMPLETED,
                }:
                    transition_workflow(
                        state,
                        WorkflowStatus.CANCELLED,
                        reason="Cancellation was requested.",
                    )
            elif isinstance(exc, CompositionApprovalRequired):
                transition_workflow(
                    state,
                    WorkflowStatus.REQUIRES_REVIEW,
                    reason=str(exc),
                )
                for scene_id, scene_status in list(state.scene_states.items()):
                    if scene_status == SceneWorkflowStatus.COMPLETED:
                        transition_scene(
                            state,
                            scene_id,
                            SceneWorkflowStatus.REQUIRES_REVIEW,
                            reason="Validation requires reviewer approval.",
                        )
            else:
                if state.status not in {
                    WorkflowStatus.FAILED,
                    WorkflowStatus.CANCELLED,
                }:
                    transition_workflow(
                        state,
                        WorkflowStatus.FAILED,
                        reason=state.error,
                    )
                for scene_id, scene_status in list(state.scene_states.items()):
                    if scene_status == SceneWorkflowStatus.EXECUTING:
                        transition_scene(
                            state,
                            scene_id,
                            SceneWorkflowStatus.FAILED,
                            reason=state.error,
                        )
            if Path(state.plan.run_directory).is_dir():
                state.run_directory = state.plan.run_directory
            save_workflow_state(state)
            self._sync_manifest(state)
            self._write_report(state)
            raise

        state.run_directory = str(result.parent.resolve())
        manifest = self._manifest(state) or {}
        self._refresh_scene_states(state, manifest)
        if state.policy.get("require_final_approval") and not auto_approve_final:
            transition_workflow(
                state,
                WorkflowStatus.REQUIRES_REVIEW,
                reason="Final composition is ready for human approval.",
            )
        else:
            if state.policy.get("require_final_approval"):
                state.final_approval = WorkflowApproval(
                    status="approved",
                    reviewer="automatic policy",
                    reason="Automatic final approval was explicitly enabled.",
                    decided_at=datetime.now(timezone.utc),
                )
            if state.status != WorkflowStatus.COMPOSING:
                if state.status in {
                    WorkflowStatus.EXECUTING,
                    WorkflowStatus.VALIDATING,
                }:
                    transition_workflow(
                        state,
                        WorkflowStatus.COMPOSING,
                        reason="Validated clips are being composed.",
                    )
            transition_workflow(
                state,
                WorkflowStatus.COMPLETED,
                reason="Final composition completed.",
            )
        state.error = None
        save_workflow_state(state)
        self._sync_manifest(state)
        self._write_report(state)
        return result

    def _refresh_scene_states(
        self,
        state: WorkflowState,
        manifest: Mapping[str, Any],
    ) -> None:
        records = manifest.get("scenes", {})
        if not isinstance(records, Mapping):
            return
        for scene_id, record in records.items():
            if not isinstance(record, Mapping) or scene_id not in state.scene_states:
                continue
            if record.get("status") == "completed":
                current = state.scene_states[scene_id]
                if current == SceneWorkflowStatus.PENDING:
                    transition_scene(
                        state,
                        scene_id,
                        SceneWorkflowStatus.SKIPPED,
                        reason="Completed output already existed.",
                    )
                elif current in {
                    SceneWorkflowStatus.EXECUTING,
                    SceneWorkflowStatus.VALIDATING,
                    SceneWorkflowStatus.REQUIRES_REVIEW,
                }:
                    transition_scene(
                        state,
                        scene_id,
                        SceneWorkflowStatus.COMPLETED,
                        reason="Existing pipeline recorded scene completion.",
                    )
            elif record.get("status") in {
                "failed",
                "provider_failed",
                "image_invalid",
            } and state.scene_states[scene_id] == SceneWorkflowStatus.EXECUTING:
                transition_scene(
                    state,
                    scene_id,
                    SceneWorkflowStatus.FAILED,
                    reason=str(record.get("error", "Scene execution failed.")),
                )

    def cancel(self, workflow_id: str, *, reason: str = "User requested cancellation.") -> WorkflowState:
        state = self.load(workflow_id)
        if state.status in {WorkflowStatus.COMPLETED, WorkflowStatus.FAILED}:
            raise ValueError(
                f"Cannot cancel workflow in state {state.status.value}."
            )
        state.cancellation_requested = True
        if state.status != WorkflowStatus.CANCELLED:
            transition_workflow(
                state,
                WorkflowStatus.CANCELLED,
                actor="user",
                reason=reason,
            )
        save_workflow_state(state)
        self._sync_manifest(state)
        return state

    def request_regeneration(
        self,
        workflow_id: str,
        finding_id: str,
        *,
        reviewer: str,
        reason: str,
    ) -> dict[str, Any]:
        state = self.load(workflow_id)
        if not state.run_directory:
            raise ValueError("Workflow has no generated run to update.")
        request = request_validation_regeneration(
            state.run_directory,
            finding_id,
            reviewer=reviewer,
            reason=reason,
        )
        state.final_approval = WorkflowApproval()
        transition_workflow(
            state,
            WorkflowStatus.REGENERATION_REQUESTED,
            actor=reviewer,
            reason=f"Regeneration requested for {request['scene_id']}.",
        )
        scene_id = str(request["scene_id"])
        if state.scene_states[scene_id] in {
            SceneWorkflowStatus.COMPLETED,
            SceneWorkflowStatus.REQUIRES_REVIEW,
        }:
            transition_scene(
                state,
                scene_id,
                SceneWorkflowStatus.REGENERATION_REQUESTED,
                reason=reason,
            )
        save_workflow_state(state)
        self._sync_manifest(state)
        self._write_report(state)
        return request

    def regenerate_scene(
        self,
        workflow_id: str,
        scene_id: str,
        *,
        allow_provider_calls: bool = False,
        backend_override: str | None = None,
    ) -> dict[str, object]:
        state = self.load(workflow_id)
        if scene_id not in state.scene_states:
            raise ValueError(f"Unknown workflow scene {scene_id!r}.")
        if not state.run_directory:
            raise ValueError("Workflow has no generation run.")
        manifest = self._manifest(state) or {}
        record = manifest.get("scenes", {}).get(scene_id, {})
        provider = (
            backend_override
            or record.get("active_video_provider")
            or record.get("provider")
        )
        if provider in {"runway", "veo"} and not allow_provider_calls:
            raise PermissionError(
                "Regeneration uses a paid provider; explicitly pass "
                "--allow-provider-calls."
            )
        if state.status not in {
            WorkflowStatus.REGENERATION_REQUESTED,
            WorkflowStatus.READY,
            WorkflowStatus.FAILED,
        }:
            raise ValueError(
                "Workflow must be ready or have a recorded regeneration "
                "request."
            )
        if state.status in {WorkflowStatus.READY, WorkflowStatus.FAILED}:
            transition_workflow(
                state,
                WorkflowStatus.REGENERATION_REQUESTED,
                reason=f"Selective regeneration requested for {scene_id}.",
            )
        if state.scene_states[scene_id] in {
            SceneWorkflowStatus.COMPLETED,
            SceneWorkflowStatus.REQUIRES_REVIEW,
            SceneWorkflowStatus.FAILED,
        }:
            if state.scene_states[scene_id] == SceneWorkflowStatus.FAILED:
                transition_scene(
                    state,
                    scene_id,
                    SceneWorkflowStatus.READY,
                    reason="Retrying the failed selective regeneration.",
                )
            transition_scene(
                state,
                scene_id,
                SceneWorkflowStatus.REGENERATION_REQUESTED,
                reason="Selective regeneration started.",
            )
        budget_config = state.policy.get("budget", {})
        from app.video.regeneration import regenerate_scene_video

        def paid_request_guard(
            target_scene_id: str,
            selected_provider: str,
            operation: str,
            is_new_request: bool,
        ) -> None:
            if not allow_provider_calls:
                raise PermissionError(
                    f"Paid provider {operation} execution was not explicitly "
                    "approved."
                )
            current_manifest = self._manifest(state) or {}
            current_budget = BudgetManager(
                current_manifest,
                BudgetPolicy.model_validate(
                    budget_config if isinstance(budget_config, Mapping) else {}
                ),
            )
            current_budget.authorize_request(
                scene_id=target_scene_id,
                provider=selected_provider,
                is_new_request=is_new_request,
            )

        try:
            result = regenerate_scene_video(
                load_storyboard_file(state.storyboard_snapshot),
                state.run_directory,
                scene_id,
                backend_override=backend_override,
                before_paid_request=paid_request_guard,
            )
        except Exception as exc:
            state.error = f"{type(exc).__name__}: {exc}"
            if state.scene_states[scene_id] in {
                SceneWorkflowStatus.REGENERATION_REQUESTED,
                SceneWorkflowStatus.EXECUTING,
            }:
                transition_scene(
                    state,
                    scene_id,
                    SceneWorkflowStatus.FAILED,
                    reason=state.error,
                )
            if state.status != WorkflowStatus.FAILED:
                transition_workflow(
                    state,
                    WorkflowStatus.FAILED,
                    reason=state.error,
                )
            save_workflow_state(state)
            self._sync_manifest(state)
            self._write_report(state)
            raise
        current_scene_status = state.scene_states[scene_id]
        if current_scene_status == SceneWorkflowStatus.COMPLETED:
            transition_scene(
                state,
                scene_id,
                SceneWorkflowStatus.REGENERATION_REQUESTED,
                reason="Selective regeneration started.",
            )
        if state.scene_states[scene_id] in {
            SceneWorkflowStatus.READY,
            SceneWorkflowStatus.REGENERATION_REQUESTED,
            SceneWorkflowStatus.FAILED,
        }:
            if state.scene_states[scene_id] != SceneWorkflowStatus.READY:
                transition_scene(
                    state,
                    scene_id,
                    SceneWorkflowStatus.READY,
                    reason="Regeneration completed successfully.",
                )
            transition_scene(
                state,
                scene_id,
                SceneWorkflowStatus.EXECUTING,
                reason="Regeneration output was produced.",
            )
            transition_scene(
                state,
                scene_id,
                SceneWorkflowStatus.COMPLETED,
                reason="Selective regeneration completed.",
            )
        downstream = result.get("potentially_stale_scenes", [])
        for downstream_scene_id in downstream:
            if downstream_scene_id in state.scene_states:
                if (
                    state.scene_states[downstream_scene_id]
                    == SceneWorkflowStatus.PENDING
                ):
                    transition_scene(
                        state,
                        downstream_scene_id,
                        SceneWorkflowStatus.READY,
                        reason="Upstream regeneration may affect this scene.",
                    )
                elif (
                    state.scene_states[downstream_scene_id]
                    == SceneWorkflowStatus.COMPLETED
                ):
                    transition_scene(
                        state,
                        downstream_scene_id,
                        SceneWorkflowStatus.REGENERATION_REQUESTED,
                        reason="Upstream regeneration made this scene stale.",
                    )
        if state.status == WorkflowStatus.REGENERATION_REQUESTED:
            transition_workflow(
                state,
                WorkflowStatus.READY,
                reason=(
                    f"Selective regeneration completed for {scene_id}; "
                    "downstream scenes may need regeneration."
                ),
            )
        elif state.status != WorkflowStatus.READY:
            raise ValueError(
                f"Workflow cannot finish regeneration from {state.status.value}."
            )
        if result.get("final_video_path") and not downstream:
            transition_workflow(
                state,
                WorkflowStatus.EXECUTING,
                reason="The updated run is being finalized.",
            )
            transition_workflow(
                state,
                WorkflowStatus.COMPOSING,
                reason="Selective regeneration recomposed the complete run.",
            )
            if state.policy.get("require_final_approval"):
                transition_workflow(
                    state,
                    WorkflowStatus.REQUIRES_REVIEW,
                    reason="Updated final composition requires approval.",
                )
            else:
                transition_workflow(
                    state,
                    WorkflowStatus.COMPLETED,
                    reason="Selective regeneration and composition completed.",
                )
        state.error = None
        save_workflow_state(state)
        self._sync_manifest(state)
        self._write_report(state)
        return result

    def approve_final(
        self,
        workflow_id: str,
        *,
        reviewer: str,
        reason: str,
        approve: bool = True,
    ) -> WorkflowState:
        state = self.load(workflow_id)
        if state.status != WorkflowStatus.REQUIRES_REVIEW:
            raise ValueError("Workflow is not waiting for final approval.")
        if not state.policy.get("require_final_approval"):
            raise ValueError("Final-composition approval is not enabled.")
        manifest = self._manifest(state) or {}
        if not isinstance(manifest.get("final_composition"), Mapping):
            raise ValueError(
                "Validation review must be completed and the workflow "
                "resumed before final-composition approval."
            )
        if not reviewer.strip() or not reason.strip():
            raise ValueError("Reviewer and approval reason are required.")
        state.final_approval = WorkflowApproval(
            status="approved" if approve else "rejected",
            reviewer=reviewer.strip(),
            reason=reason.strip(),
            decided_at=datetime.now(timezone.utc),
        )
        if approve:
            transition_workflow(
                state,
                WorkflowStatus.COMPLETED,
                actor=reviewer,
                reason=reason,
            )
        else:
            transition_workflow(
                state,
                WorkflowStatus.FAILED,
                actor=reviewer,
                reason="Final composition rejected: " + reason,
            )
            state.error = "Final composition was rejected."
        save_workflow_state(state)
        self._sync_manifest(state)
        self._write_report(state)
        return state

    def _write_report(self, state: WorkflowState) -> Path:
        run_directory = (
            Path(state.run_directory)
            if state.run_directory
            else Path(state.plan.run_directory)
        )
        report_directory = run_directory if run_directory.is_dir() else Path(state.state_path).parent
        index = 1
        while True:
            path = report_directory / f"workflow_report_v{index:03d}.md"
            try:
                with path.open("x", encoding="utf-8", newline="\n") as report:
                    report.write(f"# Production workflow {state.workflow_id}\n\n")
                    report.write(f"- Run: `{state.run_id}`\n")
                    report.write(f"- Status: **{state.status.value}**\n")
                    report.write(f"- Output: `{state.run_directory or state.plan.run_directory}`\n")
                    report.write(f"- Error: `{state.error or 'none'}`\n\n")
                    report.write("## Approval gates\n\n")
                    report.write(
                        f"- Plan: **{state.plan_approval.status}** "
                        f"({state.plan_approval.reviewer or 'no reviewer'})\n"
                    )
                    report.write(
                        f"- Final composition: **{state.final_approval.status}** "
                        f"({state.final_approval.reviewer or 'no reviewer'})\n"
                    )
                    report.write(
                        f"- Reference approval required: "
                        f"{bool(state.policy.get('require_approved_references'))}\n"
                    )
                    report.write(
                        f"- Annotation approval required: "
                        f"{bool(state.policy.get('require_approved_annotations'))}\n\n"
                    )
                    report.write("## Scenes\n\n")
                    report.write(
                        "| Scene | Status | Backend / layers | Dependencies |\n"
                    )
                    report.write("|---|---|---|---|\n")
                    for scene in state.plan.scenes:
                        status = state.scene_states[scene.scene_id].value
                        deps = ", ".join(scene.dependencies) or "none"
                        backends = ", ".join(
                            f"{layer.layer_id}:{layer.backend_id}"
                            for layer in scene.layers
                        ) or (scene.backend_id or "unresolved")
                        report.write(
                            f"| {scene.scene_id} | {status} | "
                            f"{backends} | {deps} |\n"
                        )
                    report.write("\n## Preflight issues\n\n")
                    if not state.plan.preflight_issues:
                        report.write("None.\n")
                    for issue in state.plan.preflight_issues:
                        report.write(
                            f"- **{issue.severity} / {issue.code}** "
                            f"{issue.scene_id or ''}: {issue.message}\n"
                        )
                    manifest = self._manifest(state) or {}
                    report.write("\n## Budget warnings\n\n")
                    warnings = state.policy.get("budget_warnings", [])
                    if not isinstance(warnings, list) or not warnings:
                        report.write("None.\n")
                    else:
                        for warning in warnings:
                            report.write(f"- {warning}\n")
                    report.write("\n## Scene failures\n\n")
                    scene_records = manifest.get("scenes", {})
                    failures = [
                        (scene_id, record)
                        for scene_id, record in scene_records.items()
                        if isinstance(record, Mapping) and record.get("error")
                    ] if isinstance(scene_records, Mapping) else []
                    if not failures:
                        report.write("None recorded.\n")
                    for scene_id, record in failures:
                        report.write(
                            f"- **{scene_id} / {record.get('status', 'unknown')}** "
                            f"{record.get('error')}\n"
                        )
                    report.write("\n## Layer execution\n\n")
                    layer_entries = [
                        (scene_id, layer_id, layer)
                        for scene_id, record in scene_records.items()
                        if isinstance(record, Mapping)
                        and isinstance(record.get("layers"), Mapping)
                        for layer_id, layer in record["layers"].items()
                        if isinstance(layer, Mapping)
                    ] if isinstance(scene_records, Mapping) else []
                    if not layer_entries:
                        report.write("No layered scene executions recorded.\n")
                    for scene_id, layer_id, layer in layer_entries:
                        report.write(
                            f"- **{scene_id}/{layer_id}** — "
                            f"{layer.get('status', 'unknown')} via "
                            f"{layer.get('backend', 'unknown')}; artifact: "
                            f"`{layer.get('artifact_path', 'not produced')}`"
                        )
                        if layer.get("error"):
                            report.write(f"; error: {layer['error']}")
                        report.write("\n")
                    report.write("\n## Local rendering resources\n\n")
                    local_records = [
                        (scene_id, record.get("local_execution"))
                        for scene_id, record in scene_records.items()
                        if isinstance(record, Mapping)
                        and isinstance(record.get("local_execution"), Mapping)
                    ] if isinstance(scene_records, Mapping) else []
                    if not local_records:
                        report.write("No local render metrics recorded.\n")
                    for scene_id, usage in local_records:
                        report.write(
                            f"- {scene_id}: {usage.get('backend')} wall time "
                            f"{usage.get('elapsed_seconds')} seconds; CPU "
                            f"time and peak memory are not collected.\n"
                        )
                    validation = manifest.get("validation", {})
                    report.write("\n## Validation\n\n")
                    if not isinstance(validation, Mapping):
                        validation = {}
                    report.write(
                        f"- Status: **{validation.get('status', 'not validated')}**\n"
                        f"- Latest validation ID: "
                        f"`{validation.get('latest_validation_id', 'none')}`\n\n"
                    )
                    report.write("\n## Costs\n\n")
                    report.write(
                        "Provider-reported values only; unknown amounts are "
                        "not estimated or converted.\n\n"
                    )
                    report.write(
                        "```json\n"
                        + json.dumps(summarize_costs(manifest), indent=2)
                        + "\n```\n"
                    )
                    report.write("\n## Final composition\n\n")
                    report.write(
                        json.dumps(
                            manifest.get("final_composition"),
                            indent=2,
                        )
                        + "\n"
                    )
                state.report_path = str(path)
                save_workflow_state(state)
                self._sync_manifest(state)
                return path
            except FileExistsError:
                index += 1


def build_run_overview(
    run_directory: str | Path,
    *,
    registry: AssetRegistry | None = None,
) -> WorkflowRunOverview:
    run_path = Path(run_directory).expanduser().resolve()
    manifest_path = run_path / "generation_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Run manifest was not found: {manifest_path}")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Run manifest is invalid: {manifest_path}") from exc
    if not isinstance(manifest, dict):
        raise ValueError("Run manifest must be a JSON object.")
    records = manifest.get("scenes", {})
    if not isinstance(records, Mapping):
        raise ValueError("Run manifest scene records are invalid.")
    scenes = []
    references = []
    failures = []
    selected_registry = registry or AssetRegistry()
    project_id = manifest.get("asset_registry_project_id")
    annotation_counts = {"approved": 0, "pending": 0, "rejected": 0}
    for scene_id, record in records.items():
        if not isinstance(record, Mapping):
            continue
        scene_annotations = (
            selected_registry.search_annotations(
                project_id=project_id,
                scene_id=scene_id,
            )
            if isinstance(project_id, str)
            else []
        )
        scene_annotation_counts = {
            "approved": 0,
            "pending": 0,
            "rejected": 0,
        }
        for annotation in scene_annotations:
            status = annotation.get("approval_status")
            if status in annotation_counts:
                annotation_counts[status] += 1
                scene_annotation_counts[status] += 1
        scenes.append(
            {
                "scene_id": scene_id,
                "status": record.get("status"),
                "backend": record.get("provider"),
                "model": record.get("model"),
                "is_stale": record.get("is_stale", False),
                "dependencies": record.get("depends_on_scene_ids", []),
                "error": record.get("error"),
                "provider_task_id": record.get("provider_task_id"),
                "local_execution": record.get("local_execution"),
                "reference_approval_status": record.get(
                    "image_approval_status"
                ),
                "annotation_status": scene_annotation_counts,
                "layers": record.get("layers", {}),
            }
        )
        reference = record.get("scene_reference")
        if isinstance(reference, Mapping):
            references.append(
                {
                    "scene_id": scene_id,
                    "approval_status": reference.get("approval_status"),
                    "path": reference.get("path"),
                    "sha256": reference.get("sha256"),
                }
            )
        if record.get("error"):
            failures.append(
                {
                    "scene_id": scene_id,
                    "status": record.get("status"),
                    "error": record.get("error"),
                }
            )
    validation = manifest.get("validation", {})
    validation = validation if isinstance(validation, Mapping) else {}
    state = manifest.get("workflow", {})
    state = state if isinstance(state, Mapping) else {}
    validation_findings = validation.get("findings", [])
    requests = validation.get("regeneration_requests", [])
    final_composition = manifest.get("final_composition")
    return WorkflowRunOverview(
        run_id=str(manifest.get("run_id", run_path.name)),
        workflow_status=state.get("status"),
        workflow=dict(state) if state else None,
        manifest_status=manifest.get("status"),
        scenes=scenes,
        references=references,
        annotations=annotation_counts,
        validation={
            "status": validation.get("status", "not_validated"),
            "findings": (
                validation_findings
                if isinstance(validation_findings, list)
                else []
            ),
            "attempts": validation.get("attempts", []),
        },
        regeneration_requests=(
            requests if isinstance(requests, list) else []
        ),
        costs=summarize_costs(manifest),
        failures=failures,
        final_composition=(
            dict(final_composition)
            if isinstance(final_composition, Mapping)
            else None
        ),
    )
