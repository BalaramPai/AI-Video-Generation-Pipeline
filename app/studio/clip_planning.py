"""Backend choices, recommendations and compatibility for individual clips.

All routing decisions come from the existing capability-based planner
(``plan_scene`` through ``WorkflowCoordinator.plan``); this module only
presents them and never overrides a user's explicit selection.
"""
from __future__ import annotations

from typing import Any

import app.config as config
from app.studio.breakdown import assemble_clip_storyboard, has_layers
from app.studio.engine import WorkflowEngine
from app.studio.models import Clip, Project
from app.video.planning import (
    _structured_blender_requirements,
    plan_scene,
)
from app.video.backends import create_backend_registry
from app.video.scene_spec import compile_scene


# Issue codes that mean the *scene's requirements* cannot be met by a backend,
# as opposed to the backend merely being unconfigured on this machine.
_INCOMPATIBLE_CODES = {
    "planning_failed",
    "blender_scene_spec_incomplete",
    "blender_layer_invalid",
    "unsupported_composite_backend_plan",
    "storyboard_invalid",
    "prompt_invalid",
}

_BILLABLE = {"runway", "veo"}
HYBRID = "hybrid"


def provider_label(backend_id: str, *, mock: bool = False) -> dict[str, str]:
    """Human labels that name the provider that will really execute."""
    suffix = " — MOCK (no real provider is called)" if mock else ""
    if backend_id == "blender":
        return {
            "label": "Blender (deterministic 3D render)",
            "kind": "blender",
            "detail": "Local headless Blender; no provider credits.",
        }
    if backend_id == "runway":
        model = config.RUNWAY_MODEL
        if "grok" in model.lower():
            label = "Grok Imagine Video (via Runway API)"
        else:
            label = f"Runway {model}"
        return {
            "label": label + suffix,
            "kind": "ai_video",
            "detail": f"Runway API, model id {model!r} (RUNWAY_MODEL).",
        }
    if backend_id == "veo":
        return {
            "label": f"Google Veo {config.VEO_MODEL}" + suffix,
            "kind": "ai_video",
            "detail": f"Gemini API, model id {config.VEO_MODEL!r} (VEO_MODEL).",
        }
    if backend_id == "ffmpeg":
        return {
            "label": "FFmpeg still-image motion (local fallback)",
            "kind": "local_fallback",
            "detail": "Animates a first-frame image locally; not generative.",
        }
    if backend_id == HYBRID:
        return {
            "label": "Hybrid (storyboard layer plan)",
            "kind": "hybrid",
            "detail": "Each layer runs on the backend the plan assigns it; "
            "FFmpeg composes the result.",
        }
    return {"label": backend_id, "kind": "other", "detail": ""}


def credentials_configured(backend_id: str, *, mock: bool) -> bool | None:
    if backend_id == "runway":
        return mock or bool(config.RUNWAY_API_SECRET)
    if backend_id == "veo":
        return mock or bool(config.GEMINI_API_KEY)
    return None


def scene_ir_summary(project: Project, clip: Clip) -> dict[str, Any]:
    """A compact view of the existing Scene IR compilation for the UI."""
    storyboard = assemble_clip_storyboard(project, clip)
    try:
        specification = compile_scene(storyboard, storyboard.scenes[0])
    except ValueError as exc:
        return {"error": str(exc)}
    deterministic = _structured_blender_requirements(specification)
    return {
        "execution_status": specification.execution_status,
        "resolution": list(specification.resolution),
        "frame_rate": specification.frame_rate,
        "camera": specification.camera.model_dump(mode="json"),
        "entities": [
            {
                "entity_id": entity.entity_id,
                "name": entity.name,
                "entity_type": entity.entity_type,
                "has_geometry": entity.shape is not None
                and entity.position is not None
                and entity.dimensions is not None,
            }
            for entity in specification.entities
        ],
        "actions": [
            {
                "action_id": action.action_id,
                "operation": action.operation,
                "start_time_seconds": action.start_time_seconds,
                "end_time_seconds": action.end_time_seconds,
                "target_entity_id": action.target_entity_id,
            }
            for action in specification.actions
        ],
        "layers": len(specification.layers),
        "issues": [
            issue.model_dump(mode="json") for issue in specification.issues
        ],
        "deterministic_requirements": list(deterministic),
        "blender_ready": bool(deterministic) or bool(specification.layers),
        "explicit_specification": "scene_specification"
        in clip.scene_planning,
    }


def _kind(backend_id: str | None, layered: bool) -> str:
    if layered:
        return "hybrid"
    return provider_label(backend_id or "", mock=False)["kind"]


class ClipPlanner:
    def __init__(self, engine: WorkflowEngine, *, mock: bool = False) -> None:
        self.engine = engine
        self.mock = mock

    def plan(
        self,
        project: Project,
        clip: Clip,
        backend_id: str | None,
        *,
        first_frame_supplied: bool,
    ) -> dict[str, Any]:
        storyboard = assemble_clip_storyboard(project, clip)

        def run(supplied: bool) -> dict[str, Any]:
            return self.engine.preview_plan(
                storyboard,
                clip.scene_id,
                backend_id=backend_id,
                first_frame_is_supplied=supplied,
            )

        # Blender renders its own first frame, so a clip it will execute never
        # needs an image-generation prompt.
        result = run(first_frame_supplied or backend_id == "blender")
        if (
            not first_frame_supplied
            and backend_id is None
            and result.get("backend_id") == "blender"
        ):
            result = run(True)
        return result

    def recommendation(
        self,
        project: Project,
        clip: Clip,
        *,
        first_frame_supplied: bool,
    ) -> dict[str, Any]:
        plan = self.plan(
            project, clip, None, first_frame_supplied=first_frame_supplied
        )
        layered = has_layers(clip)
        backend_id = plan.get("backend_id")
        return {
            "backend_id": backend_id,
            "selection": HYBRID if layered else backend_id,
            "kind": _kind(backend_id, layered),
            "reason": plan.get("backend_reason")
            or "; ".join(i["message"] for i in plan["issues"][:2])
            or "No executable backend satisfies this clip's requirements.",
            "required_capabilities": plan.get("required_capabilities", []),
            "alternatives": plan.get("backend_alternatives", []),
            "can_execute": plan["can_execute"],
            "issues": plan["issues"],
            "plan": plan,
        }

    def options(
        self,
        project: Project,
        clip: Clip,
        *,
        first_frame_supplied: bool,
    ) -> dict[str, Any]:
        recommendation = self.recommendation(
            project, clip, first_frame_supplied=first_frame_supplied
        )
        layered = has_layers(clip)
        candidates = ["blender", "runway", "veo", "ffmpeg"]
        entries: list[dict[str, Any]] = []
        for backend_id in candidates:
            plan = self.plan(
                project,
                clip,
                backend_id,
                first_frame_supplied=first_frame_supplied,
            )
            entries.append(
                self._entry(backend_id, plan, recommendation, layered)
            )
        if layered:
            plan = recommendation["plan"]
            entries.insert(
                0, self._entry(HYBRID, plan, recommendation, layered)
            )
        ir = scene_ir_summary(project, clip)
        blender_entry = next(
            (e for e in entries if e["id"] == "blender"), None
        )
        return {
            "recommendation": {
                key: value
                for key, value in recommendation.items()
                if key != "plan"
            },
            "options": entries,
            "scene_ir": ir,
            "blender_guidance": _blender_guidance(ir, blender_entry),
            "layers": recommendation["plan"].get("layers", []),
        }

    def _entry(
        self,
        option_id: str,
        plan: dict[str, Any],
        recommendation: dict[str, Any],
        layered: bool,
    ) -> dict[str, Any]:
        label = provider_label(option_id, mock=self.mock)
        errors = [i for i in plan["issues"] if i["severity"] == "error"]
        specific = [
            i for i in errors
            if not i["message"].startswith("No execution route could be selected")
        ]
        errors = specific or errors
        incompatible = [
            i["message"] for i in errors if i["code"] in _INCOMPATIBLE_CODES
        ]
        honored = option_id == HYBRID or plan.get("backend_id") == option_id
        if not honored and not incompatible:
            incompatible = [
                f"The planner routed this clip to {plan.get('backend_id')!r} "
                f"instead of {option_id!r}."
            ]
        other = [
            i["message"]
            for i in errors
            if i["code"] not in _INCOMPATIBLE_CODES
        ]
        catalog = {
            item["backend_id"]: item for item in plan.get("backend_catalog", [])
        }
        descriptor = catalog.get(option_id, {})
        available = descriptor.get("available", True)
        return {
            "id": option_id,
            "label": label["label"],
            "kind": label["kind"],
            "detail": label["detail"],
            "compatible": not incompatible,
            "incompatible_reasons": incompatible,
            "ready": plan["can_execute"] and not incompatible,
            "blocking_issues": other,
            "available": bool(available),
            "unavailable_reason": descriptor.get("unavailable_reason"),
            "credentials_configured": credentials_configured(
                option_id, mock=self.mock
            ),
            "billable": option_id in _BILLABLE and not self.mock,
            "mock": self.mock and option_id in _BILLABLE,
            "cost_estimate": plan.get("cost_estimate", {}),
            "recommended": option_id == recommendation["selection"],
            "reason": plan.get("backend_reason", ""),
        }

    def resolve(
        self,
        project: Project,
        clip: Clip,
        *,
        first_frame_supplied: bool,
    ) -> dict[str, Any]:
        """The backend a generation will use, never substituting a manual pick."""
        selection = clip.backend_selection
        if selection.mode == "manual" and selection.backend_id:
            chosen = selection.backend_id
            engine_backend = None if chosen == HYBRID else chosen
            plan = self.plan(
                project,
                clip,
                engine_backend,
                first_frame_supplied=first_frame_supplied,
            )
            return {
                "mode": "manual",
                "selection": chosen,
                "engine_backend": engine_backend,
                "plan": plan,
            }
        recommendation = self.recommendation(
            project, clip, first_frame_supplied=first_frame_supplied
        )
        return {
            "mode": "auto",
            "selection": recommendation["selection"],
            "engine_backend": recommendation["backend_id"],
            "plan": recommendation["plan"],
        }


def _blender_guidance(
    ir: dict[str, Any],
    blender_entry: dict[str, Any] | None,
) -> dict[str, Any]:
    ready = bool(ir.get("blender_ready"))
    message = (
        "This clip's Scene IR contains the structured geometry, camera and "
        "timed actions needed for deterministic Blender rendering."
        if ready
        else "This storyboard does not contain enough structured information "
        "(entity shape, position, dimensions, camera position/target and "
        "timed actions) for accurate deterministic Blender rendering. "
        "Blender is a deterministic renderer, not a physics engine: it "
        "renders only the geometry and keyframes the Scene IR defines."
    )
    return {
        "structured": ready,
        "message": message,
        "blocking": (
            blender_entry["incompatible_reasons"] if blender_entry else []
        ),
    }
