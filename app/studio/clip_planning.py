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
from app.studio.errors import StudioError
from app.studio.legacy import legacy_blender_enabled
from app.studio.models import Clip, Project
from app.video.model_context import use_runway_model
from app.video.providers.runway_models import enabled_models, get_model
from app.video.planning import (
    _structured_blender_requirements,
)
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
# Backends the studio offers. The studio is AI-native: Runway is the single
# gateway to hosted video models, FFmpeg an optional local still-image
# preview. Blender is legacy (CLI, or STUDIO_LEGACY_BLENDER=1); Veo stays
# available only to the legacy CLI path.
STUDIO_BACKENDS = ("runway", "ffmpeg")


def studio_backends() -> tuple[str, ...]:
    if legacy_blender_enabled():
        return ("runway", "ffmpeg", "blender")
    return STUDIO_BACKENDS


def provider_label(
    backend_id: str, *, mock: bool = False, model_id: str | None = None
) -> dict[str, str]:
    """Human labels that name the provider that will really execute."""
    suffix = " — MOCK (no real provider is called)" if mock else ""
    if backend_id == "blender":
        return {
            "label": "Blender (deterministic 3D render)",
            "kind": "blender",
            "detail": "Local headless Blender; no provider credits.",
        }
    if backend_id == "runway":
        model = model_id or config.RUNWAY_MODEL
        try:
            spec = get_model(model)
            label = f"{spec.label} ({spec.lab}, via Runway API)"
        except ValueError:
            label = f"Runway {model}"
        return {
            "label": label + suffix,
            "kind": "ai_video",
            "detail": f"Runway API, model id {model!r}.",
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


def _model_fit(spec: Any, duration: int, aspect: str) -> list[str]:
    """Reasons a Runway model cannot produce this clip (empty = it can)."""
    reasons = []
    try:
        spec.generation_duration(duration)
    except ValueError as exc:
        reasons.append(str(exc))
    if aspect not in spec.supported_aspect_ratios:
        reasons.append(
            f"{spec.label} does not offer the project's {aspect} aspect ratio."
        )
    return reasons


def _clip_fit(project: Project, clip: Clip) -> tuple[int, str]:
    aspect = project.storyboard_shell.get("project", {}).get("aspect_ratio", "16:9")
    return int(clip.scene.get("duration_seconds", 0) or 0), aspect


def recommend_model(project: Project, clip: Clip) -> dict[str, Any]:
    """Pick a Runway model from facts, not taste: the configured default
    (RUNWAY_MODEL) when it can produce the clip, otherwise the first enabled
    model that can (proven models first). Explains the choice in words."""
    duration, aspect = _clip_fit(project, clip)
    models = enabled_models(config.RUNWAY_MODEL)
    ordered = sorted(models, key=lambda m: (m.status != "proven",))
    default = next((m for m in models if m.model_id == config.RUNWAY_MODEL), None)
    if clip.end_frame_image is not None and clip.settings.get("use_end_frame") is not False:
        # Both keyframes are approved: only a model that takes a last frame
        # can land on the end keyframe. Prefer the default if it can, then
        # the cheapest known price, proven before spec-verified.
        keyframe = [
            m for m in models
            if m.accepts_last_frame and not _model_fit(m, duration, aspect)
        ]
        if keyframe:
            if default is not None and default in keyframe:
                pick = default
            else:
                pick = sorted(
                    keyframe,
                    key=lambda m: (
                        m.status != "proven",
                        m.cost_credits_per_second is None,
                        m.cost_credits_per_second or 0,
                    ),
                )[0]
            price = (
                f" (about {pick.cost_credits_per_second:g} credits/s)"
                if pick.cost_credits_per_second
                else ""
            )
            return {
                "model_id": pick.model_id,
                "reason": f"This clip has approved start and end keyframes, so it "
                f"needs a model that animates between two frames. {pick.label}"
                f"{price} does; "
                + (
                    f"{default.label} (your default) cannot use an end frame."
                    if default is not None and not default.accepts_last_frame
                    else "it is the best-value keyframe model enabled."
                ),
                "keyframes": True,
            }
    if default is not None and not _model_fit(default, duration, aspect):
        return {
            "model_id": default.model_id,
            "reason": f"{default.label} is your configured default model "
            "(RUNWAY_MODEL) and supports this clip's duration and aspect ratio.",
        }
    for spec in ordered:
        if not _model_fit(spec, duration, aspect):
            why = (
                "; ".join(_model_fit(default, duration, aspect))
                if default is not None
                else "the configured default is not enabled"
            )
            return {
                "model_id": spec.model_id,
                "reason": f"{spec.label} can produce this {duration} s clip; "
                f"the default cannot ({why}).",
            }
    return {"model_id": None, "reason": "No enabled Runway model fits this clip."}


def model_choices(project: Project, clip: Clip, selected: str | None) -> list[dict[str, Any]]:
    duration, aspect = _clip_fit(project, clip)
    recommended = recommend_model(project, clip)["model_id"]
    choices = []
    for spec in enabled_models(config.RUNWAY_MODEL):
        reasons = _model_fit(spec, duration, aspect)
        choices.append(
            {
                **spec.summary(),
                "compatible": not reasons,
                "incompatible_reasons": reasons,
                "recommended": spec.model_id == recommended,
                "selected": spec.model_id == selected,
            }
        )
    return choices


def effective_model(project: Project, clip: Clip) -> str | None:
    """The Runway model a generation of this clip would use."""
    selection = clip.backend_selection
    if selection.model_id:
        return selection.model_id
    return recommend_model(project, clip)["model_id"]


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
        model_id: str | None = None,
    ) -> dict[str, Any]:
        storyboard = assemble_clip_storyboard(project, clip)
        model = model_id or effective_model(project, clip)

        def run(supplied: bool) -> dict[str, Any]:
            # The Runway descriptor (durations, aspect ratios) and the prompt
            # limit depend on the model, so plan under that model.
            with use_runway_model(model):
                return self.engine.preview_plan(
                    storyboard,
                    clip.scene_id,
                    backend_id=backend_id,
                    first_frame_is_supplied=supplied,
                )

        def run_ai() -> dict[str, Any]:
            nonlocal backend_id
            backend_id = "runway"
            result = run(first_frame_supplied)
            # The planner's own reason would describe the forced route as an
            # "explicit override"; say what actually decides it instead.
            result["backend_reason"] = (
                "Generated by a hosted AI video model from the approved "
                "first-frame reference. "
                + recommend_model(project, clip)["reason"]
            )
            return result

        if not legacy_blender_enabled():
            # AI-native: automatic routing always means a hosted video model.
            return run(first_frame_supplied) if backend_id else run_ai()
        # Legacy: Blender renders its own first frame, so a clip it will
        # execute never needs an image-generation prompt.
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
        if plan.get("backend_id") == "veo":
            # VIDEO_PROVIDER=veo makes the planner default to Veo; the studio
            # uses Runway as its hosted-model gateway instead.
            plan = self.plan(
                project, clip, "runway", first_frame_supplied=first_frame_supplied
            )
            if plan.get("backend_id") == "runway":
                plan["backend_reason"] = (
                    "Runway is the studio's AI video gateway (Veo is not offered "
                    "here). " + (plan.get("backend_reason") or "")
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
        candidates = list(studio_backends())
        entries: list[dict[str, Any]] = []
        for backend_id in candidates:
            plan = self.plan(
                project,
                clip,
                backend_id,
                first_frame_supplied=first_frame_supplied,
            )
            entry = self._entry(backend_id, plan, recommendation, layered)
            if backend_id == "runway":
                model = effective_model(project, clip)
                label = provider_label("runway", mock=self.mock, model_id=model)
                entry.update(
                    label=label["label"],
                    detail=label["detail"],
                    model_id=model,
                    model_recommendation=recommend_model(project, clip),
                    models=model_choices(
                        project, clip, clip.backend_selection.model_id
                    ),
                )
            entries.append(entry)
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
            "blender_guidance": (
                _blender_guidance(ir, blender_entry)
                if legacy_blender_enabled()
                else None
            ),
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
        if selection.mode == "manual" and (
            selection.backend_id == "veo"
            or (
                selection.backend_id in {"blender", HYBRID}
                and not legacy_blender_enabled()
            )
        ):
            raise StudioError(
                "backend_not_offered",
                f"{selection.backend_id!r} is not offered in the AI studio. "
                "Choose Automatic, an AI video model or the FFmpeg preview for "
                "this clip (Blender is legacy: STUDIO_LEGACY_BLENDER=1).",
                status=409,
            )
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
                "model_id": effective_model(project, clip),
                "plan": plan,
            }
        recommendation = self.recommendation(
            project, clip, first_frame_supplied=first_frame_supplied
        )
        return {
            "mode": "auto",
            "selection": recommendation["selection"],
            "engine_backend": recommendation["backend_id"],
            "model_id": effective_model(project, clip),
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
