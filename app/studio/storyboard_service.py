"""Storyboard upload validation using the existing storyboard models/rules."""
from __future__ import annotations

import json
import re
from typing import Any

import app.config as config
from app.storyboard.generator import validate_storyboard_continuity
from app.storyboard.models import Storyboard
from app.studio.errors import StudioError
from app.video.backends import create_backend_registry
from app.video.genres.registry import strategy_for_storyboard
from app.video.planning import _structured_blender_requirements, plan_scene
from app.video.scene_spec import compile_scene
from pydantic import ValidationError


MAX_STORYBOARD_BYTES = 5 * 1024 * 1024


def _normalize(value: str) -> str:
    return re.sub(r"\s+", " ", value.strip().casefold())


def _validation_errors(exc: ValidationError) -> list[dict[str, Any]]:
    return [
        {
            "code": "schema_invalid",
            "message": item.get("msg", "invalid value"),
            "path": ".".join(str(part) for part in item.get("loc", ())),
        }
        for item in exc.errors()
    ]


def parse_storyboard_bytes(
    data: bytes,
) -> tuple[Storyboard | None, list[dict[str, Any]]]:
    """Run the same parse -> schema -> continuity steps as the CLI loader."""
    if len(data) > MAX_STORYBOARD_BYTES:
        return None, [
            {
                "code": "too_large",
                "message": "The storyboard exceeds the "
                f"{MAX_STORYBOARD_BYTES // (1024 * 1024)} MB upload limit.",
            }
        ]
    if not data.strip():
        return None, [{"code": "empty", "message": "The file is empty."}]
    try:
        raw = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        return None, [
            {"code": "not_utf8", "message": "The file is not UTF-8 text."}
        ]
    try:
        document: Any = json.loads(raw)
    except json.JSONDecodeError as exc:
        return None, [
            {
                "code": "invalid_json",
                "message": f"Not valid JSON: {exc.msg}.",
                "line": exc.lineno,
                "column": exc.colno,
            }
        ]
    if not isinstance(document, dict):
        return None, [
            {
                "code": "not_an_object",
                "message": "Storyboard JSON must contain a top-level object.",
            }
        ]
    try:
        storyboard = Storyboard.model_validate(document)
    except ValidationError as exc:
        return None, _validation_errors(exc)
    try:
        strategy_for_storyboard(storyboard)
        validate_storyboard_continuity(storyboard)
    except ValueError as exc:
        return None, [{"code": "continuity_invalid", "message": str(exc)}]
    return storyboard, []


def build_report(
    storyboard: Storyboard | None,
    errors: list[dict[str, Any]],
) -> dict[str, Any]:
    if storyboard is None:
        return {
            "valid": False,
            "errors": errors,
            "warnings": [],
            "summary": None,
            "scenes": [],
        }
    warnings: list[dict[str, Any]] = []
    strategy = strategy_for_storyboard(storyboard)
    if storyboard.video_type and strategy is None:
        warnings.append(
            {
                "code": "generic_genre",
                "severity": "info",
                "message": f"video_type {storyboard.video_type!r} has no "
                "specialised prompt strategy; the generic strategy is used.",
            }
        )
    elif not storyboard.video_type:
        warnings.append(
            {
                "code": "no_genre",
                "severity": "info",
                "message": "No video_type is set; the generic prompt "
                "strategy is used.",
            }
        )
    scene_ids = {scene.id for scene in storyboard.scenes}
    planning = storyboard.genre_config.get("scene_planning", {})
    if isinstance(planning, dict):
        for scene_id in sorted(set(planning) - scene_ids):
            warnings.append(
                {
                    "code": "orphan_scene_planning",
                    "severity": "warning",
                    "scene_id": scene_id,
                    "message": f"scene_planning refers to unknown scene "
                    f"{scene_id!r}; it will be ignored.",
                }
            )
    from app.studio.lint import inherited_start_state_findings

    warnings.extend(
        inherited_start_state_findings(
            [scene.model_dump(mode="json") for scene in storyboard.scenes]
        )
    )
    registry = create_backend_registry(runway_model=config.RUNWAY_MODEL)
    scenes: list[dict[str, Any]] = []
    elapsed = 0
    for index, scene in enumerate(storyboard.scenes):
        if index and _normalize(
            storyboard.scenes[index - 1].continuity.ending_state
        ) != _normalize(scene.continuity.required_start_state):
            previous = storyboard.scenes[index - 1]
            shared = (set(previous.prop_ids) | set(previous.character_ids)) & (
                set(scene.prop_ids) | set(scene.character_ids)
            )
            warnings.append(
                {
                    "code": "continuity_text_differs",
                    # Different subjects: a scene-specific start state is
                    # expected, so this is informational only.
                    "severity": "warning" if shared else "info",
                    "scene_id": scene.id,
                    "message": f"{scene.id}: required start state differs "
                    "textually from the previous scene's ending state "
                    + (
                        "(diagnostic only)."
                        if shared
                        else "(expected: this scene shows different subjects)."
                    ),
                }
            )
        entry: dict[str, Any] = {
            "id": scene.id,
            "index": index,
            "start_seconds": elapsed,
            "duration_seconds": scene.duration_seconds,
            "action": scene.action,
            "visual_description": scene.visual_description,
            "camera": scene.camera.model_dump(mode="json"),
            "location_id": scene.location_id,
            "character_ids": list(scene.character_ids),
            "prop_ids": list(scene.prop_ids),
            "dialogue": scene.dialogue,
        }
        elapsed += scene.duration_seconds
        try:
            specification = compile_scene(storyboard, scene)
            structured = bool(_structured_blender_requirements(specification))
            entry["structured_geometry"] = structured or bool(
                specification.layers
            )
            entry["has_layers"] = bool(specification.layers)
            for issue in specification.issues:
                warnings.append(
                    {
                        "code": issue.code,
                        "severity": issue.severity,
                        "scene_id": scene.id,
                        "message": f"{scene.id}: {issue.message}",
                    }
                )
        except ValueError as exc:
            entry["structured_geometry"] = False
            entry["has_layers"] = False
            warnings.append(
                {
                    "code": "scene_ir_unavailable",
                    "severity": "warning",
                    "scene_id": scene.id,
                    "message": f"{scene.id}: Scene IR could not be compiled: {exc}",
                }
            )
        try:
            plan = plan_scene(
                storyboard,
                scene,
                registry,
                default_backend=config.VIDEO_PROVIDER,
            )
            entry["recommended_backend"] = plan.backend_route.backend_id
            entry["backend_reason"] = plan.backend_route.reason
            entry["required_capabilities"] = list(
                plan.backend_route.required_capabilities
            )
        except ValueError as exc:
            entry["recommended_backend"] = None
            entry["backend_reason"] = str(exc)
            entry["required_capabilities"] = []
        scenes.append(entry)
    return {
        "valid": True,
        "errors": [],
        "warnings": warnings,
        "summary": {
            "title": storyboard.project.title,
            "description": storyboard.project.description,
            "video_type": storyboard.video_type,
            "genre_recognized": strategy is not None,
            "aspect_ratio": storyboard.project.aspect_ratio,
            "visual_style": storyboard.project.visual_style,
            "declared_duration_seconds": storyboard.project.duration_seconds,
            "computed_duration_seconds": elapsed,
            "scene_count": len(storyboard.scenes),
            "characters": [c.name for c in storyboard.characters],
            "locations": [l.name for l in storyboard.locations],
            "props": [p.name for p in storyboard.props],
        },
        "scenes": scenes,
    }


def validate_upload(data: bytes) -> tuple[Storyboard | None, dict[str, Any]]:
    storyboard, errors = parse_storyboard_bytes(data)
    return storyboard, build_report(storyboard, errors)


def require_valid(data: bytes) -> tuple[Storyboard, dict[str, Any]]:
    storyboard, report = validate_upload(data)
    if storyboard is None:
        raise StudioError(
            "storyboard_invalid",
            "The storyboard has blocking validation errors.",
            status=422,
            details={"report": report},
        )
    return storyboard, report
