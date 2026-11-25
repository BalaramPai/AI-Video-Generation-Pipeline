"""Scene-to-clip breakdown: the editable production plan derived from a storyboard.

Every clip wraps one existing ``Scene`` definition (never a re-implementation
of it) plus the scene's ``genre_config.scene_planning`` entry, so the existing
Scene IR compiler, planner and prompt strategies operate on clips unchanged.
"""
from __future__ import annotations

import copy
from typing import Any, Iterable

from pydantic import ValidationError

from app.storyboard.generator import validate_storyboard_continuity
from app.storyboard.models import Scene, Storyboard
from app.studio.legacy import ai_native_planning, legacy_blender_enabled
from app.studio.errors import Conflict, NotFound, StudioError
from app.studio.lifecycle import (
    add_flag,
    clip_fingerprint,
    has_result,
    invalidate_approval,
    recompute_status,
)
from app.studio.models import (
    BackendSelection,
    Clip,
    ClipStatus,
    Project,
)
from app.studio.store import new_id, utc_now


MAX_CLIP_SECONDS = 10

_TEXT_FIELDS = (
    "visual_description",
    "action",
    "dialogue",
    "shot_intent",
    "blocking",
    "negative_prompt",
    "visual_continuity",
)
_CAMERA_FIELDS = ("shot_type", "angle", "movement", "lens")
_CONTINUITY_FIELDS = (
    "required_start_state",
    "ending_state",
    "character_state",
    "environment_state",
)
_CONTINUITY_AFFECTING = {
    "visual_description",
    "action",
    "camera",
    "continuity",
    "character_ids",
    "prop_ids",
    "location_id",
}
_BOOL_SETTING_KEYS = {"use_end_frame"}
_SETTING_KEYS = {
    "resolution", "frame_rate", "visual_style", "prompt_style"
} | _BOOL_SETTING_KEYS


def title_for_scene(scene: Scene | dict[str, Any], index: int) -> str:
    return f"Clip {index + 1}"


def _planning_for(storyboard: Storyboard, scene_id: str) -> dict[str, Any]:
    planning = storyboard.genre_config.get("scene_planning", {})
    if isinstance(planning, dict) and isinstance(planning.get(scene_id), dict):
        return copy.deepcopy(planning[scene_id])
    return {}


def split_storyboard(storyboard: Storyboard) -> tuple[dict[str, Any], list[Clip]]:
    """Return the scene-less storyboard shell and one clip per scene."""
    document = storyboard.model_dump(mode="json")
    scenes = document.pop("scenes")
    genre_config = dict(document.get("genre_config") or {})
    genre_config.pop("scene_planning", None)
    document["genre_config"] = genre_config
    now = utc_now()
    clips: list[Clip] = []
    for index, scene in enumerate(scenes):
        scene_id = scene["id"]
        planning = _planning_for(storyboard, scene_id)
        clips.append(
            Clip(
                clip_id=new_id("clip", 8),
                scene_id=scene_id,
                name=title_for_scene(scene, index),
                kind="original",
                source_scene_ids=[scene_id],
                scene=copy.deepcopy(scene),
                scene_planning=planning,
                original_scene=copy.deepcopy(scene),
                original_scene_planning=copy.deepcopy(planning),
                updated_at=now,
            )
        )
    return document, clips


# Every hosted model accepts at least this many prompt characters, so a
# director prompt within it is valid whichever model the clip ends up using.
DIRECTOR_PROMPT_BUDGET = 1000


def director_prompt(project: Project, clip: Clip) -> dict[str, Any]:
    from app.studio.director import compose_prompt, shot_plan

    plan = shot_plan(project, clip)
    return {"plan": plan, **compose_prompt(plan, DIRECTOR_PROMPT_BUDGET)}


def _settings_planning(clip: Clip, project: Project | None = None) -> dict[str, Any]:
    planning = ai_native_planning(copy.deepcopy(clip.scene_planning))
    settings = clip.settings or {}
    # An authored video prompt applies to any route (pipeline field
    # genre_config.scene_planning.<scene>.video_prompt).
    if settings.get("video_prompt"):
        planning["video_prompt"] = str(settings["video_prompt"])
    elif (
        project is not None
        and settings.get("prompt_style", "director") == "director"
        and not legacy_blender_enabled()
    ):
        # The default AI prompt: motion-first, from the scene director.
        composed = director_prompt(project, clip)["text"]
        if composed:
            planning["video_prompt"] = composed
    if "scene_specification" in planning:
        return planning
    if settings.get("resolution"):
        planning["resolution"] = list(settings["resolution"])
    if settings.get("frame_rate"):
        planning["frame_rate"] = int(settings["frame_rate"])
    if settings.get("visual_style"):
        planning["visual_style"] = str(settings["visual_style"])
    return planning


def _scene_payload(clip: Clip, previous_scene_id: str | None) -> dict[str, Any]:
    scene = copy.deepcopy(clip.scene)
    scene["id"] = clip.scene_id
    scene["previous_scene_id"] = previous_scene_id
    continuity = dict(scene.get("continuity") or {})
    continuity["previous_scene_id"] = previous_scene_id
    scene["continuity"] = continuity
    return scene


def assemble_storyboard(
    project: Project,
    clips: list[Clip] | None = None,
    *,
    only_referenced: bool = False,
    project_id: str | None = None,
) -> Storyboard:
    clips = project.clips if clips is None else clips
    if not clips:
        raise StudioError(
            "empty_breakdown",
            "The production breakdown has no clips.",
        )
    shell = copy.deepcopy(project.storyboard_shell)
    scenes = [
        _scene_payload(clip, clips[index - 1].scene_id if index else None)
        for index, clip in enumerate(clips)
    ]
    shell["scenes"] = scenes
    shell["project"]["duration_seconds"] = sum(
        scene["duration_seconds"] for scene in scenes
    )
    genre_config = dict(shell.get("genre_config") or {})
    genre_config["scene_planning"] = {
        clip.scene_id: _settings_planning(clip, project) for clip in clips
    }
    if project_id is not None:
        genre_config["project_id"] = project_id
    shell["genre_config"] = genre_config
    if only_referenced:
        locations = {scene["location_id"] for scene in scenes}
        characters = {i for scene in scenes for i in scene["character_ids"]}
        props = {i for scene in scenes for i in scene["prop_ids"]}
        shell["locations"] = [
            item for item in shell["locations"] if item["id"] in locations
        ]
        shell["characters"] = [
            item for item in shell["characters"] if item["id"] in characters
        ]
        shell["props"] = [
            item for item in shell["props"] if item["id"] in props
        ]
    try:
        return Storyboard.model_validate(shell)
    except ValidationError as exc:
        raise StudioError(
            "breakdown_invalid",
            "The working storyboard is invalid: " + _first_error(exc),
            status=422,
        ) from exc


def assemble_clip_storyboard(project: Project, clip: Clip) -> Storyboard:
    """A single-scene storyboard that the existing engine can execute."""
    return assemble_storyboard(
        project,
        [clip],
        only_referenced=True,
        project_id=project.project_id,
    )


def _first_error(exc: ValidationError) -> str:
    items = exc.errors()
    if not items:
        return str(exc)
    first = items[0]
    location = ".".join(str(part) for part in first.get("loc", ()))
    return f"{location}: {first.get('msg', 'invalid value')}"


def validate_working_storyboard(project: Project) -> list[str]:
    """Run the existing continuity validation over the working breakdown."""
    try:
        validate_storyboard_continuity(assemble_storyboard(project))
    except StudioError as exc:
        return [exc.message]
    except ValueError as exc:
        return [str(exc)]
    return []


def timeline(project: Project) -> list[dict[str, Any]]:
    elapsed = 0
    entries = []
    for clip in project.clips:
        duration = int(clip.scene["duration_seconds"])
        entries.append(
            {
                "clip_id": clip.clip_id,
                "start_seconds": elapsed,
                "end_seconds": elapsed + duration,
                "duration_seconds": duration,
            }
        )
        elapsed += duration
    return entries


def find_clip(project: Project, clip_id: str) -> Clip:
    for clip in project.clips:
        if clip.clip_id == clip_id:
            return clip
    raise NotFound("Clip", clip_id)


def find_clip_any(project: Project, clip_id: str) -> Clip:
    """Find a clip in the live breakdown or among archived (replaced) clips."""
    for clip in [*project.clips, *project.archived_clips]:
        if clip.clip_id == clip_id:
            return clip
    raise NotFound("Clip", clip_id)


def clip_index(project: Project, clip_id: str) -> int:
    for index, clip in enumerate(project.clips):
        if clip.clip_id == clip_id:
            return index
    raise NotFound("Clip", clip_id)


# ---------------------------------------------------------------------------
# State invalidation
# ---------------------------------------------------------------------------


def mark_clip_changed(
    project: Project,
    clip: Clip,
    *,
    reason: str,
    timing_changed: bool = False,
    continuity_changed: bool = False,
) -> dict[str, Any]:
    """Invalidate approval for a modified clip and flag impacted neighbours."""
    clip.content_revision += 1
    clip.updated_at = utc_now()
    was_approved = clip.status == ClipStatus.APPROVED
    invalidate_approval(clip, reason)
    recompute_status(clip)
    affected: list[str] = []
    index = clip_index(project, clip.clip_id)
    # Only clips that already have a result can be invalidated by a change
    # upstream; un-generated clips will simply be produced with the new state.
    later = [
        item
        for item in project.clips[index + 1 :]
        if has_result(item)
    ]
    if timing_changed:
        for item in later:
            add_flag(
                item,
                "timeline_shifted",
                f"Timing of {clip.name} changed; this clip's position in the "
                "timeline moved.",
                source_clip_id=clip.clip_id,
            )
            affected.append(item.clip_id)
    elif continuity_changed:
        following = project.clips[index + 1 : index + 2]
        if following and has_result(following[0]):
            add_flag(
                following[0],
                "upstream_changed",
                f"{clip.name} was modified; check continuity into this clip.",
                source_clip_id=clip.clip_id,
            )
            affected.append(following[0].clip_id)
    return {
        "approval_invalidated": was_approved,
        "downstream_flagged": affected,
    }


# ---------------------------------------------------------------------------
# Editing
# ---------------------------------------------------------------------------


def _explicit_spec(clip: Clip) -> dict[str, Any] | None:
    spec = clip.scene_planning.get("scene_specification")
    return spec if isinstance(spec, dict) else None


def has_layers(clip: Clip) -> bool:
    if not legacy_blender_enabled():
        return False
    spec = _explicit_spec(clip)
    return bool(clip.scene_planning.get("layers")) or bool(
        spec and spec.get("layers")
    )


def _validated_scene(clip: Clip, payload: dict[str, Any]) -> dict[str, Any]:
    try:
        scene = Scene.model_validate(payload)
    except ValidationError as exc:
        raise StudioError(
            "invalid_clip",
            "The edit produces an invalid scene: " + _first_error(exc),
            status=422,
        ) from exc
    return scene.model_dump(mode="json")


def apply_clip_patch(
    project: Project,
    clip: Clip,
    patch: dict[str, Any],
) -> dict[str, Any]:
    """Apply user edits to a clip's working scene definition."""
    allowed = (
        {"name", "needs_review", "settings", "camera", "continuity",
         "duration_seconds", "character_ids", "prop_ids", "location_id"}
        | set(_TEXT_FIELDS)
    )
    unknown = sorted(set(patch) - allowed)
    if unknown:
        raise StudioError(
            "unsupported_fields",
            "These fields cannot be edited: " + ", ".join(unknown),
            status=422,
        )
    if clip.status == ClipStatus.GENERATING:
        raise Conflict(
            "clip_busy", "A clip cannot be edited while it is generating."
        )
    before = clip_fingerprint(clip)
    scene = copy.deepcopy(clip.scene)
    touched: set[str] = set()
    timing_changed = False

    if "name" in patch:
        name = str(patch["name"]).strip()
        if not name or len(name) > 120:
            raise StudioError(
                "invalid_name", "Clip name must be 1-120 characters."
            )
        clip.name = name
    for field in _TEXT_FIELDS:
        if field in patch:
            value = patch[field]
            if value is not None and not isinstance(value, str):
                raise StudioError(
                    "invalid_clip", f"{field} must be text.", status=422
                )
            if len(value or "") > 8000:
                raise StudioError(
                    "invalid_clip", f"{field} is too long.", status=422
                )
            scene[field] = value if field == "dialogue" else (value or "")
            if field == "dialogue" and value is not None and not value.strip():
                scene[field] = None
            touched.add(field)
    if "camera" in patch:
        camera = dict(scene["camera"])
        for key, value in (patch["camera"] or {}).items():
            if key not in _CAMERA_FIELDS:
                raise StudioError(
                    "unsupported_fields",
                    f"camera.{key} cannot be edited.",
                    status=422,
                )
            if key == "lens":
                camera[key] = (str(value).strip() or None) if value else None
            else:
                camera[key] = str(value or "")
        scene["camera"] = camera
        touched.add("camera")
    if "continuity" in patch:
        continuity = dict(scene["continuity"])
        for key, value in (patch["continuity"] or {}).items():
            if key not in _CONTINUITY_FIELDS:
                raise StudioError(
                    "unsupported_fields",
                    f"continuity.{key} cannot be edited.",
                    status=422,
                )
            continuity[key] = value
        scene["continuity"] = continuity
        touched.add("continuity")
    shell_ids = {
        "location_id": {i["id"] for i in project.storyboard_shell["locations"]},
        "character_ids": {
            i["id"] for i in project.storyboard_shell["characters"]
        },
        "prop_ids": {i["id"] for i in project.storyboard_shell["props"]},
    }
    for field in ("location_id", "character_ids", "prop_ids"):
        if field in patch:
            value = patch[field]
            values = [value] if field == "location_id" else value
            if not isinstance(values, list) or any(
                item not in shell_ids[field] for item in values
            ):
                raise StudioError(
                    "invalid_clip",
                    f"{field} references an unknown storyboard entity.",
                    status=422,
                )
            scene[field] = value
            touched.add(field)
    if "duration_seconds" in patch:
        duration = patch["duration_seconds"]
        if (
            isinstance(duration, bool)
            or not isinstance(duration, int)
            or not 1 <= duration <= MAX_CLIP_SECONDS
        ):
            raise StudioError(
                "invalid_duration",
                f"Clip duration must be a whole number from 1 to "
                f"{MAX_CLIP_SECONDS} seconds.",
                status=422,
            )
        if duration != scene["duration_seconds"]:
            _retime_specification(clip, duration)
            scene["duration_seconds"] = duration
            timing_changed = True
    if "settings" in patch:
        settings = dict(clip.settings)
        for key, value in (patch["settings"] or {}).items():
            if key not in _SETTING_KEYS:
                raise StudioError(
                    "unsupported_fields",
                    f"Generation setting {key!r} is not supported.",
                    status=422,
                )
            if value in (None, "", []):
                settings.pop(key, None)
                continue
            if key == "resolution":
                if (
                    not isinstance(value, list)
                    or len(value) != 2
                    or not all(
                        isinstance(v, int) and 64 <= v <= 7680 for v in value
                    )
                ):
                    raise StudioError(
                        "invalid_setting",
                        "resolution must be [width, height] in pixels.",
                        status=422,
                    )
            elif key == "frame_rate":
                if not isinstance(value, int) or not 1 <= value <= 120:
                    raise StudioError(
                        "invalid_setting",
                        "frame_rate must be a whole number from 1 to 120.",
                        status=422,
                    )
            elif key == "prompt_style":
                if value not in {"director", "detailed"}:
                    raise StudioError(
                        "invalid_setting",
                        "prompt_style must be 'director' (motion-first) or "
                        "'detailed' (full scene description).",
                        status=422,
                    )
            elif key in _BOOL_SETTING_KEYS:
                if not isinstance(value, bool):
                    raise StudioError(
                        "invalid_setting", f"{key} must be true or false.", status=422
                    )
            elif not isinstance(value, str) or len(value) > 500:
                raise StudioError(
                    "invalid_setting", "visual_style must be text.", status=422
                )
            settings[key] = value
        clip.settings = settings
    if "needs_review" in patch:
        if patch["needs_review"]:
            add_flag(clip, "manual_review", "Marked for review by the user.")
        else:
            clip.flags = []

    if touched or timing_changed:
        clip.scene = _validated_scene(clip, _scene_payload_from(clip, scene))
        _check_single_clip(project, clip)
    changed = clip_fingerprint(clip) != before
    result: dict[str, Any] = {
        "changed": changed,
        "approval_invalidated": False,
        "downstream_flagged": [],
    }
    if changed:
        result.update(
            mark_clip_changed(
                project,
                clip,
                reason="Clip was edited after it was generated or approved.",
                timing_changed=timing_changed,
                continuity_changed=bool(touched & _CONTINUITY_AFFECTING),
            )
        )
    return result


def _scene_payload_from(clip: Clip, scene: dict[str, Any]) -> dict[str, Any]:
    payload = copy.deepcopy(scene)
    payload["id"] = clip.scene_id
    return payload


def _check_single_clip(project: Project, clip: Clip) -> None:
    try:
        validate_storyboard_continuity(
            assemble_clip_storyboard(project, clip)
        )
    except ValueError as exc:
        raise StudioError("invalid_clip", str(exc), status=422) from exc


def _retime_specification(clip: Clip, duration: int) -> None:
    spec = _explicit_spec(clip)
    if spec is None:
        return
    latest = max(
        (
            float(action.get("end_time_seconds") or 0)
            for action in spec.get("actions", [])
        ),
        default=0.0,
    )
    if latest > duration or has_layers(clip):
        raise StudioError(
            "structured_timing",
            "This clip has a structured scene specification with timed "
            "actions or layers; shortening it below its last action (or "
            "retiming layers) must be done in the source storyboard.",
            status=422,
        )
    spec["duration_seconds"] = float(duration)


# ---------------------------------------------------------------------------
# Structure: split / merge / reorder / revert
# ---------------------------------------------------------------------------


def _unique_scene_ids(project: Project, base: str, count: int) -> list[str]:
    taken = {clip.scene_id for clip in project.clips}
    taken |= {clip.scene_id for clip in project.archived_clips}
    ids: list[str] = []
    counter = 1
    while len(ids) < count:
        candidate = f"{base}_part{counter}"
        if candidate not in taken:
            ids.append(candidate)
            taken.add(candidate)
        counter += 1
    return ids


def _archive(project: Project, clip: Clip, reason: str) -> None:
    clip.status_reason = reason
    project.archived_clips.append(clip)


def split_clip(
    project: Project,
    clip_id: str,
    at_seconds: int,
) -> list[Clip]:
    clip = find_clip(project, clip_id)
    duration = int(clip.scene["duration_seconds"])
    if (
        isinstance(at_seconds, bool)
        or not isinstance(at_seconds, int)
        or not 1 <= at_seconds < duration
    ):
        raise StudioError(
            "invalid_split",
            f"Choose a whole-second split point between 1 and "
            f"{duration - 1} for this {duration}s clip.",
            status=422,
        )
    if clip.status == ClipStatus.GENERATING:
        raise Conflict(
            "clip_busy", "A clip cannot be split while it is generating."
        )
    if has_layers(clip):
        raise StudioError(
            "split_unsupported",
            "Layered (hybrid) scenes cannot be split automatically because "
            "layer timing and routing are defined by the source storyboard.",
            status=422,
        )
    first_planning = copy.deepcopy(clip.scene_planning)
    second_planning = copy.deepcopy(clip.scene_planning)
    spec = _explicit_spec(clip)
    parts = [(0, at_seconds), (at_seconds, duration)]
    ids = _unique_scene_ids(project, clip.scene_id, 2)
    if spec is not None:
        first_planning["scene_specification"] = _slice_specification(
            spec, ids[0], *parts[0]
        )
        second_planning["scene_specification"] = _slice_specification(
            spec, ids[1], *parts[1]
        )
    now = utc_now()
    pieces: list[Clip] = []
    for number, ((start, end), scene_id, planning) in enumerate(
        zip(parts, ids, (first_planning, second_planning)), start=1
    ):
        scene = copy.deepcopy(clip.scene)
        scene["id"] = scene_id
        scene["duration_seconds"] = end - start
        note = (
            f"Part {number} of 2 of {clip.scene_id}: seconds {start}-{end} "
            "of the original beat."
        )
        scene["shot_intent"] = (
            f"{scene.get('shot_intent', '')} {note}".strip()
        )
        if number == 1:
            scene["continuity"] = {
                **scene["continuity"],
                "ending_state": (
                    f"Mid-action at {end}s of the original beat "
                    f"({clip.scene['action']})"
                ),
                "expected_end": None,
            }
        else:
            scene["dialogue"] = None
            scene["continuity"] = {
                **scene["continuity"],
                "required_start_state": pieces[0].scene["continuity"][
                    "ending_state"
                ],
                "expected_start": None,
            }
        pieces.append(
            Clip(
                clip_id=new_id("clip", 8),
                scene_id=scene_id,
                name=f"{clip.name} (part {number})",
                kind="split",
                source_scene_ids=list(clip.source_scene_ids),
                parent_clip_ids=[clip.clip_id],
                scene=scene,
                scene_planning=planning,
                original_scene=copy.deepcopy(scene),
                original_scene_planning=copy.deepcopy(planning),
                backend_selection=clip.backend_selection.model_copy(),
                settings=copy.deepcopy(clip.settings),
                updated_at=now,
            )
        )
        add_flag(
            pieces[-1],
            "split_review",
            "Created by splitting a clip: review the description, action and "
            "continuity for this part.",
            source_clip_id=clip.clip_id,
        )
    index = clip_index(project, clip.clip_id)
    _archive(project, clip, "Replaced by a split into two clips.")
    project.clips[index : index + 1] = pieces
    for piece in pieces:
        _check_single_clip(project, piece)
    _flag_after(project, pieces[-1], "timeline_shifted",
                "A preceding clip was split; check continuity and timing.")
    return pieces


def _slice_specification(
    spec: dict[str, Any],
    scene_id: str,
    start: int,
    end: int,
) -> dict[str, Any]:
    actions = []
    for action in spec.get("actions", []):
        begin = action.get("start_time_seconds")
        finish = action.get("end_time_seconds")
        if begin is None or finish is None:
            raise StudioError(
                "split_unsupported",
                f"Action {action.get('action_id')!r} has no explicit timing, "
                "so the structured scene cannot be split safely.",
                status=422,
            )
        if begin < end and finish > start and not (
            begin >= start and finish <= end
        ):
            raise StudioError(
                "split_unsupported",
                f"Action {action.get('action_id')!r} spans the split point; "
                "choose a split between actions.",
                status=422,
            )
        if begin >= start and finish <= end:
            shifted = copy.deepcopy(action)
            shifted["start_time_seconds"] = begin - start
            shifted["end_time_seconds"] = finish - start
            shifted.pop("duration_seconds", None)
            actions.append(shifted)
    sliced = copy.deepcopy(spec)
    sliced["scene_id"] = scene_id
    sliced["duration_seconds"] = float(end - start)
    sliced["actions"] = actions
    return sliced


def merge_clips(
    project: Project,
    first_id: str,
    second_id: str,
) -> Clip:
    first_index = clip_index(project, first_id)
    second_index = clip_index(project, second_id)
    if second_index != first_index + 1:
        raise StudioError(
            "merge_unsupported",
            "Only adjacent clips can be merged.",
            status=422,
        )
    first = project.clips[first_index]
    second = project.clips[second_index]
    for clip in (first, second):
        if clip.status == ClipStatus.GENERATING:
            raise Conflict(
                "clip_busy", "A clip cannot be merged while it is generating."
            )
        if _explicit_spec(clip) is not None or has_layers(clip):
            raise StudioError(
                "merge_unsupported",
                f"{clip.name} has a structured scene specification or "
                "layers; merging structured scenes is not supported.",
                status=422,
            )
    if first.scene["location_id"] != second.scene["location_id"]:
        raise StudioError(
            "merge_unsupported",
            "Clips in different locations cannot be merged.",
            status=422,
        )
    total = first.scene["duration_seconds"] + second.scene["duration_seconds"]
    if total > MAX_CLIP_SECONDS:
        raise StudioError(
            "merge_unsupported",
            f"The merged clip would be {total}s; the pipeline limit is "
            f"{MAX_CLIP_SECONDS}s per clip.",
            status=422,
        )
    a, b = first.scene, second.scene
    scene = copy.deepcopy(a)
    scene["id"] = _unique_scene_ids(
        project, f"{first.scene_id}_{second.scene_id}", 1
    )[0]
    scene["duration_seconds"] = total
    scene["visual_description"] = (
        f"{a['visual_description'].rstrip()} Then: "
        f"{b['visual_description'].lstrip()}"
    )
    scene["action"] = f"{a['action'].rstrip()} Then: {b['action'].lstrip()}"
    dialogues = [d for d in (a.get("dialogue"), b.get("dialogue")) if d]
    scene["dialogue"] = " ".join(dialogues) if dialogues else None
    for field in ("blocking", "shot_intent", "visual_continuity",
                  "negative_prompt"):
        parts = [p for p in (a.get(field), b.get(field)) if p]
        scene[field] = " ".join(dict.fromkeys(parts))
    scene["character_ids"] = list(
        dict.fromkeys(a["character_ids"] + b["character_ids"])
    )
    scene["prop_ids"] = list(dict.fromkeys(a["prop_ids"] + b["prop_ids"]))
    if a["camera"]["movement"] != b["camera"]["movement"]:
        scene["camera"] = {
            **a["camera"],
            "movement": f"{a['camera']['movement']}, then "
            f"{b['camera']['movement']}",
        }
    scene["continuity"] = {
        **a["continuity"],
        "ending_state": b["continuity"]["ending_state"],
        "expected_end": b["continuity"].get("expected_end"),
    }
    planning = copy.deepcopy(first.scene_planning)
    merged = Clip(
        clip_id=new_id("clip", 8),
        scene_id=scene["id"],
        name=f"{first.name} + {second.name}",
        kind="merged",
        source_scene_ids=list(
            dict.fromkeys(first.source_scene_ids + second.source_scene_ids)
        ),
        parent_clip_ids=[first.clip_id, second.clip_id],
        scene=scene,
        scene_planning=planning,
        original_scene=copy.deepcopy(scene),
        original_scene_planning=copy.deepcopy(planning),
        backend_selection=first.backend_selection.model_copy(),
        settings=copy.deepcopy(first.settings),
        updated_at=utc_now(),
    )
    add_flag(
        merged,
        "merge_review",
        "Created by merging two clips: review the combined description, "
        "action and camera.",
        source_clip_id=first.clip_id,
    )
    _archive(project, first, "Replaced by a merged clip.")
    _archive(project, second, "Replaced by a merged clip.")
    project.clips[first_index : second_index + 1] = [merged]
    _check_single_clip(project, merged)
    _flag_after(project, merged, "timeline_shifted",
                "A preceding clip was merged; check continuity and timing.")
    return merged


def _flag_after(
    project: Project,
    clip: Clip,
    code: str,
    message: str,
) -> None:
    index = clip_index(project, clip.clip_id)
    for later in project.clips[index + 1 :]:
        add_flag(later, code, message, source_clip_id=clip.clip_id)


def reorder_clips(project: Project, ordered_ids: Iterable[str]) -> list[str]:
    ordered = list(ordered_ids)
    current = [clip.clip_id for clip in project.clips]
    if sorted(ordered) != sorted(current) or len(set(ordered)) != len(ordered):
        raise StudioError(
            "invalid_order",
            "The new order must contain every clip exactly once.",
            status=422,
        )
    if ordered == current:
        return []
    by_id = {clip.clip_id: clip for clip in project.clips}
    old_previous = {
        clip.clip_id: (current[index - 1] if index else None)
        for index, clip in enumerate(project.clips)
    }
    project.clips = [by_id[clip_id] for clip_id in ordered]
    affected: list[str] = []
    for index, clip_id in enumerate(ordered):
        previous = ordered[index - 1] if index else None
        if previous != old_previous[clip_id]:
            clip = by_id[clip_id]
            add_flag(
                clip,
                "reordered",
                "The preceding clip changed after reordering; check "
                "continuity.",
            )
            clip.content_revision += 1
            clip.updated_at = utc_now()
            affected.append(clip_id)
    return affected


def _restore_original(clip: Clip) -> bool:
    if clip.original_scene is None:
        raise StudioError(
            "no_original", "This clip has no original definition."
        )
    before = clip_fingerprint(clip)
    clip.scene = copy.deepcopy(clip.original_scene)
    clip.scene_planning = copy.deepcopy(clip.original_scene_planning or {})
    clip.settings = {}
    clip.flags = []
    return clip_fingerprint(clip) != before


def revert_clip(project: Project, clip_id: str) -> dict[str, Any]:
    clip = find_clip(project, clip_id)
    if clip.status == ClipStatus.GENERATING:
        raise Conflict(
            "clip_busy", "A clip cannot be reverted while it is generating."
        )
    result = {"changed": _restore_original(clip), "approval_invalidated": False,
              "downstream_flagged": []}
    if result["changed"]:
        result.update(
            mark_clip_changed(
                project,
                clip,
                reason="Reverted to the original storyboard definition.",
                timing_changed=True,
                continuity_changed=True,
            )
        )
    return result


def revert_breakdown(project: Project, storyboard: Storyboard) -> None:
    """Rebuild the breakdown from the original storyboard, keeping history."""
    if any(c.status == ClipStatus.GENERATING for c in project.clips):
        raise Conflict(
            "clip_busy",
            "The breakdown cannot be reverted while a clip is generating.",
        )
    _, fresh = split_storyboard(storyboard)
    existing = {
        clip.scene_id: clip
        for clip in project.clips
        if clip.kind == "original"
    }
    archived_originals = {
        clip.scene_id: clip
        for clip in project.archived_clips
        if clip.kind == "original"
    }
    previous_clips = list(project.clips)
    rebuilt: list[Clip] = []
    changed: list[Clip] = []
    for new_clip in fresh:
        old = existing.pop(new_clip.scene_id, None)
        if old is None:
            # Restore an original clip that an earlier split/merge archived,
            # so its stable ID and generation history come back with it.
            old = archived_originals.pop(new_clip.scene_id, None)
            if old is not None:
                project.archived_clips.remove(old)
                old.status_reason = ""
        if old is None:
            rebuilt.append(new_clip)
            continue
        if _restore_original(old):
            changed.append(old)
        rebuilt.append(old)
    kept = {id(clip) for clip in rebuilt}
    for clip in previous_clips:
        if id(clip) not in kept:
            _archive(project, clip, "Removed by reverting the breakdown.")
    project.clips = rebuilt
    for index, clip in enumerate(project.clips):
        clip.name = title_for_scene(clip.scene, index)
    for clip in changed:
        mark_clip_changed(
            project,
            clip,
            reason="Reverted to the original storyboard definition.",
        )
    for index, clip in enumerate(project.clips):
        if index and clip.kind == "original" and has_result(clip):
            add_flag(
                clip,
                "reverted",
                "The breakdown was reverted; confirm continuity.",
            )


def set_backend_selection(
    project: Project,
    clip: Clip,
    selection: BackendSelection,
) -> dict[str, Any]:
    if clip.status == ClipStatus.GENERATING:
        raise Conflict(
            "clip_busy",
            "The backend cannot change while this clip is generating.",
        )
    before = clip_fingerprint(clip)
    clip.backend_selection = selection
    result = {"changed": False, "approval_invalidated": False,
              "downstream_flagged": []}
    if clip_fingerprint(clip) != before:
        result["changed"] = True
        result.update(
            mark_clip_changed(
                project,
                clip,
                reason="Backend selection changed after approval.",
            )
        )
    return result
