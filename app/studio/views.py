"""Serializable read models for the API/UI (no absolute filesystem paths)."""
from __future__ import annotations

import json
from typing import Any

from app.studio.audio import DEFAULTS as _AUDIO_DEFAULTS
from app.studio.legacy import legacy_blender_enabled
from app.studio.breakdown import timeline
from app.studio.lifecycle import (
    active_generation,
    clip_fingerprint,
)
from app.studio.models import (
    ApprovalStatus,
    Clip,
    ClipStatus,
    Generation,
    GenerationStatus,
    Project,
)
from app.studio.store import ProjectStore


def generation_gate(project: Project, clip: Clip) -> tuple[bool, str]:
    """Sequential approval flow: earlier clips must be approved first.

    A clip with its own approved first-frame image does not use any earlier
    clip's output (its first frame would otherwise be the previous approved
    clip's last frame), so it may be generated in any order. Compiling still
    needs every clip approved.
    """
    if project.storyboard is None:
        return False, "Upload a storyboard first."
    if active_generation(clip) is not None:
        return False, "This clip is already generating."
    for other in project.clips:
        if other is not clip and active_generation(other) is not None:
            return False, f"{other.name} is currently generating."
    if clip.reference_image is not None:
        return True, ""
    for earlier in project.clips:
        if earlier is clip:
            break
        if earlier.status != ClipStatus.APPROVED:
            return False, f"Approve {earlier.name} before generating this clip."
    return True, ""


def _url(project_id: str, *parts: str) -> str:
    return "/api/projects/" + project_id + "/" + "/".join(parts)


def resume_possible(
    store: ProjectStore,
    project_id: str,
    clip: Clip,
    generation: Generation,
) -> bool:
    """True only when the existing pipeline can safely resume this attempt.

    The pipeline resumes a failed scene only from a submitted provider task
    (it refuses to repeat or overwrite partial work otherwise), so the UI
    offers Resume only in that situation and otherwise offers a new version.
    """
    if (
        generation.status
        not in {GenerationStatus.FAILED, GenerationStatus.INTERRUPTED}
        or not generation.workflow_id
        or active_generation(clip) is not None
    ):
        return False
    try:
        directory = store.resolve(
            project_id,
            f"clips/{clip.clip_id}/generations/{generation.generation_id}",
        )
    except Exception:  # noqa: BLE001
        return False
    for path in directory.glob("run_*/scene_*.runway-task.json"):
        try:
            state = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if isinstance(state, dict) and state.get("status") == "submitted":
            return True
    return False


def generation_view(
    store: ProjectStore,
    project: Project,
    clip: Clip,
    generation: Generation,
) -> dict[str, Any]:
    pid = project.project_id
    video_ok = False
    if generation.output_path:
        try:
            video_ok = store.resolve(pid, generation.output_path).is_file()
        except Exception:  # noqa: BLE001 - treated as a missing artifact
            video_ok = False
    thumb_ok = False
    if generation.thumbnail_path:
        try:
            thumb_ok = store.resolve(pid, generation.thumbnail_path).is_file()
        except Exception:  # noqa: BLE001
            thumb_ok = False
    stale = (
        generation.status == GenerationStatus.COMPLETED
        and generation.clip_fingerprint != clip_fingerprint(clip)
    )
    base = ("clips", clip.clip_id, "generations", generation.generation_id)
    return {
        "generation_id": generation.generation_id,
        "number": generation.number,
        "backend": generation.backend,
        "backend_mode": generation.backend_mode,
        "provider_label": generation.provider_label,
        "model": generation.model,
        "prompt_override": generation.prompt_override,
        "mock": generation.mock,
        "status": generation.status.value,
        "prompt": generation.prompt,
        "settings": generation.settings,
        "created_at": generation.created_at,
        "started_at": generation.started_at,
        "finished_at": generation.finished_at,
        "error": generation.error,
        "error_code": generation.error_code,
        "approval_status": generation.approval_status.value,
        "approval_decided_at": generation.approval_decided_at,
        "approval_note": generation.approval_note,
        "media": generation.media,
        "layers": generation.layers,
        "validation": generation.validation,
        "quality": generation.quality,
        "cost": generation.cost,
        "first_frame_source": generation.first_frame_source,
        "end_frame_used": generation.end_frame_used,
        "continuity_source_generation_id": (
            generation.continuity_source_generation_id
        ),
        "progress": generation.progress,
        "events": generation.events[-20:],
        "workflow_id": generation.workflow_id,
        "artifact_available": video_ok,
        "video_url": _url(pid, *base, "video") if video_ok else None,
        "thumbnail_url": _url(pid, *base, "thumbnail") if thumb_ok else None,
        "stale": stale,
        "approvable": (
            generation.status == GenerationStatus.COMPLETED
            and video_ok
            and not stale
            and generation.approval_status != ApprovalStatus.APPROVED
            and active_generation(clip) is None
        ),
        "rejectable": (
            generation.status == GenerationStatus.COMPLETED
            and generation.approval_status != ApprovalStatus.REJECTED
            and active_generation(clip) is None
        ),
        "resumable": resume_possible(store, pid, clip, generation),
        "cancellable": generation.status
        in {GenerationStatus.QUEUED, GenerationStatus.RUNNING},
        "paid_provider_confirmed": generation.paid_provider_confirmed,
    }


_SCENE_FIELDS = (
    "visual_description",
    "action",
    "dialogue",
    "shot_intent",
    "blocking",
    "negative_prompt",
    "visual_continuity",
    "location_id",
    "character_ids",
    "prop_ids",
    "camera",
    "continuity",
    "duration_seconds",
)


def clip_view(
    store: ProjectStore,
    project: Project,
    clip: Clip,
    index: int,
    start_seconds: int,
) -> dict[str, Any]:
    pid = project.project_id
    allowed, reason = generation_gate(project, clip)
    generations = [
        generation_view(store, project, clip, g) for g in clip.generations
    ]
    approved = next(
        (g for g in generations if g["generation_id"] == clip.approved_generation_id),
        None,
    )
    completed = [g for g in generations if g["status"] == "completed"]
    shown = approved or (completed[-1] if completed else None)
    scene = {key: clip.scene.get(key) for key in _SCENE_FIELDS}
    modified = (
        clip.original_scene is not None
        and (
            clip.scene != clip.original_scene
            or clip.scene_planning != (clip.original_scene_planning or {})
        )
    )
    selection = clip.backend_selection
    return {
        "clip_id": clip.clip_id,
        "scene_id": clip.scene_id,
        "name": clip.name,
        "kind": clip.kind,
        "index": index,
        "source_scene_ids": clip.source_scene_ids,
        "start_seconds": start_seconds,
        "end_seconds": start_seconds + int(clip.scene["duration_seconds"]),
        "duration_seconds": int(clip.scene["duration_seconds"]),
        "scene": scene,
        "original_scene": (
            {k: clip.original_scene.get(k) for k in _SCENE_FIELDS}
            if clip.original_scene
            else None
        ),
        "modified": bool(modified),
        "structured": legacy_blender_enabled()
        and (
            "scene_specification" in clip.scene_planning
            or bool(clip.scene_planning.get("layers"))
        ),
        "settings": clip.settings,
        "status": clip.status.value,
        "status_reason": clip.status_reason,
        "flags": [flag.model_dump(mode="json") for flag in clip.flags],
        "needs_review": bool(clip.flags),
        "backend_selection": selection.model_dump(mode="json"),
        "reference_image": (
            {
                "filename": clip.reference_image.filename,
                "width": clip.reference_image.width,
                "height": clip.reference_image.height,
                "sha256": clip.reference_image.sha256,
                "url": _url(pid, "clips", clip.clip_id, "reference"),
            }
            if clip.reference_image
            else None
        ),
        "end_frame_image": (
            {
                "filename": clip.end_frame_image.filename,
                "width": clip.end_frame_image.width,
                "height": clip.end_frame_image.height,
            }
            if clip.end_frame_image
            else None
        ),
        "generations": generations,
        "approved_generation_id": clip.approved_generation_id,
        "version_count": len(
            [g for g in generations if g["status"] == "completed"]
        ),
        "latest_generation_id": (
            generations[-1]["generation_id"] if generations else None
        ),
        "shown_generation_id": shown["generation_id"] if shown else None,
        "thumbnail_url": shown["thumbnail_url"] if shown else None,
        "video_url": shown["video_url"] if shown else None,
        "can_generate": {"allowed": allowed, "reason": reason},
        "needs_reopen_confirmation": clip.status == ClipStatus.APPROVED,
        "content_revision": clip.content_revision,
        "fingerprint": clip_fingerprint(clip),
    }


def compile_blockers(
    store: ProjectStore,
    project: Project,
) -> list[dict[str, str]]:
    from app.studio.compilation import CompileInput, verify_inputs

    blockers: list[dict[str, str]] = []
    if not project.clips:
        return [{"code": "no_clips", "message": "There are no clips."}]
    inputs: list[CompileInput] = []
    for clip in project.clips:
        if clip.status != ClipStatus.APPROVED:
            blockers.append(
                {
                    "clip_id": clip.clip_id,
                    "code": "not_approved",
                    "message": f"{clip.name} is {clip.status.value.replace('_', ' ')}; "
                    "every clip must be approved.",
                }
            )
            continue
        generation = next(
            g for g in clip.generations
            if g.generation_id == clip.approved_generation_id
        )
        inputs.append(
            CompileInput(
                clip_id=clip.clip_id,
                name=clip.name,
                path=store.resolve(project.project_id, generation.output_path),
                duration_seconds=int(clip.scene["duration_seconds"]),
                expected_sha256=generation.output_sha256,
            )
        )
    blockers.extend(verify_inputs(inputs))
    return blockers


def compilation_view(
    store: ProjectStore,
    project: Project,
    record,
) -> dict[str, Any]:
    pid = project.project_id
    current = [
        {"clip_id": clip.clip_id, "generation_id": clip.approved_generation_id}
        for clip in project.clips
    ]
    recorded = [
        {"clip_id": item["clip_id"], "generation_id": item["generation_id"]}
        for item in record.clip_inputs
    ]
    stale = record.status == "completed" and recorded != current
    video_ok = False
    if record.output_path:
        try:
            video_ok = store.resolve(pid, record.output_path).is_file()
        except Exception:  # noqa: BLE001
            video_ok = False
    return {
        "compilation_id": record.compilation_id,
        "number": record.number,
        "status": record.status,
        "created_at": record.created_at,
        "started_at": record.started_at,
        "finished_at": record.finished_at,
        "clip_inputs": record.clip_inputs,
        "output_path": record.output_path,
        "error": record.error,
        "report": record.report,
        "stale": stale,
        "stale_reason": (
            "Approved clips changed after this video was compiled."
            if stale
            else ""
        ),
        "artifact_available": video_ok,
        "video_url": (
            _url(pid, "compilations", record.compilation_id, "video")
            if video_ok
            else None
        ),
    }


def project_status(project: Project) -> str:
    if project.storyboard is None:
        return "new"
    if any(c.status in {"queued", "running"} for c in project.compilations):
        return "compiling"
    clips = project.clips
    all_approved = bool(clips) and all(
        c.status == ClipStatus.APPROVED for c in clips
    )
    if all_approved:
        latest = next(
            (c for c in reversed(project.compilations) if c.status == "completed"),
            None,
        )
        if latest is not None:
            recorded = [
                (i["clip_id"], i["generation_id"]) for i in latest.clip_inputs
            ]
            current = [(c.clip_id, c.approved_generation_id) for c in clips]
            if recorded == current:
                return "completed"
        return "ready_to_compile"
    if any(
        c.status != ClipStatus.PENDING or c.generations for c in clips
    ):
        return "in_progress"
    return "storyboard_ready"


def project_summary(store: ProjectStore, project: Project) -> dict[str, Any]:
    clips = project.clips
    approved = sum(1 for c in clips if c.status == ClipStatus.APPROVED)
    latest = next(
        (c for c in reversed(project.compilations) if c.status == "completed"),
        None,
    )
    final_url = None
    if latest is not None and latest.output_path:
        try:
            if store.resolve(project.project_id, latest.output_path).is_file():
                final_url = _url(
                    project.project_id,
                    "compilations",
                    latest.compilation_id,
                    "video",
                )
        except Exception:  # noqa: BLE001
            final_url = None
    return {
        "project_id": project.project_id,
        "name": project.name,
        "status": project_status(project),
        "created_at": project.created_at,
        "updated_at": project.updated_at,
        "title": project.storyboard.title if project.storyboard else None,
        "video_type": project.storyboard.video_type if project.storyboard else None,
        "clip_count": len(clips),
        "approved_count": approved,
        "total_seconds": sum(int(c.scene["duration_seconds"]) for c in clips),
        "final_video_url": final_url,
    }


def project_view(
    store: ProjectStore,
    project: Project,
    *,
    mock_mode: bool,
) -> dict[str, Any]:
    entries = {item["clip_id"]: item for item in timeline(project)}
    clips = [
        clip_view(
            store, project, clip, index, entries[clip.clip_id]["start_seconds"]
        )
        for index, clip in enumerate(project.clips)
    ]
    blockers = compile_blockers(store, project) if project.clips else []
    compilations = [
        compilation_view(store, project, record)
        for record in project.compilations
    ]
    summary = project_summary(store, project)
    return {
        **summary,
        "revision": project.revision,
        "mock_mode": mock_mode,
        "storyboard": (
            project.storyboard.model_dump(mode="json")
            if project.storyboard
            else None
        ),
        "clips": clips,
        "archived_clips": [
            {
                "clip_id": c.clip_id,
                "scene_id": c.scene_id,
                "name": c.name,
                "kind": c.kind,
                "reason": c.status_reason,
                "generation_count": len(c.generations),
            }
            for c in project.archived_clips
        ],
        "timeline_seconds": sum(
            int(c.scene["duration_seconds"]) for c in project.clips
        ),
        "compile": {
            "ready": not blockers and bool(project.clips),
            "blockers": blockers,
            "compilations": compilations,
            "audio": {
                "music": project.audio.music.model_dump(mode="json", exclude={"path"})
                if project.audio.music else None,
                "voiceover": project.audio.voiceover.model_dump(mode="json", exclude={"path"})
                if project.audio.voiceover else None,
                "settings": {**_AUDIO_DEFAULTS, **project.audio.settings},
            },
            "latest": compilations[-1] if compilations else None,
        },
        "history": project.history[-60:],
        "shell": (
            {
                "locations": [
                    {"id": i["id"], "name": i["name"]}
                    for i in project.storyboard_shell.get("locations", [])
                ],
                "characters": [
                    {"id": i["id"], "name": i["name"]}
                    for i in project.storyboard_shell.get("characters", [])
                ],
                "props": [
                    {"id": i["id"], "name": i["name"]}
                    for i in project.storyboard_shell.get("props", [])
                ],
                "aspect_ratio": project.storyboard_shell.get("project", {}).get(
                    "aspect_ratio"
                ),
            }
            if project.storyboard_shell
            else None
        ),
    }
