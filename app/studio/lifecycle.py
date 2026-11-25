"""Clip lifecycle rules: status derivation, approvals and invalidation.

A clip's status is *derived* from its generation records and its current
content fingerprint, so a stale approval can never survive an edit.
"""
from __future__ import annotations

import hashlib
import json

from app.studio.errors import Conflict, StudioError
from app.studio.models import (
    ACTIVE_GENERATION_STATUSES,
    ApprovalStatus,
    Clip,
    ClipFlag,
    ClipStatus,
    Generation,
    GenerationStatus,
)
from app.studio.store import utc_now


def clip_fingerprint(clip: Clip) -> str:
    """Hash of everything that influences what a generation produces."""
    payload = {
        "scene": clip.scene,
        "scene_id": clip.scene_id,
        "planning": clip.scene_planning,
        "backend": clip.backend_selection.model_dump(mode="json"),
        "settings": clip.settings,
        "reference": (
            clip.reference_image.sha256 if clip.reference_image else None
        ),
    }
    if clip.end_frame_image is not None:
        # Only when present, so fingerprints of existing clips are unchanged.
        payload["end_frame"] = clip.end_frame_image.sha256
    canonical = json.dumps(payload, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


def add_flag(
    clip: Clip,
    code: str,
    message: str,
    *,
    source_clip_id: str | None = None,
) -> None:
    if any(
        flag.code == code and flag.source_clip_id == source_clip_id
        for flag in clip.flags
    ):
        return
    clip.flags.append(
        ClipFlag(
            code=code,
            message=message,
            raised_at=utc_now(),
            source_clip_id=source_clip_id,
        )
    )


def has_result(clip: Clip) -> bool:
    return any(generation.output_path for generation in clip.generations)


def active_generation(clip: Clip) -> Generation | None:
    return next(
        (g for g in clip.generations if g.status in ACTIVE_GENERATION_STATUSES),
        None,
    )


def find_generation(clip: Clip, generation_id: str) -> Generation:
    for generation in clip.generations:
        if generation.generation_id == generation_id:
            return generation
    from app.studio.errors import NotFound

    raise NotFound("Generation", generation_id)


def recompute_status(clip: Clip) -> None:
    """Set ``clip.status`` from generation records and current content."""
    current = clip_fingerprint(clip)
    if active_generation(clip) is not None:
        clip.status, clip.status_reason = ClipStatus.GENERATING, ""
        return
    approved = next(
        (
            g
            for g in clip.generations
            if g.generation_id == clip.approved_generation_id
            and g.approval_status == ApprovalStatus.APPROVED
            and g.status == GenerationStatus.COMPLETED
            and g.clip_fingerprint == current
        ),
        None,
    )
    if approved is not None:
        clip.status, clip.status_reason = ClipStatus.APPROVED, ""
        return
    clip.approved_generation_id = None
    attempts = [
        g for g in clip.generations if g.status != GenerationStatus.CANCELLED
    ]
    if not attempts:
        clip.status, clip.status_reason = ClipStatus.PENDING, ""
        return
    latest = attempts[-1]
    if latest.clip_fingerprint != current:
        if latest.status == GenerationStatus.COMPLETED:
            clip.status = ClipStatus.NEEDS_CHANGES
            clip.status_reason = (
                latest.approval_note
                if latest.approval_status == ApprovalStatus.INVALIDATED
                and latest.approval_note
                else "The clip was edited after its last generation; "
                "generate a new version."
            )
        else:
            clip.status, clip.status_reason = ClipStatus.PENDING, ""
        return
    if latest.status in {GenerationStatus.FAILED, GenerationStatus.INTERRUPTED}:
        clip.status = ClipStatus.FAILED
        clip.status_reason = latest.error or "Generation did not complete."
    elif latest.approval_status == ApprovalStatus.REJECTED:
        clip.status = ClipStatus.NEEDS_CHANGES
        clip.status_reason = latest.approval_note or "Rejected by the reviewer."
    elif latest.approval_status == ApprovalStatus.INVALIDATED:
        clip.status = ClipStatus.NEEDS_CHANGES
        clip.status_reason = latest.approval_note or "Approval was withdrawn."
    else:
        clip.status, clip.status_reason = ClipStatus.GENERATED, ""


def invalidate_approval(clip: Clip, reason: str) -> bool:
    changed = False
    for generation in clip.generations:
        if generation.approval_status == ApprovalStatus.APPROVED:
            generation.approval_status = ApprovalStatus.INVALIDATED
            generation.approval_note = reason
            generation.approval_decided_at = utc_now()
            changed = True
    clip.approved_generation_id = None
    return changed


def approve_generation(clip: Clip, generation_id: str, note: str = "") -> Generation:
    generation = find_generation(clip, generation_id)
    if active_generation(clip) is not None:
        raise Conflict(
            "clip_busy", "The clip is generating; wait for it to finish."
        )
    if generation.status != GenerationStatus.COMPLETED or not generation.output_path:
        raise Conflict(
            "not_generated",
            "Only a successfully generated version can be approved.",
        )
    if generation.clip_fingerprint != clip_fingerprint(clip):
        raise Conflict(
            "stale_generation",
            "This version was generated from an earlier definition of the "
            "clip. Generate a new version before approving.",
        )
    for other in clip.generations:
        if (
            other is not generation
            and other.approval_status == ApprovalStatus.APPROVED
        ):
            other.approval_status = ApprovalStatus.INVALIDATED
            other.approval_note = (
                f"Superseded by approval of version {generation.number}."
            )
            other.approval_decided_at = utc_now()
    generation.approval_status = ApprovalStatus.APPROVED
    generation.approval_note = note
    generation.approval_decided_at = utc_now()
    clip.approved_generation_id = generation.generation_id
    clip.flags = []
    recompute_status(clip)
    return generation


def reject_generation(clip: Clip, generation_id: str, note: str = "") -> Generation:
    generation = find_generation(clip, generation_id)
    if active_generation(clip) is not None:
        raise Conflict(
            "clip_busy", "The clip is generating; wait for it to finish."
        )
    if generation.status != GenerationStatus.COMPLETED:
        raise Conflict(
            "not_generated", "Only a generated version can be rejected."
        )
    generation.approval_status = ApprovalStatus.REJECTED
    generation.approval_note = note.strip() or "Rejected by the reviewer."
    generation.approval_decided_at = utc_now()
    if clip.approved_generation_id == generation_id:
        clip.approved_generation_id = None
    recompute_status(clip)
    return generation


def reopen_clip(clip: Clip, reason: str = "Reopened for changes.") -> None:
    if active_generation(clip) is not None:
        raise Conflict(
            "clip_busy", "The clip is generating; wait for it to finish."
        )
    if clip.status != ClipStatus.APPROVED:
        raise StudioError(
            "not_approved", "Only an approved clip can be reopened.", status=409
        )
    invalidate_approval(clip, reason)
    recompute_status(clip)
