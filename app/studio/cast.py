"""Cast references: approved character and location images that keep every
generated keyframe on-model.

Why: a keyframe drawn from text alone re-invents the face, the build and the
clothes every time, and the image model drifts towards one generic face, so
clips that should show the same person do not, and different people start to
look alike. Once a subject image (a character sheet or a location) is
approved, every keyframe of a clip that names that subject is generated with
the approved image attached as a reference, and the prompt names it.

Generic by design: the subjects come from the storyboard (``character_ids``
and ``location_id`` of each scene); nothing here knows about any story.

A character may declare ``reference_character_id``: another character whose
approved image its own sheet is generated from (the same person in a second
outfit, for example). The variant keeps the face; the outfit comes from its
own description.
"""
from __future__ import annotations

import re
from typing import Any

from app.studio import breakdown as bd
from app.studio.models import Project, ReferenceSlot

#: Reference images a Runway image request accepts.
MAX_REFERENCES = 3
#: Runway reference tags: a letter, then letters, digits or "_"; at most 16.
_TAG_LENGTH = 16


def tag_for(subject_id: str) -> str:
    """The prompt tag (``@tag``) for a subject id."""
    tag = re.sub(r"[^a-z0-9_]+", "_", str(subject_id).lower()).strip("_")
    if not tag or not tag[0].isalpha():
        tag = "s_" + tag
    return tag[:_TAG_LENGTH].rstrip("_") or "subject"


def _shell(project: Project, key: str) -> dict[str, dict[str, Any]]:
    return {
        item.get("id"): item
        for item in project.storyboard_shell.get(key) or []
        if item.get("id")
    }


def character_base(project: Project, character_id: str) -> str | None:
    """The character a variant is drawn from, if it names one that exists."""
    item = _shell(project, "characters").get(character_id) or {}
    base = str(item.get("reference_character_id") or "").strip()
    if base and base != character_id and base in _shell(project, "characters"):
        return base
    return None


def approved_subject(
    project: Project, subject_type: str, subject_id: str
) -> dict[str, Any] | None:
    """The approved image of a subject slot, or ``None``."""
    for slot in project.reference_slots:
        if (
            slot.kind == "subject"
            and not slot.archived
            and slot.subject_type == subject_type
            and slot.subject_id == subject_id
            and slot.approved_version_id
        ):
            for version in slot.versions:
                if (
                    version.version_id == slot.approved_version_id
                    and version.path
                    and version.sha256
                ):
                    names = _shell(
                        project, "characters" if subject_type == "character" else "locations"
                    )
                    return {
                        "subject_type": subject_type,
                        "subject_id": subject_id,
                        "name": (names.get(subject_id) or {}).get("name", subject_id),
                        "tag": tag_for(subject_id),
                        "path": version.path,
                        "sha256": version.sha256,
                        "slot_id": slot.slot_id,
                        "version_id": version.version_id,
                    }
    return None


def cast_for_slot(
    project: Project, slot: ReferenceSlot, *, reserved: int = 0
) -> list[dict[str, Any]]:
    """Approved subject images to attach when generating ``slot``.

    Scene keyframes get the clip's characters (in storyboard order), then its
    location, while they fit; ``reserved`` places are kept for other inputs
    (the first frame an end keyframe is edited from). A character variant's
    sheet gets its base character. Subjects without an approved image are
    simply not attached."""
    room = max(0, MAX_REFERENCES - reserved)
    refs: list[dict[str, Any]] = []
    if slot.kind == "subject":
        if slot.subject_type == "character" and slot.subject_id:
            base = character_base(project, slot.subject_id)
            ref = approved_subject(project, "character", base) if base else None
            if ref and room:
                refs.append(ref)
        return refs
    if not slot.clip_id:
        return refs
    try:
        clip = bd.find_clip_any(project, slot.clip_id)
    except Exception:  # noqa: BLE001 - archived or removed clip
        return refs
    scene = clip.scene
    wanted = [("character", cid) for cid in scene.get("character_ids") or []]
    if scene.get("location_id"):
        wanted.append(("location", scene["location_id"]))
    for subject_type, subject_id in wanted:
        if len(refs) >= room:
            break
        ref = approved_subject(project, subject_type, subject_id)
        if ref is not None:
            refs.append(ref)
    return refs


def missing_cast(project: Project, slot: ReferenceSlot) -> list[str]:
    """Names of the clip's subjects that have no approved image yet."""
    if slot.kind != "scene" or not slot.clip_id:
        return []
    try:
        clip = bd.find_clip_any(project, slot.clip_id)
    except Exception:  # noqa: BLE001
        return []
    scene = clip.scene
    missing = []
    for cid in scene.get("character_ids") or []:
        if approved_subject(project, "character", cid) is None:
            missing.append((_shell(project, "characters").get(cid) or {}).get("name", cid))
    loc = scene.get("location_id")
    if loc and approved_subject(project, "location", loc) is None:
        missing.append((_shell(project, "locations").get(loc) or {}).get("name", loc))
    return missing


def cast_instruction(refs: list[dict[str, Any]], *, tagged: bool) -> str:
    """One prompt sentence naming each reference.

    ``tagged`` providers (Gen-4 Image) bind a reference to ``@tag`` in the
    prompt; untagged ones (Grok) receive the images in order, so the sentence
    names them by position instead."""
    if not refs:
        return ""
    parts = []
    for index, ref in enumerate(refs, start=1):
        handle = f"@{ref['tag']}" if tagged else f"reference image {index}"
        kind = "the setting" if ref["subject_type"] == "location" else ref["name"]
        parts.append(f"{handle} is {kind}")
    people = any(r["subject_type"] == "character" for r in refs)
    tail = (
        " Keep each person's face, hairstyle, skin tone, build and clothing "
        "exactly as in their reference; each person appears once."
        if people
        else ""
    )
    return "; ".join(parts) + "." + tail
