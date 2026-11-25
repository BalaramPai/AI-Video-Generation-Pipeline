"""Image-first reference stage.

Before any video is requested, the studio plans the visual references a
production needs, generates or accepts them as immutable versions, and lets
the user approve them. Everything is derived from storyboard data (scenes,
characters, props, locations, continuity states); nothing here knows what a
storyboard is *about*.

Planning rules (generic, data-driven):

* every clip gets a ``first_frame`` slot. Once approved, that version becomes
  the clip's first-frame input through the existing ``Clip.reference_image``
  path, which the workflow engine already passes to image-to-video providers.
  Clips with an explicit structured scene specification (Blender-capable)
  mark it optional, because Blender renders its own frame from geometry.
* a clip gets an ``end_state`` slot when its storyboard ending state differs
  from its required starting state *and* the change is substantial (the
  scene is at least ``END_STATE_MIN_SECONDS`` long or declares structured
  expected end-object states). It is a review aid for multi-phase scenes.
* every character, prop and location used by two or more clips gets a
  ``subject`` slot: one reusable visual anchor for cross-clip consistency.

Image generation reuses ``app.assets.image_generator.generate_scene_image``
(Stable Diffusion locally, or Grok Imagine Image 2 through the Runway API).
In mock mode a labelled offline test pattern is written instead.
"""
from __future__ import annotations

import hashlib
import importlib.util
import io
import json
import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any

from PIL import Image, UnidentifiedImageError

import app.config as app_config
from app.studio import breakdown as bd
from app.studio.legacy import legacy_blender_enabled
from app.studio.errors import Conflict, NotFound, StudioError
from app.studio.lifecycle import clip_fingerprint
from app.studio.models import (
    REFERENCE_ACTIVE_STATUSES,
    Clip,
    ClipStatus,
    Project,
    ReferenceImage,
    ReferenceSlot,
    ReferenceVersion,
)
from app.studio.store import atomic_write_bytes, new_id, utc_now

if TYPE_CHECKING:  # pragma: no cover
    from app.studio.service import StudioService


logger = logging.getLogger("app.studio.references")

END_STATE_MIN_SECONDS = 6
MAX_PROMPT_CHARACTERS = 4000
MAX_REFERENCE_UPLOAD_BYTES = 15 * 1024 * 1024
ASPECT_TOLERANCE = 0.02
GROK_IMAGE_PROMPT_LIMIT = 2500
STABLE_DIFFUSION_TOKEN_LIMIT = 75
_IMAGE_FORMATS = {"PNG": ".png", "JPEG": ".jpg", "WEBP": ".webp"}
# Providers whose documented prompt budget the pipeline builders know.
PROMPT_BUDGET_PROVIDERS = frozenset({"grok", "stable_diffusion"})


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def scene_hash(clip: Clip) -> str:
    """Hash of the clip content a reference depicts (not its reference)."""
    payload = {"scene": clip.scene, "planning": clip.scene_planning}
    canonical = json.dumps(payload, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


def _norm(text: str | None) -> str:
    return " ".join((text or "").lower().split()).strip(" .")


def _join(*parts: str | None) -> str:
    cleaned = [" ".join(p.split()).rstrip(" .") for p in parts if p and p.strip()]
    return ". ".join(cleaned) + ("." if cleaned else "")


def _aspect(project: Project) -> str:
    return project.storyboard_shell.get("project", {}).get("aspect_ratio", "16:9")


def _aspect_matches(width: int, height: int, aspect: str) -> bool:
    try:
        aw, ah = (int(v) for v in aspect.split(":"))
    except ValueError:
        return True
    return abs(width / height - aw / ah) <= ASPECT_TOLERANCE


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _structured(clip: Clip) -> bool:
    # Only the legacy Blender route renders its own first frame; on the
    # AI-native route every clip needs an approved first-frame reference.
    return legacy_blender_enabled() and isinstance(
        clip.scene_planning.get("scene_specification"), dict
    )


def _shell_items(project: Project, key: str) -> dict[str, dict[str, Any]]:
    return {item["id"]: item for item in project.storyboard_shell.get(key, [])}


# ---------------------------------------------------------------------------
# planning
# ---------------------------------------------------------------------------


def _subject_uses(project: Project) -> dict[tuple[str, str], list[str]]:
    uses: dict[tuple[str, str], list[str]] = {}
    for clip in project.clips:
        scene = clip.scene
        keys = [("location", scene.get("location_id"))]
        keys += [("character", cid) for cid in scene.get("character_ids", [])]
        keys += [("prop", pid) for pid in scene.get("prop_ids", [])]
        for key in keys:
            if key[1]:
                uses.setdefault(key, [])
                if clip.clip_id not in uses[key]:
                    uses[key].append(clip.clip_id)
    return uses


def _needs_end_state(clip: Clip) -> bool:
    continuity = clip.scene.get("continuity") or {}
    start, end = _norm(continuity.get("required_start_state")), _norm(
        continuity.get("ending_state")
    )
    if not end or end == start:
        return False
    expected_end = continuity.get("expected_end") or {}
    structured_end = bool(expected_end.get("object_states"))
    return (
        int(clip.scene.get("duration_seconds", 0)) >= END_STATE_MIN_SECONDS
        or structured_end
    )


def planned_slots(project: Project) -> list[dict[str, Any]]:
    """The reference slots the current breakdown calls for (pure function)."""
    plan: list[dict[str, Any]] = []
    for clip in project.clips:
        structured = _structured(clip)
        plan.append(
            {
                "key": ("first_frame", clip.clip_id),
                "kind": "scene",
                "role": "first_frame",
                "clip_id": clip.clip_id,
                "scene_id": clip.scene_id,
                "label": f"{clip.name} — first frame",
                "required": not structured,
                "purpose": (
                    "Optional: this clip has a structured scene specification, "
                    "so Blender can render its own first frame from geometry. "
                    "An approved image is used if an AI video backend is chosen."
                    if structured
                    else "Establishes the clip's opening composition. Once "
                    "approved it is the first-frame input for image-to-video "
                    "backends."
                ),
            }
        )
        if _needs_end_state(clip):
            plan.append(
                {
                    "key": ("end_state", clip.clip_id),
                    "kind": "scene",
                    "role": "end_state",
                    "clip_id": clip.clip_id,
                    "scene_id": clip.scene_id,
                    "label": f"{clip.name} — end state",
                    "required": False,
                    "purpose": "The scene changes substantially between its "
                    "start and end state. Once approved, this key frame is sent "
                    "as the last frame to models that accept one (Kling, "
                    "Seedance, WAN, MiniMax), so the clip is steered to land on "
                    "it; for other models (Gen-4.5, Grok) it is a review aid.",
                }
            )
    names = {
        "location": _shell_items(project, "locations"),
        "character": _shell_items(project, "characters"),
        "prop": _shell_items(project, "props"),
    }
    clip_names = {c.clip_id: c.name for c in project.clips}
    for (subject_type, subject_id), clip_ids in sorted(
        _subject_uses(project).items()
    ):
        if len(clip_ids) < 2:
            continue
        item = names[subject_type].get(subject_id, {})
        name = item.get("name", subject_id)
        plan.append(
            {
                "key": ("subject", subject_type, subject_id),
                "kind": "subject",
                "role": "subject",
                "subject_type": subject_type,
                "subject_id": subject_id,
                "related_clip_ids": clip_ids,
                "label": f"{subject_type.capitalize()}: {name}",
                "required": False,
                "purpose": f"Appears in {len(clip_ids)} clips ("
                + ", ".join(clip_names[c] for c in clip_ids)
                + "). An approved image is a shared visual anchor for "
                "reviewing consistency across those clips.",
            }
        )
    return plan


def _slot_key(slot: ReferenceSlot) -> tuple:
    if slot.kind == "subject":
        return ("subject", slot.subject_type, slot.subject_id)
    return (slot.role, slot.clip_id)


def sync_slots(project: Project) -> dict[str, int]:
    """Create missing slots, refresh planning metadata, archive obsolete ones.

    Slots and their versions are never deleted.
    """
    plan = {entry["key"]: entry for entry in planned_slots(project)}
    existing = {_slot_key(slot): slot for slot in project.reference_slots}
    added = archived = restored = 0
    for key, entry in plan.items():
        slot = existing.get(key)
        if slot is None:
            fields = {k: v for k, v in entry.items() if k != "key"}
            project.reference_slots.append(
                ReferenceSlot(
                    slot_id=new_id("ref", 8), created_at=utc_now(), **fields
                )
            )
            added += 1
            continue
        if slot.archived:
            slot.archived = False
            slot.archived_reason = ""
            restored += 1
        slot.label = entry["label"]
        slot.purpose = entry["purpose"]
        slot.required = entry["required"]
        slot.related_clip_ids = entry.get("related_clip_ids", [])
        slot.scene_id = entry.get("scene_id", slot.scene_id)
    for key, slot in existing.items():
        if key not in plan and not slot.archived:
            slot.archived = True
            slot.archived_reason = (
                "No longer called for by the current breakdown "
                "(clip removed, split/merged, or subject used by one clip)."
            )
            archived += 1
    return {"added": added, "archived": archived, "restored": restored}


def plan_out_of_date(project: Project) -> bool:
    plan = {entry["key"] for entry in planned_slots(project)}
    live = {_slot_key(s) for s in project.reference_slots if not s.archived}
    return plan != live


# ---------------------------------------------------------------------------
# prompts
# ---------------------------------------------------------------------------


def _fit(parts: list[str], provider: str) -> str:
    """Add prompt parts in priority order while they fit the provider limit."""
    prompt = ""
    for part in parts:
        if not part or not part.strip():
            continue
        candidate = _join(prompt, part) if prompt else _join(part)
        length, limit, _unit = prompt_length(provider, candidate)
        if limit is not None and length is not None and length > limit:
            if not prompt:  # never return an empty prompt
                prompt = candidate
            continue
        prompt = candidate
    return prompt


def compiled_prompt(
    project: Project, slot: ReferenceSlot, provider: str
) -> dict[str, Any]:
    """The prompt the studio would send for this slot (before user edits)."""
    style = project.storyboard_shell.get("project", {}).get("visual_style", "")
    try:
        if slot.kind == "subject":
            return _subject_prompt(project, slot, provider, style)
        clip = bd.find_clip_any(project, slot.clip_id or "")
        if slot.role == "first_frame":
            from app.assets.image_generator import (
                build_initial_scene_image_prompt,
                build_initial_scene_negative_prompt,
                image_prompt_provider,
            )

            storyboard = bd.assemble_clip_storyboard(project, clip)
            scene = storyboard.scenes[0]
            budget = provider if provider in PROMPT_BUDGET_PROVIDERS else None
            with image_prompt_provider(budget):
                text = build_initial_scene_image_prompt(storyboard, scene)
            return {
                "text": text,
                "negative": build_initial_scene_negative_prompt(storyboard, scene)
                or None,
                "source": "Existing pipeline initial-image prompt builder, "
                f"fitted to the {budget or app_config.IMAGE_PROVIDER} prompt "
                "budget.",
            }
        scene = clip.scene
        locations = _shell_items(project, "locations")
        props = _shell_items(project, "props")
        location = locations.get(scene.get("location_id"), {})
        continuity = scene.get("continuity") or {}
        camera = scene.get("camera") or {}
        text = _fit(
            [
                f"End state: {continuity.get('ending_state', '')}",
                f"Setting: {location.get('name', '')}",
                "Visible: "
                + ", ".join(
                    props[p]["name"] for p in scene.get("prop_ids", []) if p in props
                ),
                f"Camera: {camera.get('shot_type', '')}, {camera.get('angle', '')}",
                style,
                scene.get("visual_continuity", ""),
                location.get("lighting", ""),
            ],
            provider,
        )
        return {
            "text": text,
            "negative": scene.get("negative_prompt") or None,
            "source": "Composed from the clip's ending state, setting, props, "
            "camera and visual style.",
        }
    except StudioError as exc:
        return {"text": None, "negative": None, "error": exc.message}
    except Exception as exc:  # noqa: BLE001 - shown to the user
        return {
            "text": None,
            "negative": None,
            "error": f"{type(exc).__name__}: {exc}",
        }


def _subject_prompt(
    project: Project, slot: ReferenceSlot, provider: str, style: str
) -> dict[str, Any]:
    if slot.subject_type == "character":
        item = _shell_items(project, "characters").get(slot.subject_id or "", {})
        look = item.get("appearance", {})
        parts = [
            f"Character reference of {item.get('name', slot.subject_id)}, "
            "full figure, neutral background",
            look.get("physical_description", ""),
            look.get("clothing", ""),
            look.get("hair", ""),
            look.get("wardrobe_anchor", ""),
            look.get("distinctive_features", ""),
            f"eyes {look['eye_color']}" if look.get("eye_color") else "",
            look.get("facial_features", ""),
            style,
        ]
        negative = "multiple people, duplicate person, text, watermark"
    elif slot.subject_type == "prop":
        item = _shell_items(project, "props").get(slot.subject_id or "", {})
        parts = [
            f"Object reference of {item.get('name', slot.subject_id)}, "
            "isolated on a plain neutral background",
            item.get("description", ""),
            item.get("continuity_anchor", ""),
            style,
        ]
        negative = "people, text, watermark, clutter"
    else:
        item = _shell_items(project, "locations").get(slot.subject_id or "", {})
        parts = [
            f"Environment reference of {item.get('name', slot.subject_id)}, "
            "wide establishing view, no people",
            item.get("description", ""),
            item.get("lighting", ""),
            item.get("continuity_anchor", ""),
            item.get("visual_style", "") or style,
        ]
        negative = "people, text, watermark"
    return {
        "text": _fit(parts, provider),
        "negative": negative,
        "source": f"Composed from the storyboard {slot.subject_type} definition.",
    }


def apply_negative_prompt(
    provider: dict[str, Any], prompt: str, negative: str | None
) -> tuple[str, str]:
    """Return the prompt to send and how the negative prompt was handled.

    Providers without a negative-prompt field would silently drop it, so the
    exclusions are appended as an "Avoid: ..." sentence, item by item while
    the provider's limit allows.
    """
    negative = (negative or "").strip()
    if not negative:
        return prompt, "none"
    if provider.get("negative_prompt", True):
        return prompt, "native"
    items = [i.strip() for i in negative.replace(";", ",").split(",") if i.strip()]
    kept: list[str] = []
    for item in items:
        candidate = f"{prompt.rstrip()} Avoid: {', '.join(kept + [item])}."
        length, limit, _unit = prompt_length(provider["id"], candidate)
        if limit is not None and length is not None and length > limit:
            break
        kept.append(item)
    if not kept:
        return prompt, "dropped_no_space"
    folded = f"{prompt.rstrip()} Avoid: {', '.join(kept)}."
    return folded, "folded_into_prompt" if len(kept) == len(items) else "partially_folded"


def prompt_length(provider: str, text: str) -> tuple[int | None, int | None, str]:
    """Measured length, provider limit and unit (None when not applicable)."""
    if provider == "grok":
        return len(text.encode("utf-16-le")) // 2, GROK_IMAGE_PROMPT_LIMIT, "UTF-16 code units"
    if provider == "stable_diffusion":
        try:
            from app.assets.image_generator import _token_count

            return _token_count(text), STABLE_DIFFUSION_TOKEN_LIMIT, "CLIP tokens"
        except Exception:  # noqa: BLE001 - tokenizer unavailable
            return None, STABLE_DIFFUSION_TOKEN_LIMIT, "CLIP tokens"
    return len(text), None, "characters"


# ---------------------------------------------------------------------------
# providers
# ---------------------------------------------------------------------------


def available_providers(mock_mode: bool) -> list[dict[str, Any]]:
    """Image providers the studio can actually use, with honest labels."""
    if mock_mode:
        return [
            {
                "id": "mock",
                "label": "MOCK image (offline test pattern)",
                "available": True,
                "billable": False,
                "negative_prompt": True,
                "detail": "Mock provider mode: no image provider is contacted.",
                "cost": "None.",
            }
        ]
    sd_ok = all(
        importlib.util.find_spec(name) is not None
        for name in ("torch", "diffusers", "transformers")
    )
    secret = bool((app_config.RUNWAY_API_SECRET or "").strip())
    return [
        {
            "id": "stable_diffusion",
            "label": "Stable Diffusion (local)",
            "available": sd_ok,
            "billable": False,
            "negative_prompt": True,
            "detail": "Runs locally with the existing diffusers pipeline; "
            f"{STABLE_DIFFUSION_TOKEN_LIMIT}-token prompt limit."
            + ("" if sd_ok else " Not installed in this environment."),
            "cost": "No provider charge (local compute).",
        },
        {
            "id": "grok",
            "label": "Grok Imagine Image 2 (via Runway API)",
            "available": secret,
            "billable": True,
            # Runway's text_to_image request has no negative-prompt field.
            "negative_prompt": False,
            "detail": "Runway /v1/text_to_image with model "
            "grok_imagine_image_2; "
            f"{GROK_IMAGE_PROMPT_LIMIT} UTF-16 prompt limit."
            + ("" if secret else " RUNWAYML_API_SECRET is not configured."),
            "cost": "Billable. Runway publishes no pre-submit price for this "
            "model; its estimate and final credit cost are recorded after "
            "submission.",
        },
    ]


def _provider(mock_mode: bool, provider_id: str | None) -> dict[str, Any]:
    providers = available_providers(mock_mode)
    if provider_id is None:
        preferred = "mock" if mock_mode else app_config.IMAGE_PROVIDER
        provider_id = preferred
    for provider in providers:
        if provider["id"] == provider_id:
            if not provider["available"]:
                raise StudioError(
                    "provider_unavailable",
                    f"{provider['label']} is not available: {provider['detail']}",
                    status=422,
                )
            return provider
    raise StudioError(
        "provider_unavailable",
        f"Image provider {provider_id!r} is not available here. Choose one "
        "of: " + ", ".join(p["id"] for p in providers if p["available"]),
        status=422,
    )


# ---------------------------------------------------------------------------
# manager
# ---------------------------------------------------------------------------


class ReferenceManager:
    """Reference-stage operations; jobs share the studio's single worker."""

    def __init__(self, service: "StudioService") -> None:
        self.service = service
        self.store = service.store

    # -- lookups ---------------------------------------------------------

    @staticmethod
    def find_slot(project: Project, slot_id: str) -> ReferenceSlot:
        for slot in project.reference_slots:
            if slot.slot_id == slot_id:
                return slot
        raise NotFound("Reference slot", slot_id)

    @staticmethod
    def find_version(slot: ReferenceSlot, version_id: str) -> ReferenceVersion:
        for version in slot.versions:
            if version.version_id == version_id:
                return version
        raise NotFound("Reference version", version_id)

    @property
    def mock(self) -> bool:
        return self.service.config.mock_providers

    def _mutate(self, project_id: str, event: str, action) -> dict[str, Any]:
        with self.store.locked(project_id) as project:
            if project.storyboard is None:
                raise StudioError(
                    "no_storyboard", "Upload a storyboard first.", status=409
                )
            outcome = action(project)
            project.history.append(
                {
                    "at": utc_now(),
                    "event": event,
                    "detail": json.dumps(outcome, default=str)[:300],
                }
            )
        self.service._publish("references_updated", project_id)
        return {"result": outcome, "references": self.view(project_id)}

    # -- planning --------------------------------------------------------

    def prepare(self, project_id: str) -> dict[str, Any]:
        """Plan slots from the breakdown. Never generates anything."""
        return self._mutate(project_id, "references_planned", sync_slots)

    # -- edits -----------------------------------------------------------

    def update_slot(
        self, project_id: str, slot_id: str, patch: dict[str, Any]
    ) -> dict[str, Any]:
        allowed = {"prompt_override", "negative_prompt_override", "provider"}
        unknown = set(patch) - allowed
        if unknown:
            raise StudioError(
                "invalid_patch",
                "Unknown fields: " + ", ".join(sorted(unknown)),
                status=422,
            )

        def action(project: Project) -> dict[str, Any]:
            slot = self.find_slot(project, slot_id)
            for key in ("prompt_override", "negative_prompt_override"):
                if key in patch:
                    value = patch[key]
                    if value is not None and not isinstance(value, str):
                        raise StudioError("invalid_patch", f"{key} must be text.", status=422)
                    value = (value or "").strip() or None
                    if value and len(value) > MAX_PROMPT_CHARACTERS:
                        raise StudioError(
                            "prompt_too_long",
                            f"Prompts are limited to {MAX_PROMPT_CHARACTERS} characters.",
                            status=422,
                        )
                    setattr(slot, key, value)
            if "provider" in patch:
                provider = patch["provider"]
                if provider is not None:
                    _provider(self.mock, str(provider))
                slot.provider = provider
            return {"slot_id": slot_id}

        return self._mutate(project_id, "reference_slot_edited", action)

    def set_skipped(
        self, project_id: str, slot_id: str, skipped: bool, reason: str = ""
    ) -> dict[str, Any]:
        def action(project: Project) -> dict[str, Any]:
            slot = self.find_slot(project, slot_id)
            if skipped and slot.approved_version_id:
                raise Conflict(
                    "reference_approved",
                    "Withdraw the approval before skipping this reference.",
                )
            slot.skipped = skipped
            slot.skip_reason = (reason or "Skipped by the user.")[:300] if skipped else ""
            return {"slot_id": slot_id, "skipped": skipped}

        return self._mutate(project_id, "reference_skipped", action)

    # -- generation ------------------------------------------------------

    def generate(
        self,
        project_id: str,
        slot_ids: list[str] | None,
        *,
        provider_id: str | None = None,
        confirm_paid: bool = False,
        request_id: str | None = None,
        prompt: str | None = None,
        negative_prompt: str | None = None,
        include_optional: bool = False,
    ) -> dict[str, Any]:
        """Queue one new version per slot. ``slot_ids=None`` means every slot
        that still needs a reference (not approved, not skipped, no completed
        version, nothing running) — required slots only unless
        ``include_optional`` is set, so a bulk click cannot silently pay for
        optional review images."""
        project = self.store.load(project_id)
        if project.storyboard is None:
            raise StudioError("no_storyboard", "Upload a storyboard first.", status=409)
        live = [s for s in project.reference_slots if not s.archived]
        if not live:
            raise StudioError(
                "references_not_planned",
                "Plan the references first (nothing has been generated).",
                status=409,
            )
        if request_id:
            existing = [
                (s.slot_id, v.version_id)
                for s in project.reference_slots
                for v in s.versions
                if v.request_id and v.request_id.split(":")[0] == request_id
            ]
            if existing:
                return {
                    "queued": [{"slot_id": s, "version_id": v} for s, v in existing],
                    "duplicate_request": True,
                    "references": self.view(project_id),
                }
        if slot_ids is None:
            targets = [
                s for s in live
                if (s.required or include_optional)
                and not s.skipped
                and not s.approved_version_id
                and not any(v.status in REFERENCE_ACTIVE_STATUSES | {"completed"} for v in s.versions)
            ]
        else:
            targets = [self.find_slot(project, sid) for sid in slot_ids]
        if not targets:
            raise StudioError(
                "nothing_to_generate",
                "Every reference already has an image, is approved or is skipped."
                + ("" if include_optional or slot_ids is not None
                   else " (Optional references are only generated individually or with 'include optional'.)"),
                status=409,
            )
        if (prompt is not None or negative_prompt is not None) and len(targets) != 1:
            raise StudioError(
                "invalid_request", "A prompt can only be supplied for one slot.", status=422
            )

        prepared: list[tuple[ReferenceSlot, dict[str, Any], str, str | None]] = []
        for slot in targets:
            if slot.archived:
                raise Conflict("slot_archived", f"{slot.label} is archived.")
            if any(v.status in REFERENCE_ACTIVE_STATUSES for v in slot.versions):
                raise Conflict(
                    "reference_busy", f"{slot.label} is already generating."
                )
            provider = _provider(self.mock, provider_id or slot.provider)
            text = prompt if prompt is not None else slot.prompt_override
            negative = (
                negative_prompt
                if negative_prompt is not None
                else slot.negative_prompt_override
            )
            if text is None or negative is None:
                compiled = compiled_prompt(project, slot, provider["id"])
                if text is None:
                    text = compiled.get("text")
                    if not text:
                        raise StudioError(
                            "prompt_unavailable",
                            f"{slot.label}: the prompt could not be compiled "
                            f"({compiled.get('error', 'unknown error')}). Write a "
                            "prompt for this reference instead.",
                            status=422,
                        )
                if negative is None:
                    negative = compiled.get("negative")
            text = text.strip()
            if not text:
                raise StudioError("prompt_empty", "The prompt is empty.", status=422)
            length, limit, unit = prompt_length(provider["id"], text)
            if limit is not None and length is not None and length > limit:
                raise StudioError(
                    "prompt_too_long",
                    f"{slot.label}: the prompt is {length} {unit}; "
                    f"{provider['label']} accepts at most {limit}. Shorten it.",
                    status=422,
                    details={"slot_id": slot.slot_id, "length": length, "limit": limit},
                )
            text, negative_handling = apply_negative_prompt(provider, text, negative)
            prepared.append((slot, provider, text, negative, negative_handling))

        billable = [item[1] for item in prepared if item[1]["billable"]]
        if billable and not confirm_paid:
            raise StudioError(
                "paid_confirmation_required",
                f"This submits {len(billable)} billable image request(s) to "
                f"{billable[0]['label']}. Confirm explicitly to continue.",
                status=409,
                details={"count": len(billable), "cost": billable[0]["cost"]},
            )

        queued: list[dict[str, str]] = []
        with self.store.locked(project_id) as locked:
            for index, (slot, provider, text, negative, negative_handling) in enumerate(prepared):
                slot = self.find_slot(locked, slot.slot_id)
                if any(v.status in REFERENCE_ACTIVE_STATUSES for v in slot.versions):
                    raise Conflict("reference_busy", f"{slot.label} is already generating.")
                clip = (
                    bd.find_clip_any(locked, slot.clip_id) if slot.clip_id else None
                )
                version = ReferenceVersion(
                    version_id=new_id("rv"),
                    number=max((v.number for v in slot.versions), default=0) + 1,
                    request_id=f"{request_id}:{index}" if request_id else None,
                    source="generated",
                    provider=provider["id"],
                    provider_label=provider["label"],
                    mock=provider["id"] == "mock",
                    status="queued",
                    prompt=text,
                    negative_prompt=negative,
                    settings={
                        "aspect_ratio": _aspect(locked),
                        "negative_prompt_handling": negative_handling,
                    },
                    created_at=utc_now(),
                    paid_provider_confirmed=bool(confirm_paid and provider["billable"]),
                    scene_hash=scene_hash(clip) if clip else None,
                )
                slot.versions.append(version)
                queued.append({"slot_id": slot.slot_id, "version_id": version.version_id})
            locked.history.append(
                {"at": utc_now(), "event": "references_queued", "detail": f"{len(queued)} image(s)"}
            )
        for item in queued:
            self.service._executor.submit(
                self._run, project_id, item["slot_id"], item["version_id"]
            )
        self.service._publish("references_updated", project_id)
        return {"queued": queued, "references": self.view(project_id)}

    def _set_version(self, project_id: str, slot_id: str, version_id: str, mutate) -> None:
        with self.store.locked(project_id) as project:
            slot = self.find_slot(project, slot_id)
            mutate(self.find_version(slot, version_id))
        self.service._publish(
            "references_updated", project_id, slot_id=slot_id, version_id=version_id
        )

    def _run(self, project_id: str, slot_id: str, version_id: str) -> None:
        try:
            project = self.store.load(project_id)
            slot = self.find_slot(project, slot_id)
            version = self.find_version(slot, version_id)
            if version.status != "queued":
                return
            relative = f"references/{slot_id}/{version_id}/image.png"
            output = self.store.resolve(project_id, relative)
            metadata = output.with_name("metadata.json")

            def start(v: ReferenceVersion) -> None:
                v.status = "running"
                v.started_at = utc_now()

            self._set_version(project_id, slot_id, version_id, start)
            aspect = version.settings.get("aspect_ratio") or _aspect(project)
            if version.provider == "mock":
                from app.studio.mock_providers import write_mock_image

                write_mock_image(
                    output,
                    f"{slot.label} v{version.number}: {version.prompt}",
                    aspect,
                )
                atomic_write_bytes(
                    metadata,
                    json.dumps(
                        {"provider": "mock", "prompt": version.prompt,
                         "note": "Offline test pattern; no provider was called."},
                        indent=2,
                    ).encode("utf-8"),
                )
            else:
                from app.assets.image_generator import generate_scene_image

                generate_scene_image(
                    version.prompt or "",
                    str(output),
                    negative_prompt=version.negative_prompt,
                    aspect_ratio=aspect,
                    metadata_path=metadata,
                    provider_name=version.provider,
                )
            if not output.is_file():
                raise RuntimeError("The provider returned without writing an image.")
            data = output.read_bytes()
            with Image.open(io.BytesIO(data)) as image:
                width, height = image.size
            cost = None
            if metadata.is_file():
                try:
                    meta = json.loads(metadata.read_text(encoding="utf-8"))
                    keys = ("estimated_cost_credits", "final_cost_credits")
                    found = {k: meta.get(k) for k in keys if k in meta}
                    cost = found or None
                except (OSError, ValueError):
                    cost = None

            def finish(v: ReferenceVersion) -> None:
                v.status = "completed"
                v.finished_at = utc_now()
                v.path = relative
                v.sha256 = _sha256(data)
                v.width, v.height = width, height
                v.filename = "image.png"
                v.cost = cost

            self._set_version(project_id, slot_id, version_id, finish)
        except Exception as exc:  # noqa: BLE001 - recorded on the version
            logger.exception("Reference %s/%s failed", slot_id, version_id)
            message = f"{type(exc).__name__}: {exc}"[:800]

            def failed(v: ReferenceVersion) -> None:
                v.status = "failed"
                v.finished_at = utc_now()
                v.error = message

            try:
                self._set_version(project_id, slot_id, version_id, failed)
            except Exception:  # noqa: BLE001
                logger.exception("Could not record reference failure")

    def cancel(self, project_id: str, slot_id: str, version_id: str) -> dict[str, Any]:
        """Cancel a version that has not started. A running request may
        already be billed by the provider, so it is never abandoned here."""

        def action(project: Project) -> dict[str, Any]:
            version = self.find_version(self.find_slot(project, slot_id), version_id)
            if version.status == "running":
                raise Conflict(
                    "already_running",
                    "This image request is already with the provider and cannot "
                    "be cancelled; it will finish and be kept as a version.",
                )
            if version.status != "queued":
                raise Conflict("not_queued", "Only queued images can be cancelled.")
            version.status = "cancelled"
            version.finished_at = utc_now()
            version.error = "Cancelled before it was sent; no provider request was made."
            return {"slot_id": slot_id, "version_id": version_id}

        return self._mutate(project_id, "reference_cancelled", action)

    # -- upload ----------------------------------------------------------

    def upload(
        self, project_id: str, slot_id: str, data: bytes, filename: str
    ) -> dict[str, Any]:
        if not data or len(data) > MAX_REFERENCE_UPLOAD_BYTES:
            raise StudioError(
                "invalid_image",
                "Reference images must be between 1 byte and 15 MB.",
                status=413 if data else 422,
            )
        try:
            with Image.open(io.BytesIO(data)) as image:
                image.verify()
            with Image.open(io.BytesIO(data)) as image:
                fmt, (width, height) = image.format, image.size
        except (OSError, UnidentifiedImageError, ValueError) as exc:
            raise StudioError("invalid_image", "The file is not a readable image.") from exc
        if fmt not in _IMAGE_FORMATS:
            raise StudioError("invalid_image", "Use a PNG, JPEG or WEBP image.")
        digest = _sha256(data)

        def action(project: Project) -> dict[str, Any]:
            slot = self.find_slot(project, slot_id)
            if slot.archived:
                raise Conflict("slot_archived", f"{slot.label} is archived.")
            clip = bd.find_clip_any(project, slot.clip_id) if slot.clip_id else None
            version_id = new_id("rv")
            relative = f"references/{slot_id}/{version_id}/upload{_IMAGE_FORMATS[fmt]}"
            atomic_write_bytes(self.store.resolve(project.project_id, relative), data)
            now = utc_now()
            slot.versions.append(
                ReferenceVersion(
                    version_id=version_id,
                    number=max((v.number for v in slot.versions), default=0) + 1,
                    source="uploaded",
                    provider="upload",
                    provider_label="Uploaded by user",
                    status="completed",
                    created_at=now,
                    started_at=now,
                    finished_at=now,
                    path=relative,
                    sha256=digest,
                    width=width,
                    height=height,
                    filename=Path(filename or "upload").name[:120],
                    scene_hash=scene_hash(clip) if clip else None,
                )
            )
            return {"slot_id": slot_id, "version_id": version_id}

        return self._mutate(project_id, "reference_uploaded", action)

    # -- approval --------------------------------------------------------

    def approve(self, project_id: str, slot_id: str, version_id: str) -> dict[str, Any]:
        def action(project: Project) -> dict[str, Any]:
            slot = self.find_slot(project, slot_id)
            version = self.find_version(slot, version_id)
            if slot.archived:
                raise Conflict("slot_archived", f"{slot.label} is archived.")
            if version.status != "completed" or not version.path:
                raise Conflict(
                    "not_approvable", "Only a completed image can be approved."
                )
            path = self.store.resolve(project.project_id, version.path)
            if not path.is_file() or _sha256(path.read_bytes()) != version.sha256:
                raise Conflict(
                    "artifact_missing",
                    "The image file is missing or was modified; it cannot be approved.",
                )
            result: dict[str, Any] = {"slot_id": slot_id, "version_id": version_id}
            if slot.role == "first_frame":
                aspect = _aspect(project)
                if not _aspect_matches(version.width or 1, version.height or 1, aspect):
                    raise StudioError(
                        "image_aspect_mismatch",
                        f"This image is {version.width}x{version.height}; a first "
                        f"frame must match the project aspect ratio {aspect}.",
                        status=422,
                    )
                clip = bd.find_clip(project, slot.clip_id or "")
                if clip.status == ClipStatus.GENERATING:
                    raise Conflict("clip_busy", "The clip is generating; try again later.")
                before = clip_fingerprint(clip)
                clip.reference_image = ReferenceImage(
                    path=version.path,
                    sha256=version.sha256 or "",
                    filename=f"{slot.label} v{version.number}",
                    width=version.width or 0,
                    height=version.height or 0,
                    uploaded_at=utc_now(),
                )
                if clip_fingerprint(clip) != before:
                    result.update(
                        bd.mark_clip_changed(
                            project,
                            clip,
                            reason="The approved first-frame reference changed.",
                        )
                    )
                result["first_frame_for_clip"] = clip.clip_id
            if slot.role == "end_state" and slot.clip_id:
                clip = bd.find_clip(project, slot.clip_id)
                if clip.status == ClipStatus.GENERATING:
                    raise Conflict("clip_busy", "The clip is generating; try again later.")
                before = clip_fingerprint(clip)
                clip.end_frame_image = ReferenceImage(
                    path=version.path,
                    sha256=version.sha256 or "",
                    filename=f"{slot.label} v{version.number}",
                    width=version.width or 0,
                    height=version.height or 0,
                    uploaded_at=utc_now(),
                )
                if clip_fingerprint(clip) != before:
                    result.update(
                        bd.mark_clip_changed(
                            project,
                            clip,
                            reason="The approved end-frame reference changed.",
                        )
                    )
                result["end_frame_for_clip"] = clip.clip_id
            slot.approved_version_id = version_id
            slot.approved_at = utc_now()
            slot.skipped = False
            slot.skip_reason = ""
            return result

        return self._mutate(project_id, "reference_approved", action)

    def unapprove(self, project_id: str, slot_id: str) -> dict[str, Any]:
        def action(project: Project) -> dict[str, Any]:
            slot = self.find_slot(project, slot_id)
            if not slot.approved_version_id:
                return {"changed": False}
            version = self.find_version(slot, slot.approved_version_id)
            result: dict[str, Any] = {"changed": True}
            if slot.role == "first_frame" and slot.clip_id:
                clip = bd.find_clip_any(project, slot.clip_id)
                if (
                    clip.reference_image is not None
                    and clip.reference_image.path == version.path
                ):
                    if clip.status == ClipStatus.GENERATING:
                        raise Conflict("clip_busy", "The clip is generating; try again later.")
                    clip.reference_image = None
                    if clip in project.clips:
                        result.update(
                            bd.mark_clip_changed(
                                project,
                                clip,
                                reason="The first-frame reference approval was withdrawn.",
                            )
                        )
            if slot.role == "end_state" and slot.clip_id:
                clip = bd.find_clip_any(project, slot.clip_id)
                if (
                    clip.end_frame_image is not None
                    and clip.end_frame_image.path == version.path
                ):
                    if clip.status == ClipStatus.GENERATING:
                        raise Conflict("clip_busy", "The clip is generating; try again later.")
                    clip.end_frame_image = None
                    if clip in project.clips:
                        result.update(
                            bd.mark_clip_changed(
                                project,
                                clip,
                                reason="The end-frame reference approval was withdrawn.",
                            )
                        )
            slot.approved_version_id = None
            slot.approved_at = None
            return result

        return self._mutate(project_id, "reference_unapproved", action)

    # -- recovery --------------------------------------------------------

    def recover(self, project: Project) -> int:
        """Mark reference jobs left running by a previous process (in-lock)."""
        count = 0
        for slot in project.reference_slots:
            for version in slot.versions:
                if version.status in REFERENCE_ACTIVE_STATUSES:
                    version.status = "interrupted"
                    version.finished_at = utc_now()
                    version.error = (
                        "The studio stopped before this image finished. "
                        "Generate a new version (earlier versions are kept)."
                    )
                    count += 1
        return count

    # -- artifacts -------------------------------------------------------

    def artifact(self, project_id: str, slot_id: str, version_id: str) -> Path:
        project = self.store.load(project_id)
        version = self.find_version(self.find_slot(project, slot_id), version_id)
        if not version.path:
            raise NotFound("Reference image", version_id)
        path = self.store.resolve(project_id, version.path)
        if not path.is_file():
            raise NotFound("Reference image", version_id)
        return path

    # -- read model ------------------------------------------------------

    def view(self, project_id: str, provider: str | None = None) -> dict[str, Any]:
        project = self.store.load(project_id)
        return references_view(
            self.store, project, mock_mode=self.mock, provider=provider
        )


def stage_status(project: Project) -> dict[str, Any]:
    live = [s for s in project.reference_slots if not s.archived]
    required = [s for s in live if s.required]
    done = [s for s in required if s.approved_version_id or s.skipped]
    running = sum(
        1 for s in live for v in s.versions if v.status in REFERENCE_ACTIVE_STATUSES
    )
    if not live:
        state = "not_planned"
    elif len(done) == len(required):
        state = "complete"
    else:
        state = "in_progress"
    return {
        "state": state,
        "slots": len(live),
        "required": len(required),
        "required_done": len(done),
        "approved": sum(1 for s in live if s.approved_version_id),
        "skipped": sum(1 for s in live if s.skipped),
        "running": running,
        "out_of_date": bool(project.clips) and plan_out_of_date(project),
    }


def references_view(
    store, project: Project, *, mock_mode: bool, provider: str | None = None
) -> dict[str, Any]:
    pid = project.project_id
    providers = available_providers(mock_mode)
    default_provider = next(
        (
            p["id"]
            for p in providers
            if p["available"]
            and p["id"] == ("mock" if mock_mode else app_config.IMAGE_PROVIDER)
        ),
        next((p["id"] for p in providers if p["available"]), None),
    )
    clips = {c.clip_id: c for c in [*project.clips, *project.archived_clips]}

    def version_view(slot: ReferenceSlot, v: ReferenceVersion) -> dict[str, Any]:
        available = False
        if v.path:
            try:
                available = store.resolve(pid, v.path).is_file()
            except StudioError:
                available = False
        clip = clips.get(slot.clip_id or "")
        outdated = bool(
            clip is not None and v.scene_hash and v.scene_hash != scene_hash(clip)
        )
        return {
            **v.model_dump(mode="json", exclude={"path"}),
            "image_url": (
                f"/api/projects/{pid}/references/{slot.slot_id}/versions/"
                f"{v.version_id}/image"
                if available
                else None
            ),
            "artifact_available": available,
            "approved": slot.approved_version_id == v.version_id,
            "scene_changed_since": outdated,
        }

    from app.studio.lint import inherited_start_state_findings

    lint = inherited_start_state_findings(
        [clip.scene | {"id": clip.scene_id} for clip in project.clips],
        [clip.name for clip in project.clips],
    )
    lint_by_scene = {item["scene_id"]: item for item in lint}
    slots = []
    for slot in project.reference_slots:
        provider_for_prompt = (
            slot.provider
            or (provider if any(p["id"] == provider for p in providers) else None)
            or default_provider
            or "mock"
        )
        compiled = (
            compiled_prompt(project, slot, provider_for_prompt)
            if not slot.archived
            else {"text": None}
        )
        effective = slot.prompt_override or compiled.get("text")
        length, limit, unit = (
            prompt_length(provider_for_prompt, effective) if effective else (None, None, "")
        )
        clip = clips.get(slot.clip_id or "")
        finding = (
            lint_by_scene.get(clip.scene_id)
            if clip is not None and slot.role == "first_frame" and not slot.archived
            else None
        )
        slots.append(
            {
                **slot.model_dump(mode="json", exclude={"versions"}),
                "warnings": [finding["message"]] if finding else [],
                "clip_name": clip.name if clip else None,
                "versions": [version_view(slot, v) for v in slot.versions],
                "compiled_prompt": compiled,
                "prompt_check": {
                    "provider": provider_for_prompt,
                    "length": length,
                    "limit": limit,
                    "unit": unit,
                    "ok": limit is None or length is None or length <= limit,
                },
                "busy": any(v.status in REFERENCE_ACTIVE_STATUSES for v in slot.versions),
                "feeds_video": slot.role == "first_frame",
                "is_clip_first_frame": bool(
                    slot.role == "first_frame"
                    and clip is not None
                    and clip.reference_image is not None
                    and slot.approved_version_id
                    and any(
                        v.version_id == slot.approved_version_id
                        and v.path == clip.reference_image.path
                        for v in slot.versions
                    )
                ),
            }
        )
    return {
        "status": stage_status(project),
        "providers": providers,
        "default_provider": default_provider,
        "slots": slots,
        "notes": [
            "Approved first-frame references become the clip's first-frame "
            "input for image-to-video models via Runway (any selected model) "
            "and the FFmpeg still-image fallback.",
            "Blender does not turn a reference image into geometry; it renders "
            "from the structured scene specification.",
            "End-state and subject references are review and consistency aids. "
            "The current Runway integration accepts only a first frame, so "
            "they are not sent to video providers.",
        ],
    }
