"""Scene director: a structured shot plan per clip, and the video prompt
composed from it.

How hosted image-to-video models read a prompt (Runway's Gen-4/Gen-4.5
image-to-video guide, which other models hosted on Runway follow closely):

* The first-frame image already fixes the subject, composition, lighting and
  style, so the prompt should describe *motion*: subject action,
  environmental motion, camera motion, pacing, direction and speed.
  Re-describing what is visible dilutes the motion instruction.
* Recommended shape: "The camera [motion] as the subject [action].
  [Additional descriptions]". Events in order: "X, then Y. Finally Z."
* Negative phrasing is not supported and can produce the opposite result
  ("no mud from the pipe" can *add* mud). Exclusions belong in the
  reference image, not in the video prompt.
* Appearance is not re-described: subject descriptions often encode one
  state of a changing scene and pull every clip toward it (observed: an oil
  layer appearing while a tank was still filling).
* Video models favour motion and cuts: say "Continuous, seamless shot", and
  for a still camera say "The locked-off camera remains perfectly still".

Everything here is deterministic and generic: it reads the storyboard's own
fields (subjects, action, start/end states, camera, style, continuity) and
never assumes a subject domain. No LLM is called. The plan is shown to the
user; the composed prompt is a *default* that the user can edit (an edited
prompt is sent verbatim and is never rewritten).
"""
from __future__ import annotations

import re
from typing import Any

from app.studio.models import Clip, Project

# Words that turn a phrase into a negative instruction. Used to warn, never
# to rewrite the user's text.
_NEGATION = re.compile(
    r"\b(no|not|never|without|don't|doesn't|avoid|nothing|none)\b", re.I
)
_STILL_CAMERA = re.compile(
    r"\b(locked|static|still|fixed|stationary|tripod|no camera movement|"
    r"no movement|holds?)\b",
    re.I,
)

PACING = {
    "slower": "Motion is slow, smooth and gradual.",
    "faster": "Motion is brisk and energetic.",
    "default": "",
}

# Natural-language refinements understood deterministically. Each maps to a
# structured change of the plan, never to free text spliced into a prompt.
_REFINEMENTS: tuple[tuple[re.Pattern[str], dict[str, Any]], ...] = (
    (re.compile(r"\b(slow(er)?|calm(er)?|gentl(e|er)|gradual)\b", re.I), {"pacing": "slower"}),
    (re.compile(r"\b(fast(er)?|quick(er)?|energetic|dynamic)\b", re.I), {"pacing": "faster"}),
    (
        re.compile(r"\b(lock(ed)?|static|still|steady|stop (the )?camera|no camera)\b", re.I),
        {"camera_movement": "locked"},
    ),
    (re.compile(r"\bpush(es)? in|dolly in|move closer|zoom in\b", re.I), {"camera_movement": "slow push-in"}),
    (re.compile(r"\bpull(s)? (back|out)|dolly out|zoom out\b", re.I), {"camera_movement": "slow pull-back"}),
    (re.compile(r"\bpan(s)? left\b", re.I), {"camera_movement": "slow pan to the left"}),
    (re.compile(r"\bpan(s)? right\b", re.I), {"camera_movement": "slow pan to the right"}),
    (re.compile(r"\b(orbit|arc around|circle around)\b", re.I), {"camera_movement": "slow arc around the subject"}),
    (re.compile(r"\btrack(ing)?\b", re.I), {"camera_movement": "slow lateral tracking shot"}),
    (re.compile(r"\bhandheld\b", re.I), {"camera_movement": "handheld, natural camera shake"}),
)


def _sentence(text: str) -> str:
    text = " ".join(str(text or "").split()).strip()
    text = text.rstrip(" .;,")
    return f"{text[:1].upper()}{text[1:]}." if text else ""


_PROPER: set[str] = set()


def _lower_first(text: str) -> str:
    """Lower-case the first letter for use mid-sentence, unless the first
    word is a character's name or an acronym."""
    text = _sentence(text).rstrip(".")
    if not text:
        return ""
    first = re.split(r"[\s,;:']", text, maxsplit=1)[0]
    if first in _PROPER or (len(first) > 1 and first.isupper()):
        return text
    return f"{text[:1].lower()}{text[1:]}"


def _beats(action: str) -> list[str]:
    """Split an action into ordered beats on ';' and sentence breaks."""
    parts = re.split(r";|(?<=[.!?])\s+(?=[A-Z])", action or "")
    return [p.strip(" .,") for p in parts if p and p.strip(" .,")]


def _items(project: Project, key: str) -> dict[str, dict[str, Any]]:
    return {item["id"]: item for item in project.storyboard_shell.get(key, [])}


def _subjects(project: Project, clip: Clip) -> list[dict[str, str]]:
    scene = clip.scene
    result = []
    for key, ids in (("characters", scene.get("character_ids")), ("props", scene.get("prop_ids"))):
        catalog = _items(project, key)
        for item_id in ids or []:
            item = catalog.get(item_id, {})
            result.append(
                {
                    "id": item_id,
                    "name": str(item.get("name") or item_id),
                    "anchor": str(item.get("continuity_anchor") or ""),
                    "kind": key[:-1],
                }
            )
    return result


def _camera(scene: dict[str, Any], override: str | None) -> dict[str, Any]:
    camera = dict(scene.get("camera") or {})
    movement = override or str(camera.get("movement") or "")
    still = bool(_STILL_CAMERA.search(movement)) or not movement.strip()
    if still:
        sentence = "The locked-off camera remains perfectly still"
    else:
        sentence = f"The camera moves in a {_lower_first(movement)}"
    return {
        "framing": camera.get("shot_type") or "",
        "angle": camera.get("angle") or "",
        "movement": movement,
        "still": still,
        "sentence": sentence,
        "lens": camera.get("lens") or "",
    }


def negative_phrases(text: str) -> list[str]:
    """Clauses of ``text`` that use negative phrasing (for warnings)."""
    clauses = re.split(r"[;,.]", text or "")
    return [c.strip() for c in clauses if c.strip() and _NEGATION.search(c)]


def shot_plan(project: Project, clip: Clip, model: Any | None = None) -> dict[str, Any]:
    """The structured production plan for one clip (pure function)."""
    scene = clip.scene
    continuity = scene.get("continuity") or {}
    director = dict((clip.settings or {}).get("director") or {})
    subjects = _subjects(project, clip)
    _PROPER.clear()
    # Character names are proper nouns; prop and location names usually are not.
    for item in project.storyboard_shell.get("characters", []):
        _PROPER.update(str(item.get("name") or "").split()[:1])
    beats = _beats(str(scene.get("action") or ""))
    beats += [str(b) for b in director.get("extra_beats") or [] if str(b).strip()]
    style = str(project.storyboard_shell.get("project", {}).get("visual_style") or "")
    avoid = [
        a.strip()
        for a in re.split(r"[,;]", str(scene.get("negative_prompt") or ""))
        if a.strip()
    ]
    camera = _camera(scene, director.get("camera_movement"))
    warnings: list[dict[str, str]] = []
    fields = (
        ("Action", scene.get("action")),
        ("Ending state", continuity.get("ending_state")),
    )
    for label, value in fields:
        for phrase in negative_phrases(str(value or "")):
            warnings.append(
                {
                    "code": "negative_phrasing",
                    "message": f"{label} uses negative phrasing ({phrase!r}). Video "
                    "models can do the opposite of a 'no …' instruction; say what "
                    "should happen instead.",
                }
            )
    if not beats:
        warnings.append(
            {"code": "no_action", "message": "The scene has no action, so the "
             "model will invent its own motion. Describe what moves."}
        )
    duration = int(scene.get("duration_seconds") or 0)
    if len(beats) > max(2, duration // 2):
        warnings.append(
            {"code": "too_many_beats", "message": f"{len(beats)} actions in "
             f"{duration} s is a lot for one shot; video models usually manage "
             "one or two clear motions per 5 s. Consider splitting the clip."}
        )
    start = str(continuity.get("required_start_state") or "")
    end = str(continuity.get("ending_state") or "")
    capabilities = ["image_to_video"]
    if clip.end_frame_image is not None:
        capabilities.append("last_frame (optional: steers the ending)")
    return {
        "clip_id": clip.clip_id,
        "duration_seconds": duration,
        "subjects": subjects,
        "start_state": start,
        "action_beats": beats,
        "end_state": end,
        "environment_motion": str(continuity.get("environment_state") or ""),
        "camera": camera,
        "pacing": director.get("pacing") or "default",
        "style": style,
        "continuity_in": start,
        "continuity_out": end,
        "kept_out_of_prompt": avoid,
        "kept_out_reason": (
            "Exclusions are enforced by the approved reference image; negative "
            "phrasing in a video prompt can produce the opposite result."
            if avoid
            else ""
        ),
        "references": {
            "first_frame": clip.reference_image.filename if clip.reference_image else None,
            "end_frame": clip.end_frame_image.filename if clip.end_frame_image else None,
        },
        "required_capabilities": capabilities,
        "refinements": director,
        "warnings": warnings,
        "model": (
            {"id": model.model_id, "label": model.label, "prompt_max": model.prompt_max}
            if model is not None
            else None
        ),
    }


def compose_prompt(plan: dict[str, Any], prompt_max: int | None = None) -> dict[str, Any]:
    """A motion-first image-to-video prompt from a shot plan.

    Parts are added in priority order; if the model's limit is reached the
    lowest-priority parts are left out *whole* (and reported), so nothing is
    ever cut mid-sentence.
    """
    beats = plan["action_beats"]
    camera = plan["camera"]
    lead = camera["sentence"]
    if beats:
        first = _lower_first(beats[0])
        lead = f"{lead} as {first}"
    parts: list[tuple[str, str]] = [("camera_and_action", _sentence(lead))]
    if len(beats) > 1:
        rest = [_sentence(b) for b in beats[1:]]
        words = ["Then"] * (len(rest) - 1) + ["Finally," if len(rest) > 1 else "Then"]
        sequence = " ".join(f"{w} {_lower_first(r)}." for w, r in zip(words, rest))
        parts.append(("sequence", sequence))
    if plan["end_state"]:
        parts.append(("end_state", f"By the end of the shot, {_lower_first(plan['end_state'])}."))
    pacing = PACING.get(plan.get("pacing") or "default", "")
    if pacing:
        parts.append(("pacing", pacing))
    parts.append(("continuous", "Continuous, seamless shot."))
    # Subject descriptions stay in the shot plan for review but are NOT put in
    # the prompt: the keyframe images carry appearance, and a storyboard
    # description usually describes one *state* ("yellow layer over blue
    # water"), which contradicts clips where that state has not happened yet.
    if plan["style"]:
        style = plan["style"].split(";")[0]
        parts.append(("style", _sentence(f"Visual style throughout: {_lower_first(style)}")))
    text = ""
    used, omitted = [], []
    for name, part in parts:
        candidate = f"{text} {part}".strip() if part else text
        if prompt_max is not None and len(candidate.encode("utf-16-le")) // 2 > prompt_max:
            omitted.append(name)
            continue
        if part:
            text = candidate
            used.append(name)
    return {"text": text, "parts": used, "omitted": omitted}


def interpret_refinement(text: str) -> dict[str, Any]:
    """Translate a natural-language note into structured plan changes.

    Recognised directions (pacing, camera moves) become structured fields;
    anything else is kept as an extra positive action beat, after a check
    for negative phrasing. Nothing is executed or evaluated.
    """
    text = " ".join(str(text or "").split())
    if not text:
        raise ValueError("Describe the change you want.")
    if len(text) > 300:
        raise ValueError("Keep a refinement under 300 characters.")
    changes: dict[str, Any] = {}
    for pattern, change in _REFINEMENTS:
        if pattern.search(text):
            for key, value in change.items():
                changes.setdefault(key, value)
    understood = bool(changes)
    note = None
    if not understood:
        if negative_phrases(text):
            raise ValueError(
                "Phrase the change positively (say what should happen, e.g. "
                "'the water stays calm' rather than 'no waves'): video models "
                "can do the opposite of a negative instruction."
            )
        note = text
        changes["extra_beats"] = [text]
    return {"changes": changes, "understood": understood, "note": note}


def apply_refinement(director: dict[str, Any], changes: dict[str, Any]) -> dict[str, Any]:
    merged = dict(director)
    for key, value in changes.items():
        if key == "extra_beats":
            merged["extra_beats"] = list(merged.get("extra_beats") or []) + list(value)
            merged["extra_beats"] = merged["extra_beats"][-4:]
        else:
            merged[key] = value
    return merged
