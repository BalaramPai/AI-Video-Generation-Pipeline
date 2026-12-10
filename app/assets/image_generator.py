import json
import logging
import re
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Sequence

import torch
from diffusers import StableDiffusionPipeline

from app.config import (
    IMAGE_PROVIDER,
    IMAGE_TO_IMAGE_STRENGTH,
    RUNWAY_API_SECRET,
    RUNWAY_IMAGE_POLL_INTERVAL_SECONDS,
    RUNWAY_IMAGE_TIMEOUT_SECONDS,
)
from app.prompt_validation import PromptLimitError
from app.storyboard.models import (
    Prop,
    Storyboard,
    Scene,
)

from transformers import CLIPTokenizer
from PIL import Image


logger = logging.getLogger(__name__)

IMAGE_NEGATIVE_PROMPT = "low quality, blurry, watermark, logo"
CHARACTER_IMAGE_NEGATIVE_PROMPT = (
    "deformed, warped anatomy, extra fingers, missing fingers, extra limbs, "
    "duplicate person, duplicate face, merged faces, changing identity, "
    "changed clothing, bad hands"
)
# Keep two CLIP positions free for BOS/EOS, leaving 75 input IDs total.
IMAGE_PROMPT_MAX_TOKENS = 75
GROK_IMAGE_PROMPT_MAX_CHARACTERS = 2500
# Gen-4 Image accepts 1000 characters; the studio keeps room for the sentence
# that names the attached reference images.
GEN4_IMAGE_PROMPT_BUDGET = 680
IMAGE_NUM_INFERENCE_STEPS = 35
IMAGE_GUIDANCE_SCALE = 6.5

_IMAGE_DIMENSIONS = {
    "16:9": (768, 432),
    "9:16": (432, 768),
    "4:3": (576, 432),
    "3:4": (432, 576),
    "1:1": (512, 512),
    "21:9": (672, 288),
    "3:2": (768, 512),
    "2:3": (512, 768),
}


def _image_dimensions(aspect_ratio: str) -> tuple[int, int]:
    try:
        return _IMAGE_DIMENSIONS[aspect_ratio]
    except KeyError as exc:
        supported = ", ".join(_IMAGE_DIMENSIONS)
        raise ValueError(
            f"Unsupported image aspect ratio {aspect_ratio!r}. "
            f"Choose one of: {supported}."
        ) from exc


def _character_prompt(character) -> str:
    appearance = character.appearance

    def compact(value: str, limit: int = 72) -> str:
        value = value.strip()
        return value if len(value) <= limit else value[:limit].rsplit(" ", 1)[0]

    details = [
        f"{character.name}, age {appearance.age}",
        compact(appearance.hair),
        compact(appearance.clothing),
        compact(appearance.facial_features),
        compact(appearance.physical_description),
    ]
    existing_words = {
        word.casefold()
        for detail in details
        for word in re.findall(r"\w+", detail)
    }
    for extra in (
        f"{appearance.eye_color} eyes" if appearance.eye_color else "",
        appearance.distinctive_features,
        appearance.wardrobe_anchor,
    ):
        extra = compact(extra)
        extra_words = {
            word.casefold() for word in re.findall(r"\w+", extra)
        }
        if extra and not extra_words.issubset(existing_words):
            details.append(extra)
            existing_words.update(extra_words)
    return ", ".join(detail.strip() for detail in details if detail.strip())


def _token_count(
    prompt: str,
    tokenizer: CLIPTokenizer | None = None,
) -> int:
    if tokenizer is None:
        tokenizer = TOKENIZER
    encoded = tokenizer(
        prompt,
        truncation=False,
        add_special_tokens=True,
        return_tensors="pt",
        verbose=False,
    )
    return int(encoded["input_ids"].shape[1])


# Optional per-request override of the provider whose prompt budget the
# builders fit to. A ContextVar is local to the current thread/context, so a
# caller (e.g. the studio previewing a prompt for a provider chosen in the UI)
# cannot affect concurrent generation. Unset, IMAGE_PROVIDER applies as before.
_PROMPT_PROVIDER: ContextVar[str | None] = ContextVar(
    "image_prompt_provider", default=None
)


def _prompt_provider() -> str:
    return _PROMPT_PROVIDER.get() or IMAGE_PROVIDER


@contextmanager
def image_prompt_provider(provider_name: str | None) -> Iterator[None]:
    """Fit image prompts built inside this block to ``provider_name``."""
    token = _PROMPT_PROVIDER.set(
        provider_name.strip().lower() if provider_name else None
    )
    try:
        yield
    finally:
        _PROMPT_PROVIDER.reset(token)


def _image_prompt_limit() -> tuple[int, str]:
    if _prompt_provider() == "grok":
        return GROK_IMAGE_PROMPT_MAX_CHARACTERS, "UTF-16 code units"
    if _prompt_provider() == "gen4_image":
        return GEN4_IMAGE_PROMPT_BUDGET, "characters"
    return IMAGE_PROMPT_MAX_TOKENS, "tokens"


def _image_prompt_length(prompt: str) -> int:
    if _prompt_provider() == "grok":
        return len(prompt.encode("utf-16-le")) // 2
    if _prompt_provider() == "gen4_image":
        return len(prompt)
    return _token_count(prompt)


def _image_prompt_length_diagnostics(prompt: str) -> dict[str, object]:
    limit, unit = _image_prompt_limit()
    diagnostics: dict[str, object] = {
        "image_prompt_length": _image_prompt_length(prompt),
        "image_prompt_length_limit": limit,
        "image_prompt_counting_unit": (
            "CLIP tokens" if unit == "tokens" else unit
        ),
    }
    if _prompt_provider() not in {"grok", "gen4_image"}:
        diagnostics.update(
            {
                "image_prompt_token_count": _token_count(prompt),
                "image_prompt_token_limit": IMAGE_PROMPT_MAX_TOKENS,
            }
        )
    return diagnostics


def append_scene_image_context(prompt: str, context: str) -> tuple[str, bool]:
    """Append relevant optional context only when the provider limit permits."""
    compact_context = " ".join(context.split())
    if not compact_context:
        return prompt, False
    addition = f"Approved visual context: {compact_context}"
    candidate = f"{prompt}, {addition}"
    limit, _ = _image_prompt_limit()
    if _image_prompt_length(candidate) > limit:
        logger.info(
            "Approved visual context omitted to preserve the required image "
            "prompt within the provider limit.",
            extra={"image_prompt_context_omitted": True},
        )
        return prompt, False
    return candidate, True


def _fit_image_prompt(
    required_components: Sequence[str],
    label: str,
    optional_components: Sequence[tuple[str, str]] = (),
    *,
    strict_required: bool = False,
    scene_id: str | None = None,
    compilation_diagnostics: dict | None = None,
) -> str:
    """Fit complete, prioritized prompt sections without clipping text."""
    required = [
        " ".join(component.split())
        for component in required_components
        if component and component.strip()
    ]
    if not required:
        raise ValueError(f"{label} has no required scene information.")

    prompt_limit, length_unit = _image_prompt_limit()
    prompt_length = _image_prompt_length
    provider_name = (
        "Grok Imagine Image 2"
        if _prompt_provider() == "grok"
        else "Stable Diffusion"
    )
    if strict_required:
        complete_prompt = ", ".join(required)
        complete_length = prompt_length(complete_prompt)
        if complete_length > prompt_limit:
            candidate = ""
            overflow_fields: list[str] = []
            for component in required:
                candidate = (
                    f"{candidate}, {component}" if candidate else component
                )
                if prompt_length(candidate) > prompt_limit:
                    heading, separator, _ = component.partition(":")
                    overflow_fields.append(
                        heading.strip() if separator else component
                    )
                    break
            raise PromptLimitError(
                f"{label} essential composition details exceed the "
                f"{provider_name} prompt limit; shorten the storyboard fields. "
                "Essential genre instructions were not omitted or truncated.",
                scene_id=scene_id or "unknown scene",
                prompt_type="genre image prompt",
                actual_length=complete_length,
                limit=prompt_limit,
                length_unit=length_unit,
                required_fields=tuple(overflow_fields),
            )

    prompt = ""
    omitted_components = []
    for component in required:
        candidate = f"{prompt}, {component}" if prompt else component
        if prompt_length(candidate) <= prompt_limit:
            prompt = candidate
        else:
            heading, separator, _ = component.partition(":")
            omitted_components.append(
                heading.strip() if separator else component
            )

    if not prompt:
        raise ValueError(
            f"{label} could not fit any complete required section within "
            f"the {prompt_limit} {length_unit} {provider_name} limit. "
            "Shorten the storyboard's subject or continuity fields."
        )

    if omitted_components:
        omitted_components = list(dict.fromkeys(omitted_components))
        logger.warning(
            "%s required details exceeded the Stable Diffusion prompt limit; "
            "complete sections were omitted rather than cut mid-instruction. "
            "Omitted sections: %s. Shorten these storyboard fields for best "
            "results.",
            label,
            ", ".join(omitted_components),
            extra={
                "prompt_label": label,
                "omitted_components": omitted_components,
                "prompt_limit": prompt_limit,
                "counting_unit": length_unit,
                "final_prompt_length": prompt_length(prompt),
            },
        )

    selected_optional: list[str] = []
    omitted: list[str] = []
    for name, component in optional_components:
        compact_component = " ".join(component.split())
        if not compact_component:
            continue
        candidate = f"{prompt}, {compact_component}"
        if prompt_length(candidate) <= prompt_limit:
            prompt = candidate
            selected_optional.append(name)
        else:
            omitted.append(name)

    if omitted:
        logger.info(
            "Optional Stable Diffusion prompt context omitted to preserve "
            "required scene facts",
            extra={"prompt_label": label, "omitted_context": omitted},
        )
    if compilation_diagnostics is not None:
        compilation_diagnostics.update(
            {
                "selected_prompt_sections": [
                    component.partition(":")[0].strip()
                    for component in required
                ] + selected_optional,
                "omitted_optional_sections": omitted,
                "omitted_required_sections": [],
            }
        )
        compilation_diagnostics.update(
            _image_prompt_length_diagnostics(prompt)
        )
    return prompt


def build_scene_negative_prompt(
    scene: Scene,
    negative_prompt: str | None = None,
) -> str:
    components = [IMAGE_NEGATIVE_PROMPT]
    if scene.character_ids:
        components.append(CHARACTER_IMAGE_NEGATIVE_PROMPT)
    prompt = ", ".join(components)
    custom = (
        scene.negative_prompt if negative_prompt is None else negative_prompt
    )
    if custom and custom.strip():
        custom_components = [
            " ".join(component.split())
            for component in re.split(r"[,;]", custom)
            if component.strip()
        ]
        omitted = []
        for component in custom_components:
            candidate = f"{prompt}, {component}"
            if _token_count(candidate) <= IMAGE_PROMPT_MAX_TOKENS:
                prompt = candidate
            else:
                omitted.append(component)

        if omitted:
            logger.warning(
                "Custom negative-prompt exclusions exceeded the Stable "
                "Diffusion prompt limit; some exclusions were omitted. "
                "Shorten the scene negative_prompt to preserve them.",
                extra={
                    "scene_id": scene.id,
                    "omitted_negative_prompt_components": omitted,
                    "token_limit": IMAGE_PROMPT_MAX_TOKENS,
                },
            )
    return prompt


def build_initial_scene_negative_prompt(
    storyboard: Storyboard,
    scene: Scene,
) -> str:
    prop_names = {
        prop.name.strip().casefold()
        for prop in storyboard.props
        if prop.id in scene.prop_ids
    }
    if {"sun", "moon", "earth"}.issubset(prop_names):
        return ", ".join(
            (
                IMAGE_NEGATIVE_PROMPT,
                "text",
                "duplicate objects",
                "repeated objects",
            )
        )
    from app.video.genres import strategy_for_storyboard

    strategy = strategy_for_storyboard(storyboard)
    if strategy is not None and strategy.initial_image_negative_prompt:
        custom_negative_prompt = ", ".join(
            value.strip()
            for value in (
                (
                    scene.negative_prompt
                    if not scene.initial_image_negative_prompt
                    else ""
                ),
                scene.initial_image_negative_prompt,
                strategy.initial_image_negative_prompt,
            )
            if value.strip()
        )
        return build_scene_negative_prompt(
            scene,
            negative_prompt=custom_negative_prompt,
        )
    if scene.initial_image_negative_prompt:
        custom_negative_prompt = ", ".join(
            value.strip()
            for value in (
                scene.initial_image_negative_prompt,
            )
            if value and value.strip()
        )
        return build_scene_negative_prompt(
            scene,
            negative_prompt=custom_negative_prompt,
        )
    return build_scene_negative_prompt(scene)



def _scene_image_prompt_components(
    storyboard: Storyboard,
    scene: Scene,
    *,
    continuity: bool = False,
) -> tuple[list[str], list[tuple[str, str]]]:
    location = next(
        location
        for location in storyboard.locations
        if location.id == scene.location_id
    )

    characters = [
        character
        for character in storyboard.characters
        if character.id in scene.character_ids
    ]

    character_details = "; ".join(
        f"{character.name}, {character.appearance.clothing}"
        for character in characters
    )
    relevant_props = [
        prop
        for prop in storyboard.props
        if prop.id in scene.prop_ids
    ]
    prop_details = "; ".join(
        _compact_prop_prompt(prop)
        for prop in relevant_props
    )
    prop_names = "; ".join(
        prop.name for prop in relevant_props
    )
    subject = character_details or (
        scene.continuity.character_state if not relevant_props else ""
    )
    start_components = _prompt_sentence_components(
        "Start",
        scene.continuity.required_start_state,
        prioritize_layout=True,
    )
    required = []
    if continuity:
        required.append(
            "Reference: Preserve reference composition and object positions."
        )
    if subject:
        required.append(f"Subject: {subject}")
    if start_components:
        required.append(start_components[0])
    if prop_names:
        required.append(f"Visible props: {prop_names}")
    required.extend(
        _prompt_sentence_components(
            "Composition",
            scene.blocking,
            prioritize_layout=True,
        )
    )
    required.extend(start_components[1:])
    required.extend(
        _prompt_sentence_components(
            "Visual",
            scene.visual_description,
            prioritize_layout=True,
        )
    )

    optional = [
        ("relevant prop details", prop_details),
        ("action", scene.action),
        (
            "character appearance",
            "; ".join(
                _character_prompt(character)
                for character in characters
            ),
        ),
        ("environment state", scene.continuity.environment_state),
        (
            "location",
            ", ".join(
                detail
                for detail in (
                    location.name,
                    location.lighting,
                    location.continuity_anchor,
                )
                if detail
            ),
        ),
        ("visual style", storyboard.project.visual_style),
        (
            "camera",
            ", ".join(
                detail
                for detail in (
                    scene.camera.shot_type,
                    scene.camera.angle,
                    scene.camera.movement,
                    scene.camera.lens or "",
                )
                if detail
            ),
        ),
    ]
    return required, optional


def _prompt_sentence_components(
    label: str,
    text: str,
    *,
    prioritize_layout: bool = False,
) -> list[str]:
    sentences = [
        sentence.strip()
        for sentence in re.split(r"(?<=[.!?])\s+", " ".join(text.split()))
        if sentence.strip()
    ]
    if prioritize_layout:
        layout_terms = (
            ("visible", 6),
            ("in frame", 6),
            ("obscur", 2),
            ("cover", 1),
            ("between", 2),
            ("left", 3),
            ("right", 3),
            ("center", 2),
            ("position", 2),
            ("stationary", 2),
        )
        sentences = [
            sentence
            for _, sentence in sorted(
                enumerate(sentences),
                key=lambda item: (
                    -sum(
                        weight
                        for term, weight in layout_terms
                        if term in item[1].casefold()
                    ),
                    item[0],
                ),
            )
        ]
    return [f"{label}: {sentence}" for sentence in sentences]


def _compact_prop_prompt(prop: Prop) -> str:
    def remove_repeated_name(detail: str) -> str:
        without_name = re.sub(
            rf"\b{re.escape(prop.name)}\b",
            "",
            detail,
            flags=re.IGNORECASE,
        )
        return " ".join(
            without_name.strip(" ,;:.").split()
        )

    details = [prop.name]
    known_words = {
        word.casefold() for word in re.findall(r"\w+", prop.name)
    }
    for detail in (prop.description, prop.continuity_anchor):
        if detail and detail.strip():
            compact_detail = remove_repeated_name(detail)
            if compact_detail:
                words = re.findall(r"\w+", compact_detail)
                unique_words = [
                    word
                    for word in words
                    if word.casefold() not in known_words
                ]
                if unique_words:
                    details.append(" ".join(unique_words))
                    known_words.update(word.casefold() for word in unique_words)
    return " ".join(details)


def build_scene_image_prompt(
    storyboard: Storyboard,
    scene: Scene,
    compilation_diagnostics: dict | None = None,
) -> str:
    from app.video.genres import strategy_for_storyboard

    strategy = strategy_for_storyboard(storyboard)
    if strategy is not None:
        return strategy.build_image_prompt(
            storyboard,
            scene,
            compilation_diagnostics=compilation_diagnostics,
        )

    required, optional = _scene_image_prompt_components(
        storyboard,
        scene,
    )
    return _fit_image_prompt(
        required,
        "Scene image prompt",
        optional_components=optional,
        compilation_diagnostics=compilation_diagnostics,
    )


def _fit_initial_scene_image_prompt(
    required_components: Sequence[tuple[str, str]],
    optional_components: Sequence[tuple[str, str]],
    *,
    scene_id: str,
    compilation_diagnostics: dict | None = None,
) -> str:
    def join_section(existing: str, component: str) -> str:
        previous = existing.rstrip().rstrip(".,;")
        return f"{previous}; {component}" if previous else component

    prompt = ""
    normalized_required = [
        (field, " ".join(component.split()))
        for field, component in required_components
        if component and component.strip()
    ]
    for field, component in normalized_required:
        candidate = join_section(prompt, component)
        prompt = candidate
    prompt_limit, length_unit = _image_prompt_limit()
    prompt_length = _image_prompt_length
    provider_name = (
        "Grok Imagine Image 2"
        if _prompt_provider() == "grok"
        else "Stable Diffusion"
    )
    prompt_count = prompt_length(prompt)
    if prompt_count > prompt_limit:
        crossing_fields: list[str] = []
        candidate = ""
        for field, component in normalized_required:
            candidate = join_section(candidate, component)
            if prompt_length(candidate) > prompt_limit:
                crossing_fields.append(field)
                break
        raise PromptLimitError(
            f"Initial scene composition details exceed the {provider_name} "
            "prompt limit; shorten the storyboard fields. Essential "
            "composition details were not omitted or truncated.",
            scene_id=scene_id,
            prompt_type="initial image prompt",
            actual_length=prompt_count,
            limit=prompt_limit,
            length_unit=length_unit,
            required_fields=tuple(crossing_fields),
        )

    selected_optional: list[str] = []
    omitted: list[str] = []
    for name, component in optional_components:
        compact_component = " ".join(component.split())
        if not compact_component:
            continue
        candidate = join_section(prompt, compact_component)
        if prompt_length(candidate) <= prompt_limit:
            prompt = candidate
            selected_optional.append(name)
        else:
            omitted.append(name)

    if omitted:
        logger.info(
            "Optional initial-scene image prompt context omitted to preserve "
            "composition within the Stable Diffusion limit",
            extra={
                "prompt_label": "Initial scene image prompt",
                "omitted_context": omitted,
                "prompt_limit": prompt_limit,
                "counting_unit": length_unit,
                "final_prompt_length": prompt_length(prompt),
            },
        )
    if compilation_diagnostics is not None:
        compilation_diagnostics.update(
            {
                "selected_prompt_sections": [
                    field for field, _ in normalized_required
                ] + selected_optional,
                "omitted_optional_sections": omitted,
                "omitted_required_sections": [],
            }
        )
        compilation_diagnostics.update(
            _image_prompt_length_diagnostics(prompt)
        )
    return prompt


def build_initial_scene_image_prompt(
    storyboard: Storyboard,
    scene: Scene,
    compilation_diagnostics: dict | None = None,
) -> str:
    from app.video.genres import strategy_for_storyboard

    strategy = strategy_for_storyboard(storyboard)
    if strategy is not None:
        return strategy.build_image_prompt(
            storyboard,
            scene,
            compilation_diagnostics=compilation_diagnostics,
        )

    location = next(
        location
        for location in storyboard.locations
        if location.id == scene.location_id
    )
    characters = [
        character
        for character in storyboard.characters
        if character.id in scene.character_ids
    ]
    props = [
        prop
        for prop in storyboard.props
        if prop.id in scene.prop_ids
    ]
    layout_components = _prompt_sentence_components(
        "Layout",
        scene.blocking,
        prioritize_layout=True,
    )
    layout_components = [
        component
        for component in layout_components
        if not re.search(
            r"\b(then|later|finally|raises|lowers|moves|moving|aligns)\b",
            component,
            re.IGNORECASE,
        )
    ]
    if not layout_components:
        layout_components = _prompt_sentence_components(
            "Layout",
            location.continuity_anchor or location.description,
            prioritize_layout=True,
        )
    opening_state_components = _prompt_sentence_components(
        "Opening state",
        scene.continuity.required_start_state,
    )
    character_names = "; ".join(
        character.name for character in characters
    )
    prop_names = "; ".join(prop.name for prop in props)
    props_by_name = {
        prop.name.strip().casefold(): prop for prop in props
    }
    solar_system_scene = all(
        role in props_by_name for role in ("sun", "moon", "earth")
    )
    storyboard_context = " ".join(
        (
            location.description,
            location.continuity_anchor,
            scene.blocking,
            scene.continuity.required_start_state,
            scene.visual_description,
        )
    )
    frame_target = (
        "full table"
        if re.search(r"\btable\b", storyboard_context, re.IGNORECASE)
        else "complete scene setup"
    )

    if solar_system_scene:
        required = [
            (
                "camera framing",
                f"{scene.camera.shot_type} view",
            ),
            ("dark-space setting", "Dark space"),
            (
                "Sun identity and placement",
                f"One luminous star {props_by_name['sun'].name} on the left",
            ),
            (
                "Moon identity and placement",
                f"One small gray cratered {props_by_name['moon'].name} near "
                "center, slightly above the Sun-Earth line",
            ),
            (
                "Earth identity and placement",
                f"One recognizable blue {props_by_name['earth'].name} on "
                "the right",
            ),
            (
                "distinct visible bodies",
                "All three distinct and fully visible",
            ),
        ]
    else:
        required = [
            (
                "camera framing",
                f"{scene.camera.shot_type} establishing; {frame_target}.",
            ),
        ]
        if character_names:
            required.append(
                (
                    "character identity and visibility",
                    f"{character_names}; face and both hands visible.",
                )
            )
        if prop_names:
            required.append(
                ("assigned prop identities", f"Props: {prop_names}.")
            )
        if layout_components:
            required.append(
                (
                    "storyboard blocking and layout",
                    layout_components[0].partition(":")[2].strip(),
                )
            )
        if opening_state_components:
            required.append(
                (
                    "required opening state",
                    opening_state_components[0].partition(":")[2].strip(),
                )
            )
        required.append(
            (
                "scale, background, and duplicate constraints",
                "Natural scale; clean background; no duplicates.",
            )
        )

    visual_context = [
        sentence.strip()
        for sentence in re.split(
            r"(?<=[.!?])\s+",
            " ".join(scene.visual_description.split()),
        )
        if sentence.strip()
        and not re.search(
            r"\b(then|later|finally|raises|lowers|moves|moving)\b",
            sentence,
            re.IGNORECASE,
        )
    ]
    visual_context.sort(
        key=lambda sentence: (
            -sum(
                term in sentence.casefold()
                for term in (
                    "visible",
                    "in frame",
                    "left",
                    "right",
                    "behind",
                    "between",
                    "center",
                    "table",
                )
            ),
            scene.visual_description.find(sentence),
        )
    )
    optional = [
        ("camera angle", scene.camera.angle),
        ("camera movement", scene.camera.movement),
        ("visual description", " ".join(visual_context)),
        (
            "character appearance",
            "; ".join(
                _character_prompt(character)
                for character in characters
            ),
        ),
        (
            "prop descriptions",
            "; ".join(_compact_prop_prompt(prop) for prop in props),
        ),
        (
            "location",
            ", ".join(
                detail for detail in (location.name, location.description)
                if detail
            ),
        ),
        ("location visual style", location.visual_style),
        ("lighting", location.lighting),
        ("visual style", storyboard.project.visual_style),
    ]
    if solar_system_scene:
        optional = [("camera angle", scene.camera.angle)]
    return _fit_initial_scene_image_prompt(
        required,
        optional,
        scene_id=scene.id,
        compilation_diagnostics=compilation_diagnostics,
    )


MODEL_ID = "runwayml/stable-diffusion-v1-5"


class _LazyClipTokenizer:
    def __init__(self) -> None:
        self._tokenizer: CLIPTokenizer | None = None

    def _load(self) -> CLIPTokenizer:
        if self._tokenizer is None:
            self._tokenizer = CLIPTokenizer.from_pretrained(
                MODEL_ID,
                subfolder="tokenizer",
            )
        return self._tokenizer

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self._load()(*args, **kwargs)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._load(), name)


TOKENIZER = _LazyClipTokenizer()
_pipe = None

def get_pipeline():
    global _pipe

    if _pipe is None:
        print("\nLoading Stable Diffusion...\n")

        _pipe = StableDiffusionPipeline.from_pretrained(
            MODEL_ID,
            torch_dtype=torch.float16,
        )

        _pipe.enable_model_cpu_offload()

    return _pipe


def generate_scene_image(
    prompt: str,
    output_path: str,
    negative_prompt: str | None = None,
    aspect_ratio: str = "16:9",
    metadata_path: str | Path | None = None,
    provider_name: str | None = None,
    edit_from: str | Path | None = None,
    references: list[tuple[str | Path, str]] | None = None,
) -> str:
    """Generate one image. With ``edit_from`` the provider edits that image
    (Grok: reference + edit mode; Gen-4 Image: reference ``@start``; Stable
    Diffusion: img2img) instead of drawing a new one, which keeps keyframes
    consistent. ``references`` are approved cast images as ``(path, tag)``;
    Stable Diffusion cannot use them and ignores them."""

    output = Path(output_path)
    selected_provider = (
        IMAGE_PROVIDER if provider_name is None else provider_name.strip().lower()
    )

    output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    if selected_provider in {"grok", "gen4_image"}:
        from app.assets.runway_image_provider import (
            GEN4_IMAGE_MODEL,
            GROK_IMAGE_MODEL,
            RunwayImageGenerationProvider,
        )

        provider = RunwayImageGenerationProvider(
            api_secret=RUNWAY_API_SECRET,
            model=GEN4_IMAGE_MODEL if selected_provider == "gen4_image" else GROK_IMAGE_MODEL,
            poll_interval_seconds=RUNWAY_IMAGE_POLL_INTERVAL_SECONDS,
            timeout_seconds=RUNWAY_IMAGE_TIMEOUT_SECONDS,
        )
        provider.generate_image(
            prompt=prompt,
            output_path=output,
            aspect_ratio=aspect_ratio,
            metadata_path=metadata_path,
            edit_from=edit_from,
            references=references,
        )
        return str(output)
    if selected_provider != "stable_diffusion":
        raise ValueError(
            f"Unsupported scene image provider {selected_provider!r}."
        )
    if edit_from is not None:
        return generate_scene_image_from_reference(
            prompt,
            str(edit_from),
            str(output),
            aspect_ratio=aspect_ratio,
            negative_prompt=negative_prompt,
        )

    effective_negative_prompt = negative_prompt or IMAGE_NEGATIVE_PROMPT
    _validate_pipeline_prompts(prompt, effective_negative_prompt, TOKENIZER)
    pipe = get_pipeline()
    _validate_pipeline_prompts(
        prompt,
        effective_negative_prompt,
        pipe.tokenizer,
    )

    print("\nGenerating image...\n")

    width, height = _image_dimensions(aspect_ratio)
    image = pipe(
        prompt=prompt,
        negative_prompt=effective_negative_prompt,
        width=width,
        height=height,
        num_inference_steps=IMAGE_NUM_INFERENCE_STEPS,
        guidance_scale=IMAGE_GUIDANCE_SCALE,
    ).images[0]

    image.save(output)
    if metadata_path is not None:
        metadata_output = Path(metadata_path)
        metadata_output.parent.mkdir(parents=True, exist_ok=True)
        metadata_output.write_text(
            json.dumps(
                {
                    "generated_at_utc": datetime.now(timezone.utc).isoformat(),
                    "prompt": prompt,
                    "negative_prompt": effective_negative_prompt,
                    "model_id": MODEL_ID,
                    "dimensions": {"width": width, "height": height},
                    "num_inference_steps": IMAGE_NUM_INFERENCE_STEPS,
                    "guidance_scale": IMAGE_GUIDANCE_SCALE,
                },
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

    print(f"Image saved to: {output}")

    return str(output)


def build_continuity_image_prompt(
    storyboard: Storyboard,
    scene: Scene,
    reference_frames: list[str],
    compilation_diagnostics: dict | None = None,
) -> str:

    if not reference_frames:
        raise ValueError(
            "Scene 2 requires continuity reference frames."
        )

    from app.video.genres import strategy_for_storyboard

    strategy = strategy_for_storyboard(storyboard)
    if strategy is not None:
        return strategy.build_image_prompt(
            storyboard,
            scene,
            continuity=True,
            compilation_diagnostics=compilation_diagnostics,
        )

    required, optional = _scene_image_prompt_components(
        storyboard,
        scene,
        continuity=True,
    )
    return _fit_image_prompt(
        required,
        "Continuity image prompt",
        optional_components=optional,
        compilation_diagnostics=compilation_diagnostics,
    )

def generate_scene_image_from_reference(
    prompt: str,
    reference_image_path: str,
    output_path: str,
    aspect_ratio: str = "16:9",
    negative_prompt: str | None = None,
    scene_id: str | None = None,
    strength: float = IMAGE_TO_IMAGE_STRENGTH,
) -> str:

    if not 0.0 <= strength <= 1.0:
        raise ValueError(
            "IMAGE_TO_IMAGE_STRENGTH must be between 0.0 and 1.0."
        )
    effective_negative_prompt = negative_prompt or IMAGE_NEGATIVE_PROMPT
    _validate_pipeline_prompts(prompt, effective_negative_prompt, TOKENIZER)

    from diffusers import StableDiffusionImg2ImgPipeline

    reference = Path(reference_image_path)

    if not reference.exists():
        raise FileNotFoundError(
            f"Reference image not found: {reference}"
        )

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)

    print("\nGenerating Scene 2 from continuity reference...\n")

    width, height = _image_dimensions(aspect_ratio)
    pipe = StableDiffusionImg2ImgPipeline.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.float16,
    )

    pipe.enable_model_cpu_offload()

    _validate_pipeline_prompts(
        prompt,
        effective_negative_prompt,
        pipe.tokenizer,
    )
    logger.info(
        "Generating scene image from previous-scene reference",
        extra={
            "scene_id": scene_id,
            "reference_image_path": str(reference),
            "output_image_path": str(output),
            "image_prompt": prompt,
            "negative_prompt": effective_negative_prompt,
            "strength": strength,
        },
    )
    with Image.open(reference) as reference_image:
        image = reference_image.convert("RGB")

    result = pipe(
        prompt=prompt,
        negative_prompt=effective_negative_prompt,
        image=image,
        width=width,
        height=height,
        # A low denoise strength preserves the reference identity and
        # composition instead of redrawing the subject from scratch.
        strength=strength,
        guidance_scale=6.5,
        num_inference_steps=35,
    ).images[0]

    result.save(output)

    print(f"Scene 2 image saved to: {output}")

    return str(output)


def _validate_pipeline_prompts(
    prompt: str,
    negative_prompt: str,
    tokenizer: CLIPTokenizer,
) -> None:
    for label, value in (
        ("positive", prompt),
        ("negative", negative_prompt),
    ):
        token_count = _token_count(value, tokenizer)
        if token_count > IMAGE_PROMPT_MAX_TOKENS:
            raise ValueError(
                f"The {label} Stable Diffusion prompt contains "
                f"{token_count} tokens, but this model supports "
                f"{IMAGE_PROMPT_MAX_TOKENS}; it would be truncated."
            )