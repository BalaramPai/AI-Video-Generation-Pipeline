"""Runway API video model contracts (image-to-video).

Runway is the single gateway to models from several labs. Each model has its
own request contract (prompt limit, duration rule, how the output frame is
specified, keyframe and reference support). A wrong contract means a rejected
or wasted paid request, so a model is listed here only with the values from
Runway's published OpenAPI schema for ``POST /v1/image_to_video``.

``status``:
* ``proven``        – used for real generations by this project.
* ``spec_verified`` – request contract taken from the schema; not yet
                      exercised by a real generation here.

Runway exposes no endpoint that lists the models an account may use, so the
available set is this registry, optionally narrowed with
``RUNWAY_ENABLED_MODELS`` (comma-separated ids). Models marked ``opt_in``
(Google Veo 3.1 via Runway) are offered only when listed there explicitly:
Veo is not part of the default studio workflow. The legacy CLI's direct
Google Veo provider is separate and unchanged.

Source: https://docs.dev.runwayml.com/openapi.json and
https://docs.dev.runwayml.com/guides/models/ (checked 2026-11-23; Veo 3.1 and the Kling/Seedance audio switch
re-checked 2026-11-26).
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Literal

SCHEMA_CHECKED = "2026-11-23"

FrameMode = Literal["ratio", "resolution", "auto_ratio", "none"]


@dataclass(frozen=True)
class RunwayVideoModel:
    model_id: str
    label: str
    lab: str
    status: Literal["proven", "spec_verified"]
    prompt_max: int
    duration_min: int
    duration_max: int
    # Discrete durations when the schema uses an enum (e.g. 5 or 10 s).
    duration_values: tuple[int, ...] = ()
    prompt_required: bool = False
    prompt_min: int = 1
    # How the output frame is requested for image-to-video:
    #   ratio      -> payload["ratio"] = ratios[aspect]
    #   resolution -> payload["resolution"] = frame_value (aspect from image)
    #   auto_ratio -> payload["ratio"] = frame_value (e.g. "auto_720p")
    #   none       -> no field (aspect follows the input image)
    frame_mode: FrameMode = "ratio"
    ratios: dict[str, str] = field(default_factory=dict)
    frame_value: str | None = None
    # Aspect ratios accepted when the output follows the first frame.
    image_aspects: tuple[str, ...] = ("16:9", "9:16", "1:1", "4:3", "3:4")
    accepts_last_frame: bool = False
    max_reference_images: int = 0
    native_audio: bool = False
    # The request schema has an "audio" switch (verified in the OpenAPI
    # schema); the studio sends audio=false so the clip is silent and billed
    # at the no-audio rate. Unverified models never get the field, because
    # their schemas reject unknown properties.
    audio_switch: bool = False
    cost_credits_per_second: float | None = None
    cost_note: str = "No published per-second price is recorded here."
    # Offered only when named in RUNWAY_ENABLED_MODELS.
    opt_in: bool = False

    @property
    def supported_aspect_ratios(self) -> tuple[str, ...]:
        return tuple(self.ratios) if self.frame_mode == "ratio" else self.image_aspects

    def generation_duration(self, requested: int) -> int:
        """Smallest allowed duration covering ``requested`` (clips are trimmed
        to the storyboard duration afterwards). Raises if it cannot fit."""
        if self.duration_values:
            for value in sorted(self.duration_values):
                if value >= requested:
                    return value
            raise ValueError(
                f"{self.label} accepts durations {self.duration_values}; "
                f"{requested} s does not fit."
            )
        if requested > self.duration_max:
            raise ValueError(
                f"{self.label} supports {self.duration_min}–{self.duration_max} s; "
                f"received {requested} s. Split longer scenes."
            )
        return max(requested, self.duration_min)

    def frame_fields(self, aspect_ratio: str) -> dict[str, str]:
        if aspect_ratio not in self.supported_aspect_ratios:
            raise ValueError(
                f"{self.label} does not support aspect ratio {aspect_ratio!r} "
                "for image-to-video."
            )
        if self.frame_mode == "ratio":
            return {"ratio": self.ratios[aspect_ratio]}
        if self.frame_mode == "resolution":
            return {"resolution": str(self.frame_value)}
        if self.frame_mode == "auto_ratio":
            return {"ratio": str(self.frame_value)}
        return {}

    def summary(self) -> dict[str, object]:
        return {
            "model_id": self.model_id,
            "label": self.label,
            "lab": self.lab,
            "status": self.status,
            "prompt_max": self.prompt_max,
            "duration": (
                list(self.duration_values)
                if self.duration_values
                else [self.duration_min, self.duration_max]
            ),
            "duration_is_enum": bool(self.duration_values),
            "aspect_ratios": list(self.supported_aspect_ratios),
            "accepts_last_frame": self.accepts_last_frame,
            "max_reference_images": self.max_reference_images,
            "native_audio": self.native_audio,
            "cost_credits_per_second": self.cost_credits_per_second,
            "cost_note": self.cost_note,
            "opt_in": self.opt_in,
        }


_RUNWAY_RATIOS = {
    "16:9": "1280:720", "9:16": "720:1280", "4:3": "1104:832",
    "3:4": "832:1104", "1:1": "960:960", "21:9": "1584:672",
}
_SEEDANCE_720 = {
    "16:9": "1280:720", "9:16": "720:1280", "1:1": "960:960",
    "4:3": "1112:834", "3:4": "834:1112", "21:9": "1470:630",
}
_SEEDANCE_1080 = {
    "16:9": "1920:1080", "9:16": "1080:1920", "1:1": "1440:1440",
    "4:3": "1664:1248", "3:4": "1248:1664", "21:9": "2206:946",
}

_MODELS: tuple[RunwayVideoModel, ...] = (
    RunwayVideoModel(
        "gen4.5", "Gen-4.5", "Runway", "proven", prompt_max=1000,
        duration_min=2, duration_max=10, ratios=_RUNWAY_RATIOS,
        cost_credits_per_second=12,
        cost_note="12 credits/s (Runway API reference).",
    ),
    RunwayVideoModel(
        "gen4_turbo", "Gen-4 Turbo", "Runway", "spec_verified", prompt_max=1000,
        duration_min=2, duration_max=10, ratios=_RUNWAY_RATIOS,
        cost_credits_per_second=5,
        cost_note="5 credits/s (Runway API reference).",
    ),
    RunwayVideoModel(
        "grok_imagine_1_5", "Grok Imagine Video 1.5", "xAI", "proven",
        prompt_max=2500, duration_min=1, duration_max=15,
        frame_mode="resolution", frame_value="720p",
        image_aspects=("1:1", "16:9", "9:16", "4:3", "3:4", "3:2", "2:3"),
        native_audio=True,
        cost_note="About 16 credits/s observed in this project's runs "
        "(97 credits for 6 s, 81 for 5 s); Runway reports the exact cost.",
    ),
    RunwayVideoModel(
        "grok_imagine_1_5_lite", "Grok Imagine Video 1.5 Lite", "xAI",
        "spec_verified", prompt_max=2500, duration_min=1, duration_max=15,
        frame_mode="auto_ratio", frame_value="auto_720p",
        cost_note="Lower-cost Grok tier; no per-second price recorded here.",
    ),
    RunwayVideoModel(
        "kling3.0_standard", "Kling 3.0 Standard (720p)", "Kling", "proven",
        prompt_max=2500, prompt_min=2, duration_min=3, duration_max=15,
        ratios={"16:9": "1280:720", "9:16": "720:1280", "1:1": "960:960"},
        accepts_last_frame=True, native_audio=True, audio_switch=True,
        cost_credits_per_second=9,
        cost_note="Runway API pricing: 9 credits/s without audio (13 with audio). "
        "Proven here 2026-11-25: 6 s first+last keyframe clip, 54 credits.",
    ),
    RunwayVideoModel(
        "veo3.1_fast", "Veo 3.1 Fast", "Google", "spec_verified",
        prompt_max=1000, duration_min=4, duration_max=8, duration_values=(4, 6, 8),
        ratios={"16:9": "1280:720", "9:16": "720:1280"},
        accepts_last_frame=True, native_audio=True, audio_switch=True,
        cost_credits_per_second=10,
        cost_note="Runway lists Veo 3.1 Fast from $0.10/s (about 10 credits/s); "
        "audio affects the price.",
        opt_in=True,
    ),
    RunwayVideoModel(
        "veo3.1", "Veo 3.1", "Google", "spec_verified",
        prompt_max=1000, duration_min=4, duration_max=8, duration_values=(4, 6, 8),
        ratios={"16:9": "1920:1080", "9:16": "1080:1920"},
        accepts_last_frame=True, native_audio=True, audio_switch=True,
        cost_credits_per_second=20,
        cost_note="Runway lists Veo 3.1 from $0.20/s (about 20 credits/s); "
        "audio affects the price.",
        opt_in=True,
    ),
    RunwayVideoModel(
        "kling3.0_pro", "Kling 3.0 Pro (1080p)", "Kling", "spec_verified",
        prompt_max=2500, prompt_min=2, duration_min=3, duration_max=15,
        ratios={"16:9": "1920:1080", "9:16": "1080:1920", "1:1": "1440:1440"},
        accepts_last_frame=True, native_audio=True, audio_switch=True,
        cost_credits_per_second=12,
        cost_note="Runway API pricing: 12 credits/s without audio (17 with audio). "
        "Native 1080p: the same model family as the proven Kling 3.0 Standard, "
        "for clips that must look sharp in a 1080p edit.",
    ),
    RunwayVideoModel(
        "klingO3_pro", "Kling O3 Pro (1080p)", "Kling", "spec_verified",
        prompt_max=2500, prompt_min=2, duration_min=3, duration_max=15,
        ratios={"16:9": "1920:1080", "9:16": "1080:1920", "1:1": "1440:1440"},
        accepts_last_frame=True, max_reference_images=7, native_audio=True,
    ),
    RunwayVideoModel(
        "kling2.5_turbo_pro", "Kling 2.5 Turbo Pro", "Kling", "spec_verified",
        prompt_max=2500, prompt_min=2, prompt_required=True,
        duration_min=5, duration_max=10, duration_values=(5, 10),
        frame_mode="none", accepts_last_frame=True,
    ),
    RunwayVideoModel(
        "seedance2_fast", "Seedance 2.0 Fast (720p)", "ByteDance", "spec_verified",
        prompt_max=10000, duration_min=4, duration_max=15, ratios=_SEEDANCE_720,
        accepts_last_frame=True, native_audio=True, audio_switch=True,
        cost_credits_per_second=24,
        cost_note="Runway API pricing: 24 credits/s at 720p (44 credit minimum).",
    ),
    RunwayVideoModel(
        "seedance2", "Seedance 2.0 (1080p)", "ByteDance", "spec_verified",
        prompt_max=10000, duration_min=4, duration_max=15, ratios=_SEEDANCE_1080,
        accepts_last_frame=True, native_audio=True,
    ),
    RunwayVideoModel(
        "seedance2_5", "Seedance 2.5 (1080p)", "ByteDance", "spec_verified",
        prompt_max=15000, duration_min=4, duration_max=30, ratios=_SEEDANCE_1080,
        accepts_last_frame=True, native_audio=True,
    ),
    RunwayVideoModel(
        "wan3", "WAN 3.0", "Alibaba", "spec_verified",
        prompt_max=20000, prompt_required=True, duration_min=2, duration_max=30,
        # The schema requires an auto_ ratio for keyframe image-to-video.
        frame_mode="auto_ratio", frame_value="auto_720p", accepts_last_frame=True,
    ),
    RunwayVideoModel(
        "hailuo3_highspeed", "MiniMax H3 Highspeed", "MiniMax", "spec_verified",
        prompt_max=7000, prompt_required=True, duration_min=4, duration_max=15,
        ratios={a: a for a in ("16:9", "9:16", "1:1", "4:3", "3:4", "21:9")},
        accepts_last_frame=True,
    ),
    RunwayVideoModel(
        "kling_4", "Kling 4.0", "Kling", "spec_verified",
        prompt_max=26000, duration_min=3, duration_max=30,
        frame_mode="auto_ratio", frame_value="auto_720p",
        accepts_last_frame=True, max_reference_images=10,
    ),
)

RUNWAY_VIDEO_MODELS: dict[str, RunwayVideoModel] = {m.model_id: m for m in _MODELS}


def get_model(model_id: str) -> RunwayVideoModel:
    try:
        return RUNWAY_VIDEO_MODELS[model_id]
    except KeyError:
        raise ValueError(
            f"Unsupported Runway model {model_id!r}. Known models: "
            + ", ".join(RUNWAY_VIDEO_MODELS)
        ) from None


def enabled_models(default_model: str | None = None) -> list[RunwayVideoModel]:
    """Models offered for selection: all registered ones, or the subset named
    in RUNWAY_ENABLED_MODELS. The configured default is always included."""
    raw = os.getenv("RUNWAY_ENABLED_MODELS", "").strip()
    if not raw:
        return [m for m in _MODELS if not m.opt_in or m.model_id == default_model]
    wanted = {item.strip() for item in raw.split(",") if item.strip()}
    if default_model:
        wanted.add(default_model)
    return [m for m in _MODELS if m.model_id in wanted]
