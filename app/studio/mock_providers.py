"""Offline stand-ins for paid generation providers.

Installed only on explicit request (``--mock-providers`` or
``STUDIO_MOCK_PROVIDERS=1``) and by automated tests. Output produced through
these stand-ins is never a real provider result: the video itself carries a
"MOCK" overlay and every generation record is flagged ``mock=True``.
"""
from __future__ import annotations

import hashlib
import subprocess
import tempfile
from pathlib import Path
from threading import Event
from typing import Sequence

from PIL import Image, ImageDraw

from app.video.composer import get_ffmpeg
from app.video.providers.base import (
    VideoGenerationProvider,
    VideoGenerationResult,
    VideoProviderCapabilities,
)


def _aspect_size(aspect_ratio: str, long_edge: int = 1280) -> tuple[int, int]:
    try:
        width, height = (int(part) for part in aspect_ratio.split(":"))
    except ValueError:
        width, height = 16, 9
    if width >= height:
        size = (long_edge, round(long_edge * height / width))
    else:
        size = (round(long_edge * width / height), long_edge)
    return size[0] + size[0] % 2, size[1] + size[1] % 2


def _color_for(text: str) -> tuple[int, int, int]:
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    return (40 + digest[0] % 120, 40 + digest[1] % 120, 90 + digest[2] % 130)


def write_mock_image(
    path: Path,
    label: str,
    aspect_ratio: str = "16:9",
) -> Path:
    width, height = _aspect_size(aspect_ratio)
    image = Image.new("RGB", (width, height), _color_for(label))
    draw = ImageDraw.Draw(image)
    draw.rectangle(
        (width * 0.05, height * 0.08, width * 0.95, height * 0.92),
        outline=(255, 255, 255),
        width=4,
    )
    draw.text((width * 0.08, height * 0.12), "MOCK PROVIDER OUTPUT", fill="white")
    draw.text((width * 0.08, height * 0.20), "No real provider was called.", fill="white")
    for offset, line in enumerate(_wrap(label, 70)[:6]):
        draw.text((width * 0.08, height * (0.32 + 0.07 * offset)), line, fill="white")
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path)
    return path


def write_mock_edit(base: Path, path: Path, label: str) -> Path:
    """Mock of an image edit: the base image, tinted and labelled, so a mock
    keyframe chain keeps the same layout like a real edit would."""
    with Image.open(base) as source:
        image = source.convert("RGB")
    overlay = Image.new("RGB", image.size, _color_for(label))
    image = Image.blend(image, overlay, 0.25)
    draw = ImageDraw.Draw(image)
    draw.text((12, 12), f"MOCK EDIT — {label}", fill="white")
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path)
    return path


def _wrap(text: str, width: int) -> list[str]:
    words, lines, current = text.split(), [], ""
    for word in words:
        if current and len(current) + len(word) + 1 > width:
            lines.append(current)
            current = word
        else:
            current = f"{current} {word}".strip()
    if current:
        lines.append(current)
    return lines


def write_mock_video(
    output_path: Path,
    label: str,
    duration_seconds: float,
    aspect_ratio: str = "16:9",
    frame_rate: int = 24,
) -> Path:
    """Render a labelled test pattern with a moving marker via FFmpeg."""
    width, height = _aspect_size(aspect_ratio)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as scratch:
        background = write_mock_image(
            Path(scratch) / "background.png", label, aspect_ratio
        )
        marker = Path(scratch) / "marker.png"
        Image.new("RGB", (max(24, width // 24), max(24, height // 12)),
                  (255, 220, 60)).save(marker)
        duration = max(float(duration_seconds), 0.5)
        command = [
            get_ffmpeg(), "-y", "-v", "error",
            "-loop", "1", "-framerate", str(frame_rate), "-t", f"{duration}",
            "-i", str(background),
            "-loop", "1", "-framerate", str(frame_rate), "-t", f"{duration}",
            "-i", str(marker),
            "-filter_complex",
            f"[0][1]overlay=x='(W-w)*t/{duration}':y=H-h-30:shortest=1,format=yuv420p",
            "-r", str(frame_rate),
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
            "-movflags", "+faststart",
            str(output_path),
        ]
        subprocess.run(command, check=True, capture_output=True)
    return output_path


class MockVideoProvider(VideoGenerationProvider):
    capabilities = VideoProviderCapabilities(
        text_to_video=False,
        image_to_video=True,
        reference_images=False,
        first_frame=True,
        last_frame=False,
        video_extension=False,
        supported_aspect_ratios=("16:9", "9:16", "1:1", "4:3", "3:4"),
        minimum_duration_seconds=1,
        maximum_duration_seconds=10,
    )

    def __init__(self, name: str) -> None:
        self.name = f"mock-{name}"
        self._model = "mock"
        self.calls: list[dict[str, object]] = []
        if name == "runway":
            # Mirror the selected model's real contract (keyframes), so a
            # mock run fails exactly where a real one would.
            from dataclasses import replace

            import app.config as config
            from app.video.model_context import resolve_runway_model
            from app.video.providers.runway_models import get_model

            try:
                spec = get_model(resolve_runway_model(config.RUNWAY_MODEL))
            except ValueError:
                spec = None
            if spec is not None:
                self.capabilities = replace(
                    type(self).capabilities, last_frame=spec.accepts_last_frame
                )

    def generate_video(
        self,
        *,
        prompt: str,
        output_path: Path,
        duration_seconds: int | float | str | None = None,
        first_frame: Path | None = None,
        last_frame: Path | None = None,
        reference_images: Sequence[Path] = (),
        aspect_ratio: str = "16:9",
        cancel_event: Event | None = None,
    ) -> VideoGenerationResult:
        duration = float(duration_seconds or 5)
        self.calls.append({"prompt": prompt, "duration": duration})
        write_mock_video(
            Path(output_path),
            f"{self.name}: {prompt}",
            duration,
            aspect_ratio,
        )
        return VideoGenerationResult(
            video_path=Path(output_path),
            provider=self.name,
            generation_id=f"mock-{hashlib.sha256(prompt.encode()).hexdigest()[:12]}",
            duration_seconds=int(round(duration)),
            metadata={"mock": True},
        )


def _mock_provider(provider_name: str | None = None) -> MockVideoProvider:
    return MockVideoProvider((provider_name or "video").strip().lower())


def _mock_image(
    prompt: str,
    output_path: str,
    negative_prompt: str | None = None,
    aspect_ratio: str = "16:9",
    metadata_path=None,
    provider_name: str | None = None,
) -> str:
    write_mock_image(Path(output_path), prompt, aspect_ratio)
    return output_path


def _mock_image_from_reference(
    prompt: str,
    reference_image_path: str,
    output_path: str,
    aspect_ratio: str = "16:9",
    negative_prompt: str | None = None,
    scene_id: str | None = None,
    strength: float = 0.3,
) -> str:
    write_mock_image(Path(output_path), prompt, aspect_ratio)
    return output_path


def mock_patches() -> list[tuple[object, str, object]]:
    """(module, attribute, replacement) triples that enable mock generation."""
    import app.video.generator as generator
    import app.video.pipeline as pipeline
    import app.workflow.orchestrator as orchestrator

    return [
        (generator, "create_video_provider", _mock_provider),
        (pipeline, "generate_scene_image", _mock_image),
        (
            pipeline,
            "generate_scene_image_from_reference",
            _mock_image_from_reference,
        ),
        # Nothing is sent to any provider, so credential and local-model
        # dependency checks do not apply to mock generation.
        (orchestrator, "_credentials_issues", lambda *a, **k: []),
    ]


def install_mock_providers() -> None:
    """Route provider construction to offline stand-ins for this process."""
    for module, name, replacement in mock_patches():
        setattr(module, name, replacement)



