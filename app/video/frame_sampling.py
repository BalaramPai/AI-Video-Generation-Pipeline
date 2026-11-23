from __future__ import annotations

import hashlib
import math
import subprocess
from pathlib import Path
from typing import Literal
from uuid import uuid4

from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, Field, field_validator, model_validator

from app.video.composer import get_ffmpeg, probe_video


class VideoFrameSamplingConfig(BaseModel):
    strategy: Literal["first_last", "timestamps", "periodic"] = "first_last"
    timestamps_seconds: tuple[float, ...] = ()
    interval_seconds: float | None = Field(default=None, gt=0)
    max_frames: int = Field(default=8, ge=1, le=120)

    @field_validator("timestamps_seconds")
    @classmethod
    def finite_timestamps(cls, values: tuple[float, ...]) -> tuple[float, ...]:
        if any(not math.isfinite(value) or value < 0 for value in values):
            raise ValueError("Sampling timestamps must be finite and non-negative.")
        return values

    @field_validator("interval_seconds")
    @classmethod
    def finite_interval(cls, value: float | None) -> float | None:
        if value is not None and not math.isfinite(value):
            raise ValueError("Sampling intervals must be finite.")
        return value

    @model_validator(mode="after")
    def strategy_has_parameters(self) -> VideoFrameSamplingConfig:
        if self.strategy == "timestamps" and not self.timestamps_seconds:
            raise ValueError(
                "Timestamp sampling requires at least one timestamp."
            )
        if self.strategy != "timestamps" and self.timestamps_seconds:
            raise ValueError(
                "timestamps_seconds is only valid for timestamp sampling."
            )
        if self.strategy == "periodic" and self.interval_seconds is None:
            raise ValueError(
                "Periodic sampling requires interval_seconds."
            )
        if self.strategy != "periodic" and self.interval_seconds is not None:
            raise ValueError(
                "interval_seconds is only valid for periodic sampling."
            )
        return self


class SampledVideoFrame(BaseModel):
    sample_id: str = Field(default_factory=lambda: f"frame_{uuid4().hex}")
    source_video: str
    source_video_sha256: str = Field(min_length=64, max_length=64)
    timestamp_seconds: float = Field(ge=0)
    frame_number: int = Field(ge=0)
    is_first_frame: bool
    is_last_frame: bool
    sampling_configuration: dict[str, object]
    image_path: str
    sha256: str = Field(min_length=64, max_length=64)
    width: int = Field(gt=0)
    height: int = Field(gt=0)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _selected_frame_numbers(
    total_frames: int,
    frame_rate: float,
    duration_seconds: float,
    config: VideoFrameSamplingConfig,
) -> tuple[int, ...]:
    if total_frames <= 0 or frame_rate <= 0 or duration_seconds < 0:
        raise ValueError("Video metadata does not support frame sampling.")

    if config.strategy == "first_last":
        selected = (
            {total_frames - 1}
            if config.max_frames == 1
            else {0, total_frames - 1}
        )
    elif config.strategy == "timestamps":
        selected = set()
        for timestamp in config.timestamps_seconds:
            if timestamp > duration_seconds:
                raise ValueError(
                    f"Timestamp {timestamp} exceeds video duration "
                    f"{duration_seconds}."
                )
            selected.add(
                min(
                    total_frames - 1,
                    int(timestamp * frame_rate + 0.5),
                )
            )
    else:
        interval = config.interval_seconds
        if interval is None:
            raise ValueError("Periodic sampling interval is unavailable.")
        sample_count = int(duration_seconds // interval) + 1
        if sample_count > config.max_frames:
            raise ValueError(
                f"Periodic sampling would select {sample_count} frames, "
                f"exceeding max_frames={config.max_frames}."
            )
        selected = {
            min(
                total_frames - 1,
                int(index * interval * frame_rate + 0.5),
            )
            for index in range(sample_count)
        }

    if len(selected) > config.max_frames:
        raise ValueError(
            f"Sampling selected {len(selected)} unique frames, exceeding "
            f"max_frames={config.max_frames}."
        )
    return tuple(sorted(selected))


def _read_frame(path: Path) -> tuple[int, int]:
    if not path.is_file() or path.stat().st_size <= 0:
        raise ValueError(f"FFmpeg did not create a non-empty frame: {path}")
    try:
        with Image.open(path) as image:
            image.verify()
        with Image.open(path) as image:
            image.load()
            width, height = image.size
    except (OSError, UnidentifiedImageError, ValueError) as exc:
        raise ValueError(f"FFmpeg created an invalid frame: {path}") from exc
    if width <= 0 or height <= 0:
        raise ValueError(f"FFmpeg created a frame with invalid size: {path}")
    return width, height


def sample_video_frames(
    video_path: str | Path,
    output_directory: str | Path,
    config: VideoFrameSamplingConfig | None = None,
) -> list[SampledVideoFrame]:
    """Extract selected frames to a new directory without replacing evidence."""
    video = Path(video_path).expanduser().resolve()
    if not video.is_file():
        raise FileNotFoundError(f"Video not found: {video}")
    selected_config = config or VideoFrameSamplingConfig()
    video_info = probe_video(video)
    frame_rate = float(video_info.frame_rate)
    duration_seconds = float(video_info.duration_seconds)
    frame_numbers = _selected_frame_numbers(
        video_info.frame_count,
        frame_rate,
        duration_seconds,
        selected_config,
    )

    output = Path(output_directory).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=False)
    source_hash = _sha256_file(video)
    ffmpeg = get_ffmpeg()
    sampled_frames: list[SampledVideoFrame] = []
    for frame_number in frame_numbers:
        image_path = output / f"frame_{frame_number:08d}.png"
        command = [
            ffmpeg,
            "-v",
            "error",
            "-i",
            str(video),
            "-vf",
            f"select=eq(n\\,{frame_number})",
            "-frames:v",
            "1",
            "-fps_mode",
            "vfr",
            "-n",
            str(image_path),
        ]
        subprocess.run(command, check=True, capture_output=True)
        width, height = _read_frame(image_path)
        sampled_frames.append(
            SampledVideoFrame(
                source_video=str(video),
                source_video_sha256=source_hash,
                timestamp_seconds=frame_number / frame_rate,
                frame_number=frame_number,
                is_first_frame=frame_number == 0,
                is_last_frame=frame_number == video_info.frame_count - 1,
                sampling_configuration=selected_config.model_dump(mode="json"),
                image_path=str(image_path),
                sha256=_sha256_file(image_path),
                width=width,
                height=height,
            )
        )
    return sampled_frames


__all__ = [
    "SampledVideoFrame",
    "VideoFrameSamplingConfig",
    "sample_video_frames",
]
