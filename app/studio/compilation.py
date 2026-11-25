"""Final assembly of approved clips using the existing FFmpeg composer."""
from __future__ import annotations

import hashlib
import subprocess
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any, Callable

from app.studio import audio as audio_mod
from app.studio.errors import StudioError
from app.video.composer import (
    calculate_scene_frame_counts,
    concatenate_clips,
    get_ffmpeg,
    normalize_video_clip,
    probe_video,
)


Progress = Callable[[str, dict[str, Any]], None]


@dataclass
class CompileInput:
    clip_id: str
    name: str
    path: Path
    duration_seconds: int
    expected_sha256: str | None


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_inputs(inputs: list[CompileInput]) -> list[dict[str, str]]:
    """Check the approved artifacts still exist and are unmodified."""
    problems: list[dict[str, str]] = []
    for item in inputs:
        if not item.path.is_file():
            problems.append(
                {
                    "clip_id": item.clip_id,
                    "code": "artifact_missing",
                    "message": f"{item.name}: the approved video file is "
                    "missing.",
                }
            )
        elif (
            item.expected_sha256
            and sha256_file(item.path) != item.expected_sha256
        ):
            problems.append(
                {
                    "clip_id": item.clip_id,
                    "code": "artifact_modified",
                    "message": f"{item.name}: the approved video file changed "
                    "on disk after approval.",
                }
            )
    return problems


def _evenly(value: int) -> int:
    return value + value % 2


def compile_clips(
    inputs: list[CompileInput],
    directory: Path,
    *,
    aspect_ratio: str,
    on_progress: Progress = lambda _stage, _data: None,
    audio: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Normalize approved clips and join them with the existing composer."""
    if not inputs:
        raise StudioError(
            "nothing_to_compile", "There are no approved clips to compile."
        )
    problems = verify_inputs(inputs)
    if problems:
        raise StudioError(
            "artifacts_invalid",
            problems[0]["message"],
            status=409,
            details={"problems": problems},
        )
    on_progress("probing", {"clips": len(inputs)})
    infos = [probe_video(item.path) for item in inputs]
    rates = Counter(info.frame_rate for info in infos)
    frame_rate: Fraction = rates.most_common(1)[0][0]
    sizes = Counter((info.width, info.height) for info in infos)
    resolution = max(
        sizes, key=lambda size: (sizes[size], size[0] * size[1])
    )
    resolution = (_evenly(resolution[0]), _evenly(resolution[1]))
    any_audio = any(info.audio_codec for info in infos)
    durations = [item.duration_seconds for item in inputs]
    frame_counts = calculate_scene_frame_counts(durations, frame_rate)

    normalized_dir = directory / "normalized"
    normalized_dir.mkdir(parents=True, exist_ok=True)
    normalized: list[str] = []
    for index, (item, count) in enumerate(zip(inputs, frame_counts), start=1):
        on_progress(
            "normalizing",
            {"clip_id": item.clip_id, "index": index, "total": len(inputs)},
        )
        target = normalized_dir / f"clip_{index:03d}.mp4"
        try:
            normalize_video_clip(
                item.path,
                target,
                target_frame_rate=frame_rate,
                target_frame_count=count,
                target_aspect_ratio=aspect_ratio,
                target_resolution=resolution,
                ensure_audio=any_audio,
            )
        except ValueError as exc:
            raise StudioError(
                "clip_not_conformable",
                f"{item.name} cannot be conformed to the project timeline: "
                f"{exc}",
                status=422,
            ) from exc
        normalized.append(str(target))

    on_progress("concatenating", {"clips": len(inputs)})
    final_path = directory / "final_video.mp4"
    audio = audio or {}
    settings = {**audio_mod.DEFAULTS, **(audio.get("settings") or {})}
    music, voice = audio.get("music"), audio.get("voiceover")
    needs_mix = bool(music or voice) or (
        any_audio and (not settings["keep_clip_audio"] or settings["normalize"]
                       or settings["clip_volume_db"] != 0)
    )
    joined = directory / "joined_picture.mp4" if needs_mix else final_path
    concatenate_clips(
        normalized,
        str(joined),
        scene_durations_seconds=durations,
        frame_rate=frame_rate,
    )
    audio_report: dict[str, Any] = {"mixed": False}
    expect_audio = any_audio
    if needs_mix:
        on_progress("mixing_audio", {})
        total = float(sum(durations))
        if music or voice or settings["keep_clip_audio"]:
            audio_report = {"mixed": True, **audio_mod.mix(
                joined, final_path, duration=total, video_has_audio=any_audio,
                settings=settings, music=music, voiceover=voice,
            )}
            expect_audio = True
        else:
            # Clip audio turned off and nothing else to play: picture only.
            subprocess.run(
                [get_ffmpeg(), "-v", "error", "-y", "-i", str(joined), "-map", "0:v:0",
                 "-c:v", "copy", "-an", str(final_path)],
                check=True, capture_output=True, timeout=600,
            )
            audio_report = {"mixed": False, "sources": [], "removed_clip_audio": True}
            expect_audio = False

    on_progress("validating", {})
    final_info = probe_video(final_path)
    expected_frames = sum(frame_counts)
    checks = [
        _check(
            "frame_count",
            final_info.frame_count == expected_frames,
            f"{final_info.frame_count} frames (expected {expected_frames}).",
        ),
        _check(
            "frame_rate",
            final_info.frame_rate == frame_rate,
            f"{float(final_info.frame_rate):.3f} fps.",
        ),
        _check(
            "resolution",
            (final_info.width, final_info.height) == resolution,
            f"{final_info.width}x{final_info.height}.",
        ),
        _check(
            "duration",
            abs(float(final_info.duration_seconds) - sum(durations)) < 0.25,
            f"{float(final_info.duration_seconds):.2f}s "
            f"(storyboard timeline {sum(durations)}s).",
        ),
        _check(
            "audio_track",
            (final_info.audio_codec is not None) == expect_audio,
            "audio present" if final_info.audio_codec else "no audio track",
        ),
    ]
    measured = audio_report.get("measured_lufs")
    if audio_report.get("normalized") and audio_report.get("target_lufs") is not None:
        checks.append(_check(
            "loudness",
            measured is not None and abs(measured - audio_report["target_lufs"]) <= 2.0,
            f"{measured if measured is not None else 'unmeasured'} LUFS integrated "
            f"(target {audio_report['target_lufs']}).",
        ))
    failed = [c for c in checks if not c["passed"]]
    return {
        "output_path": str(final_path),
        "output_sha256": sha256_file(final_path),
        "validation": {
            "passed": not failed,
            "checks": checks,
            "method": "ffprobe frame/stream verification of the joined output "
            "(per-clip pipeline validation ran at generation time).",
        },
        "media": {
            "duration_seconds": float(final_info.duration_seconds),
            "frame_count": final_info.frame_count,
            "frame_rate": float(final_info.frame_rate),
            "frame_rate_text": str(final_info.frame_rate),
            "width": final_info.width,
            "height": final_info.height,
            "video_codec": final_info.video_codec,
            "audio_codec": final_info.audio_codec,
            "audio_sample_rate": final_info.audio_sample_rate,
            "audio_channels": final_info.audio_channels,
            "size_bytes": final_path.stat().st_size,
        },
        "timeline": {
            "frame_rate": str(frame_rate),
            "resolution": list(resolution),
            "transitions": "hard cuts (the only transition the existing "
            "composer supports)",
            "audio": (
                "mixed: " + ", ".join(audio_report.get("sources") or ["silence"])
                if audio_report.get("mixed")
                else "clip audio removed"
                if audio_report.get("removed_clip_audio")
                else "clip audio preserved; silent tracks added where a clip has "
                "none"
                if any_audio
                else "no clip contains audio"
            ),
        },
        "audio": audio_report,
    }


def _check(name: str, passed: bool, detail: str) -> dict[str, Any]:
    return {"name": name, "passed": bool(passed), "detail": detail}
