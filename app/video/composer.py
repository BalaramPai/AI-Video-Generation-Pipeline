import json
import math
import os
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Sequence


@dataclass(frozen=True)
class VideoInfo:
    frame_rate: Fraction
    frame_count: int
    duration_seconds: Fraction
    video_codec: str
    width: int
    height: int
    pixel_format: str
    audio_codec: str | None
    audio_sample_rate: int | None
    audio_channels: int | None


@dataclass(frozen=True)
class VideoOverlay:
    path: str | Path
    start_time_seconds: float = 0.0
    end_time_seconds: float | None = None
    position: tuple[float, float] = (0.0, 0.0)
    scale: tuple[float, float] = (1.0, 1.0)
    opacity: float = 1.0
    z_order: int = 0


def get_ffmpeg() -> str:
    configured_path = os.getenv("FFMPEG_PATH")
    if configured_path:
        ffmpeg = Path(configured_path)
        if ffmpeg.is_file():
            return str(ffmpeg)
        raise FileNotFoundError(
            f"FFMPEG_PATH does not point to an executable file: {ffmpeg}"
        )

    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        return ffmpeg
    local_app_data = os.getenv("LOCALAPPDATA")
    if os.name == "nt" and local_app_data:
        winget_packages = (
            Path(local_app_data) / "Microsoft" / "WinGet" / "Packages"
        )
        installed_versions = sorted(
            winget_packages.glob(
                "Gyan.FFmpeg*/ffmpeg-*/bin/ffmpeg.exe"
            ),
            reverse=True,
        )
        if installed_versions:
            return str(installed_versions[0])
    raise FileNotFoundError(
        "FFmpeg was not found on PATH or in the standard Windows WinGet "
        "location. Install FFmpeg or set FFMPEG_PATH to its executable."
    )


def get_ffprobe() -> str:
    ffmpeg = Path(get_ffmpeg())
    ffprobe = ffmpeg.with_name(
        "ffprobe.exe" if ffmpeg.suffix.lower() == ".exe" else "ffprobe"
    )
    if ffprobe.is_file():
        return str(ffprobe)

    discovered = shutil.which("ffprobe")
    if discovered:
        return discovered
    raise FileNotFoundError(
        "FFprobe was not found beside FFmpeg or on PATH. Install the FFmpeg "
        "suite, including ffprobe, to verify video frame timing."
    )


def _parse_fraction(value: object, description: str) -> Fraction:
    if (
        isinstance(value, bool)
        or not isinstance(value, (str, int, float, Fraction))
        or (isinstance(value, str) and value in {"", "N/A", "0/0"})
        or (isinstance(value, float) and not math.isfinite(value))
    ):
        raise ValueError(f"Video {description} is missing or invalid: {value!r}")
    try:
        parsed = Fraction(value)
    except (ValueError, ZeroDivisionError) as exc:
        raise ValueError(
            f"Video {description} is missing or invalid: {value!r}"
        ) from exc
    if parsed <= 0:
        raise ValueError(f"Video {description} must be positive: {value!r}")
    return parsed


def _parse_aspect_ratio(value: str) -> Fraction:
    try:
        width, height = (int(part) for part in value.split(":"))
        ratio = Fraction(width, height)
    except (AttributeError, ValueError, ZeroDivisionError) as exc:
        raise ValueError(
            f"Target aspect ratio is invalid: {value!r}"
        ) from exc
    if ratio <= 0:
        raise ValueError(f"Target aspect ratio must be positive: {value!r}")
    return ratio


def _padded_dimensions(
    width: int,
    height: int,
    aspect_ratio: Fraction,
) -> tuple[int, int]:
    if Fraction(width, height) > aspect_ratio:
        output_width = width
        output_height = (
            width * aspect_ratio.denominator
            + aspect_ratio.numerator
            - 1
        ) // aspect_ratio.numerator
    else:
        output_height = height
        output_width = (
            height * aspect_ratio.numerator
            + aspect_ratio.denominator
            - 1
        ) // aspect_ratio.denominator
    return (
        output_width + output_width % 2,
        output_height + output_height % 2,
    )


def probe_video(video_path: str | Path) -> VideoInfo:
    path = Path(video_path)
    if not path.is_file():
        raise FileNotFoundError(f"Video not found: {path}")

    command = [
        get_ffprobe(),
        "-v",
        "error",
        "-count_frames",
        "-show_streams",
        "-show_format",
        "-of",
        "json",
        str(path),
    ]
    try:
        result = subprocess.run(
            command,
            check=True,
            capture_output=True,
            text=True,
        )
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(f"Could not inspect video timing: {path}") from exc

    try:
        payload = json.loads(result.stdout)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"FFprobe returned invalid metadata for {path}") from exc
    streams = payload.get("streams")
    if not isinstance(streams, list):
        raise RuntimeError(f"FFprobe returned no stream metadata for {path}")

    video_stream = next(
        (
            stream
            for stream in streams
            if isinstance(stream, dict) and stream.get("codec_type") == "video"
        ),
        None,
    )
    if not isinstance(video_stream, dict):
        raise RuntimeError(f"Video contains no video stream: {path}")

    frame_rate = _parse_fraction(
        video_stream.get("avg_frame_rate")
        or video_stream.get("r_frame_rate"),
        "effective frame rate",
    )
    frame_count_value = video_stream.get("nb_read_frames")
    if frame_count_value in {None, "N/A"}:
        frame_count_value = video_stream.get("nb_frames")
    try:
        frame_count = int(frame_count_value)
    except (TypeError, ValueError) as exc:
        raise RuntimeError(
            f"FFprobe could not determine the decoded frame count for {path}"
        ) from exc
    if frame_count <= 0:
        raise RuntimeError(f"Video contains no decoded frames: {path}")

    try:
        duration = _parse_fraction(
            str(video_stream.get("duration") or ""),
            "stream duration",
        )
    except ValueError:
        duration = Fraction(frame_count, 1) / frame_rate

    audio_stream = next(
        (
            stream
            for stream in streams
            if isinstance(stream, dict) and stream.get("codec_type") == "audio"
        ),
        None,
    )
    audio_sample_rate: int | None = None
    audio_channels: int | None = None
    audio_codec: str | None = None
    if isinstance(audio_stream, dict):
        audio_codec = str(audio_stream.get("codec_name") or "")
        try:
            audio_sample_rate = int(audio_stream.get("sample_rate"))
            audio_channels = int(audio_stream.get("channels"))
        except (TypeError, ValueError) as exc:
            raise RuntimeError(
                f"FFprobe returned invalid audio metadata for {path}"
            ) from exc

    try:
        width = int(video_stream.get("width"))
        height = int(video_stream.get("height"))
    except (TypeError, ValueError) as exc:
        raise RuntimeError(
            f"FFprobe returned invalid video dimensions for {path}"
        ) from exc

    return VideoInfo(
        frame_rate=frame_rate,
        frame_count=frame_count,
        duration_seconds=duration,
        video_codec=str(video_stream.get("codec_name") or ""),
        width=width,
        height=height,
        pixel_format=str(video_stream.get("pix_fmt") or ""),
        audio_codec=audio_codec,
        audio_sample_rate=audio_sample_rate,
        audio_channels=audio_channels,
    )


def extract_first_frame(
    video_path: str | Path,
    output_path: str | Path,
    *,
    resolution: tuple[int, int] | None = None,
) -> Path:
    source = Path(video_path)
    if not source.is_file():
        raise FileNotFoundError(f"Video not found: {source}")
    output = Path(output_path)
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite preserved frame: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    command = [get_ffmpeg(), "-v", "error", "-i", str(source)]
    if resolution is not None:
        width = resolution[0] + resolution[0] % 2
        height = resolution[1] + resolution[1] % 2
        command.extend(
            [
                "-vf",
                (
                    f"scale={width}:{height}:"
                    "force_original_aspect_ratio=decrease,"
                    f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2:color=black,"
                    "setsar=1"
                ),
            ]
        )
    command.extend(
        ["-frames:v", "1", "-update", "1", str(output)]
    )
    subprocess.run(command, check=True)
    if not output.is_file() or output.stat().st_size == 0:
        raise RuntimeError(f"FFmpeg did not extract a first frame from {source}.")
    return output


def create_still_video(
    image_path: str | Path,
    output_path: str | Path,
    *,
    duration_seconds: float,
    frame_rate: Fraction | str,
    resolution: tuple[int, int],
) -> Path:
    image = Path(image_path)
    if not image.is_file():
        raise FileNotFoundError(f"Image not found: {image}")
    output = Path(output_path)
    if output.exists():
        raise FileExistsError(
            f"Refusing to overwrite preserved local media output: {output}"
        )
    if duration_seconds <= 0 or not math.isfinite(duration_seconds):
        raise ValueError("Still-video duration must be positive and finite.")
    if len(resolution) != 2 or any(value <= 0 for value in resolution):
        raise ValueError("Still-video resolution dimensions must be positive.")
    fps = (
        frame_rate
        if isinstance(frame_rate, Fraction)
        else _parse_fraction(frame_rate, "target frame rate")
    )
    if fps <= 0:
        raise ValueError("Still-video frame rate must be positive.")
    output.parent.mkdir(parents=True, exist_ok=True)
    frame_count = calculate_scene_frame_counts([duration_seconds], fps)[0]
    width = resolution[0] + resolution[0] % 2
    height = resolution[1] + resolution[1] % 2
    command = [
        get_ffmpeg(),
        "-y",
        "-loop",
        "1",
        "-framerate",
        f"{fps.numerator}/{fps.denominator}",
        "-i",
        str(image),
        "-vf",
        (
            f"scale={width}:{height}:force_original_aspect_ratio=decrease,"
            f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2:color=black,"
            "setsar=1,format=yuv420p"
        ),
        "-frames:v",
        str(frame_count),
        "-r",
        f"{fps.numerator}/{fps.denominator}",
        "-fps_mode",
        "cfr",
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        "fast",
        "-crf",
        "18",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(output),
    ]
    subprocess.run(command, check=True)
    result = probe_video(output)
    if result.frame_count != frame_count or result.frame_rate != fps:
        raise RuntimeError(
            f"Still-video output has {result.frame_count} frames at "
            f"{result.frame_rate}; expected {frame_count} at {fps}."
        )
    return output


def composite_video_layers(
    base_video_path: str | Path,
    overlays: Sequence[VideoOverlay],
    output_path: str | Path,
    *,
    resolution: tuple[int, int] | None = None,
    frame_rate: Fraction | str | None = None,
    duration_seconds: float | None = None,
) -> VideoInfo:
    base = Path(base_video_path)
    if not base.is_file():
        raise FileNotFoundError(f"Base scene media was not found: {base}")
    output = Path(output_path)
    if output.exists():
        raise FileExistsError(
            f"Refusing to overwrite preserved scene composite: {output}"
        )
    ordered_overlays = sorted(overlays, key=lambda item: item.z_order)
    for overlay in ordered_overlays:
        path = Path(overlay.path)
        if not path.is_file():
            raise FileNotFoundError(f"Overlay media was not found: {path}")
        if (
            not math.isfinite(overlay.start_time_seconds)
            or overlay.start_time_seconds < 0
            or (
                overlay.end_time_seconds is not None
                and (
                    not math.isfinite(overlay.end_time_seconds)
                    or overlay.end_time_seconds <= overlay.start_time_seconds
                )
            )
        ):
            raise ValueError("Overlay timing must be finite and ordered.")
        if (
            len(overlay.position) != 2
            or any(not math.isfinite(value) or value < 0 for value in overlay.position)
            or len(overlay.scale) != 2
            or any(not math.isfinite(value) or value <= 0 for value in overlay.scale)
            or not math.isfinite(overlay.opacity)
            or not 0 <= overlay.opacity <= 1
        ):
            raise ValueError("Overlay position, scale, and opacity are invalid.")

    base_info = probe_video(base)
    fps = (
        frame_rate
        if isinstance(frame_rate, Fraction)
        else (
            _parse_fraction(frame_rate, "target frame rate")
            if frame_rate is not None
            else base_info.frame_rate
        )
    )
    target_width, target_height = resolution or (
        base_info.width,
        base_info.height,
    )
    target_width += target_width % 2
    target_height += target_height % 2
    target_duration = (
        base_info.duration_seconds
        if duration_seconds is None
        else Fraction(str(duration_seconds))
    )
    if target_duration <= 0 or target_duration > base_info.duration_seconds:
        raise ValueError(
            "The base media must cover the positive requested scene duration."
        )
    frame_count = calculate_scene_frame_counts([target_duration], fps)[0]
    duration = Fraction(frame_count, 1) / fps
    fps_text = f"{fps.numerator}/{fps.denominator}"
    filter_parts = [
        (
            f"[0:v]fps=fps={fps_text}:round=near,"
            f"scale={target_width}:{target_height}:"
            "force_original_aspect_ratio=decrease,"
            f"pad={target_width}:{target_height}:"
            "(ow-iw)/2:(oh-ih)/2:color=black,"
            "setsar=1,format=yuv420p,setpts=PTS-STARTPTS[base0]"
        )
    ]
    previous_label = "base0"
    input_args: list[str] = []
    for index, overlay in enumerate(ordered_overlays, start=1):
        overlay_path = Path(overlay.path)
        if overlay_path.suffix.casefold() in {".png", ".jpg", ".jpeg", ".webp"}:
            input_args.extend(
                [
                    "-loop",
                    "1",
                    "-framerate",
                    fps_text,
                    "-i",
                    str(overlay_path),
                ]
            )
        else:
            input_args.extend(["-i", str(overlay_path)])
        end_time = (
            min(overlay.end_time_seconds, float(duration))
            if overlay.end_time_seconds is not None
            else float(duration)
        )
        x_position = round(overlay.position[0] * target_width)
        y_position = round(overlay.position[1] * target_height)
        input_index = index
        overlay_label = f"overlay{index}"
        result_label = f"base{index}"
        filter_parts.append(
            f"[{input_index}:v]fps=fps={fps_text}:round=near,"
            f"scale=iw*{overlay.scale[0]:.9f}:"
            f"ih*{overlay.scale[1]:.9f},"
            "format=rgba,"
            f"colorchannelmixer=aa={overlay.opacity:.9f},"
            "setpts=PTS-STARTPTS"
            f"[{overlay_label}]"
        )
        filter_parts.append(
            f"[{previous_label}][{overlay_label}]overlay="
            f"x={x_position}:y={y_position}:"
            "eof_action=pass:shortest=0:format=auto:"
            f"enable='between(t,{overlay.start_time_seconds:.9f},"
            f"{end_time:.9f})'[{result_label}]"
        )
        previous_label = result_label

    output.parent.mkdir(parents=True, exist_ok=True)
    temporary_output = output.with_name(
        f".{output.stem}.composing{output.suffix}"
    )
    if temporary_output.exists():
        raise FileExistsError(
            f"Refusing to overwrite temporary composition: {temporary_output}"
        )
    command = [
        get_ffmpeg(),
        "-y",
        "-i",
        str(base),
        *input_args,
        "-filter_complex",
        ";".join(filter_parts),
        "-map",
        f"[{previous_label}]",
        "-map",
        "0:a?",
        "-frames:v",
        str(frame_count),
        "-r",
        fps_text,
        "-fps_mode",
        "cfr",
        "-c:v",
        "libx264",
        "-preset",
        "fast",
        "-crf",
        "18",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-af",
        f"atrim=duration={float(duration):.9f},asetpts=PTS-STARTPTS",
        "-movflags",
        "+faststart",
        str(temporary_output),
    ]
    try:
        subprocess.run(command, check=True)
        result = probe_video(temporary_output)
        if (
            result.frame_count != frame_count
            or result.frame_rate != fps
            or (result.width, result.height) != (target_width, target_height)
        ):
            raise RuntimeError(
                "FFmpeg hybrid composite did not match the requested timing "
                "and dimensions."
            )
        if base_info.audio_codec is not None and result.audio_codec is None:
            raise RuntimeError("FFmpeg hybrid composite dropped base audio.")
        temporary_output.replace(output)
        return result
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(
            f"FFmpeg failed to composite layers over {base}."
        ) from exc
    finally:
        temporary_output.unlink(missing_ok=True)


def _round_fraction_half_up(value: Fraction) -> int:
    """Round positive frame boundaries to nearest frame; ties round up."""
    return (2 * value.numerator + value.denominator) // (
        2 * value.denominator
    )


def calculate_scene_frame_counts(
    durations_seconds: Sequence[int | float | str],
    frame_rate: Fraction | str,
) -> list[int]:
    """Round cumulative boundaries; half-frame ties round up.

    A scene receives the difference between its rounded end and start
    boundaries. Thus scene frame counts sum to the rounded project duration.
    """
    fps = (
        frame_rate
        if isinstance(frame_rate, Fraction)
        else _parse_fraction(frame_rate, "target frame rate")
    )
    if fps <= 0:
        raise ValueError("Target frame rate must be positive.")

    frame_counts: list[int] = []
    elapsed = Fraction(0)
    previous_boundary = 0
    for duration in durations_seconds:
        try:
            scene_duration = Fraction(str(duration))
        except (ValueError, ZeroDivisionError) as exc:
            raise ValueError(
                f"Invalid scene duration: {duration!r}"
            ) from exc
        if scene_duration <= 0:
            raise ValueError(
                f"Scene duration must be positive: {duration!r}"
            )
        elapsed += scene_duration
        boundary = _round_fraction_half_up(elapsed * fps)
        scene_frames = boundary - previous_boundary
        if scene_frames <= 0:
            raise ValueError(
                f"Scene duration {duration!r}s is shorter than one "
                f"representable frame at {fps} fps."
            )
        frame_counts.append(scene_frames)
        previous_boundary = boundary
    return frame_counts


def normalize_video_clip(
    input_path: str | Path,
    output_path: str | Path,
    *,
    target_frame_rate: Fraction | str,
    target_frame_count: int,
    target_aspect_ratio: str | None = None,
    target_resolution: tuple[int, int] | None = None,
    ensure_audio: bool = False,
) -> VideoInfo:
    """Encode a clip to an exact CFR frame count and retain optional audio.

    ``target_resolution`` scales (preserving aspect) and pads the picture to an
    exact size so clips from different backends can be joined, and
    ``ensure_audio`` adds a silent stereo track to clips that have none.
    """
    source = Path(input_path)
    source_info = probe_video(source)
    fps = (
        target_frame_rate
        if isinstance(target_frame_rate, Fraction)
        else _parse_fraction(target_frame_rate, "target frame rate")
    )
    if fps <= 0:
        raise ValueError("Target frame rate must be positive.")
    if target_frame_count <= 0:
        raise ValueError("Target frame count must be positive.")
    target_dimensions = None
    if target_resolution is not None:
        target_dimensions = (
            target_resolution[0] + target_resolution[0] % 2,
            target_resolution[1] + target_resolution[1] % 2,
        )
    elif target_aspect_ratio is not None:
        target_dimensions = _padded_dimensions(
            source_info.width,
            source_info.height,
            _parse_aspect_ratio(target_aspect_ratio),
        )

    target_duration = Fraction(target_frame_count, 1) / fps
    available_duration = Fraction(
        source_info.frame_count, 1
    ) / source_info.frame_rate
    if available_duration < target_duration:
        raise ValueError(
            f"Video {source} is too short to normalize safely: "
            f"{source_info.frame_count} frames at {source_info.frame_rate} fps "
            f"provide {float(available_duration):.6f}s, but "
            f"{target_frame_count} frames at {fps} fps require "
            f"{float(target_duration):.6f}s."
        )

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary_output = output.with_name(
        f".{output.stem}.normalized{output.suffix}"
    )
    frame_rate_text = f"{fps.numerator}/{fps.denominator}"
    video_filters = [
        f"fps=fps={frame_rate_text}:round=near",
        f"trim=end_frame={target_frame_count}",
        "setpts=PTS-STARTPTS",
    ]
    if target_dimensions is not None:
        width, height = target_dimensions
        if target_resolution is not None:
            video_filters.append(
                f"scale={width}:{height}:force_original_aspect_ratio=decrease"
            )
        video_filters.extend(
            [
                f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2:color=black",
                "setsar=1",
            ]
        )
    silent_audio = ensure_audio and source_info.audio_codec is None
    command = [
        get_ffmpeg(),
        "-y",
        "-i",
        str(source),
    ]
    if silent_audio:
        command.extend(
            [
                "-f",
                "lavfi",
                "-t",
                f"{float(target_duration):.9f}",
                "-i",
                "anullsrc=r=48000:cl=stereo",
            ]
        )
    command.extend(
        [
            "-map",
            "0:v:0",
            "-vf",
            ",".join(video_filters),
            "-frames:v",
            str(target_frame_count),
            "-r",
            frame_rate_text,
            "-fps_mode",
            "cfr",
            "-c:v",
            "libx264",
            "-preset",
            "fast",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
        ]
    )
    if silent_audio:
        command.extend(
            ["-map", "1:a:0", "-c:a", "aac", "-ar", "48000", "-ac", "2"]
        )
    elif source_info.audio_codec is not None:
        command.extend(
            [
                "-map",
                "0:a:0",
                "-af",
                (
                    f"atrim=duration={float(target_duration):.9f},"
                    "asetpts=PTS-STARTPTS"
                ),
                "-c:a",
                "aac",
                "-ar",
                "48000",
                "-ac",
                "2",
            ]
        )
    else:
        command.append("-an")
    command.extend(
        [
            "-movflags",
            "+faststart",
            str(temporary_output),
        ]
    )

    try:
        subprocess.run(command, check=True)
        normalized_info = probe_video(temporary_output)
        if (
            normalized_info.frame_count != target_frame_count
            or normalized_info.frame_rate != fps
        ):
            raise RuntimeError(
                f"FFmpeg produced {normalized_info.frame_count} frames at "
                f"{normalized_info.frame_rate} fps; expected "
                f"{target_frame_count} frames at {fps} fps."
            )
        if (
            target_dimensions is not None
            and (normalized_info.width, normalized_info.height)
            != target_dimensions
        ):
            raise RuntimeError(
                f"FFmpeg produced {normalized_info.width}x"
                f"{normalized_info.height}; expected "
                f"{target_dimensions[0]}x{target_dimensions[1]} for "
                f"{target_aspect_ratio}."
            )
        temporary_output.replace(output)
        return normalized_info
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(
            f"FFmpeg failed to normalize video clip: {source}"
        ) from exc
    finally:
        temporary_output.unlink(missing_ok=True)


def create_motion_clip(
    image_path: str,
    output_path: str,
    duration: int = 5,
) -> str:

    image = Path(image_path)

    if not image.exists():
        raise FileNotFoundError(
            f"Image not found: {image}"
        )

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)

    ffmpeg = get_ffmpeg()

    command = [
        ffmpeg,
        "-y",
        "-loop",
        "1",
        "-i",
        str(image),
        "-t",
        str(duration),
        "-vf",
        (
            "scale=768:432,"
            "zoompan="
            "z='min(zoom+0.0015,1.08)':"
            "x='iw/2-(iw/zoom/2)':"
            "y='ih/2-(ih/zoom/2)':"
            "d=1:"
            "s=768x432:"
            "fps=24"
        ),
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        str(output),
    ]

    subprocess.run(command, check=True)

    return str(output)


def trim_video(
    input_path: str,
    output_path: str,
    duration_seconds: int | float,
) -> str:
    output = Path(output_path)
    source_info = probe_video(input_path)
    frame_count = calculate_scene_frame_counts(
        [duration_seconds],
        source_info.frame_rate,
    )[0]
    normalize_video_clip(
        input_path,
        output_path,
        target_frame_rate=source_info.frame_rate,
        target_frame_count=frame_count,
    )
    return str(output)


def concatenate_clips(
    clip_paths: list[str],
    output_path: str,
    *,
    scene_durations_seconds: Sequence[int | float | str] | None = None,
    frame_rate: Fraction | str | None = None,
) -> str:

    if not clip_paths:
        raise ValueError("At least one video clip is required.")
    missing_clips = [
        Path(clip) for clip in clip_paths if not Path(clip).is_file()
    ]
    if missing_clips:
        raise FileNotFoundError(f"Video clip not found: {missing_clips[0]}")

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)

    ffmpeg = get_ffmpeg()
    expected_frame_count: int | None = None
    target_frame_rate: Fraction | None = None

    if scene_durations_seconds is not None:
        if len(scene_durations_seconds) != len(clip_paths):
            raise ValueError(
                "The number of scene durations must match the number of clips."
            )
        if frame_rate is None:
            raise ValueError(
                "A target frame rate is required when validating scene "
                "durations."
            )
        target_frame_rate = (
            frame_rate
            if isinstance(frame_rate, Fraction)
            else _parse_fraction(frame_rate, "target frame rate")
        )
        expected_counts = calculate_scene_frame_counts(
            scene_durations_seconds,
            target_frame_rate,
        )
        expected_frame_count = sum(expected_counts)
        clip_infos: list[VideoInfo] = []
        for index, (clip, frame_count) in enumerate(
            zip(clip_paths, expected_counts)
        ):
            info = probe_video(clip)
            if (
                info.frame_count != frame_count
                or info.frame_rate != target_frame_rate
            ):
                raise ValueError(
                    f"Scene clip {index + 1} is not normalized: expected "
                    f"{frame_count} frames at {target_frame_rate} fps, got "
                    f"{info.frame_count} frames at {info.frame_rate} fps."
                )
            clip_infos.append(info)

        signatures = {
            (
                info.video_codec,
                info.width,
                info.height,
                info.pixel_format,
                info.frame_rate,
                info.audio_codec,
                info.audio_sample_rate,
                info.audio_channels,
            )
            for info in clip_infos
        }
        if len(signatures) != 1:
            raise ValueError(
                "Scene clips do not have matching normalized video/audio "
                "streams; refusing a potentially mistimed concatenation."
            )

    temporary_output = output.with_name(
        f".{output.stem}.joined{output.suffix}"
    )
    concat_file_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            suffix=".ffconcat",
            dir=output.parent,
            delete=False,
        ) as concat_file:
            concat_file_path = concat_file.name
            for clip in clip_paths:
                absolute = Path(clip).resolve().as_posix()
                escaped = absolute.replace("'", "'\\''")
                concat_file.write(f"file '{escaped}'\n")

        command = [
            ffmpeg,
            "-y",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            concat_file_path,
            "-map",
            "0:v:0",
            "-map",
            "0:a?",
        ]
        if expected_frame_count is None:
            command.extend(
                [
                    "-c:v",
                    "libx264",
                    "-preset",
                    "fast",
                    "-crf",
                    "18",
                    "-pix_fmt",
                    "yuv420p",
                    "-c:a",
                    "aac",
                ]
            )
        else:
            command.extend(["-c", "copy"])
        command.extend(
            [
                "-movflags",
                "+faststart",
                str(temporary_output),
            ]
        )
        subprocess.run(command, check=True)
        if expected_frame_count is not None and target_frame_rate is not None:
            final_info = probe_video(temporary_output)
            if (
                final_info.frame_count != expected_frame_count
                or final_info.frame_rate != target_frame_rate
            ):
                raise RuntimeError(
                    f"Concatenated video has {final_info.frame_count} frames "
                    f"at {final_info.frame_rate} fps; expected "
                    f"{expected_frame_count} frames at {target_frame_rate} fps."
                )
        temporary_output.replace(output)
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(
            f"FFmpeg failed to concatenate video clips into {output}."
        ) from exc
    finally:
        temporary_output.unlink(missing_ok=True)
        if concat_file_path:
            Path(concat_file_path).unlink(missing_ok=True)
    return str(output)