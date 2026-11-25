"""Final-video audio: background music, voiceover, clip audio, loudness.

Built on FFmpeg only. The joined picture is never re-encoded (stream copy);
audio is mixed, ducked under the voiceover, faded out, loudness-normalised
to a streaming target (EBU R128 integrated loudness) and then measured, so
the export report states what was actually delivered.
"""
from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path
from typing import Any

from app.studio.errors import StudioError
from app.video.composer import get_ffmpeg, get_ffprobe

MAX_AUDIO_BYTES = 200 * 1024 * 1024
MAX_AUDIO_SECONDS = 60 * 60
AUDIO_TYPES = {
    "audio/mpeg": ".mp3", "audio/mp3": ".mp3", "audio/wav": ".wav",
    "audio/x-wav": ".wav", "audio/wave": ".wav", "audio/aac": ".aac",
    "audio/mp4": ".m4a", "audio/x-m4a": ".m4a", "audio/ogg": ".ogg",
    "audio/flac": ".flac", "audio/x-flac": ".flac",
}
TARGET_LUFS = -16.0  # common streaming/web delivery target
TRUE_PEAK = -1.5
ROLES = ("music", "voiceover")

DEFAULTS: dict[str, Any] = {
    "keep_clip_audio": True,
    "clip_volume_db": 0.0,
    "music_volume_db": -12.0,
    "voiceover_volume_db": 0.0,
    "voiceover_offset_seconds": 0.0,
    "duck_music_under_voice": True,
    "fade_out_seconds": 1.5,
    "normalize": True,
}
_LIMITS = {
    "clip_volume_db": (-40.0, 12.0),
    "music_volume_db": (-40.0, 12.0),
    "voiceover_volume_db": (-40.0, 12.0),
    "voiceover_offset_seconds": (0.0, 600.0),
    "fade_out_seconds": (0.0, 10.0),
}


def probe_audio(path: Path) -> dict[str, Any]:
    result = subprocess.run(
        [get_ffprobe(), "-v", "error", "-select_streams", "a:0", "-show_entries",
         "stream=codec_name,sample_rate,channels:format=duration", "-of", "json",
         str(path)],
        capture_output=True, text=True, timeout=60,
    )
    try:
        data = json.loads(result.stdout or "{}")
    except json.JSONDecodeError:
        data = {}
    streams = data.get("streams") or []
    if result.returncode != 0 or not streams:
        raise StudioError("not_audio", "The file has no readable audio track.", status=422)
    duration = float((data.get("format") or {}).get("duration") or 0)
    if not 0.2 <= duration <= MAX_AUDIO_SECONDS:
        raise StudioError("audio_length", "Audio must be between 0.2 s and 60 min.", status=422)
    stream = streams[0]
    return {
        "codec": stream.get("codec_name"),
        "sample_rate": int(stream.get("sample_rate") or 0),
        "channels": int(stream.get("channels") or 0),
        "duration_seconds": round(duration, 3),
    }


def validate_settings(patch: dict[str, Any]) -> dict[str, Any]:
    clean: dict[str, Any] = {}
    for key, value in patch.items():
        if key not in DEFAULTS:
            raise StudioError("invalid_setting", f"Unknown audio setting {key!r}.", status=422)
        if isinstance(DEFAULTS[key], bool):
            if not isinstance(value, bool):
                raise StudioError("invalid_setting", f"{key} must be true or false.", status=422)
        else:
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise StudioError("invalid_setting", f"{key} must be a number.", status=422)
            low, high = _LIMITS[key]
            if not low <= float(value) <= high:
                raise StudioError("invalid_setting", f"{key} must be {low}..{high}.", status=422)
            value = float(value)
        clean[key] = value
    return clean


def _run(command: list[str], what: str) -> None:
    result = subprocess.run(command, capture_output=True, text=True, timeout=1800)
    if result.returncode != 0:
        raise StudioError(
            "audio_mix_failed",
            f"FFmpeg could not {what}: " + (result.stderr.strip()[-400:] or "unknown error"),
            status=500,
        )


def measure_loudness(path: Path) -> float | None:
    result = subprocess.run(
        [get_ffmpeg(), "-hide_banner", "-nostats", "-i", str(path), "-map", "0:a:0",
         "-af", "ebur128", "-f", "null", "-"],
        capture_output=True, text=True, timeout=300,
    )
    found = re.findall(r"I:\s+(-?[\d.]+) LUFS", result.stderr)
    return float(found[-1]) if found else None


def mix(
    video: Path,
    output: Path,
    *,
    duration: float,
    video_has_audio: bool,
    settings: dict[str, Any],
    music: Path | None = None,
    voiceover: Path | None = None,
) -> dict[str, Any]:
    """Write ``output``: ``video``'s picture (copied) with the mixed audio."""
    s = {**DEFAULTS, **settings}
    inputs = ["-i", str(video)]
    chains: list[str] = []
    labels: list[str] = []
    fmt = "aformat=sample_rates=48000:channel_layouts=stereo"
    end = f"atrim=0:{duration:.3f},apad=whole_dur={duration:.3f}"
    used: list[str] = []
    if video_has_audio and s["keep_clip_audio"]:
        chains.append(f"[0:a]{fmt},volume={s['clip_volume_db']}dB,{end}[clip]")
        labels.append("[clip]")
        used.append("clip audio")
    index = 1
    voice_label = None
    if voiceover is not None:
        inputs += ["-i", str(voiceover)]
        delay = int(s["voiceover_offset_seconds"] * 1000)
        chains.append(
            f"[{index}:a]{fmt},adelay={delay}|{delay},volume={s['voiceover_volume_db']}dB,"
            f"{end}[voice_raw]"
        )
        voice_label = "[voice_raw]"
        index += 1
        used.append("voiceover")
    if music is not None:
        inputs += ["-stream_loop", "-1", "-i", str(music)]
        fade = min(s["fade_out_seconds"], duration / 2)
        chain = f"[{index}:a]{fmt},volume={s['music_volume_db']}dB,{end}"
        if fade > 0:
            chain += f",afade=t=out:st={duration - fade:.3f}:d={fade:.3f}"
        chains.append(chain + "[music_raw]")
        music_label = "[music_raw]"
        if voice_label and s["duck_music_under_voice"]:
            chains.append(f"{voice_label}asplit=2[voice][voice_key]")
            chains.append(
                f"{music_label}[voice_key]sidechaincompress=threshold=0.03:ratio=6:"
                "attack=30:release=500[music]"
            )
            voice_label, music_label = "[voice]", "[music]"
        labels.append(music_label)
        used.append("music" + (" (ducked under voiceover)" if "[music]" == music_label else ""))
    if voice_label:
        labels.append(voice_label)
    if not labels:
        raise StudioError("no_audio", "There is no audio to mix.", status=422)
    mixed = (
        f"{''.join(labels)}amix=inputs={len(labels)}:duration=first:normalize=0"
        if len(labels) > 1
        else f"{labels[0]}anull"
    )
    mixed += f",aresample=48000,{end}[out]"
    chains.append(mixed)
    premix = output.with_name(output.stem + ".premix" + output.suffix)
    command = [
        get_ffmpeg(), "-v", "error", "-y", *inputs,
        "-filter_complex", ";".join(chains),
        "-map", "0:v:0", "-map", "[out]",
        "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-ar", "48000",
        "-t", f"{duration:.3f}", "-movflags", "+faststart",
        str(premix if s["normalize"] else output),
    ]
    _run(command, "mix the audio")
    gain = None
    if s["normalize"]:
        # Measured gain + true-peak limiter: exact on short clips, where
        # single-pass dynamic loudnorm undershoots.
        before = measure_loudness(premix)
        gain = round(TARGET_LUFS - before, 2) if before is not None and before > -70 else 0.0
        limit = 10 ** (TRUE_PEAK / 20)
        _run(
            [get_ffmpeg(), "-v", "error", "-y", "-i", str(premix), "-map", "0:v:0",
             "-map", "0:a:0", "-c:v", "copy", "-af",
             f"volume={gain}dB,alimiter=limit={limit:.4f}:level=disabled",
             "-c:a", "aac", "-b:a", "192k", "-ar", "48000",
             "-movflags", "+faststart", str(output)],
            "normalise loudness",
        )
        premix.unlink(missing_ok=True)  # our own intermediate file
    loudness = measure_loudness(output)
    return {
        "sources": used,
        "normalized": bool(s["normalize"]),
        "target_lufs": TARGET_LUFS if s["normalize"] else None,
        "measured_lufs": loudness,
        "gain_db": gain,
        "settings": s,
    }
