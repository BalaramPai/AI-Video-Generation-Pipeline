"""Deterministic visual checks on the frames a model actually produced.

Every finding comes from decoded pixels (FFmpeg + NumPy), never from the
prompt or the model's name, and carries a confidence plus a concrete next
step. These are signal-level checks: they can tell that a clip froze, cut,
flickered, or drifted away from its approved first frame; they cannot tell
whether the *content* is correct (that the water clears, that the right
character appears). That judgement stays with the reviewer, or an optional
vision model when one is configured (never called automatically, because it
may be billable).
"""
from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

import numpy as np

from app.video.composer import get_ffmpeg, probe_video

SAMPLE_W, SAMPLE_H = 96, 54
SAMPLES = 24


def _decode(args: list[str], frames: int | None = None) -> np.ndarray:
    command = [get_ffmpeg(), "-v", "error", *args,
               "-vf", f"scale={SAMPLE_W}:{SAMPLE_H}:flags=area,format=rgb24"]
    if frames is not None:
        command += ["-frames:v", str(frames)]
    command += ["-f", "rawvideo", "-"]
    raw = subprocess.run(command, check=True, capture_output=True, timeout=120).stdout
    size = SAMPLE_W * SAMPLE_H * 3
    count = len(raw) // size
    if count == 0:
        raise ValueError("No frames could be decoded.")
    return np.frombuffer(raw[: count * size], np.uint8).reshape(
        count, SAMPLE_H, SAMPLE_W, 3
    ).astype(np.float32)


def _sampled(video: Path, samples: int) -> tuple[np.ndarray, float]:
    info = probe_video(video)
    duration = float(info.duration_seconds) or 1.0
    rate = max(samples / duration, 0.5)
    command = [
        get_ffmpeg(), "-v", "error", "-i", str(video),
        "-vf", f"fps={rate:.4f},scale={SAMPLE_W}:{SAMPLE_H}:flags=area,format=rgb24",
        "-f", "rawvideo", "-",
    ]
    raw = subprocess.run(command, check=True, capture_output=True, timeout=180).stdout
    size = SAMPLE_W * SAMPLE_H * 3
    count = len(raw) // size
    if count == 0:
        raise ValueError("No frames could be decoded from the clip.")
    frames = np.frombuffer(raw[: count * size], np.uint8).reshape(
        count, SAMPLE_H, SAMPLE_W, 3
    ).astype(np.float32)
    return frames, duration


def load_image(path: Path) -> np.ndarray:
    return _decode(["-i", str(path)], frames=1)[0]


def last_frame(video: Path) -> np.ndarray:
    return _decode(["-sseof", "-0.25", "-i", str(video)])[-1]


def similarity(a: np.ndarray, b: np.ndarray) -> float:
    """0..1 image similarity: structure (correlation of luminance) blended
    with colour closeness. Robust to small motion, sensitive to a different
    scene, composition or palette."""
    la, lb = a.mean(axis=2), b.mean(axis=2)
    da, db = la - la.mean(), lb - lb.mean()
    denom = float(np.sqrt((da * da).sum() * (db * db).sum()))
    corr = float((da * db).sum() / denom) if denom > 1e-6 else (1.0 if np.allclose(la, lb, atol=4) else 0.0)
    colour = 1.0 - float(np.abs(a.mean(axis=(0, 1)) - b.mean(axis=(0, 1))).mean()) / 255.0
    return round(max(0.0, min(1.0, 0.6 * max(corr, 0.0) + 0.4 * colour)), 3)


def _finding(code, severity, confidence, message, suggestion=None, at=None, refine=None):
    return {
        "code": code,
        "severity": severity,  # info | warning | problem
        "confidence": confidence,  # low | medium | high
        "message": message,
        "suggestion": suggestion,
        "at_seconds": at,
        "refinement": refine,  # a direction note the user can apply in one click
    }


def analyse_clip(
    video: Path,
    *,
    first_frame: Path | None = None,
    end_frame: Path | None = None,
    expected_duration: float | None = None,
    camera_still: bool | None = None,
    mock: bool = False,
) -> dict[str, Any]:
    info = probe_video(video)
    frames, duration = _sampled(video, SAMPLES)
    findings: list[dict[str, Any]] = []
    step = duration / max(len(frames), 1)
    diffs = (
        np.abs(np.diff(frames, axis=0)).mean(axis=(1, 2, 3))
        if len(frames) > 1
        else np.zeros(0)
    )
    luma = frames.mean(axis=(1, 2, 3))
    # Motion per region (6x8 grid): a still diagram where one tank fills has a
    # tiny whole-frame average but a busy region; judge stillness by that.
    region = 0.0
    if diffs.size:
        d = np.abs(np.diff(frames, axis=0)).mean(axis=3)
        h, w = d.shape[1] // 6, d.shape[2] // 8
        blocks = d[:, : h * 6, : w * 8].reshape(len(d), 6, h, 8, w).mean(axis=(2, 4))
        region = float(blocks.mean(axis=0).max())
    # Net change start -> end per region: a slow change (a layer forming over
    # 6 s) has little frame-to-frame motion but a clear overall change.
    net = 0.0
    if len(frames) > 1:
        dn = np.abs(frames[-1] - frames[0]).mean(axis=2)
        h, w = dn.shape[0] // 6, dn.shape[1] // 8
        net = float(dn[: h * 6, : w * 8].reshape(6, h, 8, w).mean(axis=(1, 3)).max())
    metrics: dict[str, Any] = {
        "duration_seconds": round(float(info.duration_seconds), 3),
        "resolution": [info.width, info.height],
        "frame_rate": round(float(info.frame_rate), 3),
        "samples": int(len(frames)),
        "mean_motion": round(float(diffs.mean()), 2) if diffs.size else 0.0,
        "max_motion": round(float(diffs.max()), 2) if diffs.size else 0.0,
        "busiest_region_motion": round(region, 2),
        "net_region_change": round(net, 1),
        "mean_brightness": round(float(luma.mean()), 1),
    }

    if expected_duration and abs(float(info.duration_seconds) - expected_duration) > 0.5:
        findings.append(_finding(
            "duration_mismatch", "warning", "high",
            f"The clip is {float(info.duration_seconds):.1f} s; the scene asks for "
            f"{expected_duration:.0f} s.",
            "Check the model's supported durations for this clip."))

    if diffs.size:
        median = float(np.median(diffs))
        if diffs.mean() < 0.6 and region < 1.5 and net < 6.0:
            findings.append(_finding(
                "nearly_static", "warning", "high",
                "Almost nothing moves in this clip.",
                "Describe the motion more concretely (what moves, which way, how fast).",
                refine="faster, more visible motion"))
        spikes = [i for i, d in enumerate(diffs) if d > max(20.0, 4.0 * max(median, 1.0))]
        for i in spikes[:3]:
            findings.append(_finding(
                "possible_cut", "problem", "medium",
                f"A sudden full-frame change around {step * (i + 1):.1f} s looks like "
                "a cut or a jump.",
                "Ask for one continuous shot, or shorten the clip so the model "
                "does not insert a new shot.",
                at=round(step * (i + 1), 2), refine="one continuous shot, slower"))
        signs = np.sign(np.diff(luma))
        flips = int((signs[1:] * signs[:-1] < 0).sum()) if signs.size > 1 else 0
        swing = float(np.abs(np.diff(luma)).mean()) if luma.size > 1 else 0.0
        if flips > len(luma) * 0.6 and swing > 4.0:
            findings.append(_finding(
                "flicker", "warning", "medium",
                "Brightness alternates rapidly from sample to sample (flicker).",
                "Regenerate; if it persists, ask for steady, even lighting.",
                refine="steady, even lighting"))
        if camera_still and median > 12.0:
            findings.append(_finding(
                "camera_moving", "warning", "low",
                "The whole frame keeps changing although the camera is meant to be "
                "locked off.",
                "Make the locked camera explicit and reduce subject motion.",
                refine="locked camera, minimal motion"))
    if luma.min() < 8 or luma.max() > 247:
        findings.append(_finding(
            "exposure", "warning", "medium",
            "Some frames are almost black or blown out.",
            "Check the reference image's exposure; regenerate if it is fine."))

    if first_frame is not None and first_frame.is_file():
        score = similarity(frames[0], load_image(first_frame))
        metrics["first_frame_similarity"] = score
        if score < 0.55:
            findings.append(_finding(
                "first_frame_drift", "problem", "medium",
                f"The opening frame differs strongly from the approved first frame "
                f"(similarity {score:.2f}).",
                "The model ignored or re-framed the reference; regenerate, or try a "
                "model that holds the first frame more closely."))
    if end_frame is not None and end_frame.is_file():
        score = similarity(last_frame(video), load_image(end_frame))
        metrics["end_frame_similarity"] = score
        if score < 0.5:
            findings.append(_finding(
                "end_state_missed", "warning", "low",
                f"The final frame looks unlike the approved end-state key frame "
                f"(similarity {score:.2f}).",
                "Send the end frame to a keyframe-capable model, or describe the "
                "ending more concretely."))

    problems = sum(f["severity"] == "problem" for f in findings)
    warnings = sum(f["severity"] == "warning" for f in findings)
    return {
        "kind": "deterministic_frame_checks",
        "mock_output": mock,
        "verdict": "problems" if problems else "check" if warnings else "no_issues_detected",
        "summary": (
            f"{problems} problem(s), {warnings} warning(s) from frame analysis."
            if findings
            else "No signal-level problems detected. Content correctness still "
            "needs your review."
        ),
        "findings": findings,
        "metrics": metrics,
        "limits": "Frame statistics only: detects freezes, cuts, flicker, exposure "
        "and drift from the reference images; does not judge whether the content "
        "matches the story.",
        "note": "Mock output: these numbers describe a placeholder video, not AI "
        "generation." if mock else None,
    }


def junction(previous_video: Path, next_first: Path | np.ndarray) -> dict[str, Any]:
    """How well clip N's last frame lines up with clip N+1's first frame."""
    a = last_frame(previous_video)
    b = next_first if isinstance(next_first, np.ndarray) else load_image(next_first)
    score = similarity(a, b)
    return {
        "similarity": score,
        "verdict": "continuous" if score >= 0.7 else "noticeable_change" if score >= 0.5 else "hard_jump",
    }
