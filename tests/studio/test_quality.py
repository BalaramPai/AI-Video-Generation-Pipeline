from __future__ import annotations

import subprocess

import numpy as np

from app.studio.quality import analyse_clip, similarity
from app.video.composer import get_ffmpeg
from tests.studio.conftest import new_studio


def _clip(path, source, seconds=3):
    subprocess.run([get_ffmpeg(), "-v", "error", "-y", "-f", "lavfi", "-i",
                    f"{source}{':' if '=' in source else '='}s=320x180:d={seconds}:r=24", "-pix_fmt", "yuv420p",
                    str(path)], check=True)
    return path


def test_static_clip_is_flagged(tmp_path):
    report = analyse_clip(_clip(tmp_path / "s.mp4", "color=c=gray"), expected_duration=3)
    codes = {f["code"] for f in report["findings"]}
    assert "nearly_static" in codes and report["verdict"] == "check"
    assert all(f["confidence"] in {"low", "medium", "high"} for f in report["findings"])


def test_moving_clip_has_no_static_warning_and_reports_duration(tmp_path):
    report = analyse_clip(_clip(tmp_path / "m.mp4", "testsrc", 4), expected_duration=8)
    codes = {f["code"] for f in report["findings"]}
    assert "nearly_static" not in codes and "duration_mismatch" in codes
    assert report["metrics"]["samples"] > 10


def test_cut_between_two_shots_is_detected(tmp_path):
    a = _clip(tmp_path / "a.mp4", "color=c=black", 2)
    b = _clip(tmp_path / "b.mp4", "color=c=white", 2)
    joined = tmp_path / "j.mp4"
    subprocess.run([get_ffmpeg(), "-v", "error", "-y", "-i", str(a), "-i", str(b),
                    "-filter_complex", "concat=n=2:v=1", str(joined)], check=True)
    codes = [f["code"] for f in analyse_clip(joined)["findings"]]
    assert "possible_cut" in codes


def test_similarity_separates_same_from_different():
    rng = np.random.default_rng(1)
    image = rng.uniform(0, 255, (54, 96, 3)).astype(np.float32)
    assert similarity(image, image) > 0.95
    assert similarity(image, 255 - image) < 0.5


def test_generations_carry_quality_and_continuity_report(service):
    studio = new_studio(service, "bakery")
    studio.upload_reference(0)
    gen = studio.generate(0)["generations"][-1]
    assert gen["quality"]["kind"] == "deterministic_frame_checks"
    assert gen["quality"]["mock_output"] is True and gen["quality"]["note"]
    assert "first_frame_similarity" in gen["quality"]["metrics"]
    report = service.continuity_report(studio.pid)
    assert report["junctions"][0]["status"] == "pending"
