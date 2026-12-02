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


def test_motion_in_one_region_of_a_still_frame_is_not_called_static(tmp_path):
    # A locked-off diagram where only one small area changes (a tank filling).
    video = tmp_path / "local.mp4"
    subprocess.run([get_ffmpeg(), "-v", "error", "-y",
                    "-f", "lavfi", "-i", "color=c=gray:s=320x180:d=3:r=24",
                    "-f", "lavfi", "-i", "color=c=brown:s=60x150:d=3:r=24",
                    "-filter_complex", "[0][1]overlay=x=40:y='180-t*45':shortest=1",
                    "-pix_fmt", "yuv420p", str(video)], check=True)
    report = analyse_clip(video)
    assert "nearly_static" not in {f["code"] for f in report["findings"]}
    assert report["metrics"]["busiest_region_motion"] >= 1.5


def test_slow_change_is_not_called_static(tmp_path):
    # A layer fading in over the whole clip: tiny frame-to-frame motion,
    # clear change from start to end.
    video = tmp_path / "slow.mp4"
    subprocess.run([get_ffmpeg(), "-v", "error", "-y",
                    "-f", "lavfi", "-i", "color=c=gray:s=320x180:d=6:r=24",
                    "-f", "lavfi", "-i", "color=c=yellow:s=200x40:d=6:r=24",
                    "-filter_complex",
                    "[1]format=rgba,fade=t=in:st=0:d=6:alpha=1[l];[0][l]overlay=x=60:y=20:shortest=1",
                    "-pix_fmt", "yuv420p", str(video)], check=True)
    report = analyse_clip(video)
    assert report["metrics"]["net_region_change"] >= 6
    assert "nearly_static" not in {f["code"] for f in report["findings"]}
