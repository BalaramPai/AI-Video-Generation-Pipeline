from fractions import Fraction
from pathlib import Path

import pytest
from PIL import Image

import app.video.frame_sampling as frame_sampling
from app.video.composer import VideoInfo


def _video_info() -> VideoInfo:
    return VideoInfo(
        frame_rate=Fraction(2, 1),
        frame_count=5,
        duration_seconds=Fraction(5, 2),
        video_codec="h264",
        width=16,
        height=9,
        pixel_format="yuv420p",
        audio_codec=None,
        audio_sample_rate=None,
        audio_channels=None,
    )


def _fake_ffmpeg_run(command, **_kwargs):
    output_path = Path(command[-1])
    Image.new("RGB", (16, 9), (50, 80, 120)).save(output_path)


def test_sampling_extracts_first_last_frames_with_hash_and_provenance(
    tmp_path,
    monkeypatch,
):
    video_path = tmp_path / "scene.mp4"
    video_path.write_bytes(b"synthetic-video")
    monkeypatch.setattr(frame_sampling, "probe_video", lambda _path: _video_info())
    monkeypatch.setattr(frame_sampling, "get_ffmpeg", lambda: "ffmpeg")
    monkeypatch.setattr(frame_sampling.subprocess, "run", _fake_ffmpeg_run)

    frames = frame_sampling.sample_video_frames(
        video_path,
        tmp_path / "samples",
        frame_sampling.VideoFrameSamplingConfig(strategy="first_last"),
    )

    assert [item.frame_number for item in frames] == [0, 4]
    assert [item.timestamp_seconds for item in frames] == [0.0, 2.0]
    assert frames[0].is_first_frame is True
    assert frames[0].is_last_frame is False
    assert frames[1].is_last_frame is True
    assert all(len(item.sha256) == 64 for item in frames)
    assert all(len(item.source_video_sha256) == 64 for item in frames)
    assert all(Path(item.image_path).is_file() for item in frames)


def test_sampling_handles_timestamps_periodic_bounds_and_no_overwrite(
    tmp_path,
    monkeypatch,
):
    video_path = tmp_path / "scene.mp4"
    video_path.write_bytes(b"synthetic-video")
    monkeypatch.setattr(frame_sampling, "probe_video", lambda _path: _video_info())
    monkeypatch.setattr(frame_sampling, "get_ffmpeg", lambda: "ffmpeg")
    monkeypatch.setattr(frame_sampling.subprocess, "run", _fake_ffmpeg_run)

    timestamp_frames = frame_sampling.sample_video_frames(
        video_path,
        tmp_path / "timestamps",
        frame_sampling.VideoFrameSamplingConfig(
            strategy="timestamps",
            timestamps_seconds=(0.6, 2.2),
        ),
    )
    assert [item.frame_number for item in timestamp_frames] == [1, 4]

    periodic_frames = frame_sampling.sample_video_frames(
        video_path,
        tmp_path / "periodic",
        frame_sampling.VideoFrameSamplingConfig(
            strategy="periodic",
            interval_seconds=1,
        ),
    )
    assert [item.frame_number for item in periodic_frames] == [0, 2, 4]

    with pytest.raises(ValueError, match="exceeding max_frames"):
        frame_sampling.sample_video_frames(
            video_path,
            tmp_path / "capped",
            frame_sampling.VideoFrameSamplingConfig(
                strategy="periodic",
                interval_seconds=0.25,
                max_frames=4,
            ),
        )
    with pytest.raises(FileExistsError):
        frame_sampling.sample_video_frames(
            video_path,
            tmp_path / "timestamps",
        )


def test_first_last_sampling_can_select_only_ending_frame(tmp_path, monkeypatch):
    video_path = tmp_path / "scene.mp4"
    video_path.write_bytes(b"synthetic-video")
    monkeypatch.setattr(frame_sampling, "probe_video", lambda _path: _video_info())
    monkeypatch.setattr(frame_sampling, "get_ffmpeg", lambda: "ffmpeg")
    monkeypatch.setattr(frame_sampling.subprocess, "run", _fake_ffmpeg_run)

    frames = frame_sampling.sample_video_frames(
        video_path,
        tmp_path / "last",
        frame_sampling.VideoFrameSamplingConfig(
            strategy="first_last",
            max_frames=1,
        ),
    )

    assert len(frames) == 1
    assert frames[0].frame_number == 4
    assert frames[0].is_last_frame is True
