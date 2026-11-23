import hashlib
import json
from fractions import Fraction
from pathlib import Path

from PIL import Image
import pytest

from app.storyboard.models import Continuity
from app.video import regeneration
from app.video.backends.base import BackendCapabilities
from app.video.backends.registry import BackendRegistry
from app.video.composer import VideoInfo
from app.video.providers import VideoGenerationResult
from tests.genre_fixtures import genre_storyboard


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _completed_run(tmp_path: Path):
    storyboard = genre_storyboard("motion_graphics")
    storyboard.scenes[0].camera.movement = "Static camera"
    second_scene = storyboard.scenes[0].model_copy(deep=True)
    second_scene.id = "SECOND"
    second_scene.previous_scene_id = "OPENING"
    second_scene.continuity = Continuity(
        previous_scene_id="OPENING",
        character_state=second_scene.continuity.character_state,
        environment_state=second_scene.continuity.environment_state,
        required_start_state=second_scene.continuity.ending_state,
        ending_state="The chart settles into its final state.",
    )
    storyboard.scenes.append(second_scene)
    storyboard.project.duration_seconds = 10

    run_directory = tmp_path / "existing-run"
    run_directory.mkdir()
    snapshot_path = run_directory / "storyboard.json"
    snapshot_path.write_text(
        storyboard.model_dump_json(indent=2),
        encoding="utf-8",
    )
    scenes = {}
    for index, scene in enumerate(storyboard.scenes, 1):
        clip = run_directory / f"scene_{index:03d}.mp4"
        clip.write_bytes(f"original clip {index}".encode())
        first_frame = run_directory / f"scene_{index:03d}_first_frame.png"
        Image.new("RGB", (1280, 720), (index * 30, 40, 50)).save(first_frame)
        digest = _sha256(clip)
        frame_digest = _sha256(first_frame)
        scenes[scene.id] = {
            "status": "completed",
            "provider": "ffmpeg",
            "provider_task_id": f"original-task-{index}",
            "returned_video_clip": str(clip),
            "video_clip_sha256": digest,
            "active_video_path": str(clip),
            "active_video_sha256": digest,
            "active_video_version": 1,
            "video_versions": [
                {
                    "version": 1,
                    "path": str(clip),
                    "sha256": digest,
                    "provider": "ffmpeg",
                    "status": "completed",
                }
            ],
            "first_frame_image_path": str(first_frame),
            "first_frame_image_sha256": frame_digest,
            "video_prompt": "Animate the chart clearly and steadily.",
            "is_stale": False,
        }
    final_video = run_directory / "final_video.mp4"
    final_video.write_bytes(b"original final composition")
    manifest = {
        "schema_version": 1,
        "run_id": "existing-run",
        "storyboard_snapshot": str(snapshot_path),
        "storyboard_sha256": _sha256(snapshot_path),
        "status": "completed",
        "scenes": scenes,
        "composition_versions": [
            {
                "version": 1,
                "path": str(final_video),
                "sha256": _sha256(final_video),
            }
        ],
        "final_composition": {
            "version": 1,
            "path": str(final_video),
            "sha256": _sha256(final_video),
        },
        "final_composition_is_stale": False,
    }
    manifest_path = run_directory / "generation_manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    return storyboard, run_directory, manifest_path, manifest


def test_scene_video_regeneration_versions_outputs_and_invalidates_dependencies(
    monkeypatch,
    tmp_path,
):
    storyboard, run_directory, manifest_path, original_manifest = (
        _completed_run(tmp_path)
    )
    original_clip_bytes = {
        scene_id: Path(record["active_video_path"]).read_bytes()
        for scene_id, record in original_manifest["scenes"].items()
    }
    original_final_bytes = Path(
        original_manifest["final_composition"]["path"]
    ).read_bytes()
    registry = BackendRegistry(
        [
            BackendCapabilities(
                backend_id="ffmpeg",
                backend_type="video",
                features=frozenset(
                    {
                        "video.render",
                        "video.image_to_video",
                        "reference.first_frame",
                        "video.local_fallback",
                    }
                ),
                supported_output_formats=(".mp4",),
            )
        ]
    )
    monkeypatch.setattr(
        regeneration,
        "create_backend_registry",
        lambda: registry,
    )

    def fake_generate_video(**kwargs):
        output_path = Path(kwargs["output_path"])
        output_path.write_bytes(b"generated scene clip")
        kwargs["on_generation_result"](
            VideoGenerationResult(
                video_path=output_path,
                provider=kwargs["provider_name"],
                generation_id=f"new-task-{Path(output_path).name}",
                duration_seconds=kwargs["duration_seconds"],
                metadata={
                    "estimated_cost_credits": 0,
                    "final_cost_credits": 0,
                },
            ),
            Path(kwargs["image_path"]),
        )

    predecessor_frames = []

    def fake_extract_frames(*, video_path, output_dir):
        frame = Path(output_dir) / "ending.png"
        frame.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (1280, 720), (1, 2, 3)).save(frame)
        predecessor_frames.append((Path(video_path), frame))
        return [str(frame)]

    video_info = VideoInfo(
        frame_rate=Fraction(24, 1),
        frame_count=120,
        duration_seconds=Fraction(5, 1),
        video_codec="h264",
        width=1280,
        height=720,
        pixel_format="yuv420p",
        audio_codec=None,
        audio_sample_rate=None,
        audio_channels=None,
    )
    monkeypatch.setattr(regeneration, "generate_scene_video", fake_generate_video)
    monkeypatch.setattr(
        regeneration,
        "extract_last_frames",
        fake_extract_frames,
    )
    monkeypatch.setattr(regeneration, "probe_video", lambda _path: video_info)
    monkeypatch.setattr(
        regeneration,
        "normalize_video_clip",
        lambda _source, output, **_kwargs: Path(output).write_bytes(
            b"normalized regenerated clip"
        ),
    )
    monkeypatch.setattr(
        regeneration,
        "concatenate_clips",
        lambda **kwargs: Path(kwargs["output_path"]).write_bytes(
            b"new final composition"
        ),
    )

    first_result = regeneration.regenerate_scene_video(
        storyboard,
        run_directory,
        "OPENING",
    )
    assert first_result["video_version"] == 2
    assert first_result["potentially_stale_scenes"] == ["SECOND"]
    assert first_result["final_video_path"] is None

    second_result = regeneration.regenerate_scene_video(
        storyboard,
        run_directory,
        "SECOND",
        continuity_review_callback=lambda *_args: True,
    )
    assert second_result["video_version"] == 2
    assert second_result["potentially_stale_scenes"] == []
    assert second_result["final_video_path"].endswith(
        "final_video_v002.mp4"
    )
    assert len(predecessor_frames) == 1
    assert Path(second_result["video_path"]).is_file()

    final_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert final_manifest["scenes"]["OPENING"]["active_video_version"] == 2
    assert final_manifest["scenes"]["SECOND"]["active_video_version"] == 2
    assert (
        final_manifest["scenes"]["SECOND"][
            "active_first_frame_image_sha256"
        ]
        == _sha256(predecessor_frames[0][1])
    )
    assert final_manifest["final_composition"]["version"] == 2
    assert final_manifest["final_composition_is_stale"] is False
    for scene_id, original_bytes in original_clip_bytes.items():
        original_path = Path(
            original_manifest["scenes"][scene_id]["returned_video_clip"]
        )
        assert original_path.read_bytes() == original_bytes
    assert Path(
        original_manifest["final_composition"]["path"]
    ).read_bytes() == original_final_bytes


def test_rejected_first_frame_is_recorded_and_retry_uses_new_version(
    monkeypatch,
    tmp_path,
):
    storyboard, run_directory, manifest_path, _ = _completed_run(tmp_path)
    registry = BackendRegistry(
        [
            BackendCapabilities(
                backend_id="ffmpeg",
                backend_type="video",
                features=frozenset({"video.render"}),
                supported_output_formats=(".mp4",),
            )
        ]
    )
    generation_calls = []
    monkeypatch.setattr(
        regeneration,
        "create_backend_registry",
        lambda: registry,
    )

    def fake_generate_video(**kwargs):
        generation_calls.append(kwargs)
        output_path = Path(kwargs["output_path"])
        output_path.write_bytes(b"generated scene clip")
        kwargs["on_generation_result"](
            VideoGenerationResult(
                video_path=output_path,
                provider=kwargs["provider_name"],
                generation_id="new-task",
                duration_seconds=kwargs["duration_seconds"],
            ),
            Path(kwargs["image_path"]),
        )

    video_info = VideoInfo(
        frame_rate=Fraction(24, 1),
        frame_count=120,
        duration_seconds=Fraction(5, 1),
        video_codec="h264",
        width=1280,
        height=720,
        pixel_format="yuv420p",
        audio_codec=None,
        audio_sample_rate=None,
        audio_channels=None,
    )
    monkeypatch.setattr(regeneration, "generate_scene_video", fake_generate_video)
    monkeypatch.setattr(regeneration, "probe_video", lambda _path: video_info)
    monkeypatch.setattr(
        regeneration,
        "normalize_video_clip",
        lambda _source, output, **_kwargs: Path(output).write_bytes(
            b"normalized regenerated clip"
        ),
    )
    monkeypatch.setattr(
        regeneration,
        "concatenate_clips",
        lambda **kwargs: Path(kwargs["output_path"]).write_bytes(
            b"unexpected composition"
        ),
    )

    with pytest.raises(RuntimeError, match="no video request was made"):
        regeneration.regenerate_scene_video(
            storyboard,
            run_directory,
            "OPENING",
            image_review_callback=lambda *_args: False,
        )
    assert generation_calls == []

    after_rejection = json.loads(manifest_path.read_text(encoding="utf-8"))
    rejected_attempt = after_rejection["scenes"]["OPENING"][
        "regeneration_attempts"
    ][0]
    assert rejected_attempt["version"] == 2
    assert rejected_attempt["status"] == "review_rejected"

    result = regeneration.regenerate_scene_video(
        storyboard,
        run_directory,
        "OPENING",
        image_review_callback=lambda *_args: True,
    )

    assert result["video_version"] == 3
    assert len(generation_calls) == 1
    assert Path(
        after_rejection["scenes"]["OPENING"]["regeneration_attempts"][0][
            "first_frame_image_path"
        ]
    ).is_file()
