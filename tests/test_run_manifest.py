import json
import shutil
from fractions import Fraction
from pathlib import Path

import pytest
from PIL import Image

from app.assets.registry import AssetRegistry
from app.storyboard.models import Camera, Continuity
from app.video import pipeline
from app.video.backends.base import BackendCapabilities
from app.video.backends.registry import BackendRegistry
from app.video.composer import VideoInfo
from app.video.providers import VideoGenerationResult
from tests.genre_fixtures import genre_storyboard


def test_write_run_manifest_retries_transient_replace_denials(
    monkeypatch,
    tmp_path,
):
    manifest_path = tmp_path / "generation_manifest.json"
    manifest_path.write_text('{"previous": true}', encoding="utf-8")
    replace = pipeline.os.replace
    attempts = 0

    def transient_replace(source, destination):
        nonlocal attempts
        attempts += 1
        if attempts < 3:
            raise PermissionError(5, "Access is denied", str(destination))
        replace(source, destination)

    monkeypatch.setattr(pipeline.os, "replace", transient_replace)
    monkeypatch.setattr(pipeline.time, "sleep", lambda _delay: None)

    pipeline._write_run_manifest(
        manifest_path,
        {"status": "completed", "scenes": {"scene_001": "completed"}},
    )

    assert attempts == 3
    assert json.loads(manifest_path.read_text(encoding="utf-8")) == {
        "status": "completed",
        "scenes": {"scene_001": "completed"},
    }
    assert not list(tmp_path.glob(".generation_manifest.json.*.tmp"))


def test_write_run_manifest_bounds_retries_and_preserves_old_manifest(
    monkeypatch,
    tmp_path,
):
    manifest_path = tmp_path / "generation_manifest.json"
    original = b'{"status": "previous"}'
    manifest_path.write_bytes(original)
    attempts = 0

    def denied_replace(_source, destination):
        nonlocal attempts
        attempts += 1
        raise PermissionError(5, "Access is denied", str(destination))

    monkeypatch.setattr(pipeline.os, "replace", denied_replace)
    monkeypatch.setattr(pipeline.time, "sleep", lambda _delay: None)

    with pytest.raises(PermissionError, match="Access is denied"):
        pipeline._write_run_manifest(manifest_path, {"status": "new"})

    assert attempts == len(
        pipeline._MANIFEST_REPLACE_RETRY_DELAYS_SECONDS
    ) + 1
    assert manifest_path.read_bytes() == original
    assert not list(tmp_path.glob(".generation_manifest.json.*.tmp"))


def _interrupted_run(tmp_path, monkeypatch, task_status="submitted"):
    storyboard = genre_storyboard("motion_graphics")
    storyboard.scenes[0].camera = Camera(
        shot_type="Wide shot",
        angle="Eye-level",
        movement="Static",
    )
    second = storyboard.scenes[0].model_copy(deep=True)
    second.id = "SECOND"
    second.previous_scene_id = "OPENING"
    second.continuity = Continuity(
        previous_scene_id="OPENING",
        character_state="The chart remains visible.",
        environment_state="The studio lighting is unchanged.",
        required_start_state="The bars remain raised.",
        ending_state="The chart settles.",
    )
    second.camera = Camera(
        shot_type="Wide shot",
        angle="Eye-level",
        movement="Static",
    )
    storyboard.scenes.append(second)
    storyboard.project.duration_seconds = 10
    run_directory = tmp_path / "run-resume"
    run_directory.mkdir()
    monkeypatch.setattr(pipeline, "VIDEO_PROVIDER", "runway")
    snapshot_path = run_directory / "storyboard.json"
    snapshot_path.write_text(
        storyboard.model_dump_json(indent=2),
        encoding="utf-8",
    )
    first_clip = run_directory / "scene_001.mp4"
    first_clip.write_bytes(b"completed clip")
    first_frame = run_directory / "scene_002_first_frame.png"
    Image.new("RGB", (1280, 720), (20, 30, 40)).save(first_frame)
    scene_image = run_directory / "scene_002.png"
    shutil.copyfile(first_frame, scene_image)
    input_snapshot = run_directory / "scene_002.runway-input.png"
    shutil.copyfile(first_frame, input_snapshot)
    prompt = "Continue the scene."
    (run_directory / "scene_002_video_prompt.txt").write_text(
        prompt,
        encoding="utf-8",
    )
    diagnostics_path = run_directory / "scene_002_generation.json"
    diagnostics_path.write_text(
        json.dumps(
            {
                "scene_id": "SECOND",
                "model": pipeline._selected_video_model("runway"),
                "video_prompt": prompt,
                "continuity_boundary": {
                    "reference_frame_sha256": pipeline._sha256_file(
                        run_directory / "scene_002_first_frame.png"
                    )
                },
            }
        ),
        encoding="utf-8",
    )
    task_state_path = run_directory / "scene_002.runway-task.json"
    task_state_path.write_text(
        json.dumps(
            {
                "status": task_status,
                "task_id": "task-123",
                "input_snapshot": str(input_snapshot),
            }
        ),
        encoding="utf-8",
    )
    manifest = {
        "run_id": run_directory.name,
        "provider": "runway",
        "model": pipeline._selected_video_model(),
        "storyboard_snapshot": str(snapshot_path),
        "storyboard_sha256": pipeline._sha256_file(snapshot_path),
        "scenes": {
            "OPENING": {
                "status": "completed",
                "active_video_path": str(first_clip),
                "active_video_sha256": pipeline._sha256_file(first_clip),
                "is_stale": False,
            },
            "SECOND": {
                "status": "provider_task_pending",
                "provider": "runway",
                "model": pipeline._selected_video_model("runway"),
                "scene_image_path": str(scene_image),
                "first_frame_image_path": str(first_frame),
                "first_frame_image_sha256": pipeline._sha256_file(first_frame),
                "diagnostics_path": str(diagnostics_path),
            },
        },
        "final_composition": None,
    }
    manifest_path = run_directory / "generation_manifest.json"
    pipeline._write_run_manifest(manifest_path, manifest)
    return storyboard, run_directory, task_state_path


def test_resume_loads_submitted_runway_task_without_new_output(
    monkeypatch,
    tmp_path,
):
    storyboard, run_directory, task_state_path = _interrupted_run(
        tmp_path,
        monkeypatch,
    )

    run_id, manifest, start_index, clips, pending_scene = (
        pipeline._load_resumable_run(
            storyboard,
            run_directory,
            ["Opening prompt", "Continue the scene."],
        )
    )

    assert run_id == run_directory.name
    assert start_index == 1
    assert len(clips) == 1
    assert pending_scene == "SECOND"
    assert manifest["scenes"]["SECOND"]["status"] == "provider_task_pending"
    assert json.loads(task_state_path.read_text(encoding="utf-8"))["task_id"] == (
        "task-123"
    )
    assert not (run_directory / "scene_002.mp4").exists()


def test_resume_refuses_uncertain_runway_submission_marker(
    monkeypatch,
    tmp_path,
):
    storyboard, run_directory, _ = _interrupted_run(
        tmp_path,
        monkeypatch,
        task_status="submission_pending",
    )

    with pytest.raises(ValueError, match="uncertain outcome"):
        pipeline._load_resumable_run(
            storyboard,
            run_directory,
            ["Opening prompt", "Continue the scene."],
        )


def test_pipeline_resumes_saved_runway_task_without_rebuilding_evidence(
    monkeypatch,
    tmp_path,
):
    storyboard, run_directory, task_state_path = _interrupted_run(
        tmp_path,
        monkeypatch,
    )
    storyboard.genre_config["scene_planning"] = {
        "OPENING": {"backend": "ffmpeg"},
        "SECOND": {"backend": "runway"},
    }
    manifest_path = run_directory / "generation_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    snapshot_path = run_directory / "storyboard.json"
    snapshot_path.write_text(
        storyboard.model_dump_json(indent=2),
        encoding="utf-8",
    )
    manifest["storyboard_sha256"] = pipeline._sha256_file(snapshot_path)
    prompt = pipeline._build_motion_prompt(
        storyboard,
        storyboard.scenes[1],
        {},
        provider_name="runway",
        model_name=pipeline._selected_video_model("runway"),
        registered_context="",
    )
    (run_directory / "scene_002_video_prompt.txt").write_text(
        prompt,
        encoding="utf-8",
    )
    diagnostics_path = run_directory / "scene_002_generation.json"
    diagnostics_path.write_text(
        json.dumps(
            {
                "scene_id": "SECOND",
                "model": pipeline._selected_video_model("runway"),
                "video_prompt": prompt,
                "continuity_boundary": {
                    "reference_frame_sha256": pipeline._sha256_file(
                        run_directory / "scene_002_first_frame.png"
                    )
                },
            }
        ),
        encoding="utf-8",
    )
    manifest["scenes"]["SECOND"]["video_prompt"] = prompt
    manifest["scenes"]["SECOND"]["diagnostics_path"] = str(diagnostics_path)
    manifest["registered_scene_contexts"] = {
        "OPENING": "",
        "SECOND": "",
    }
    pipeline._write_run_manifest(manifest_path, manifest)
    registry = AssetRegistry(tmp_path / "asset_registry.json")
    backend_registry = BackendRegistry(
        [
            BackendCapabilities(
                backend_id="ffmpeg",
                backend_type="video",
                features=frozenset({"video.render", "video.local_fallback"}),
                supported_output_formats=(".mp4",),
            ),
            BackendCapabilities(
                backend_id="runway",
                backend_type="video",
                features=frozenset(
                    {"video.render", "video.image_to_video", "video.first_frame"}
                ),
                supported_output_formats=(".mp4",),
            ),
        ]
    )
    submitted_calls = []
    image_hash = pipeline._sha256_file(
        run_directory / "scene_002_first_frame.png"
    )

    def fake_generate_video(**kwargs):
        submitted_calls.append(kwargs)
        output_path = Path(kwargs["output_path"])
        output_path.write_bytes(b"resumed video")
        kwargs["on_generation_result"](
            VideoGenerationResult(
                video_path=output_path,
                provider="runway",
                generation_id="task-123",
                duration_seconds=kwargs["duration_seconds"],
            ),
            Path(kwargs["image_path"]),
        )
        return str(output_path)

    monkeypatch.setattr(pipeline, "create_backend_registry", lambda **_: backend_registry)
    monkeypatch.setattr(pipeline, "_token_count", lambda value: len(value.split()))
    monkeypatch.setattr(
        pipeline,
        "_image_prompt_limit",
        lambda: (10000, "characters"),
    )
    monkeypatch.setattr(
        "app.assets.registry.AssetRegistry",
        lambda path=None: registry,
    )
    monkeypatch.setattr(
        pipeline,
        "generate_scene_image",
        lambda **_: (_ for _ in ()).throw(
            AssertionError("Resuming a video task must not regenerate an image.")
        ),
    )
    monkeypatch.setattr(pipeline, "generate_scene_video", fake_generate_video)
    monkeypatch.setattr(
        pipeline,
        "probe_video",
        lambda _: VideoInfo(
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
        ),
    )
    monkeypatch.setattr(
        pipeline,
        "concatenate_clips",
        lambda **kwargs: Path(kwargs["output_path"]).write_bytes(
            b"resumed final video"
        ),
    )
    paid_request_checks = []

    final_video = pipeline.generate_video_from_storyboard(
        storyboard,
        resume_run_dir=run_directory,
        before_paid_request=lambda *args: paid_request_checks.append(args),
    )

    assert final_video.read_bytes() == b"resumed final video"
    assert len(submitted_calls) == 1
    assert paid_request_checks == [("SECOND", "runway", "video", False)]
    assert pipeline._sha256_file(
        run_directory / "scene_002_first_frame.png"
    ) == image_hash
    assert json.loads(task_state_path.read_text(encoding="utf-8"))["task_id"] == (
        "task-123"
    )
