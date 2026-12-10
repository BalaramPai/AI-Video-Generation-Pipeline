import json
from fractions import Fraction
from pathlib import Path

import pytest
from PIL import Image

from app.storyboard.io import parse_storyboard_json
from app.video import pipeline
from app.video.composer import VideoInfo
from app.video.providers import VideoGenerationResult
from tests.test_image_prompt import _circuit_storyboard
from tests.test_storyboard_io import _storyboard_data
from tests.genre_fixtures import machine_animation_storyboard


def test_generate_video_from_storyboard_runs_without_storyboard_generation(
    monkeypatch,
    tmp_path,
):
    storyboard = parse_storyboard_json(
        json.dumps(_storyboard_data())
    )
    storyboard.scenes[0].id = "OPENING_SCENE"
    calls = {}
    initial_prompt_builder = pipeline.build_initial_scene_image_prompt

    def capture_initial_prompt(storyboard, scene, **kwargs):
        calls["initial_prompt_scene_id"] = scene.id
        return initial_prompt_builder(storyboard, scene, **kwargs)

    def fake_generate_image(**kwargs):
        Image.new("RGB", (768, 432), (1, 2, 3)).save(kwargs["output_path"])
        calls["image_prompt"] = kwargs["prompt"]
        calls["image_negative_prompt"] = kwargs["negative_prompt"]
        calls["image_generation_metadata_path"] = kwargs["metadata_path"]

    def fake_generate_video(**kwargs):
        Path(kwargs["output_path"]).write_bytes(b"video")
        calls["video_prompt"] = kwargs["prompt"]
        calls["duration"] = kwargs["duration_seconds"]
        calls["target_frame_rate"] = kwargs["target_frame_rate"]
        calls["target_frame_count"] = kwargs["target_frame_count"]
        calls["normalize_output"] = kwargs["normalize_output"]
        kwargs["on_generation_result"](
            VideoGenerationResult(
                video_path=Path(kwargs["output_path"]),
                provider="runway",
                generation_id="video-task-123",
                duration_seconds=kwargs["duration_seconds"],
                metadata={
                    "estimated_cost_credits": 12.5,
                    "final_cost_credits": 11,
                },
            ),
            Path(kwargs["image_path"]),
        )
        return kwargs["output_path"]

    def fake_normalize(source, output, **kwargs):
        Path(output).write_bytes(b"normalized video")
        calls["normalization_source"] = source
        calls["normalized_frame_count"] = kwargs["target_frame_count"]
        calls["normalized_aspect_ratio"] = kwargs["target_aspect_ratio"]

    def fake_concatenate(**kwargs):
        Path(kwargs["output_path"]).write_bytes(b"final video")
        calls["join_durations"] = kwargs["scene_durations_seconds"]
        calls["join_frame_rate"] = kwargs["frame_rate"]

    monkeypatch.setattr(pipeline, "generate_scene_image", fake_generate_image)
    monkeypatch.setattr(
        pipeline,
        "build_initial_scene_image_prompt",
        capture_initial_prompt,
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
        "normalize_video_clip",
        fake_normalize,
    )
    monkeypatch.setattr(pipeline, "concatenate_clips", fake_concatenate)

    final_path = pipeline.generate_video_from_storyboard(
        storyboard,
        output_dir=tmp_path,
        run_id="single-scene",
    )
    run_directory = tmp_path / "single-scene"

    assert final_path == run_directory / "final_video.mp4"
    assert final_path.read_bytes() == b"final video"
    assert "engine" in calls["image_prompt"].lower()
    assert calls["image_negative_prompt"] == (
        pipeline.build_initial_scene_negative_prompt(
            storyboard,
            storyboard.scenes[0],
        )
    )
    assert calls["image_generation_metadata_path"] == (
        run_directory / "scene_001_image_generation.json"
    )
    assert "Subject lock" in calls["video_prompt"]
    assert calls["duration"] == 5
    assert calls["target_frame_rate"] is None
    assert calls["target_frame_count"] is None
    assert calls["normalize_output"] is False
    assert (
        run_directory.joinpath("scene_001_video_prompt.txt").read_text(
            encoding="utf-8"
        )
        == calls["video_prompt"]
    )
    assert (
        run_directory.joinpath("scene_001_image_prompt.txt").read_text(
            encoding="utf-8"
        )
        == calls["image_prompt"]
    )
    assert calls["normalization_source"] == str(run_directory / "scene_001.mp4")
    assert calls["normalized_frame_count"] == 120
    assert calls["normalized_aspect_ratio"] == "16:9"
    assert calls["join_durations"] == [5]
    assert calls["join_frame_rate"] == Fraction(24, 1)
    manifest = json.loads(
        (run_directory / "generation_manifest.json").read_text(
            encoding="utf-8"
        )
    )
    assert manifest["scenes"]["OPENING_SCENE"][
        "video_estimated_cost_credits"
    ] == 12.5
    assert manifest["scenes"]["OPENING_SCENE"][
        "video_final_cost_credits"
    ] == 11
    assert (run_directory / "scene_001_image_prompt.txt").is_file()
    assert (run_directory / "scene_001_video_prompt.txt").is_file()
    diagnostics = json.loads(
        (run_directory / "scene_001_generation.json").read_text(encoding="utf-8")
    )
    assert diagnostics["scene_id"] == "OPENING_SCENE"
    assert calls["initial_prompt_scene_id"] == "OPENING_SCENE"
    assert diagnostics["provider"] == pipeline.VIDEO_PROVIDER
    assert diagnostics["model"]
    assert diagnostics["image_prompt"]
    assert diagnostics["video_prompt"]
    assert diagnostics["generated_duration_seconds"] == "5"
    assert diagnostics["first_frame_image_path"] == str(
        run_directory / "scene_001_first_frame.png"
    )
    assert diagnostics["first_frame_image_sha256"] == (
        pipeline._sha256_file(run_directory / "scene_001_first_frame.png")
    )
    manifest = json.loads(
        (run_directory / "generation_manifest.json").read_text(
            encoding="utf-8"
        )
    )
    assert manifest["run_id"] == "single-scene"
    assert manifest["storyboard_snapshot"] == str(
        run_directory / "storyboard.json"
    )
    assert manifest["scenes"]["OPENING_SCENE"]["first_frame_image_sha256"] == (
        diagnostics["first_frame_image_sha256"]
    )
    assert manifest["final_composition"]["path"] == str(final_path)
    first_frame = run_directory / "scene_001_first_frame.png"
    first_frame_bytes = first_frame.read_bytes()
    second_path = pipeline.generate_video_from_storyboard(
        storyboard,
        output_dir=tmp_path,
        run_id="second-scene-run",
    )
    assert second_path.parent != run_directory
    assert first_frame.read_bytes() == first_frame_bytes
    with pytest.raises(FileExistsError, match="will not be overwritten"):
        pipeline.generate_video_from_storyboard(
            storyboard,
            output_dir=tmp_path,
            run_id="single-scene",
        )
    assert diagnostics["audio_generation"] == (
        "not supported by this video pipeline"
    )


def test_resume_run_skips_completed_scenes_and_preserves_evidence(
    monkeypatch,
    tmp_path,
):
    data = _storyboard_data()
    first_scene = data["scenes"][0]
    second_scene = json.loads(json.dumps(first_scene))
    second_scene["id"] = "SCENE_002"
    second_scene["previous_scene_id"] = first_scene["id"]
    second_scene["continuity"]["previous_scene_id"] = first_scene["id"]
    second_scene["continuity"]["required_start_state"] = (
        first_scene["continuity"]["ending_state"]
    )
    second_scene["continuity"]["ending_state"] = (
        "The engine cover remains open."
    )
    data["scenes"] = [first_scene, second_scene]
    data["project"]["duration_seconds"] = 10
    storyboard = parse_storyboard_json(json.dumps(data))

    monkeypatch.setattr(pipeline, "VIDEO_PROVIDER", "runway")
    monkeypatch.setattr(pipeline, "RUNWAY_MODEL", "grok_imagine_1_5")
    monkeypatch.setattr(pipeline, "IMAGE_PROVIDER", "grok")
    monkeypatch.setattr(
        "app.assets.image_generator.IMAGE_PROVIDER",
        "grok",
    )
    monkeypatch.setattr(
        pipeline,
        "CONTINUITY_IMAGE_MODE",
        "previous_frame",
    )

    run_directory = tmp_path / "existing-run"
    run_directory.mkdir()
    snapshot_path = run_directory / "storyboard.json"
    snapshot_path.write_text(
        storyboard.model_dump_json(indent=2),
        encoding="utf-8",
    )
    first_clip = run_directory / "scene_001.mp4"
    first_clip.write_bytes(b"completed scene one")
    first_diagnostics = run_directory / "scene_001_generation.json"
    first_diagnostics.write_bytes(b"preserved diagnostics")
    preflight = pipeline.preflight_storyboard(storyboard)
    resumed_prompt = pipeline._build_motion_prompt(
        storyboard,
        storyboard.scenes[1],
        provider_name="ffmpeg",
        model_name="local-ffmpeg",
    )
    next_prompt_path = run_directory / "scene_002_video_prompt.txt"
    next_prompt_path.write_text(
        resumed_prompt,
        encoding="utf-8",
    )
    preserved_scene_record = {
        "scene_id": first_scene["id"],
        "status": "completed",
        "provider_task_id": "preserved-task-id",
        "first_frame_image_sha256": "preserved-image-hash",
        "returned_video_clip": str(first_clip),
        "video_clip_sha256": pipeline._sha256_file(first_clip),
    }
    manifest_path = run_directory / "generation_manifest.json"
    pipeline._write_run_manifest(
        manifest_path,
        {
            "schema_version": 1,
            "run_id": run_directory.name,
            "provider": "runway",
            "model": "grok_imagine_1_5",
            "storyboard_snapshot": str(snapshot_path),
            "storyboard_sha256": pipeline._sha256_file(snapshot_path),
            "scenes": {first_scene["id"]: preserved_scene_record},
            "final_composition": None,
        },
    )

    video_calls = []
    concatenation = {}

    def fake_extract_last_frames(*, video_path, output_dir):
        assert Path(video_path) == first_clip
        frame_directory = Path(output_dir)
        frame_directory.mkdir(parents=True, exist_ok=True)
        frame_path = frame_directory / "frame_000119.png"
        Image.new("RGB", (768, 432), (1, 2, 3)).save(frame_path)
        return [str(frame_path)]

    def fake_generate_video(**kwargs):
        video_calls.append(kwargs)
        Path(kwargs["output_path"]).write_bytes(b"completed scene two")
        return kwargs["output_path"]

    def fake_concatenate(**kwargs):
        concatenation.update(kwargs)
        Path(kwargs["output_path"]).write_bytes(b"final video")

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
    monkeypatch.setattr(pipeline, "probe_video", lambda _path: video_info)
    monkeypatch.setattr(pipeline, "extract_last_frames", fake_extract_last_frames)
    monkeypatch.setattr(
        pipeline,
        "build_continuity_reference",
        lambda frames: tuple(frames),
    )
    monkeypatch.setattr(pipeline, "generate_scene_video", fake_generate_video)
    monkeypatch.setattr(pipeline, "concatenate_clips", fake_concatenate)
    monkeypatch.setattr(
        pipeline,
        "generate_scene_image",
        lambda **_kwargs: pytest.fail(
            "Resume must not regenerate a completed scene image."
        ),
    )

    final_path = pipeline.generate_video_from_storyboard(
        storyboard,
        resume_run_dir=run_directory,
        backend_overrides={"SCENE_002": "ffmpeg"},
    )

    assert len(video_calls) == 1
    assert video_calls[0]["output_path"] == str(
        run_directory / "scene_002.mp4"
    )
    assert video_calls[0]["provider_name"] == "ffmpeg"
    assert video_calls[0]["target_frame_count"] == 120
    assert Path(video_calls[0]["image_path"]).is_file()
    assert final_path == run_directory / "final_video.mp4"
    assert concatenation["clip_paths"] == [
        str(first_clip),
        str(run_directory / "scene_002.mp4"),
    ]
    assert first_clip.read_bytes() == b"completed scene one"
    assert first_diagnostics.read_bytes() == b"preserved diagnostics"
    assert next_prompt_path.read_text(encoding="utf-8") == (
        resumed_prompt
    )
    updated_manifest = json.loads(
        manifest_path.read_text(encoding="utf-8")
    )
    assert updated_manifest["scenes"][first_scene["id"]] == (
        preserved_scene_record
    )
    assert updated_manifest["scenes"]["SCENE_002"]["status"] == "completed"
    assert updated_manifest["scenes"]["SCENE_002"]["provider"] == "ffmpeg"
    assert updated_manifest["status"] == "completed"


def test_motion_prompt_preserves_required_scene_content_before_optional_style(
    monkeypatch,
):
    storyboard = _circuit_storyboard()
    storyboard.project.visual_style = "educational style " * 300
    scene = storyboard.scenes[0]
    scene.camera.lens = "35mm natural perspective"
    monkeypatch.setattr(pipeline, "VIDEO_PROVIDER", "runway")
    monkeypatch.setattr(pipeline, "RUNWAY_MODEL", "gen4.5")

    prompt = pipeline._build_motion_prompt(storyboard, scene)

    assert scene.continuity.required_start_state in prompt
    assert scene.action in prompt
    assert scene.continuity.ending_state in prompt
    assert scene.visual_description in prompt
    assert scene.camera.shot_type in prompt
    assert scene.camera.lens in prompt
    assert len(prompt.encode("utf-16-le")) // 2 <= 1000
    assert "educational style educational style" not in prompt


def test_motion_prompt_fails_instead_of_truncating_required_action(
    monkeypatch,
):
    storyboard = _circuit_storyboard()
    scene = storyboard.scenes[0]
    scene.action = "perform " + "critical action " * 300
    scene.negative_prompt = (
        "No camera movement; no cuts; no extra filters."
    )
    monkeypatch.setattr(pipeline, "VIDEO_PROVIDER", "runway")
    with pytest.raises(
        ValueError,
        match="Required Runway motion details exceed the provider limit",
    ):
        pipeline._build_motion_prompt(storyboard, scene)


def test_grok_prompt_compiler_uses_its_verified_model_limit(monkeypatch):
    storyboard = _circuit_storyboard()
    scene = storyboard.scenes[0]
    scene.action = "Continue the movement " * 70
    monkeypatch.setattr(pipeline, "VIDEO_PROVIDER", "runway")
    monkeypatch.setattr(pipeline, "RUNWAY_MODEL", "grok_imagine_1_5")

    prompt = pipeline._build_motion_prompt(storyboard, scene)

    assert scene.action in prompt
    assert len(prompt.encode("utf-16-le")) // 2 <= 2500
    assert len(prompt.encode("utf-16-le")) // 2 > 1000


def test_motion_prompt_preserves_complete_core_and_priority_negatives(
    monkeypatch,
    caplog,
):
    storyboard = _circuit_storyboard()
    scene = storyboard.scenes[0]
    scene.negative_prompt = (
        "No camera cuts; no reverse flow; no extra switches; no text."
    )
    scene.blocking = (
        "Keep the battery, wire, switch, and bulb visible together in a "
        "left-to-right layout."
    )
    scene.visual_description = "Detailed visual context " * 250
    monkeypatch.setattr(pipeline, "VIDEO_PROVIDER", "runway")
    monkeypatch.setattr(pipeline, "RUNWAY_MODEL", "gen4.5")
    caplog.set_level("INFO", logger="app.video.pipeline")

    prompt = pipeline._build_motion_prompt(storyboard, scene)

    assert len(prompt.encode("utf-16-le")) // 2 <= 1000
    assert scene.continuity.required_start_state in prompt
    assert scene.action in prompt
    assert scene.continuity.ending_state in prompt
    assert scene.camera.movement in prompt
    assert "visible together in a left-to-right layout" in prompt.lower()
    assert "Props: Battery; Red wire; Switch; Bulb." in prompt
    assert "No extra or duplicate props." in prompt
    assert "No camera cuts" in prompt
    assert "no reverse flow" in prompt
    assert any(
        record.message == "Optional Runway prompt context omitted to preserve "
        "required subject, action, state, and camera details"
        for record in caplog.records
    )


@pytest.mark.parametrize(
    "continuity_mode",
    ["previous_frame", "img2img"],
)
def test_later_scenes_use_verified_predecessor_video_frame_end_to_end(
    monkeypatch,
    tmp_path,
    continuity_mode,
):
    storyboard = _circuit_storyboard()
    storyboard.project.duration_seconds = 15
    scene_three = storyboard.scenes[1].model_copy(deep=True)
    scene_three.id = "SCENE_003"
    scene_three.previous_scene_id = "SCENE_002"
    scene_three.continuity.previous_scene_id = "SCENE_002"
    scene_three.continuity.required_start_state = (
        "The switch remains closed and the bulb remains lit."
    )
    scene_three.continuity.ending_state = (
        "The circuit remains closed and the bulb remains lit."
    )
    scene_three.continuity.character_state = (
        "The switch is closed and the bulb is lit."
    )
    storyboard.scenes.append(scene_three)
    extracted_sources = []
    img2img_handoffs = []
    img2img_strengths = []
    video_first_frames = []

    def fake_generate_image(**kwargs):
        Image.new("RGB", (32, 18), (1, 1, 1)).save(kwargs["output_path"])

    def fake_extract_last_frames(video_path, output_dir, frame_count=5):
        source = Path(video_path)
        assert source.read_bytes().startswith(b"normalized:")
        extracted_sources.append(source)
        output = Path(output_dir)
        output.mkdir(parents=True, exist_ok=True)
        reference = output / "frame_000119.png"
        color = (len(extracted_sources), 10, 20)
        Image.new("RGB", (32, 18), color).save(reference)
        return [str(reference)]

    def fake_generate_from_reference(**kwargs):
        reference = Path(kwargs["reference_image_path"])
        img2img_strengths.append(kwargs["strength"])
        with Image.open(reference) as image:
            image.load()
            img2img_handoffs.append((reference, image.getpixel((0, 0))))
        Image.new(
            "RGB",
            (32, 18),
            (20 + len(img2img_handoffs), 30, 40),
        ).save(kwargs["output_path"])
        return kwargs["output_path"]

    def fake_generate_video(**kwargs):
        image_path = Path(kwargs["image_path"])
        with Image.open(image_path) as image:
            image.load()
            video_first_frames.append(
                (image_path, image.getpixel((0, 0)))
            )
        output_path = Path(kwargs["output_path"])
        output_path.write_bytes(
            f"normalized:{output_path.stem}".encode("utf-8")
        )
        kwargs["on_generation_result"](
            VideoGenerationResult(
                video_path=output_path,
                provider="runway",
                generation_id=f"task-{output_path.stem}",
                duration_seconds=5,
                metadata={"model": "gen4.5"},
            ),
            image_path,
        )
        return str(output_path)

    def fake_normalize(source, output, **kwargs):
        Path(output).write_bytes(b"normalized:scene_001")

    def fake_probe(_):
        return VideoInfo(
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

    def fake_concatenate(**kwargs):
        Path(kwargs["output_path"]).write_bytes(b"final")

    monkeypatch.setattr(pipeline, "VIDEO_PROVIDER", "runway")
    monkeypatch.setattr(
        pipeline,
        "CONTINUITY_IMAGE_MODE",
        continuity_mode,
    )
    monkeypatch.setattr(pipeline, "generate_scene_image", fake_generate_image)
    monkeypatch.setattr(
        pipeline,
        "generate_scene_image_from_reference",
        fake_generate_from_reference,
    )
    monkeypatch.setattr(
        pipeline,
        "extract_last_frames",
        fake_extract_last_frames,
    )
    monkeypatch.setattr(
        pipeline,
        "generate_scene_video",
        fake_generate_video,
    )
    monkeypatch.setattr(pipeline, "probe_video", fake_probe)
    monkeypatch.setattr(
        pipeline,
        "normalize_video_clip",
        fake_normalize,
    )
    monkeypatch.setattr(pipeline, "concatenate_clips", fake_concatenate)

    final_path = pipeline.generate_video_from_storyboard(
        storyboard,
        output_dir=tmp_path,
        run_id=f"continuity-{continuity_mode}",
    )
    run_directory = tmp_path / f"continuity-{continuity_mode}"

    scene_one_video = run_directory / "scene_001.mp4"
    scene_two_video = run_directory / "scene_002.mp4"
    assert extracted_sources == [scene_one_video, scene_two_video]
    assert [path.read_bytes() for path in extracted_sources] == [
        b"normalized:scene_001",
        b"normalized:scene_002",
    ]
    if continuity_mode == "img2img":
        assert [pixel for _, pixel in img2img_handoffs] == [
            (1, 10, 20),
            (2, 10, 20),
        ]
        assert [path for path, _ in img2img_handoffs] == [
            run_directory / "scene_002_previous_scene_end_frame.png",
            run_directory / "scene_003_previous_scene_end_frame.png",
        ]
    else:
        assert img2img_handoffs == []
    assert [path for path, _ in video_first_frames] == [
        run_directory / "scene_001_first_frame.png",
        run_directory / "scene_002_first_frame.png",
        run_directory / "scene_003_first_frame.png",
    ]
    expected_later_pixels = (
        ((21, 30, 40), (22, 30, 40))
        if continuity_mode == "img2img"
        else ((1, 10, 20), (2, 10, 20))
    )
    assert [pixel for _, pixel in video_first_frames] == [
        (1, 1, 1),
        *expected_later_pixels,
    ]
    assert img2img_strengths == (
        [pipeline.IMAGE_TO_IMAGE_STRENGTH] * 2
        if continuity_mode == "img2img"
        else []
    )
    scene_two_diagnostics = json.loads(
        (run_directory / "scene_002_generation.json").read_text(encoding="utf-8")
    )
    assert scene_two_diagnostics["video_reference_images_submitted"] == []
    assert scene_two_diagnostics["reference_source_video_path"] == str(
        scene_one_video
    )
    assert scene_two_diagnostics["reference_frame_used_for_img2img"] == (
        str(run_directory / "scene_002_previous_scene_end_frame.png")
        if continuity_mode == "img2img"
        else None
    )
    assert scene_two_diagnostics["continuity_image_generation_mode"] == (
        continuity_mode
    )
    assert scene_two_diagnostics["image_prompt_applied"] is (
        continuity_mode == "img2img"
    )
    assert scene_two_diagnostics["first_frame_image_path"] == str(
        run_directory / "scene_002_first_frame.png"
    )
    assert scene_two_diagnostics["provider_generation_id"] == (
        "task-scene_002"
    )
    boundary = scene_two_diagnostics["continuity_boundary"]
    assert boundary["status"] == "completed"
    assert boundary["previous_scene_id"] == "SCENE_001"
    assert boundary["next_scene_id"] == "SCENE_002"
    assert boundary["candidate_frames"] == [
        {
            "path": str(run_directory / "scene_001_end_frames" / "frame_000119.png"),
            "frame_index": 119,
            "timestamp_seconds": pytest.approx(119 / 24),
        }
    ]
    assert boundary["selected_frame"]["path"] == str(
        run_directory / "scene_001_end_frames" / "frame_000119.png"
    )
    assert boundary["selected_frame_archive_path"] == str(
        run_directory / "scene_002_previous_scene_end_frame.png"
    )
    assert boundary["selected_frame_produced_by_scene"] == "SCENE_001"
    assert boundary["source_video_frame_rate"] == "24"
    assert boundary["candidate_timestamp_basis"] == (
        "frame_index / normalized CFR frame rate"
    )
    assert boundary["img2img_input_path"] == (
        str(run_directory / "scene_002_previous_scene_end_frame.png")
        if continuity_mode == "img2img"
        else None
    )
    assert boundary["img2img_output_path"] == (
        str(run_directory / "scene_002.png")
        if continuity_mode == "img2img"
        else None
    )
    assert boundary["provider_input_image_path"] == str(
        run_directory / "scene_002_first_frame.png"
    )
    assert boundary["provider_input_image_sha256"] == pipeline._sha256_file(
        run_directory / "scene_002_first_frame.png"
    )
    assert boundary["provider_input_matches_reference"] is (
        continuity_mode == "previous_frame"
    )
    assert boundary["img2img_strength"] == (
        pipeline.IMAGE_TO_IMAGE_STRENGTH
        if continuity_mode == "img2img"
        else None
    )
    assert boundary["continuity_image_matches_reference"] is (
        continuity_mode == "previous_frame"
    )
    assert scene_two_diagnostics["video_prompt_character_count"] <= (
        scene_two_diagnostics["video_prompt_character_limit"]
    )
    assert scene_two_diagnostics["video_prompt_character_count_unit"] == (
        "UTF-16 code units"
    )
    assert scene_two_diagnostics["transition_strategy"] == "hard_cut"
    assert final_path.read_bytes() == b"final"


def test_declined_image_review_stops_before_video_generation(
    monkeypatch,
    tmp_path,
):
    storyboard = _circuit_storyboard()
    reviewed = []

    def fake_generate_image(**kwargs):
        Image.new("RGB", (32, 18), (1, 2, 3)).save(kwargs["output_path"])

    def review_image(scene, image_path):
        with Image.open(image_path) as image:
            image.verify()
        reviewed.append(scene.id)
        return False

    monkeypatch.setattr(pipeline, "generate_scene_image", fake_generate_image)
    monkeypatch.setattr(
        pipeline,
        "generate_scene_video",
        lambda **_kwargs: pytest.fail(
            "Video generation must not start after review is declined."
        ),
    )

    with pytest.raises(pipeline.ImageReviewDeclined):
        pipeline.generate_video_from_storyboard(
            storyboard,
            output_dir=tmp_path,
            image_review_callback=review_image,
            run_id="declined-image",
        )

    assert reviewed == ["SCENE_001"]
    run_directory = tmp_path / "declined-image"
    diagnostics = json.loads(
        (run_directory / "scene_001_generation.json").read_text(
            encoding="utf-8"
        )
    )
    assert diagnostics["image_review_status"] == "declined"
    assert diagnostics["error"] == (
        "Image review declined before video generation."
    )
    assert not (run_directory / "scene_001.mp4").exists()


def _two_scene_machine_storyboard():
    storyboard = machine_animation_storyboard("conveyor")
    first_scene = storyboard.scenes[0]
    second_scene = first_scene.model_copy(deep=True)
    second_scene.id = "CONVEYOR_SCENE_002"
    second_scene.previous_scene_id = first_scene.id
    second_scene.continuity.previous_scene_id = first_scene.id
    second_scene.continuity.required_start_state = (
        first_scene.continuity.ending_state
    )
    second_scene.action = "The box reaches the discharge chute."
    second_scene.continuity.ending_state = (
        "The box rests at the chute and the conveyor is stopped."
    )
    storyboard.scenes = [first_scene, second_scene]
    storyboard.project.duration_seconds = 10
    return storyboard


def test_machine_animation_requires_initial_image_approval(
    monkeypatch,
    tmp_path,
):
    storyboard = machine_animation_storyboard("conveyor")
    monkeypatch.setattr(
        pipeline,
        "generate_scene_image",
        lambda **kwargs: Image.new("RGB", (768, 432), (1, 2, 3)).save(
            kwargs["output_path"]
        ),
    )
    monkeypatch.setattr(
        pipeline,
        "generate_scene_video",
        lambda **_kwargs: pytest.fail(
            "Machine video generation must wait for explicit approval."
        ),
    )

    with pytest.raises(pipeline.ImageReviewRequired):
        pipeline.generate_video_from_storyboard(
            storyboard,
            output_dir=tmp_path,
            run_id="approval-required",
        )

    run_directory = tmp_path / "approval-required"
    diagnostics = json.loads(
        (run_directory / "scene_001_generation.json").read_text(
            encoding="utf-8"
        )
    )
    manifest = json.loads(
        (run_directory / "generation_manifest.json").read_text(
            encoding="utf-8"
        )
    )
    assert diagnostics["image_review_status"] == "approval_required"
    assert Path(diagnostics["first_frame_image_path"]).is_file()
    assert manifest["scenes"][storyboard.scenes[0].id]["status"] == (
        "image_approval_required"
    )
    assert not (run_directory / "scene_001.mp4").exists()


def test_rejected_machine_continuity_frame_stops_before_next_video(
    monkeypatch,
    tmp_path,
):
    storyboard = _two_scene_machine_storyboard()
    generated_scenes = []
    review_calls = []

    monkeypatch.setattr(
        pipeline,
        "VIDEO_PROVIDER",
        "runway",
    )
    monkeypatch.setattr(
        pipeline,
        "CONTINUITY_IMAGE_MODE",
        "previous_frame",
    )
    monkeypatch.setattr(
        pipeline,
        "generate_scene_image",
        lambda **kwargs: Image.new("RGB", (768, 432), (1, 2, 3)).save(
            kwargs["output_path"]
        ),
    )

    def generate_video(**kwargs):
        generated_scenes.append(Path(kwargs["output_path"]).stem)
        output = Path(kwargs["output_path"])
        output.write_bytes(b"clip")
        kwargs["on_generation_result"](
            VideoGenerationResult(
                video_path=output,
                provider="runway",
                generation_id=f"task-{output.stem}",
                duration_seconds=5,
                metadata={
                    "model": "gen4.5",
                    "request_parameters": {
                        "model": "gen4.5",
                        "duration": 5,
                    },
                },
            ),
            Path(kwargs["image_path"]),
        )
        return str(output)

    def extract_frame(video_path, output_dir, frame_count=5):
        del video_path, frame_count
        directory = Path(output_dir)
        directory.mkdir(parents=True, exist_ok=True)
        frame = directory / "frame_000119.png"
        Image.new("RGB", (768, 432), (4, 5, 6)).save(frame)
        return [str(frame)]

    def normalize(source, output, **kwargs):
        Path(output).write_bytes(Path(source).read_bytes())

    monkeypatch.setattr(pipeline, "generate_scene_video", generate_video)
    monkeypatch.setattr(pipeline, "extract_last_frames", extract_frame)
    monkeypatch.setattr(pipeline, "normalize_video_clip", normalize)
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

    def reject_frame(previous_scene, next_scene, image_path):
        review_calls.append(
            (previous_scene.id, next_scene.id, Path(image_path))
        )
        return False

    def approve_initial(scene, image_path):
        assert scene.id == storyboard.scenes[0].id
        assert Path(image_path).is_file()
        return True

    with pytest.raises(pipeline.ContinuityReviewDeclined):
        pipeline.generate_video_from_storyboard(
            storyboard,
            output_dir=tmp_path,
            initial_image_approval_callback=approve_initial,
            continuity_review_callback=reject_frame,
            run_id="continuity-rejected",
        )

    run_directory = tmp_path / "continuity-rejected"
    assert generated_scenes == ["scene_001"]
    assert len(review_calls) == 1
    previous_id, next_id, frame_path = review_calls[0]
    assert previous_id == storyboard.scenes[0].id
    assert next_id == storyboard.scenes[1].id
    assert frame_path == (
        run_directory / "scene_002_previous_scene_end_frame.png"
    )
    assert frame_path.is_file()
    diagnostics = json.loads(
        (run_directory / "scene_002_generation.json").read_text(
            encoding="utf-8"
        )
    )
    assert diagnostics["continuity_boundary"]["review_status"] == "rejected"
    assert diagnostics["continuity_boundary"][
        "selected_frame_produced_by_scene"
    ] == storyboard.scenes[0].id
    assert not (run_directory / "scene_002.mp4").exists()
