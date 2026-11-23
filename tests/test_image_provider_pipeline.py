import json
from pathlib import Path

import pytest
from PIL import Image

import app.assets.image_generator as image_generator
from app.video import pipeline
from tests.genre_fixtures import genre_storyboard, machine_animation_storyboard
from tests.test_genre_strategies import GENRES


def _use_grok_image_provider(monkeypatch):
    monkeypatch.setattr(pipeline, "IMAGE_PROVIDER", "grok")
    monkeypatch.setattr(image_generator, "IMAGE_PROVIDER", "grok")


def test_grok_initial_image_requires_approval_before_provider_call(
    monkeypatch,
    tmp_path,
):
    _use_grok_image_provider(monkeypatch)
    calls = []

    def generate_image(**kwargs):
        calls.append(kwargs)
        pytest.fail("No paid image request may occur without approval.")

    monkeypatch.setattr(pipeline, "generate_scene_image", generate_image)
    storyboard = machine_animation_storyboard("conveyor")

    with pytest.raises(pipeline.ImageGenerationApprovalRequired):
        pipeline.generate_video_from_storyboard(
            storyboard,
            output_dir=tmp_path,
            run_id="grok-approval-required",
        )

    run_directory = tmp_path / "grok-approval-required"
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
    assert calls == []
    assert (run_directory / "scene_001_image_prompt.txt").is_file()
    assert diagnostics["image_generation_approval_status"] == (
        "approval_required"
    )
    assert manifest["scenes"][storyboard.scenes[0].id]["status"] == (
        "image_generation_approval_required"
    )


def test_rejected_grok_image_approval_stops_before_request(
    monkeypatch,
    tmp_path,
):
    _use_grok_image_provider(monkeypatch)
    calls = []
    storyboard = genre_storyboard("motion_graphics")

    monkeypatch.setattr(
        pipeline,
        "generate_scene_image",
        lambda **kwargs: calls.append(kwargs),
    )
    with pytest.raises(pipeline.ImageGenerationApprovalDeclined):
        pipeline.generate_video_from_storyboard(
            storyboard,
            output_dir=tmp_path,
            run_id="grok-approval-declined",
            image_generation_approval_callback=lambda *_args: False,
        )

    run_directory = tmp_path / "grok-approval-declined"
    diagnostics = json.loads(
        (run_directory / "scene_001_generation.json").read_text(
            encoding="utf-8"
        )
    )
    assert calls == []
    assert diagnostics["image_generation_approval_status"] == "declined"
    assert "no Runway image request was made" in diagnostics["error"]


def test_grok_unsupported_image_ratio_fails_preflight_locally(monkeypatch):
    _use_grok_image_provider(monkeypatch)
    storyboard = genre_storyboard("machine_animation")
    storyboard.project.aspect_ratio = "21:9"

    with pytest.raises(pipeline.PreflightValidationError) as error:
        pipeline.preflight_storyboard(storyboard)

    assert any(
        "aspect ratio" in message.lower()
        and "does not support" in message.lower()
        for message in error.value.other_errors
    )


def test_grok_preflight_does_not_load_stable_diffusion_tokenizer(
    monkeypatch,
):
    _use_grok_image_provider(monkeypatch)
    monkeypatch.setattr(
        image_generator.TOKENIZER,
        "_load",
        lambda: pytest.fail("Grok preflight must not load the CLIP tokenizer."),
    )

    report = pipeline.preflight_storyboard(
        genre_storyboard("machine_animation")
    )

    assert report.image_prompt_diagnostics[0][
        "image_prompt_counting_unit"
    ] == "UTF-16 code units"


def test_approved_grok_image_request_records_metadata_and_hash(
    monkeypatch,
    tmp_path,
):
    _use_grok_image_provider(monkeypatch)
    storyboard = machine_animation_storyboard("conveyor")
    generator_calls = []
    approval_parameters = []

    def generate_image(**kwargs):
        generator_calls.append(kwargs)
        Image.new("RGB", (1280, 720), (1, 2, 3)).save(kwargs["output_path"])
        metadata_path = Path(kwargs["metadata_path"])
        metadata_path.write_text(
            json.dumps(
                {
                    "provider": "runway",
                    "model": "grok_imagine_image_2",
                    "task_id": "image-task-approved",
                    "estimated_cost_credits": 8,
                    "final_cost_credits": 7,
                    "request_parameters": {
                        "model": "grok_imagine_image_2",
                        "ratio": "1280:720",
                        "quality": "medium",
                    },
                }
            ),
            encoding="utf-8",
        )

    monkeypatch.setattr(pipeline, "generate_scene_image", generate_image)

    def approve_image(_scene, _prompt, _path, request_parameters):
        approval_parameters.append(request_parameters)
        return True

    with pytest.raises(pipeline.ImageReviewDeclined):
        pipeline.generate_video_from_storyboard(
            storyboard,
            output_dir=tmp_path,
            run_id="grok-approved",
            image_generation_approval_callback=approve_image,
            initial_image_approval_callback=lambda *_args: False,
        )

    run_directory = tmp_path / "grok-approved"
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
    scene_manifest = manifest["scenes"][storyboard.scenes[0].id]
    assert len(generator_calls) == 1
    assert approval_parameters[0]["model"] == "grok_imagine_image_2"
    assert approval_parameters[0]["ratio"] == "1280:720"
    assert approval_parameters[0]["quality"] == "medium"
    assert approval_parameters[0]["promptText"] == (
        run_directory / "scene_001_image_prompt.txt"
    ).read_text(encoding="utf-8")
    assert diagnostics["image_generation_approval_status"] == "approved"
    assert diagnostics["image_provider_generation_id"] == (
        "image-task-approved"
    )
    assert scene_manifest["image_provider_task_id"] == "image-task-approved"
    assert scene_manifest["image_estimated_cost_credits"] == 8
    assert scene_manifest["image_final_cost_credits"] == 7
    assert scene_manifest["first_frame_image_sha256"]
    assert (run_directory / "scene_001_first_frame.png").is_file()


def test_image_only_mode_generates_one_image_and_never_calls_video(
    monkeypatch,
    tmp_path,
):
    _use_grok_image_provider(monkeypatch)
    storyboard = machine_animation_storyboard("conveyor")
    first_scene = storyboard.scenes[0]
    second_scene = first_scene.model_copy(deep=True)
    second_scene.id = "CONVEYOR_SCENE_002"
    second_scene.previous_scene_id = first_scene.id
    second_scene.continuity.previous_scene_id = first_scene.id
    second_scene.continuity.required_start_state = (
        first_scene.continuity.ending_state
    )
    second_scene.continuity.ending_state = (
        "The conveyor has completed the second movement."
    )
    storyboard.scenes = [first_scene, second_scene]
    storyboard.project.duration_seconds = 10
    image_requests = []

    def generate_image(**kwargs):
        image_requests.append(kwargs)
        Image.new("RGB", (1280, 720), (1, 2, 3)).save(kwargs["output_path"])
        Path(kwargs["metadata_path"]).write_text(
            json.dumps(
                {
                    "provider": "runway",
                    "model": "grok_imagine_image_2",
                    "task_id": "image-only-task",
                    "estimated_cost_credits": 8,
                    "final_cost_credits": 8,
                    "request_parameters": {
                        "model": "grok_imagine_image_2",
                        "promptText": kwargs["prompt"],
                        "ratio": "1280:720",
                        "quality": "medium",
                        "outputCount": 1,
                    },
                }
            ),
            encoding="utf-8",
        )

    monkeypatch.setattr(pipeline, "generate_scene_image", generate_image)
    monkeypatch.setattr(
        pipeline,
        "generate_scene_video",
        lambda **_kwargs: pytest.fail(
            "Image-only mode must never invoke video generation."
        ),
    )
    monkeypatch.setattr(
        pipeline,
        "generate_scene_image_from_reference",
        lambda **_kwargs: pytest.fail(
            "Image-only mode must not generate later-scene images."
        ),
    )

    image_path = pipeline.generate_initial_image_only(
        storyboard,
        output_dir=tmp_path,
        run_id="initial-image-only",
        image_generation_approval_callback=(
            lambda _scene, _prompt, _path, params: (
                params["outputCount"] == 1
            )
        ),
    )

    run_directory = tmp_path / "initial-image-only"
    manifest = json.loads(
        (run_directory / "generation_manifest.json").read_text(
            encoding="utf-8"
        )
    )
    diagnostics = json.loads(
        (run_directory / "scene_001_generation.json").read_text(
            encoding="utf-8"
        )
    )
    assert len(image_requests) == 1
    assert image_requests[0]["output_path"] == str(image_path)
    assert image_path == run_directory / "scene_001.png"
    assert list(run_directory.glob("*.png")) == [image_path]
    assert manifest["operation"] == "initial_image_only"
    assert manifest["status"] == "initial_image_only_completed"
    assert len(manifest["scenes"]) == 1
    scene_manifest = manifest["scenes"][storyboard.scenes[0].id]
    assert scene_manifest["image_provider_task_id"] == "image-only-task"
    assert scene_manifest["image_provider_request_parameters"][
        "outputCount"
    ] == 1
    assert scene_manifest["first_frame_image_sha256"]
    assert diagnostics["status"] == "completed"
    assert diagnostics["image_dimensions"] == [1280, 720]
    assert not list(run_directory.glob("*.mp4"))


@pytest.mark.parametrize("genre", GENRES)
def test_grok_prompt_compiler_uses_api_limit_for_every_genre(
    monkeypatch,
    genre,
):
    _use_grok_image_provider(monkeypatch)
    storyboard = genre_storyboard(genre)
    storyboard.scenes[0].visual_description = (
        "Detailed visual state: " + "precise visible arrangement " * 28
    )

    compilation_diagnostics = {}
    prompt = image_generator.build_initial_scene_image_prompt(
        storyboard,
        storyboard.scenes[0],
        compilation_diagnostics,
    )
    report = pipeline.preflight_storyboard(genre_storyboard(genre))
    diagnostics = report.image_prompt_diagnostics[0]

    assert len(prompt.encode("utf-16-le")) // 2 <= 2500
    assert len(prompt.encode("utf-16-le")) // 2 > 75
    assert compilation_diagnostics["image_prompt_counting_unit"] == (
        "UTF-16 code units"
    )
    assert compilation_diagnostics["image_prompt_length_limit"] == 2500
    assert diagnostics["image_prompt_counting_unit"] == "UTF-16 code units"
    assert diagnostics["selected_prompt_sections"]


@pytest.mark.parametrize(
    ("task_status", "expected_run_status"),
    [
        ("SUCCEEDED", "initial_image_only_completed"),
        ("RUNNING", "image_generation_running"),
        ("PENDING", "image_generation_pending"),
        ("FAILED", "initial_image_generation_failed"),
    ],
)
def test_recover_runway_image_task_updates_existing_evidence(
    monkeypatch,
    tmp_path,
    task_status,
    expected_run_status,
):
    run_directory = tmp_path / "run-recovery"
    run_directory.mkdir()
    task_id = "existing-image-task"
    image_path = run_directory / "scene_001.png"
    scene_record = {
        "scene_id": "scene_001",
        "status": "image_generation_failed",
        "image_provider_task_id": task_id,
        "image_model": "grok_imagine_image_2",
        "scene_image_path": str(image_path),
        "image_estimated_cost_credits": 6,
        "image_final_cost_credits": None,
        "error": "Old local polling error",
    }
    manifest_path = run_directory / "generation_manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "operation": "initial_image_only",
                "status": "initial_image_generation_failed",
                "scenes": {"scene_001": scene_record},
            }
        ),
        encoding="utf-8",
    )
    metadata_path = run_directory / "scene_001_image_generation.json"
    metadata_path.write_text(
        json.dumps(
            {
                "model": "grok_imagine_image_2",
                "task_id": task_id,
                "status": "generation_failed",
                "estimated_cost_credits": 6,
                "final_cost_credits": None,
                "error": "Old local polling error",
                "request_parameters": {"ratio": "1280:720"},
            }
        ),
        encoding="utf-8",
    )
    diagnostics_path = run_directory / "scene_001_generation.json"
    diagnostics_path.write_text("{}", encoding="utf-8")
    provider_calls = []
    failure = "Task creation timed out" if task_status == "FAILED" else None

    class FakeProvider:
        def __init__(self, **kwargs):
            assert kwargs["model"] == "grok_imagine_image_2"

        def recover_task(self, *, task_id, output_path):
            provider_calls.append((task_id, output_path))
            if task_status == "SUCCEEDED":
                Image.new("RGB", (1280, 720), (1, 2, 3)).save(output_path)
            result = {
                "task_id": task_id,
                "status": task_status,
                "estimated_cost_credits": None,
                "final_cost_credits": 6,
            }
            if failure is not None:
                result["failure"] = failure
            return result

    monkeypatch.setattr(pipeline, "RUNWAY_API_SECRET", "test-secret")
    monkeypatch.setattr(
        "app.assets.runway_image_provider.RunwayImageGenerationProvider",
        FakeProvider,
    )

    result = pipeline.recover_runway_image_task(run_directory, task_id)

    updated_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    updated_scene = updated_manifest["scenes"]["scene_001"]
    updated_metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    assert provider_calls == [(task_id, image_path)]
    assert result["task_id"] == task_id
    assert updated_manifest["status"] == expected_run_status
    assert updated_scene["image_provider_task_id"] == task_id
    assert updated_scene["image_estimated_cost_credits"] == 6
    assert updated_scene["image_final_cost_credits"] == 6
    assert updated_metadata["estimated_cost_credits"] == 6
    assert updated_metadata["final_cost_credits"] == 6
    assert updated_metadata["initial_generation_error"] == (
        "Old local polling error"
    )
    assert image_path.is_file() is (task_status == "SUCCEEDED")
    if task_status == "SUCCEEDED":
        assert updated_scene["first_frame_image_sha256"]
        assert updated_scene["image_dimensions"] == [1280, 720]
    if task_status == "FAILED":
        assert updated_scene["image_provider_failure"] == failure


def test_recover_runway_image_task_rejects_unrecorded_task_id(tmp_path):
    run_directory = tmp_path / "run-recovery"
    run_directory.mkdir()
    (run_directory / "generation_manifest.json").write_text(
        json.dumps(
            {
                "operation": "initial_image_only",
                "scenes": {
                    "scene_001": {
                        "scene_id": "scene_001",
                        "image_provider_task_id": "recorded-task",
                    }
                },
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="not recorded"):
        pipeline.recover_runway_image_task(run_directory, "other-task")
