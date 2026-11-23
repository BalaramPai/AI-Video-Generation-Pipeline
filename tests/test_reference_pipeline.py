import json
from fractions import Fraction
from pathlib import Path

from PIL import Image

from app.storyboard.io import parse_storyboard_json
from app.video import pipeline, reference_pipeline
from app.video.backends.base import (
    BackendCapabilities,
    BackendExecutionResult,
)
from app.video.backends.registry import BackendRegistry
from app.video.composer import VideoInfo


def _storyboard():
    return parse_storyboard_json(
        json.dumps(
            {
                "project": {
                    "title": "Simple scene",
                    "description": "A generic scene for reference testing.",
                    "duration_seconds": 5,
                    "aspect_ratio": "16:9",
                    "visual_style": "Clean neutral 3D.",
                },
                "characters": [],
                "locations": [
                    {
                        "id": "STUDIO",
                        "name": "Studio",
                        "description": "A neutral studio.",
                        "lighting": "Even lighting",
                        "visual_style": "Clean neutral 3D.",
                    }
                ],
                "props": [],
                "scenes": [
                    {
                        "id": "SCENE_001",
                        "previous_scene_id": None,
                        "duration_seconds": 5,
                        "location_id": "STUDIO",
                        "character_ids": [],
                        "prop_ids": [],
                        "action": "A sphere moves across the studio.",
                        "visual_description": "One sphere is centered.",
                        "camera": {
                            "shot_type": "Wide",
                            "angle": "Front",
                            "movement": "Locked",
                        },
                        "continuity": {
                            "character_state": "No characters.",
                            "environment_state": "The studio is unchanged.",
                            "required_start_state": "The sphere is on the left.",
                            "ending_state": "The sphere is on the right.",
                        },
                    }
                ],
            }
        )
    )


def test_scene_references_are_prepared_approved_and_reused_offline(
    monkeypatch,
    tmp_path,
):
    storyboard = _storyboard()
    monkeypatch.setattr(reference_pipeline, "IMAGE_PROVIDER", "stable_diffusion")
    monkeypatch.setattr(pipeline, "IMAGE_PROVIDER", "stable_diffusion")
    monkeypatch.setattr(pipeline, "VIDEO_PROVIDER", "runway")
    monkeypatch.setattr(pipeline, "RUNWAY_MODEL", "grok_imagine_1_5")

    def fake_generate_image(**kwargs):
        Image.new("RGB", (768, 432), (15, 25, 35)).save(kwargs["output_path"])

    monkeypatch.setattr(
        reference_pipeline,
        "generate_scene_image",
        fake_generate_image,
    )
    reference_run = reference_pipeline.prepare_scene_reference_run(
        storyboard,
        output_dir=tmp_path,
        run_id="scene-references",
        image_review_callback=lambda _scene, _path: True,
    )
    approved = reference_pipeline.load_approved_scene_references(
        storyboard,
        reference_run,
    )
    assert approved["SCENE_001"]["approval_status"] == "approved"
    assert (reference_run / "scene_reference_contact_sheet.png").is_file()

    generated_video_calls = []

    def fake_generate_video(**kwargs):
        generated_video_calls.append(kwargs)
        Path(kwargs["output_path"]).write_bytes(b"raw video")
        return kwargs["output_path"]

    monkeypatch.setattr(
        pipeline,
        "generate_scene_image",
        lambda **_kwargs: (_ for _ in ()).throw(
            AssertionError("Scene-reference generation must not regenerate images.")
        ),
    )
    monkeypatch.setattr(
        pipeline,
        "generate_scene_video",
        fake_generate_video,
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
    monkeypatch.setattr(pipeline, "probe_video", lambda _path: video_info)
    monkeypatch.setattr(
        pipeline,
        "normalize_video_clip",
        lambda _source, output, **_kwargs: Path(output).write_bytes(
            b"normalized video"
        ),
    )
    monkeypatch.setattr(
        pipeline,
        "concatenate_clips",
        lambda **kwargs: Path(kwargs["output_path"]).write_bytes(
            b"final video"
        ),
    )

    output = pipeline.generate_video_from_storyboard(
        storyboard,
        output_dir=tmp_path,
        run_id="video-from-references",
        scene_reference_run_dir=reference_run,
    )

    assert output.is_file()
    assert len(generated_video_calls) == 1
    expected_hash = approved["SCENE_001"]["sha256"]
    assert (
        generated_video_calls[0]["image_path"]
        == str(tmp_path / "video-from-references" / "scene_001_first_frame.png")
    )
    assert pipeline._sha256_file(
        Path(generated_video_calls[0]["image_path"])
    ) == expected_hash
    manifest = json.loads(
        (output.parent / "generation_manifest.json").read_text(
            encoding="utf-8"
        )
    )
    scene_record = manifest["scenes"]["SCENE_001"]
    assert scene_record["image_provider"] == "scene_reference"
    assert scene_record["scene_reference"]["sha256"] == expected_hash


def test_scene_reference_preparation_can_render_with_blender(
    monkeypatch,
    tmp_path,
):
    storyboard = _storyboard()
    monkeypatch.setattr(reference_pipeline, "VIDEO_PROVIDER", "runway")
    registry = BackendRegistry(
        [
            BackendCapabilities(
                backend_id="runway",
                backend_type="video",
                features=frozenset({"video.render"}),
                supported_aspect_ratios=("16:9",),
                supported_output_formats=(".mp4",),
            ),
            BackendCapabilities(
                backend_id="image:blender",
                backend_type="image",
                features=frozenset(
                    {"image.render", "geometry.3d", "render.still"}
                ),
                supported_aspect_ratios=("16:9",),
                supported_output_formats=(".png",),
            ),
        ]
    )
    monkeypatch.setattr(
        reference_pipeline,
        "create_backend_registry",
        lambda **_: registry,
    )
    render_calls = []

    class MockBlenderBackend:
        def render(self, specification, output_path, *, output_type):
            render_calls.append((specification, output_type))
            Image.new("RGB", specification.resolution, (5, 15, 25)).save(
                output_path
            )
            return BackendExecutionResult(
                backend_id="blender",
                output_path=str(Path(output_path).resolve()),
                output_type=output_type,
                metadata={"frame_rate": specification.frame_rate},
            )

    monkeypatch.setattr(
        reference_pipeline,
        "BlenderBackend",
        MockBlenderBackend,
    )
    storyboard.genre_config["scene_planning"] = {
        "SCENE_001": {
            "reference_backend": "blender",
            "backend_configuration": {
                "blender": {
                    "objects": [{"name": "Sphere", "primitive": "uv_sphere"}]
                }
            },
        }
    }

    run_directory = reference_pipeline.prepare_scene_reference_run(
        storyboard,
        output_dir=tmp_path,
        run_id="blender-references",
        image_review_callback=lambda _scene, _path: True,
    )

    assert [kind for _, kind in render_calls] == ["still"]
    assert render_calls[0][0].scene_id == "SCENE_001"
    manifest = json.loads(
        (run_directory / "generation_manifest.json").read_text(
            encoding="utf-8"
        )
    )
    assert manifest["scene_reference_backends"]["SCENE_001"] == "image:blender"
    assert manifest["scenes"]["SCENE_001"]["provider"] == "image:blender"
    assert (run_directory / "scene_reference_contact_sheet.png").is_file()


def test_scene_reference_regeneration_preserves_versions_until_approval(
    monkeypatch,
    tmp_path,
):
    storyboard = _storyboard()
    monkeypatch.setattr(reference_pipeline, "IMAGE_PROVIDER", "stable_diffusion")
    monkeypatch.setattr(reference_pipeline, "VIDEO_PROVIDER", "runway")
    monkeypatch.setattr(
        reference_pipeline,
        "generate_scene_image",
        lambda **kwargs: Image.new(
            "RGB",
            (768, 432),
            (15, 25, 35),
        ).save(kwargs["output_path"]),
    )
    run_directory = reference_pipeline.prepare_scene_reference_run(
        storyboard,
        output_dir=tmp_path,
        run_id="reference-versions",
        image_review_callback=lambda _scene, _path: True,
    )
    initial = reference_pipeline.load_approved_scene_references(
        storyboard,
        run_directory,
    )["SCENE_001"]
    initial_bytes = Path(str(initial["path"])).read_bytes()

    imported_image = tmp_path / "replacement.jpg"
    Image.new("RGB", (768, 432), (90, 80, 70)).save(imported_image)
    pending = reference_pipeline.regenerate_scene_reference(
        storyboard,
        run_directory,
        "SCENE_001",
        imported_image_path=imported_image,
    )
    assert pending["version"] == 2
    assert pending["approval_status"] == "pending"
    assert Path(str(initial["path"])).read_bytes() == initial_bytes
    assert (
        reference_pipeline.load_approved_scene_references(
            storyboard,
            run_directory,
        )["SCENE_001"]["sha256"]
        == initial["sha256"]
    )

    review_result = reference_pipeline.review_scene_references(
        storyboard,
        run_directory,
        review_callback=lambda _scene, _path: True,
    )
    assert review_result == {"SCENE_001": "approved"}
    active = reference_pipeline.load_approved_scene_references(
        storyboard,
        run_directory,
    )["SCENE_001"]
    assert active["version"] == 2
    manifest = json.loads(
        (run_directory / "generation_manifest.json").read_text(
            encoding="utf-8"
        )
    )
    assert manifest["scenes"]["SCENE_001"]["reference_versions"][1][
        "approval_status"
    ] == "approved"
    assert manifest["contact_sheet_version"] == 2
    assert Path(manifest["contact_sheet"]["path"]).is_file()
    assert Path(str(initial["path"])).read_bytes() == initial_bytes


def test_scene_reference_preparation_imports_individual_images_without_api(
    monkeypatch,
    tmp_path,
):
    storyboard = _storyboard()
    source_image = tmp_path / "approved.jpg"
    Image.new("RGB", (768, 432), (25, 35, 45)).save(source_image)
    monkeypatch.setattr(reference_pipeline, "VIDEO_PROVIDER", "runway")
    monkeypatch.setattr(
        reference_pipeline,
        "create_backend_registry",
        lambda **_: BackendRegistry(
            [
                BackendCapabilities(
                    backend_id="runway",
                    backend_type="video",
                    features=frozenset({"video.render"}),
                    supported_aspect_ratios=("16:9",),
                    supported_output_formats=(".mp4",),
                )
            ]
        ),
    )
    monkeypatch.setattr(
        reference_pipeline,
        "generate_scene_image",
        lambda **_: (_ for _ in ()).throw(
            AssertionError("Imported references must not call an image API.")
        ),
    )

    run_directory = reference_pipeline.prepare_scene_reference_run(
        storyboard,
        output_dir=tmp_path,
        run_id="imported-references",
        imported_reference_images={"SCENE_001": source_image},
        image_review_callback=lambda _scene, _path: True,
    )

    imported_path = run_directory / "scene_001_reference.jpg"
    assert imported_path.is_file()
    references = reference_pipeline.load_approved_scene_references(
        storyboard,
        run_directory,
    )
    assert references["SCENE_001"]["source"] == "user_import"
    assert references["SCENE_001"]["sha256"] == pipeline._sha256_file(
        imported_path
    )
