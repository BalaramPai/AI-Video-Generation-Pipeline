import hashlib
import json
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

from PIL import Image

from app.assets.annotations import AnnotationService
from app.assets import image_generator
from app.assets.models import RegisteredObject, VisualAnalysisResult
from app.assets.pipeline_assets import register_file_asset
from app.assets.registry import AssetRegistry
from app.storyboard.models import Camera, Continuity, Prop
from app.video import frame_sampling, validation
from app.video import pipeline
from app.video.backends.base import (
    BackendCapabilities,
    BackendExecutionResult,
)
from app.video.backends.registry import BackendRegistry
from app.video.composer import VideoInfo
from app.video.providers import VideoGenerationResult
from tests.genre_fixtures import genre_storyboard
import app.workflow.orchestrator as workflow_orchestrator


def _hybrid_storyboard():
    storyboard = genre_storyboard("motion_graphics")
    storyboard.scenes[0].camera = Camera(
        shot_type="Wide shot",
        angle="Eye-level",
        movement="Static",
    )
    second_scene = storyboard.scenes[0].model_copy(deep=True)
    second_scene.id = "SECOND"
    second_scene.previous_scene_id = "OPENING"
    second_scene.continuity = Continuity(
        previous_scene_id="OPENING",
        character_state="No characters are present.",
        environment_state="The studio remains evenly lit.",
        required_start_state="The bars remain raised.",
        ending_state="The chart settles into its final state.",
    )
    second_scene.camera = Camera(
        shot_type="Wide shot",
        angle="Eye-level",
        movement="Static",
    )
    storyboard.scenes.append(second_scene)
    storyboard.project.duration_seconds = 10
    storyboard.genre_config["scene_planning"] = {
        "OPENING": {
            "backend": "blender",
            "required_capabilities": [
                "video.render",
                "geometry.3d",
                "geometry.deterministic",
                "animation.keyframes",
            ],
            "backend_configuration": {
                "blender": {
                    "objects": [
                        {
                            "name": "Chart",
                            "primitive": "cube",
                            "keyframes": [
                                {"frame": 1, "location": [0, 0, 0]},
                                {"frame": 120, "location": [1, 0, 0]},
                            ],
                        }
                    ]
                }
            },
        },
        "SECOND": {"backend": "ffmpeg"},
    }
    return storyboard


def test_storyboard_executes_mixed_blender_and_procedural_scene_backends(
    monkeypatch,
    tmp_path,
):
    storyboard = _hybrid_storyboard()
    registry = BackendRegistry(
        [
            BackendCapabilities(
                backend_id="blender",
                backend_type="video",
                features=frozenset(
                    {
                        "video.render",
                        "geometry.3d",
                        "geometry.deterministic",
                        "animation.keyframes",
                        "render.still",
                        "render.animation",
                    }
                ),
                supported_output_formats=(".mp4", ".mkv", ".png"),
            ),
            BackendCapabilities(
                backend_id="ffmpeg",
                backend_type="video",
                features=frozenset({"video.render", "video.local_fallback"}),
                supported_output_formats=(".mp4",),
            ),
        ]
    )
    render_calls = []
    provider_calls = []

    class MockBlenderBackend:
        def __init__(self):
            pass

        def render(self, specification, output_path, *, output_type):
            output_path = Path(output_path)
            render_calls.append((specification, output_type))
            if output_type == "still":
                Image.new(
                    "RGB",
                    specification.resolution,
                    (12, 34, 56),
                ).save(output_path)
            else:
                output_path.write_bytes(b"mock blender video")
            return BackendExecutionResult(
                backend_id="blender",
                output_path=str(output_path.resolve()),
                output_type=output_type,
                metadata={
                    "scene_specification": {
                        "scene_id": specification.scene_id,
                        "frame_rate": specification.frame_rate,
                    },
                    "frame_rate": specification.frame_rate,
                },
            )

    def fake_generate_video(**kwargs):
        provider_calls.append(kwargs["provider_name"])
        output_path = Path(kwargs["output_path"])
        output_path.write_bytes(b"mock procedural clip")
        kwargs["on_generation_result"](
            VideoGenerationResult(
                video_path=output_path,
                provider=kwargs["provider_name"],
                generation_id="local-ffmpeg",
                duration_seconds=kwargs["duration_seconds"],
            ),
            Path(kwargs["image_path"]),
        )
        return str(output_path)

    def fake_extract_frames(*, video_path, output_dir):
        frame_path = Path(output_dir) / "frame_0001.png"
        frame_path.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (1280, 720), (45, 67, 89)).save(frame_path)
        return [str(frame_path)]

    monkeypatch.setattr(pipeline, "create_backend_registry", lambda **_: registry)
    monkeypatch.setattr(pipeline, "BlenderBackend", MockBlenderBackend)
    monkeypatch.setattr(
        pipeline,
        "generate_scene_image",
        lambda **_: (_ for _ in ()).throw(
            AssertionError("Blender scenes must not call an image provider.")
        ),
    )
    monkeypatch.setattr(
        pipeline,
        "generate_scene_video",
        fake_generate_video,
    )
    monkeypatch.setattr(pipeline, "extract_last_frames", fake_extract_frames)
    monkeypatch.setattr(
        pipeline,
        "build_continuity_reference",
        lambda frames: frames,
    )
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
        lambda source, output, **_: Path(output).write_bytes(
            b"normalized clip"
        ),
    )
    monkeypatch.setattr(
        pipeline,
        "concatenate_clips",
        lambda **kwargs: Path(kwargs["output_path"]).write_bytes(
            b"final mixed video"
        ),
    )

    final_video = pipeline.generate_video_from_storyboard(
        storyboard,
        output_dir=tmp_path,
        run_id="mixed-backends",
    )

    assert final_video.read_bytes() == b"final mixed video"
    assert [output_type for _, output_type in render_calls] == [
        "still",
        "animation",
    ]
    assert render_calls[0][0].scene_id == "OPENING"
    assert provider_calls == ["ffmpeg"]
    manifest = json.loads(
        (tmp_path / "mixed-backends" / "generation_manifest.json").read_text(
            encoding="utf-8"
        )
    )
    assert manifest["scenes"]["OPENING"]["provider"] == "blender"
    assert manifest["scenes"]["SECOND"]["provider"] == "ffmpeg"
    assert manifest["scenes"]["OPENING"][
        "provider_request_parameters"
    ]["backend"] == "blender"


def test_workflow_executes_mixed_backends_and_reuses_completed_run(
    monkeypatch,
    tmp_path,
):
    storyboard = _hybrid_storyboard()
    storyboard.props.append(
        Prop(
            id="PUMP",
            name="Pump",
            description="A fixed blue process pump.",
            continuity_anchor="Blue housing with a circular inlet.",
        )
    )
    storyboard.scenes[0].prop_ids = ["PUMP"]
    backend_registry = BackendRegistry(
        [
            BackendCapabilities(
                backend_id="blender",
                backend_type="video",
                features=frozenset(
                    {
                        "video.render",
                        "geometry.3d",
                        "geometry.deterministic",
                        "animation.keyframes",
                        "render.still",
                        "render.animation",
                    }
                ),
                supported_output_formats=(".mp4", ".mkv", ".png"),
            ),
            BackendCapabilities(
                backend_id="ffmpeg",
                backend_type="video",
                features=frozenset({"video.render", "video.local_fallback"}),
                supported_output_formats=(".mp4",),
            ),
        ]
    )
    registry = AssetRegistry(tmp_path / "asset_registry.json")
    project_id = registry.resolve_project_id(
        storyboard.project.title,
        f"project_{storyboard.project.title.casefold().replace(' ', '_')}",
    )
    registry.register_object(
        RegisteredObject(
            project_id=project_id,
            object_id="PUMP",
            name="Pump",
            description="A fixed blue process pump.",
            object_type="prop",
            scene_ids=("OPENING",),
            source="manual",
        )
    )
    reference_path = tmp_path / "clean-reference.png"
    Image.new("RGB", (96, 64), (10, 30, 70)).save(reference_path)
    reference = register_file_asset(
        registry,
        project_id=project_id,
        logical_key="reference:opening",
        asset_type="reference_image",
        name="Opening clean reference",
        description="Unannotated source reference.",
        file_path=reference_path,
        version=1,
        scene_ids=("OPENING",),
        object_ids=("PUMP",),
        generation_backend="mock",
        approval_status="approved",
    )

    class MockVisionAnalyzer:
        provider = "mock"
        model = "offline-test"

        def analyze_image(self, image_path, objects):
            del objects
            return VisualAnalysisResult.model_validate(
                {
                    "image_hash": hashlib.sha256(
                        Path(image_path).read_bytes()
                    ).hexdigest(),
                    "provider": self.provider,
                    "model": self.model,
                    "objects": [
                        {
                            "label": "Blue pump",
                            "description": "A compact blue pump housing.",
                            "object_category": "prop",
                            "proposed_object_id": "PUMP",
                            "identity_assessment": "likely_existing",
                            "annotation_type": "label",
                            "anchor_coordinates": {"x": 0.35, "y": 0.42},
                            "label_coordinates": {"x": 0.12, "y": 0.2},
                            "confidence": 0.83,
                            "evidence": "Blue housing and circular inlet.",
                            "suggested_relationships": [],
                        }
                    ],
                }
            )

        def validate_scene(self, images, context, objects):
            assert images
            expected_object = (
                "PUMP" if context["scene_id"] == "OPENING" else "BARS"
            )
            assert any(
                item.object_id == expected_object for item in objects
            )
            return {
                "provider": self.provider,
                "model": self.model,
                "findings": [],
            }

    analyzer = MockVisionAnalyzer()
    annotation_service = AnnotationService(registry)
    suggestion = annotation_service.suggest(
        reference.asset_id,
        analyzer=analyzer,
    )[0]
    annotation_service.link_object(
        suggestion.annotation_id,
        "PUMP",
        reviewer="integration reviewer",
    )
    annotation_service.approve(
        suggestion.annotation_id,
        reviewer="integration reviewer",
    )
    blender_calls = []
    procedural_calls = []
    image_generation_calls = []

    class MockBlenderBackend:
        def render(self, specification, output_path, *, output_type):
            output_path = Path(output_path)
            blender_calls.append((specification.scene_id, output_type))
            if output_type == "still":
                Image.new(
                    "RGB",
                    specification.resolution,
                    (12, 34, 56),
                ).save(output_path)
            else:
                output_path.write_bytes(b"mock blender scene")
            return BackendExecutionResult(
                backend_id="blender",
                output_path=str(output_path.resolve()),
                output_type=output_type,
                metadata={
                    "scene_specification": {
                        "scene_id": specification.scene_id,
                        "frame_rate": specification.frame_rate,
                    },
                    "frame_rate": specification.frame_rate,
                },
            )

    def fake_generate_video(**kwargs):
        procedural_calls.append(kwargs["provider_name"])
        output_path = Path(kwargs["output_path"])
        output_path.write_bytes(b"mock procedural scene")
        kwargs["on_generation_result"](
            VideoGenerationResult(
                video_path=output_path,
                provider=kwargs["provider_name"],
                generation_id="mock-local",
                duration_seconds=kwargs["duration_seconds"],
            ),
            Path(kwargs["image_path"]),
        )
        return str(output_path)

    def fake_extract_frames(*, video_path, output_dir):
        frame_path = Path(output_dir) / "frame_0001.png"
        frame_path.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (1280, 720), (45, 67, 89)).save(frame_path)
        return [str(frame_path)]

    def fake_generate_image_from_reference(
        prompt,
        reference_image_path,
        output_path,
        **kwargs,
    ):
        del prompt, kwargs
        image_generation_calls.append(output_path)
        with Image.open(reference_image_path) as reference_image:
            reference_image.save(output_path)

    def fake_sample_frame(command, **kwargs):
        del kwargs
        Image.new("RGB", (1280, 720), (30, 50, 70)).save(command[-1])

    def mock_video_info(_path):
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

    class MockTokenizer:
        def __call__(self, prompt, **kwargs):
            del kwargs
            return {
                "input_ids": SimpleNamespace(
                    shape=(1, len(prompt.split()) + 2)
                )
            }

    monkeypatch.setattr(
        "app.assets.registry.AssetRegistry",
        lambda path=None: registry,
    )
    monkeypatch.setattr(validation, "AssetRegistry", lambda path=None: registry)
    monkeypatch.setattr(validation, "create_vision_analyzer", lambda: analyzer)
    monkeypatch.setattr(image_generator, "TOKENIZER", MockTokenizer())
    monkeypatch.setattr(frame_sampling, "get_ffmpeg", lambda: "ffmpeg")
    monkeypatch.setattr(frame_sampling, "probe_video", mock_video_info)
    monkeypatch.setattr(frame_sampling.subprocess, "run", fake_sample_frame)
    monkeypatch.setattr("app.video.composer.probe_video", mock_video_info)
    monkeypatch.setattr(pipeline, "VIDEO_PROVIDER", "ffmpeg")
    monkeypatch.setattr(pipeline, "CONTINUITY_IMAGE_MODE", "img2img")
    monkeypatch.setattr(pipeline, "create_backend_registry", lambda **_: backend_registry)
    monkeypatch.setattr(pipeline, "BlenderBackend", MockBlenderBackend)
    monkeypatch.setattr(
        pipeline,
        "generate_scene_image_from_reference",
        fake_generate_image_from_reference,
    )
    monkeypatch.setattr(pipeline, "generate_scene_video", fake_generate_video)
    monkeypatch.setattr(pipeline, "extract_last_frames", fake_extract_frames)
    monkeypatch.setattr(
        pipeline,
        "build_continuity_reference",
        lambda frames: frames,
    )
    monkeypatch.setattr(
        pipeline,
        "probe_video",
        mock_video_info,
    )
    monkeypatch.setattr(
        pipeline,
        "normalize_video_clip",
        lambda source, output, **_: Path(output).write_bytes(
            b"normalized clip"
        ),
    )
    monkeypatch.setattr(
        pipeline,
        "concatenate_clips",
        lambda **kwargs: Path(kwargs["output_path"]).write_bytes(
            b"final workflow video"
        ),
    )
    monkeypatch.setattr(workflow_orchestrator, "VIDEO_PROVIDER", "ffmpeg")
    monkeypatch.setattr(workflow_orchestrator, "VISION_PROVIDER", "openai")
    monkeypatch.setattr(workflow_orchestrator, "OPENAI_API_KEY", "offline-test")
    monkeypatch.setattr(workflow_orchestrator, "get_ffmpeg", lambda: "ffmpeg")
    monkeypatch.setattr(workflow_orchestrator, "get_ffprobe", lambda: "ffprobe")

    coordinator = workflow_orchestrator.WorkflowCoordinator(
        tmp_path / "outputs",
        registry=registry,
        backend_registry_factory=lambda **_: backend_registry,
    )
    state = coordinator.plan(
        storyboard,
        policy={
            "validation_mode": "both",
            "require_approved_annotations": True,
        },
        auto_approve_plan=True,
    )
    assert state.plan.scenes[0].object_ids == ["PUMP"]
    final_video = coordinator.execute(
        state.workflow_id,
        allow_provider_calls=True,
    )

    assert final_video.read_bytes() == b"final workflow video"
    assert len(image_generation_calls) == 1
    assert blender_calls == [
        ("OPENING", "still"),
        ("OPENING", "animation"),
    ]
    assert procedural_calls == ["ffmpeg"]
    completed = coordinator.load(state.workflow_id)
    assert completed.status.value == "COMPLETED"
    assert [event.status.value for event in completed.history] == [
        "CREATED",
        "PLANNING",
        "READY",
        "EXECUTING",
        "VALIDATING",
        "COMPOSING",
        "COMPLETED",
    ]
    manifest = json.loads(
        (final_video.parent / "generation_manifest.json").read_text(
            encoding="utf-8"
        )
    )
    assert manifest["scenes"]["OPENING"]["local_execution"]["backend"] == (
        "blender"
    )
    assert manifest["scenes"]["OPENING"]["local_execution"][
        "elapsed_seconds"
    ] >= 0
    assert manifest["scenes"]["OPENING"]["local_execution"][
        "peak_memory_bytes"
    ] is None
    assert manifest["validation"]["status"] == "validated"
    assert manifest["validation"]["sampled_frames"]
    continuity = json.loads(
        (final_video.parent / "scene_002_generation.json").read_text(
            encoding="utf-8"
        )
    )["continuity_boundary"]
    assert continuity["previous_scene_id"] == "OPENING"
    assert continuity["next_scene_id"] == "SECOND"
    assert continuity["status"] == "completed"
    assert continuity["continuity_image_mode"] == "img2img"
    assert all(
        item["approval_status"] == "approved"
        for item in registry.search_annotations(
            project_id=project_id,
            scene_id="OPENING",
        )
    )
    assert (final_video.parent / "workflow_report_v001.md").is_file()

    repeated = coordinator.execute(state.workflow_id)
    assert repeated == final_video
    assert procedural_calls == ["ffmpeg"]
    assert len(image_generation_calls) == 1

    manifest["validation"]["findings"].append(
        {
            "finding_id": "integration-finding",
            "scene_id": "OPENING",
            "recommended_action": "regenerate_video",
            "review_status": "pending",
            "affected_downstream_scene_ids": ["SECOND"],
            "recommendation": {},
        }
    )
    pipeline._write_run_manifest(
        final_video.parent / "generation_manifest.json",
        manifest,
    )
    coordinator.request_regeneration(
        state.workflow_id,
        "integration-finding",
        reviewer="integration reviewer",
        reason="Exercise selective regeneration orchestration.",
    )
    regenerated_scenes = []

    def fake_regenerate(_storyboard, _run_directory, scene_id, **kwargs):
        del kwargs
        regenerated_scenes.append(scene_id)
        return {
            "potentially_stale_scenes": ["SECOND"],
            "final_video_path": None,
        }

    import app.video.regeneration as regeneration

    monkeypatch.setattr(
        regeneration,
        "regenerate_scene_video",
        fake_regenerate,
    )
    regeneration_result = coordinator.regenerate_scene(
        state.workflow_id,
        "OPENING",
    )
    assert regenerated_scenes == ["OPENING"]
    assert regeneration_result["potentially_stale_scenes"] == ["SECOND"]
    after_regeneration = coordinator.load(state.workflow_id)
    assert after_regeneration.scene_states["OPENING"].value == "COMPLETED"
    assert (
        after_regeneration.scene_states["SECOND"].value
        == "REGENERATION_REQUESTED"
    )
