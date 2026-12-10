import json
from fractions import Fraction
from pathlib import Path

import pytest
from PIL import Image, ImageDraw

from app.storyboard.models import Storyboard
from app.video import composer
from app.video import pipeline
from app.video.backends.base import BackendCapabilities
from app.video.backends.registry import BackendRegistry
from app.video.composer import VideoInfo, VideoOverlay
from app.video.layer_execution import execute_scene_layers
from app.video.planning import plan_scene
from app.video.providers import VideoGenerationResult
from app.video.scene_spec import SceneLayer, SceneSpecification, compile_scene
from tests.genre_fixtures import genre_storyboard


def _storyboard_with_layers(
    layers: list[SceneLayer],
) -> tuple[Storyboard, SceneSpecification]:
    storyboard = genre_storyboard("motion_graphics")
    scene = storyboard.scenes[0]
    scene.camera.movement = "Locked camera"
    original = compile_scene(storyboard, scene)
    specification = SceneSpecification.model_validate(
        original.model_dump(mode="python") | {"layers": layers}
    )
    storyboard.genre_config["scene_planning"] = {
        scene.id: {
            "backend": "ffmpeg",
            "scene_specification": specification.model_dump(mode="json"),
        }
    }
    return storyboard, specification


def _registry() -> BackendRegistry:
    return BackendRegistry(
        [
            BackendCapabilities(
                backend_id="ffmpeg",
                backend_type="video",
                features=frozenset(
                    {
                        "video.render",
                        "media.local_input",
                        "video.alpha_composite",
                    }
                ),
                supported_output_formats=(".mp4", ".png", ".jpg"),
                maximum_resolution=(1920, 1080),
            ),
            BackendCapabilities(
                backend_id="blender",
                backend_type="video",
                features=frozenset(
                    {
                        "video.render",
                        "geometry.3d",
                        "geometry.deterministic",
                        "animation.keyframes",
                        "camera.animation",
                        "render.alpha_video",
                    }
                ),
                supported_output_formats=(".mov",),
                maximum_resolution=(1920, 1080),
            ),
            BackendCapabilities(
                backend_id="runway",
                backend_type="video",
                features=frozenset(
                    {
                        "video.render",
                        "video.image_to_video",
                        "reference.first_frame",
                        "camera.prompted_motion",
                    }
                ),
                supported_output_formats=(".mp4",),
                maximum_resolution=(1920, 1080),
            ),
        ]
    )


def test_scene_layer_validation_rejects_bad_position_and_cycles():
    with pytest.raises(ValueError, match="normalized"):
        SceneLayer(
            layer_id="overlay",
            layer_type="image",
            position=(-0.1, 0.5),
        )

    storyboard = genre_storyboard("motion_graphics")
    scene = storyboard.scenes[0]
    base = compile_scene(storyboard, scene)
    raw = base.model_dump(mode="python")
    raw["layers"] = [
        {
            "layer_id": "base",
            "layer_type": "video",
            "role": "base",
            "dependencies": ["overlay"],
        },
        {
            "layer_id": "overlay",
            "layer_type": "animation",
            "role": "overlay",
            "dependencies": ["base"],
        },
    ]
    with pytest.raises(ValueError, match="cycle"):
        SceneSpecification.model_validate(raw)


def test_layer_planning_routes_local_base_and_blender_overlay(tmp_path):
    base_path = tmp_path / "base.mp4"
    overlay_path = tmp_path / "overlay.mov"
    base_path.write_bytes(b"base")
    overlay_path.write_bytes(b"overlay")
    layers = [
        SceneLayer(
            layer_id="base",
            layer_type="video",
            role="base",
            source_uri=str(base_path),
        ),
        SceneLayer(
            layer_id="graphic",
            layer_type="animation",
            role="overlay",
            backend_id="blender",
            dependencies=["base"],
        ),
    ]
    storyboard, _ = _storyboard_with_layers(layers)
    scene = storyboard.scenes[0]

    plan = plan_scene(
        storyboard,
        scene,
        _registry(),
        default_backend="ffmpeg",
    )

    assert plan.layer_routes["base"].backend_id == "ffmpeg"
    assert plan.layer_routes["graphic"].backend_id == "blender"
    assert "render.alpha_video" in plan.layer_routes["graphic"].required_capabilities


def test_layer_planning_combines_generated_video_and_precise_blender_overlay():
    storyboard = genre_storyboard("motion_graphics")
    scene = storyboard.scenes[0]
    scene.camera.movement = "Slow dolly in"
    original = compile_scene(storyboard, scene)
    specification_data = original.model_dump(mode="python")
    specification_data["camera"].update(
        {
            "position": [0.0, -8.0, 4.0],
            "target": [0.0, 0.0, 0.0],
        }
    )
    specification_data["entities"].append(
        {
            "entity_id": "ORBITER",
            "name": "Orbiter",
            "entity_type": "object",
            "shape": "uv_sphere",
            "position": [2.0, 0.0, 0.0],
            "dimensions": [0.5, 0.5, 0.5],
        }
    )
    specification_data["actions"] = [
        {
            "action_id": "orbiter-path",
            "operation": "follow_path",
            "sequence_order": 0,
            "start_time_seconds": 0.25,
            "end_time_seconds": 4.75,
            "duration_seconds": 4.5,
            "target_entity_id": "ORBITER",
            "parameters": {
                "path": [[2.0, 0.0, 0.0], [0.0, 2.0, 0.0]]
            },
            "execution_mode": "parallel",
            "parallel_group": "visual-motion",
        },
        {
            "action_id": "camera-dolly",
            "operation": "camera_move",
            "sequence_order": 1,
            "start_time_seconds": 0.25,
            "end_time_seconds": 4.75,
            "duration_seconds": 4.5,
            "parameters": {
                "destination_position": [0.0, -5.0, 2.5],
                "destination_target": [0.0, 0.0, 0.0],
            },
            "execution_mode": "parallel",
            "parallel_group": "visual-motion",
        }
    ]
    specification_data["layers"] = [
        SceneLayer(
            layer_id="cinematic-base",
            layer_type="video",
            role="base",
            backend_id="runway",
        ),
        SceneLayer(
            layer_id="orbital-geometry",
            layer_type="animation",
            role="overlay",
            backend_id="blender",
            entity_ids=["ORBITER"],
            action_ids=["orbiter-path", "camera-dolly"],
            dependencies=["cinematic-base"],
        ),
    ]
    specification = SceneSpecification.model_validate(specification_data)
    storyboard.genre_config["scene_planning"] = {
        scene.id: {
            "backend": "runway",
            "scene_specification": specification.model_dump(mode="json"),
        }
    }

    plan = plan_scene(
        storyboard,
        scene,
        _registry(),
        default_backend="runway",
    )

    assert plan.backend_route.backend_id == "runway"
    assert plan.layer_routes["cinematic-base"].backend_id == "runway"
    overlay_route = plan.layer_routes["orbital-geometry"]
    assert overlay_route.backend_id == "blender"
    assert {
        "geometry.3d",
        "geometry.deterministic",
        "animation.keyframes",
        "render.alpha_video",
    }.issubset(overlay_route.required_capabilities)
    assert "geometry.3d" in overlay_route.reason
    assert "camera.animation" in overlay_route.required_capabilities
    assert "video.image_to_video" in (
        plan.layer_routes["cinematic-base"].reason
    )
    assert "camera.prompted_motion" in (
        plan.layer_routes["cinematic-base"].required_capabilities
    )


def test_layer_planning_rejects_missing_overlay_compositor(tmp_path):
    base_path = tmp_path / "base.mp4"
    overlay_path = tmp_path / "overlay.png"
    base_path.write_bytes(b"base")
    overlay_path.write_bytes(b"overlay")
    storyboard, _ = _storyboard_with_layers(
        [
            SceneLayer(
                layer_id="base",
                layer_type="video",
                role="base",
                source_uri=str(base_path),
            ),
            SceneLayer(
                layer_id="overlay",
                layer_type="image",
                role="overlay",
                source_uri=str(overlay_path),
            ),
        ]
    )
    registry = BackendRegistry(
        [
            BackendCapabilities(
                backend_id="ffmpeg",
                backend_type="video",
                features=frozenset({"video.render", "media.local_input"}),
                supported_output_formats=(".mp4",),
            )
        ]
    )

    with pytest.raises(ValueError, match="video.alpha_composite"):
        plan_scene(
            storyboard,
            storyboard.scenes[0],
            registry,
            default_backend="ffmpeg",
        )


def test_execute_scene_layers_records_mocked_provider_and_resumes(
    monkeypatch,
    tmp_path,
):
    image_path = tmp_path / "first_frame.png"
    image_path.write_bytes(b"frame")
    layers = [
        SceneLayer(
            layer_id="base",
            layer_type="video",
            role="base",
            backend_id="runway",
        ),
        SceneLayer(
            layer_id="overlay",
            layer_type="image",
            role="overlay",
            source_uri=str(tmp_path / "overlay.png"),
        ),
    ]
    source_overlay = tmp_path / "overlay.png"
    source_overlay.write_bytes(b"overlay")
    scene = SceneSpecification.model_validate(
        {
            "scene_id": "SCENE",
            "duration_seconds": 2,
            "frame_rate": 24,
            "resolution": [320, 180],
            "environment": {"entity_id": "ENV", "name": "Room"},
            "camera": {},
            "entities": [{"entity_id": "ENV", "name": "Room", "entity_type": "environment"}],
            "layers": [layer.model_dump(mode="python") for layer in layers],
        }
    )
    routes = {
        "base": _registry().route(
            {"video.render"}, preferred_backend="runway"
        ),
        "overlay": _registry().route(
            {"media.local_input", "video.alpha_composite"},
            preferred_backend="ffmpeg",
            output_format=".mp4",
        ),
    }
    generated = []
    composite_calls = []

    def fake_generate_video(**kwargs):
        generated.append(kwargs["provider_name"])
        output = Path(kwargs["output_path"])
        output.write_bytes(b"provider video")
        kwargs["on_generation_result"](
            VideoGenerationResult(
                video_path=output,
                provider=kwargs["provider_name"],
                generation_id="mock-task",
                duration_seconds=kwargs["duration_seconds"],
                metadata={
                    "estimated_cost_credits": 2.5,
                    "final_cost_credits": 2,
                },
            ),
            image_path,
        )
        return str(output)

    def fake_composite(base, overlays, output, **kwargs):
        composite_calls.append((Path(base), overlays, kwargs))
        Path(output).write_bytes(b"composite")
        return VideoInfo(
            frame_rate=Fraction(24),
            frame_count=48,
            duration_seconds=Fraction(2),
            video_codec="h264",
            width=320,
            height=180,
            pixel_format="yuv420p",
            audio_codec="aac",
            audio_sample_rate=48000,
            audio_channels=2,
        )

    monkeypatch.setattr(
        "app.video.layer_execution.composite_video_layers",
        fake_composite,
    )
    manifest = {}
    persist_calls = []

    def run():
        return execute_scene_layers(
            scene=scene,
            layer_routes=routes,
            output_directory=tmp_path,
            scene_number=1,
            requested_scene_output=tmp_path / "scene_001.mp4",
            scene_image_path=image_path,
            motion_prompt="A neutral motion description.",
            aspect_ratio="16:9",
            blender_backend=None,
            base_blender_specification=None,
            generate_video=fake_generate_video,
            record_generation_result=lambda *_: None,
            before_paid_request=lambda *_: None,
            cancellation_check=None,
            scene_manifest=manifest,
            persist=lambda: persist_calls.append(True),
        )

    first_path, first_record = run()
    first_base_record = dict(manifest["layers"]["base"])
    second_path, second_record = run()

    assert first_path == second_path
    assert first_path.read_bytes() == b"composite"
    assert generated == ["runway"], (
        first_base_record,
        manifest["layers"]["base"],
    )
    assert first_record["audio_codec"] == "aac"
    assert second_record["fingerprint"] == first_record["fingerprint"]
    assert manifest["layers"]["base"]["provider_task_id"] == "mock-task"
    assert manifest["layers"]["base"]["estimated_cost_credits"] == 2.5
    assert manifest["layers"]["base"]["final_cost_credits"] == 2
    assert manifest["layers"]["overlay"]["status"] == "completed"
    assert manifest["layers"]["base"]["resumed"] is True
    assert len(composite_calls) == 1
    assert persist_calls


def test_alpha_composition_builds_timed_ordered_command_and_preserves_audio(
    monkeypatch,
    tmp_path,
):
    base = tmp_path / "base.mp4"
    lower = tmp_path / "lower.mov"
    upper = tmp_path / "upper.png"
    for path in (base, lower, upper):
        path.write_bytes(b"input")
    output = tmp_path / "composite.mp4"
    captured = {}
    infos = iter(
        [
            VideoInfo(
                frame_rate=Fraction(24),
                frame_count=120,
                duration_seconds=Fraction(5),
                video_codec="h264",
                width=1280,
                height=720,
                pixel_format="yuv420p",
                audio_codec="aac",
                audio_sample_rate=48000,
                audio_channels=2,
            ),
            VideoInfo(
                frame_rate=Fraction(24),
                frame_count=120,
                duration_seconds=Fraction(5),
                video_codec="h264",
                width=640,
                height=360,
                pixel_format="yuv420p",
                audio_codec="aac",
                audio_sample_rate=48000,
                audio_channels=2,
            ),
        ]
    )

    def fake_run(command, check):
        captured["command"] = command
        assert check is True
        Path(command[-1]).write_bytes(b"encoded")

    monkeypatch.setattr(composer, "get_ffmpeg", lambda: "ffmpeg")
    monkeypatch.setattr(composer, "probe_video", lambda _: next(infos))
    monkeypatch.setattr(composer.subprocess, "run", fake_run)

    result = composer.composite_video_layers(
        base,
        [
            VideoOverlay(lower, start_time_seconds=1, end_time_seconds=4, z_order=1),
            VideoOverlay(upper, start_time_seconds=0.5, end_time_seconds=2, z_order=2),
        ],
        output,
        resolution=(640, 360),
        frame_rate=24,
        duration_seconds=5,
    )

    command = captured["command"]
    filter_graph = command[command.index("-filter_complex") + 1]
    assert str(lower) in command
    assert str(upper) in command
    assert filter_graph.index("between(t,1.000000000,4.000000000)") < filter_graph.index(
        "between(t,0.500000000,2.000000000)"
    )
    assert "[0:a?]" not in command
    map_arguments = [
        command[index + 1]
        for index, value in enumerate(command[:-1])
        if value == "-map"
    ]
    assert "0:a?" in map_arguments
    assert result.audio_codec == "aac"
    assert output.read_bytes() == b"encoded"


def test_pipeline_uses_hybrid_composite_as_its_scene_clip(
    monkeypatch,
    tmp_path,
):
    storyboard = genre_storyboard("motion_graphics")
    scene = storyboard.scenes[0]
    scene.camera.movement = "Locked camera"
    base_path = tmp_path / "base.png"
    overlay_path = tmp_path / "overlay.png"
    base_image = Image.new("RGB", (320, 180), (20, 45, 70))
    base_image.save(base_path)
    overlay_image = Image.new("RGBA", (96, 96), (0, 0, 0, 0))
    ImageDraw.Draw(overlay_image).ellipse(
        (10, 10, 86, 86),
        fill=(255, 96, 16, 255),
    )
    overlay_image.save(overlay_path)
    original = compile_scene(storyboard, scene)
    specification = SceneSpecification.model_validate(
        original.model_dump(mode="python")
        | {
            "resolution": [320, 180],
            "layers": [
                SceneLayer(
                    layer_id="base",
                    layer_type="image",
                    role="base",
                    source_uri=str(base_path),
                ),
                SceneLayer(
                    layer_id="overlay",
                    layer_type="image",
                    role="overlay",
                    source_uri=str(overlay_path),
                    start_time_seconds=1,
                    end_time_seconds=4,
                    position=(0.35, 0.25),
                    scale=(0.5, 0.5),
                    dependencies=["base"],
                ),
            ],
        }
    )
    storyboard.genre_config["scene_planning"] = {
        scene.id: {
            "backend": "ffmpeg",
            "scene_specification": specification.model_dump(mode="json"),
        }
    }
    registry = BackendRegistry(
        [
            BackendCapabilities(
                backend_id="ffmpeg",
                backend_type="video",
                features=frozenset(
                    {
                        "video.render",
                        "media.local_input",
                        "video.alpha_composite",
                    }
                ),
                supported_output_formats=(".mp4",),
            )
        ]
    )
    monkeypatch.setattr(pipeline, "VIDEO_PROVIDER", "ffmpeg")
    monkeypatch.setattr(
        pipeline,
        "create_backend_registry",
        lambda **_: registry,
    )
    monkeypatch.setattr(
        pipeline,
        "preflight_storyboard",
        lambda _: pipeline.StoryboardPreflight(
            initial_image_prompt="local base",
            initial_image_prompt_tokens=0,
            scene_image_prompts=("local base",),
            motion_prompts=("Local layered scene.",),
            motion_prompt_diagnostics=({},),
            image_prompt_diagnostics=({},),
        ),
    )
    import app.assets.registry as asset_registry_module

    from app.assets.registry import AssetRegistry as RealAssetRegistry

    monkeypatch.setattr(
        asset_registry_module,
        "AssetRegistry",
        lambda: RealAssetRegistry(
            tmp_path / "asset_registry.json"
        ),
    )

    final_video = pipeline.generate_video_from_storyboard(
        storyboard,
        output_dir=tmp_path / "outputs",
        run_id="hybrid-pipeline-test",
    )

    run_directory = tmp_path / "outputs" / "hybrid-pipeline-test"
    manifest = json.loads(
        (run_directory / "generation_manifest.json").read_text(
            encoding="utf-8"
        )
    )
    scene_record = manifest["scenes"][scene.id]
    assert final_video.is_file()
    assert scene_record["provider"] == "hybrid"
    assert scene_record["execution_mode"] == "layered"
    assert scene_record["layers"]["base"]["status"] == "completed"
    assert scene_record["layers"]["overlay"]["status"] == "completed"
    assert Path(scene_record["composite"]["path"]).is_file()
    assert scene_record["returned_video_clip"] == str(
        run_directory / "scene_001.mp4"
    )
