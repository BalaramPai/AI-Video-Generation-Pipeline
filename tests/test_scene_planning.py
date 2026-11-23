import pytest

from app.storyboard.models import Prop
from app.video.backends.base import BackendCapabilities
from app.video.backends.catalog import create_backend_registry
from app.video.backends.registry import BackendRegistry
from app.video.blender import BlenderBackend
from app.video.planning import plan_storyboard, plan_scene
from app.video.scene_spec import (
    SceneSpecification,
    compile_scene,
)
from tests.genre_fixtures import genre_storyboard


@pytest.mark.parametrize(
    "genre",
    (
        "motion_graphics",
        "avatar_explainer",
        "multi_character_interaction",
        "machine_animation",
        "cartoon",
    ),
)
def test_scene_planning_preserves_all_existing_genres(genre):
    storyboard = genre_storyboard(genre)
    registry = BackendRegistry(
        [
            BackendCapabilities(
                backend_id="video:test",
                backend_type="video",
                features=frozenset(
                    {"video.render", "camera.prompted_motion"}
                ),
            )
        ]
    )

    plans = plan_storyboard(
        storyboard,
        registry,
        default_backend="video:test",
    )

    assert len(plans) == len(storyboard.scenes)
    assert plans[0].scene_id == storyboard.scenes[0].id
    assert plans[0].objective == storyboard.scenes[0].action
    assert plans[0].backend_route.backend_id == "video:test"
    assert plans[0].required_capabilities == (
        "camera.prompted_motion",
        "video.render",
    )


def test_scene_planner_extracts_generic_requirements_and_capabilities():
    storyboard = genre_storyboard("conveyor")
    scene = storyboard.scenes[0]
    scene.camera.movement = "Locked camera"
    storyboard.genre_config["scene_planning"] = {
        scene.id: {
            "required_capabilities": [
                "video.render",
                "geometry.precise",
            ],
            "geometry_requirements": ["Fixed dimensions", "Orthographic view"],
            "motion_requirements": ["Translate along X"],
            "reference_requirements": ["Use scene-local reference"],
        }
    }
    storyboard.props.append(
        Prop(
            id="FIXTURE",
            name="Fixture",
            description="A support object.",
            continuity_anchor="Bolted to the frame.",
        )
    )
    scene.prop_ids.append("FIXTURE")
    registry = BackendRegistry(
        [
            BackendCapabilities(
                backend_id="video:ai",
                backend_type="video",
                features=frozenset({"video.render"}),
            ),
            BackendCapabilities(
                backend_id="blender",
                backend_type="video",
                features=frozenset(
                    {
                        "video.render",
                        "geometry.precise",
                        "geometry.3d",
                        "render.still",
                    }
                ),
            ),
        ]
    )
    storyboard.genre_config["scene_planning"][scene.id][
        "capability_groups"
    ] = {
        "geometry_render": {
            "required_capabilities": [
                "geometry.3d",
                "render.still",
            ],
            "backend_type": "video",
        }
    }

    plan = plan_scene(storyboard, scene, registry)

    assert plan.backend_route.backend_id == "blender"
    assert plan.geometry_requirements == (
        "Fixed dimensions",
        "Orthographic view",
    )
    assert plan.motion_requirements == ("Translate along X",)
    assert plan.reference_requirements == ("Use scene-local reference",)
    assert "Fixture: Bolted to the frame." in plan.object_relationships
    assert plan.continuity_requirements["starting_state"] == (
        scene.continuity.required_start_state
    )
    assert plan.auxiliary_routes["geometry_render"].backend_id == "blender"


def test_explicit_backend_override_wins_and_checks_capabilities():
    registry = BackendRegistry(
        [
            BackendCapabilities(
                backend_id="runway",
                backend_type="video",
                features=frozenset({"video.render"}),
            ),
            BackendCapabilities(
                backend_id="veo",
                backend_type="video",
                features=frozenset({"video.render", "reference.last_frame"}),
            ),
        ]
    )

    route = registry.route(
        {"video.render"},
        backend_type="video",
        preferred_backend="veo",
    )

    assert route.backend_id == "veo"
    assert route.alternatives == ("runway",)
    with pytest.raises(ValueError, match="lacks required capabilities"):
        registry.route(
            {"reference.last_frame"},
            backend_type="video",
            preferred_backend="runway",
        )


def test_planner_selects_blender_for_complete_structured_motion():
    storyboard = genre_storyboard("machine_animation")
    scene = storyboard.scenes[0]
    original = compile_scene(storyboard, scene)
    specification = SceneSpecification.model_validate(
        original.model_dump(mode="python")
        | {
            "environment": {
                "entity_id": "ROOM",
                "name": "Room",
                "description": "A neutral studio.",
            },
            "camera": {
                "shot_type": "Three-quarter view",
                "movement": "Locked camera",
                "position": [6, -8, 5],
                "target": [0, 0, 0],
            },
            "entities": [
                {
                    "entity_id": "ROOM",
                    "name": "Room",
                    "entity_type": "environment",
                },
                {
                    "entity_id": "GEAR",
                    "name": "Gear",
                    "entity_type": "object",
                    "shape": "cylinder",
                    "position": [0, 0, 0],
                    "dimensions": [2, 0.3, 2],
                },
            ],
            "actions": [
                {
                    "action_id": "rotate-gear",
                    "operation": "rotate",
                    "sequence_order": 0,
                    "start_time_seconds": 0.5,
                    "end_time_seconds": 4.5,
                    "duration_seconds": 4.0,
                    "target_entity_id": "GEAR",
                    "parameters": {
                        "destination_orientation": [0, 0, 6.28]
                    },
                }
            ],
            "issues": [],
        }
    )
    storyboard.genre_config["scene_planning"] = {
        scene.id: {
            "scene_specification": specification.model_dump(mode="json"),
        }
    }
    registry = BackendRegistry(
        [
            BackendCapabilities(
                backend_id="runway",
                backend_type="video",
                features=frozenset({"video.render"}),
                supported_output_formats=(".mp4",),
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
                    }
                ),
                supported_output_formats=(".mp4",),
            ),
            BackendCapabilities(
                backend_id="precision-render",
                backend_type="video",
                features=frozenset(
                    {
                        "video.render",
                        "geometry.3d",
                        "geometry.deterministic",
                        "animation.keyframes",
                    }
                ),
                supported_output_formats=(".mp4",),
            ),
        ]
    )

    plan = plan_scene(
        storyboard,
        scene,
        registry,
        default_backend="runway",
    )

    assert plan.backend_route.backend_id == "blender"
    assert set(plan.backend_route.required_capabilities) == {
        "video.render",
        "geometry.3d",
        "geometry.deterministic",
        "animation.keyframes",
    }
    assert "geometry.3d" in plan.backend_route.reason
    assert plan.backend_route.alternatives == ("precision-render",)


def test_backend_routing_checks_duration_and_output_format():
    registry = BackendRegistry(
        [
            BackendCapabilities(
                backend_id="short-mp4",
                backend_type="video",
                features=frozenset({"video.render"}),
                supported_output_formats=(".mp4",),
                maximum_duration_seconds=5,
            ),
            BackendCapabilities(
                backend_id="long-mkv",
                backend_type="video",
                features=frozenset({"video.render"}),
                supported_output_formats=(".mkv",),
                maximum_duration_seconds=20,
            ),
        ]
    )

    route = registry.route(
        {"video.render"},
        backend_type="video",
        duration_seconds=10,
        output_format=".mkv",
    )

    assert route.backend_id == "long-mkv"
    with pytest.raises(ValueError, match="cannot execute"):
        registry.route(
            {"video.render"},
            backend_type="video",
            preferred_backend="short-mp4",
            duration_seconds=10,
            output_format=".mp4",
        )


def test_planner_rejects_unknown_scene_overrides():
    storyboard = genre_storyboard("cartoon")
    registry = BackendRegistry(
        [
            BackendCapabilities(
                backend_id="runway",
                backend_type="video",
                features=frozenset({"video.render"}),
            )
        ]
    )

    with pytest.raises(ValueError, match="unknown scenes"):
        plan_storyboard(
            storyboard,
            registry,
            backend_overrides={"NO_SUCH_SCENE": "runway"},
        )


def test_text_camera_motion_requires_a_prompt_capable_video_backend():
    storyboard = genre_storyboard("documentary")
    scene = storyboard.scenes[0]
    scene.camera.movement = "Slow push in"
    registry = BackendRegistry(
        [
            BackendCapabilities(
                backend_id="ffmpeg",
                backend_type="video",
                features=frozenset({"video.render"}),
            ),
            BackendCapabilities(
                backend_id="runway",
                backend_type="video",
                features=frozenset(
                    {"video.render", "camera.prompted_motion"}
                ),
            ),
        ]
    )

    plan = plan_scene(
        storyboard,
        scene,
        registry,
        default_backend="ffmpeg",
    )

    assert plan.backend_route.backend_id == "runway"
    assert "camera.prompted_motion" in (
        plan.backend_route.required_capabilities
    )
    assert "camera-motion support" in plan.backend_route.reason
    with pytest.raises(ValueError, match="camera.prompted_motion"):
        plan_scene(
            storyboard,
            scene,
            registry,
            preferred_backend="ffmpeg",
            strict_preference=True,
        )


def test_builtin_backends_declare_prompted_and_deterministic_camera_motion():
    registry = create_backend_registry(include_blender=False)

    video_features = {
        backend.backend_id: backend.features
        for backend in registry.list()
        if backend.backend_id in {"runway", "veo"}
    }

    assert {
        "camera.prompted_motion",
    }.issubset(video_features["runway"])
    assert {"camera.prompted_motion"}.issubset(video_features["veo"])
    assert "camera.animation" in BlenderBackend.capabilities.features


def test_planner_rejects_unavailable_physics_requirements():
    storyboard = genre_storyboard("machine_animation")
    scene = storyboard.scenes[0]
    original = compile_scene(storyboard, scene)
    specification_data = original.model_dump(mode="python")
    specification_data["camera"].update(
        {
            "movement": "Locked camera",
            "position": [4, -6, 4],
            "target": [0, 0, 0],
        }
    )
    specification_data["entities"].append(
        {
            "entity_id": "COLLIDER",
            "name": "Collider",
            "entity_type": "object",
            "shape": "uv_sphere",
            "position": [0, 0, 0],
            "dimensions": [1, 1, 1],
        }
    )
    specification_data["actions"] = [
        {
            "action_id": "physical-collision",
            "operation": "collide",
            "sequence_order": 0,
            "start_time_seconds": 0.5,
            "end_time_seconds": 4.5,
            "duration_seconds": 4.0,
            "target_entity_id": "COLLIDER",
        }
    ]
    specification_data["issues"] = []
    specification = SceneSpecification.model_validate(specification_data)
    storyboard.genre_config["scene_planning"] = {
        scene.id: {
            "scene_specification": specification.model_dump(mode="json")
        }
    }
    registry = BackendRegistry(
        [
            BackendCapabilities(
                backend_id="runway",
                backend_type="video",
                features=frozenset({"video.render"}),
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
                    }
                ),
            ),
        ]
    )

    with pytest.raises(ValueError, match="physics.simulation"):
        plan_scene(storyboard, scene, registry)
