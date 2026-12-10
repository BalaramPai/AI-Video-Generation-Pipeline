import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from app.storyboard.models import (
    Camera,
    Character,
    CharacterAppearance,
    Continuity,
    Location,
    Project,
    Prop,
    Scene,
    Storyboard,
)
from app.video.blender import blender_specification_for_scene
from app.video.blender_scene_adapter import blender_specification_from_scene
from app.video.planning import plan_storyboard
from app.video.backends.base import BackendCapabilities
from app.video.backends.registry import BackendRegistry
from app.video.scene_spec import (
    ActionRegistry,
    SceneAction,
    SceneEntity,
    SceneSpecification,
    compile_scene,
    compile_storyboard,
)
from tests.genre_fixtures import machine_animation_storyboard


ROOT = Path(__file__).resolve().parents[1]


def _storyboard(
    *,
    action: str,
    characters: list[Character] | None = None,
    props: list[Prop] | None = None,
    character_ids: list[str] | None = None,
    prop_ids: list[str] | None = None,
) -> Storyboard:
    scene_id = "SCENE_A"
    return Storyboard(
        video_type="machine_animation",
        project=Project(
            title="Compiler test",
            description="Exercise generic scene compilation.",
            duration_seconds=5,
            aspect_ratio="16:9",
            visual_style="Clear instructional animation",
        ),
        characters=characters or [],
        locations=[
            Location(
                id="ROOM",
                name="Room",
                description="A simple room.",
                lighting="Soft, even lighting.",
                visual_style="Neutral",
            )
        ],
        props=props or [],
        scenes=[
            Scene(
                id=scene_id,
                previous_scene_id=None,
                duration_seconds=5,
                location_id="ROOM",
                character_ids=character_ids or [],
                prop_ids=prop_ids or [],
                action=action,
                visual_description=action,
                camera=Camera(
                    shot_type="Wide",
                    angle="Eye-level",
                    movement="Locked",
                ),
                continuity=Continuity(
                    previous_scene_id=None,
                    character_state="Objects are at their starting positions.",
                    environment_state="The room remains unchanged.",
                    required_start_state="All entities are at their starting positions.",
                    ending_state="The described action is complete.",
                ),
            )
        ],
    )


def _robotic_arm_storyboard() -> Storyboard:
    return _storyboard(
        action=(
            "The robotic arm picks up the part, moves it along the path, "
            "and places the part on the conveyor."
        ),
        props=[
            Prop(id="ARM", name="Robotic arm", description="Six-axis arm."),
            Prop(id="PART", name="Part", description="Metal component."),
            Prop(id="CONVEYOR", name="Conveyor", description="Moving belt."),
        ],
        prop_ids=["ARM", "PART", "CONVEYOR"],
    )


def _everyday_storyboard() -> Storyboard:
    person = Character(
        id="PERSON",
        name="Person",
        appearance=CharacterAppearance(
            age=30,
            hair="dark hair",
            clothing="casual shirt",
            facial_features="",
            physical_description="average build",
        ),
    )
    return _storyboard(
        action=(
            "The person enters the room, picks up the cup, pours water into "
            "the glass, and places the cup on the table."
        ),
        characters=[person],
        character_ids=["PERSON"],
        props=[
            Prop(id="CUP", name="Cup", description="Ceramic cup."),
            Prop(id="WATER", name="Water", description="Clear liquid."),
            Prop(id="GLASS", name="Glass", description="Drinking glass."),
            Prop(id="TABLE", name="Table", description="Wooden table."),
        ],
        prop_ids=["CUP", "WATER", "GLASS", "TABLE"],
    )


def test_compiler_generalizes_to_wastewater_robotic_and_everyday_scenes():
    wastewater = json.loads(
        (
            ROOT
            / "storyboards"
            / "wastewater_treatment_machine_animation_final.json"
        ).read_text(encoding="utf-8")
    )
    wastewater_storyboard = Storyboard.model_validate(wastewater)
    wastewater_specs = compile_storyboard(wastewater_storyboard)
    wastewater_middle = next(
        item for item in wastewater_specs if item.scene_id == "scene_006"
    )
    assert {action.operation for action in wastewater_middle.actions} >= {
        "settle",
        "rise",
    }

    robot = compile_scene(
        _robotic_arm_storyboard(),
        _robotic_arm_storyboard().scenes[0],
    )
    assert [action.operation for action in robot.actions] == [
        "pick_up",
        "move",
        "place",
    ]
    assert robot.actions[0].target_entity_id == "PART"
    assert robot.actions[-1].destination_entity_id == "CONVEYOR"
    assert robot.execution_status == "review_required"

    everyday_storyboard = _everyday_storyboard()
    everyday = compile_scene(
        everyday_storyboard,
        everyday_storyboard.scenes[0],
    )
    assert [action.operation for action in everyday.actions] == [
        "enter",
        "pick_up",
        "pour",
        "place",
    ]
    assert everyday.actions[2].target_entity_id == "WATER"
    assert everyday.actions[2].destination_entity_id == "GLASS"


def test_compiler_preserves_scene_state_camera_and_entity_identity():
    storyboard = _robotic_arm_storyboard()
    spec = compile_scene(storyboard, storyboard.scenes[0])

    assert spec.environment.entity_id == "ROOM"
    assert spec.dependencies == []
    assert spec.camera.shot_type == "Wide"
    assert spec.entry_state.summary == (
        "All entities are at their starting positions."
    )
    assert {entity.entity_id for entity in spec.entities} == {
        "ROOM",
        "ARM",
        "PART",
        "CONVEYOR",
    }
    assert spec.narrative_action == storyboard.scenes[0].action
    assert spec.visual_constraints == []


def test_generic_blender_adapter_builds_camera_move_keyframes():
    specification = SceneSpecification.model_validate(
        {
            "scene_id": "CAMERA_MOVE",
            "duration_seconds": 2,
            "frame_rate": 24,
            "environment": {"entity_id": "SPACE", "name": "Space"},
            "camera": {
                "movement": "Slow dolly in",
                "position": [0, -8, 4],
                "target": [0, 0, 0],
            },
            "entities": [
                {
                    "entity_id": "SPACE",
                    "name": "Space",
                    "entity_type": "environment",
                },
                {
                    "entity_id": "PLANET",
                    "name": "Planet",
                    "entity_type": "object",
                    "shape": "uv_sphere",
                    "position": [0, 0, 0],
                    "dimensions": [1, 1, 1],
                },
            ],
            "actions": [
                {
                    "action_id": "camera-dolly",
                    "operation": "camera_move",
                    "sequence_order": 0,
                    "start_time_seconds": 0,
                    "end_time_seconds": 2,
                    "duration_seconds": 2,
                    "parameters": {
                        "destination_position": [0, -4, 2],
                    },
                }
            ],
        }
    )

    blender_specification = blender_specification_from_scene(specification)

    assert len(blender_specification.camera_keyframes) == 2
    assert blender_specification.camera_keyframes[0]["location"] == (
        0.0,
        -8.0,
        4.0,
    )
    assert blender_specification.camera_keyframes[-1]["location"] == (
        0.0,
        -4.0,
        2.0,
    )
    assert blender_specification.camera_keyframes[-1]["target"] == (
        0.0,
        0.0,
        0.0,
    )


def test_action_registry_supports_extension_and_unknown_language_is_reviewed():
    storyboard = _storyboard(action="The balloon gently bobs above the desk.")
    spec = compile_scene(storyboard, storyboard.scenes[0])
    assert spec.actions == []
    assert any(issue.code == "action_not_recognized" for issue in spec.issues)
    assert spec.execution_status == "review_required"

    registry = ActionRegistry()
    registry.register("bob", "bobs", "bobbing")
    extended = compile_scene(
        storyboard,
        storyboard.scenes[0],
        action_registry=registry,
    )
    assert extended.actions[0].operation == "bob"


def test_explicit_scene_specification_is_validated_and_added_to_plan():
    storyboard = machine_animation_storyboard("conveyor")
    scene = storyboard.scenes[0]
    scene_specification = {
        "scene_id": scene.id,
        "duration_seconds": scene.duration_seconds,
        "environment": {
            "entity_id": "MACHINE",
            "name": "Machine",
        },
        "camera": {
            "shot_type": "Side",
            "position": [6.0, -8.0, 5.0],
            "target": [0.0, 0.0, 0.0],
        },
        "entities": [
            {
                "entity_id": "MACHINE",
                "name": "Machine",
                "entity_type": "environment",
            },
            {
                "entity_id": "BOX",
                "name": "Box",
                "entity_type": "object",
                "shape": "cube",
                "position": [0.0, 0.0, 0.5],
                "dimensions": [1.0, 1.0, 1.0],
                "appearance": {"color": [0.8, 0.4, 0.1, 1.0]},
            },
        ],
        "actions": [
            {
                "action_id": "move-box",
                "operation": "move",
                "sequence_order": 0,
                "start_time_seconds": 0.5,
                "end_time_seconds": 2.5,
                "target_entity_id": "BOX",
                "parameters": {"destination_position": [2.0, 0.0, 0.5]},
            }
        ],
    }
    storyboard.genre_config["scene_planning"] = {
        scene.id: {"scene_specification": scene_specification}
    }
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
                    }
                ),
                supported_output_formats=(".mp4",),
            ),
            BackendCapabilities(
                backend_id="local",
                backend_type="video",
                features=frozenset({"video.render"}),
            )
        ]
    )

    plan = plan_storyboard(
        storyboard,
        registry,
        default_backend="local",
    )[0]
    assert plan.backend_route.backend_id == "blender"
    assert plan.scene_specification is not None
    assert plan.scene_specification.execution_status == "ready"
    assert plan.to_dict()["scene_specification"]["scene_id"] == scene.id

    blender_spec = blender_specification_from_scene(
        plan.scene_specification
    )
    via_backend_factory = blender_specification_for_scene(
        {},
        scene_id=scene.id,
        description=scene.visual_description,
        genre=plan.genre,
        visual_style=plan.visual_style,
        duration_seconds=scene.duration_seconds,
        aspect_ratio=storyboard.project.aspect_ratio,
        scene_specification=plan.scene_specification,
    )
    assert via_backend_factory.objects == blender_spec.objects
    assert via_backend_factory.camera_location == blender_spec.camera_location
    assert via_backend_factory.camera_target == blender_spec.camera_target
    assert via_backend_factory.frame_rate == blender_spec.frame_rate
    box = next(item for item in blender_spec.objects if item.object_id == "BOX")
    assert box.primitive == "cube"
    assert [item["frame"] for item in box.keyframes] == [1, 13, 61]
    assert [item["location"] for item in box.keyframes] == [
        (0.0, 0.0, 0.5),
        (0.0, 0.0, 0.5),
        (2.0, 0.0, 0.5),
    ]
    assert blender_spec.camera_location == (6.0, -8.0, 5.0)


def test_scene_specification_rejects_bad_references_times_and_cycles():
    with pytest.raises(ValidationError, match="unknown entity"):
        SceneSpecification.model_validate(
            {
                "scene_id": "S1",
                "duration_seconds": 5,
                "environment": {"entity_id": "ENV", "name": "Environment"},
                "camera": {},
                "entities": [
                    {
                        "entity_id": "ENV",
                        "name": "Environment",
                        "entity_type": "environment",
                    }
                ],
                "actions": [
                    {
                        "action_id": "move",
                        "operation": "move",
                        "sequence_order": 0,
                        "target_entity_id": "MISSING",
                    }
                ],
            }
        )

    with pytest.raises(ValidationError, match="cycle"):
        SceneSpecification.model_validate(
            {
                "scene_id": "S1",
                "duration_seconds": 5,
                "environment": {"entity_id": "ENV", "name": "Environment"},
                "camera": {},
                "entities": [
                    {
                        "entity_id": "ENV",
                        "name": "Environment",
                        "entity_type": "environment",
                    }
                ],
                "actions": [
                    {
                        "action_id": "a",
                        "operation": "move",
                        "sequence_order": 0,
                        "dependencies": ["b"],
                    },
                    {
                        "action_id": "b",
                        "operation": "move",
                        "sequence_order": 1,
                        "dependencies": ["a"],
                    },
                ],
            }
        )


def test_blender_adapter_rejects_unmodeled_operations_and_unspecified_timing():
    storyboard = machine_animation_storyboard("conveyor")
    scene = storyboard.scenes[0]
    spec = SceneSpecification.model_validate(
        {
            "scene_id": scene.id,
            "duration_seconds": 5,
            "environment": {"entity_id": "ENV", "name": "Environment"},
            "camera": {
                "position": [6.0, -8.0, 5.0],
                "target": [0.0, 0.0, 0.0],
            },
            "entities": [
                {"entity_id": "ENV", "name": "Environment", "entity_type": "environment"},
                {
                    "entity_id": "BOX",
                    "name": "Box",
                    "entity_type": "object",
                    "shape": "cube",
                    "position": [0.0, 0.0, 0.5],
                    "dimensions": [1.0, 1.0, 1.0],
                },
            ],
            "actions": [
                {
                    "action_id": "flow",
                    "operation": "change_color",
                    "sequence_order": 0,
                    "start_time_seconds": 1.0,
                    "end_time_seconds": 3.0,
                    "target_entity_id": "BOX",
                }
            ],
        }
    )
    with pytest.raises(ValueError, match="no generic handler"):
        blender_specification_from_scene(spec)

    untimed = spec.model_copy(
        update={
            "actions": [
                SceneAction(
                    action_id="move",
                    operation="move",
                    sequence_order=0,
                    target_entity_id="BOX",
                )
            ],
            "issues": [],
            "execution_status": "ready",
        }
    )
    with pytest.raises(ValueError, match="explicit start and end times"):
        blender_specification_from_scene(untimed)
