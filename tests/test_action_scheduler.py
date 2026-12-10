import pytest
from pydantic import ValidationError

from app.video.action_scheduler import (
    ActionSchedulingError,
    schedule_scene_actions,
)
from app.video.blender_scene_adapter import blender_specification_from_scene
from app.video.scene_spec import SceneSpecification


def _scene(actions, entities=None, *, duration=4.0):
    return SceneSpecification.model_validate(
        {
            "scene_id": "INTERACTION",
            "duration_seconds": duration,
            "frame_rate": 24,
            "environment": {"entity_id": "ENV", "name": "Environment"},
            "camera": {
                "position": [6.0, -8.0, 5.0],
                "target": [0.0, 0.0, 0.0],
            },
            "entities": entities
            or [
                {
                    "entity_id": "ENV",
                    "name": "Environment",
                    "entity_type": "environment",
                },
                {
                    "entity_id": "ACTOR",
                    "name": "Actor",
                    "entity_type": "character",
                    "shape": "cube",
                    "position": [-1.0, 0.0, 0.0],
                    "dimensions": [0.5, 0.5, 1.0],
                },
                {
                    "entity_id": "ITEM",
                    "name": "Item",
                    "entity_type": "object",
                    "shape": "cube",
                    "position": [-0.5, 0.0, 0.0],
                    "dimensions": [0.3, 0.3, 0.3],
                },
                {
                    "entity_id": "SURFACE",
                    "name": "Surface",
                    "entity_type": "object",
                    "shape": "cube",
                    "position": [1.5, 0.0, -0.5],
                    "dimensions": [1.5, 1.0, 0.5],
                },
            ],
            "actions": actions,
        }
    )


def test_pickup_carry_place_and_release_update_relationship_state():
    scene = _scene(
        [
            {
                "action_id": "pickup",
                "operation": "pick_up",
                "sequence_order": 0,
                "start_time_seconds": 0.2,
                "end_time_seconds": 0.8,
                "target_entity_id": "ITEM",
                "source_entity_id": "ACTOR",
                "postconditions": ["held_by:ACTOR"],
            },
            {
                "action_id": "carry",
                "operation": "move",
                "sequence_order": 1,
                "start_time_seconds": 0.8,
                "end_time_seconds": 2.4,
                "target_entity_id": "ACTOR",
                "parameters": {"destination_position": [1.0, 0.0, 0.0]},
            },
            {
                "action_id": "place",
                "operation": "place",
                "sequence_order": 2,
                "start_time_seconds": 2.4,
                "end_time_seconds": 2.8,
                "target_entity_id": "ITEM",
                "destination_entity_id": "SURFACE",
                "preconditions": ["held_by:ACTOR"],
                "postconditions": ["placed_on:SURFACE"],
            },
            {
                "action_id": "release",
                "operation": "release",
                "sequence_order": 3,
                "start_time_seconds": 2.8,
                "end_time_seconds": 3.2,
                "target_entity_id": "ITEM",
                "source_entity_id": "SURFACE",
                "preconditions": ["placed_on:SURFACE"],
                "postconditions": ["free"],
            },
        ]
    )

    schedule = schedule_scene_actions(scene)

    assert schedule.execution_status == "ready"
    assert [item.action.action_id for item in schedule.actions] == [
        "pickup",
        "carry",
        "place",
        "release",
    ]
    assert [
        (
            item.operation,
            item.entity_id,
            item.parent_entity_id,
            item.frame,
        )
        for item in schedule.relationship_transitions
    ] == [
        ("attach", "ITEM", "ACTOR", 20),
        ("detach", "ITEM", "ACTOR", 59),
        ("place", "ITEM", "SURFACE", 68),
        ("detach", "ITEM", "SURFACE", 78),
    ]

    blender = blender_specification_from_scene(scene)
    assert [
        (
            item["operation"],
            item["entity_id"],
            item["parent_entity_id"],
            item["frame"],
        )
        for item in blender.relationship_keyframes
    ] == [
        ("attach", "ITEM", "ACTOR", 20),
        ("detach", "ITEM", "ACTOR", 59),
        ("place", "ITEM", "SURFACE", 68),
        ("detach", "ITEM", "SURFACE", 78),
    ]
    assert len(blender.action_events) == 4


def test_parallel_actions_require_a_shared_group_and_nonconflicting_channels():
    actions = [
        {
            "action_id": "move-actor",
            "operation": "move",
            "sequence_order": 0,
            "start_time_seconds": 0.5,
            "end_time_seconds": 2.0,
            "target_entity_id": "ACTOR",
            "parameters": {"destination_position": [0.0, 0.0, 0.0]},
            "execution_mode": "parallel",
            "parallel_group": "machine-cycle",
        },
        {
            "action_id": "rotate-item",
            "operation": "rotate",
            "sequence_order": 1,
            "start_time_seconds": 0.5,
            "end_time_seconds": 2.0,
            "target_entity_id": "ITEM",
            "parameters": {"destination_orientation": [0.0, 0.0, 3.14]},
            "execution_mode": "parallel",
            "parallel_group": "machine-cycle",
        },
    ]
    assert len(schedule_scene_actions(_scene(actions)).actions) == 2

    actions[1]["parallel_group"] = None
    with pytest.raises(ActionSchedulingError, match="overlap"):
        schedule_scene_actions(_scene(actions))

    actions[1]["parallel_group"] = "machine-cycle"
    actions[1]["target_entity_id"] = "ACTOR"
    actions[1]["operation"] = "move"
    actions[1]["parameters"] = {"destination_position": [0.0, 1.0, 0.0]}
    with pytest.raises(ActionSchedulingError, match="same entity channel"):
        schedule_scene_actions(_scene(actions))


def test_scheduler_rejects_bad_relationships_and_operation_arguments():
    missing_parent = _scene(
        [
            {
                "action_id": "pickup",
                "operation": "pick_up",
                "sequence_order": 0,
                "start_time_seconds": 0.2,
                "end_time_seconds": 1.0,
                "target_entity_id": "ITEM",
            }
        ]
    )
    with pytest.raises(ActionSchedulingError, match="source_entity_id"):
        schedule_scene_actions(missing_parent)

    invalid_detach = _scene(
        [
            {
                "action_id": "detach",
                "operation": "detach",
                "sequence_order": 0,
                "start_time_seconds": 0.2,
                "end_time_seconds": 1.0,
                "target_entity_id": "ITEM",
            }
        ]
    )
    with pytest.raises(ActionSchedulingError, match="free entity"):
        schedule_scene_actions(invalid_detach)

    wrong_precondition = _scene(
        [
            {
                "action_id": "move",
                "operation": "move",
                "sequence_order": 0,
                "start_time_seconds": 0.2,
                "end_time_seconds": 1.0,
                "target_entity_id": "ITEM",
                "preconditions": ["held_by:ACTOR"],
                "parameters": {"destination_position": [0.0, 0.0, 0.0]},
            }
        ]
    )
    with pytest.raises(ActionSchedulingError, match="precondition"):
        schedule_scene_actions(wrong_precondition)

    invalid_postcondition = _scene(
        [
            {
                "action_id": "pickup",
                "operation": "pick_up",
                "sequence_order": 0,
                "start_time_seconds": 0.2,
                "end_time_seconds": 1.0,
                "target_entity_id": "ITEM",
                "source_entity_id": "ACTOR",
                "postconditions": ["placed_on:SURFACE"],
            }
        ]
    )
    with pytest.raises(ActionSchedulingError, match="postcondition"):
        schedule_scene_actions(invalid_postcondition)


def test_scheduler_reports_missing_time_and_rejects_bad_dependency_timing():
    untimed = _scene(
        [
            {
                "action_id": "move",
                "operation": "move",
                "sequence_order": 0,
                "target_entity_id": "ITEM",
                "parameters": {"destination_position": [0.0, 0.0, 0.0]},
            }
        ]
    )
    schedule = schedule_scene_actions(untimed)
    assert schedule.execution_status == "review_required"
    assert schedule.issues[0].code == "action_timing_unspecified"

    with pytest.raises(ValidationError, match="starts before its dependency"):
        _scene(
            [
                {
                    "action_id": "first",
                    "operation": "move",
                    "sequence_order": 0,
                    "start_time_seconds": 1.0,
                    "end_time_seconds": 2.0,
                    "target_entity_id": "ACTOR",
                    "parameters": {"destination_position": [0.0, 0.0, 0.0]},
                },
                {
                    "action_id": "second",
                    "operation": "move",
                    "sequence_order": 1,
                    "start_time_seconds": 1.5,
                    "end_time_seconds": 3.0,
                    "target_entity_id": "ITEM",
                    "parameters": {"destination_position": [0.0, 0.0, 0.0]},
                    "dependencies": ["first"],
                },
            ]
        )


def test_follow_path_generates_interpolated_keyframes():
    scene = _scene(
        [
            {
                "action_id": "path",
                "operation": "follow_path",
                "sequence_order": 0,
                "start_time_seconds": 0.0,
                "end_time_seconds": 3.0,
                "target_entity_id": "ITEM",
                "easing": "linear",
                "parameters": {
                    "path": [
                        [-0.5, 0.0, 0.0],
                        [0.0, 0.5, 0.0],
                        [0.5, 0.0, 0.0],
                    ]
                },
            }
        ]
    )
    blender = blender_specification_from_scene(scene)
    item = next(obj for obj in blender.objects if obj.object_id == "ITEM")

    assert [frame["location"] for frame in item.keyframes] == [
        (-0.5, 0.0, 0.0),
        (0.0, 0.5, 0.0),
        (0.5, 0.0, 0.0),
    ]
    assert {frame["interpolation"] for frame in item.keyframes} == {"LINEAR"}
