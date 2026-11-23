from __future__ import annotations

import pytest

from app.video.action_scheduler import schedule_scene_actions
from app.video.blender_scene_adapter import blender_specification_from_scene
from app.video.scene_spec import compile_scene
from tests.action_storyboard_fixtures import interaction_storyboards


@pytest.mark.parametrize(
    "storyboard",
    interaction_storyboards(),
    ids=("industrial-automation", "everyday-interaction", "mechanism"),
)
def test_distinct_storyboards_use_the_same_interaction_pipeline(storyboard):
    scene = compile_scene(storyboard, storyboard.scenes[0])

    schedule = schedule_scene_actions(scene)
    blender = blender_specification_from_scene(scene)

    assert scene.scene_id == storyboard.scenes[0].id
    assert schedule.execution_status == "ready"
    assert len(blender.objects) == len(scene.entities) - 1
    assert len(blender.action_events) == len(scene.actions)
    assert all(
        event["execution_status"] == "scheduled"
        for event in blender.action_events
    )


def test_relationship_entities_keep_declared_transforms_before_first_action():
    storyboard = interaction_storyboards()[0]
    scene = compile_scene(storyboard, storyboard.scenes[0])
    blender = blender_specification_from_scene(scene)
    part = next(item for item in blender.objects if item.object_id == "PART")

    assert part.keyframes[0] == {
        "frame": 1,
        "interpolation": "CONSTANT",
        "location": (-0.5, 0.0, 0.7),
        "rotation_euler": (0.0, 0.0, 0.0),
        "scale": (1.0, 1.0, 1.0),
    }


def test_transfer_detaches_at_start_and_attaches_to_destination_at_end():
    storyboard = interaction_storyboards()[1]
    scene = compile_scene(storyboard, storyboard.scenes[0])

    transition = [
        item
        for item in schedule_scene_actions(scene).relationship_transitions
        if item.action_id == "pour-water"
    ]

    assert [(item.operation, item.frame) for item in transition] == [
        ("detach", 23),
        ("transfer", 31),
    ]
    assert transition[0].parent_entity_id == "CUP"
    assert transition[1].parent_entity_id == "GLASS"


def test_transfer_animation_uses_explicit_world_start_position():
    storyboard = interaction_storyboards()[1]
    scene = compile_scene(storyboard, storyboard.scenes[0])
    blender = blender_specification_from_scene(scene)
    water = next(item for item in blender.objects if item.object_id == "WATER")

    assert water.keyframes[1]["location"] == (1.45, 0.0, 0.82)
    assert water.keyframes[-1]["location"] == (1.45, 0.0, 0.3)


def test_place_moves_object_before_attaching_it_to_surface():
    storyboard = interaction_storyboards()[1]
    scene = compile_scene(storyboard, storyboard.scenes[0])
    schedule = schedule_scene_actions(scene)
    cup_transitions = [
        item
        for item in schedule.relationship_transitions
        if item.entity_id == "CUP"
    ]
    blender = blender_specification_from_scene(scene)
    cup = next(item for item in blender.objects if item.object_id == "CUP")

    assert [item.operation for item in cup_transitions] == [
        "attach",
        "detach",
        "place",
    ]
    assert cup.keyframes[1]["location"] == (1.45, 0.0, 0.72)
    assert cup.keyframes[-1]["location"] == (1.2, 0.0, 0.21)
