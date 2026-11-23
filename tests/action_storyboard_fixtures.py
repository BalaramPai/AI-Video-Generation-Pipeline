from __future__ import annotations

from typing import Any

from app.storyboard.models import (
    Camera,
    Continuity,
    Location,
    Project,
    Scene,
    Storyboard,
)


def _storyboard(
    *,
    title: str,
    action: str,
    specification: dict[str, Any],
) -> Storyboard:
    scene_id = str(specification["scene_id"])
    duration = int(specification["duration_seconds"])
    return Storyboard(
        video_type="machine_animation",
        genre_config={
            "scene_planning": {
                scene_id: {
                    "scene_specification": specification,
                }
            }
        },
        project=Project(
            title=title,
            description=action,
            duration_seconds=duration,
            aspect_ratio="16:9",
            visual_style="Clear, neutral instructional visualization",
        ),
        characters=[],
        locations=[
            Location(
                id="ENV",
                name="Environment",
                description="A neutral uncluttered studio.",
                lighting="Soft, even studio lighting.",
                visual_style="Neutral engineering visualization",
            )
        ],
        props=[],
        scenes=[
            Scene(
                id=scene_id,
                previous_scene_id=None,
                duration_seconds=duration,
                location_id="ENV",
                character_ids=[],
                prop_ids=[],
                action=action,
                visual_description=action,
                camera=Camera(
                    shot_type="Three-quarter view",
                    angle="Eye-level",
                    movement="Locked",
                ),
                continuity=Continuity(
                    previous_scene_id=None,
                    character_state="All entities preserve their declared IDs.",
                    environment_state="The environment remains static.",
                    required_start_state="Entities begin in declared positions.",
                    ending_state="All scheduled actions complete.",
                ),
            )
        ],
    )


def industrial_automation_storyboard() -> Storyboard:
    specification = {
        "scene_id": "AUTOMATION",
        "duration_seconds": 4,
        "resolution": [480, 270],
        "frame_rate": 12,
        "environment": {"entity_id": "ENV", "name": "Environment"},
        "camera": {
            "shot_type": "Three-quarter view",
            "position": [5.0, -7.0, 3.5],
            "target": [0.0, 0.0, 0.2],
        },
        "entities": [
            {"entity_id": "ENV", "name": "Environment", "entity_type": "environment"},
            {
                "entity_id": "ROBOT",
                "name": "Robot",
                "entity_type": "mechanism",
                "shape": "cube",
                "position": [-1.0, 0.0, 0.6],
                "dimensions": [0.45, 0.45, 1.2],
                "appearance": {"color": [0.12, 0.35, 0.72, 1.0], "metallic": 0.35},
            },
            {
                "entity_id": "PART",
                "name": "Part",
                "entity_type": "object",
                "shape": "cube",
                "position": [-0.5, 0.0, 0.7],
                "dimensions": [0.32, 0.32, 0.32],
                "appearance": {"color": [0.9, 0.52, 0.08, 1.0], "metallic": 0.15},
            },
            {
                "entity_id": "CONVEYOR",
                "name": "Conveyor",
                "entity_type": "mechanism",
                "shape": "cube",
                "position": [1.5, 0.0, -0.1],
                "dimensions": [1.8, 0.9, 0.3],
                "appearance": {"color": [0.22, 0.24, 0.27, 1.0], "metallic": 0.35},
            },
        ],
        "actions": [
            {
                "action_id": "pick-up-part",
                "operation": "pick_up",
                "sequence_order": 0,
                "start_time_seconds": 0.4,
                "end_time_seconds": 0.9,
                "target_entity_id": "PART",
                "source_entity_id": "ROBOT",
                "postconditions": ["held_by:ROBOT"],
            },
            {
                "action_id": "carry-part",
                "operation": "move",
                "sequence_order": 1,
                "start_time_seconds": 0.9,
                "end_time_seconds": 2.5,
                "target_entity_id": "ROBOT",
                "parameters": {
                    "destination_position": [1.0, 0.0, 0.05],
                },
            },
            {
                "action_id": "place-part",
                "operation": "place",
                "sequence_order": 2,
                "start_time_seconds": 2.5,
                "end_time_seconds": 3.0,
                "target_entity_id": "PART",
                "destination_entity_id": "CONVEYOR",
                "preconditions": ["held_by:ROBOT"],
                "postconditions": ["placed_on:CONVEYOR"],
            },
        ],
    }
    return _storyboard(
        title="Industrial automation interaction",
        action="A robot picks up a part, carries it, and places it on a conveyor.",
        specification=specification,
    )


def everyday_interaction_storyboard() -> Storyboard:
    specification = {
        "scene_id": "EVERYDAY",
        "duration_seconds": 4,
        "resolution": [480, 270],
        "frame_rate": 12,
        "environment": {"entity_id": "ENV", "name": "Environment"},
        "camera": {
            "shot_type": "Three-quarter view",
            "position": [5.0, -7.0, 3.5],
            "target": [0.0, 0.0, 0.25],
        },
        "entities": [
            {"entity_id": "ENV", "name": "Environment", "entity_type": "environment"},
            {
                "entity_id": "PERSON",
                "name": "Person",
                "entity_type": "character",
                "shape": "cube",
                "position": [-1.0, 0.0, 0.55],
                "dimensions": [0.45, 0.45, 1.1],
                "appearance": {"color": [0.2, 0.48, 0.76, 1.0]},
            },
            {
                "entity_id": "CUP",
                "name": "Cup",
                "entity_type": "object",
                "shape": "cylinder",
                "position": [-0.55, 0.0, 0.72],
                "dimensions": [0.28, 0.28, 0.42],
                "appearance": {"color": [0.86, 0.82, 0.7, 1.0]},
            },
            {
                "entity_id": "WATER",
                "name": "Water",
                "entity_type": "liquid",
                "shape": "uv_sphere",
                "position": [-0.55, 0.0, 0.82],
                "dimensions": [0.14, 0.14, 0.14],
                "appearance": {"color": [0.15, 0.58, 0.9, 1.0], "transmission": 0.1},
                "relationships": [
                    {
                        "relation": "contained_by",
                        "target_entity_id": "CUP",
                        "evidence": "Declared starting containment.",
                    }
                ],
            },
            {
                "entity_id": "GLASS",
                "name": "Glass",
                "entity_type": "object",
                "shape": "cylinder",
                "position": [1.45, 0.0, 0.2],
                "dimensions": [0.34, 0.34, 0.4],
                "appearance": {"color": [0.55, 0.78, 0.9, 1.0], "alpha": 0.45},
            },
            {
                "entity_id": "TABLE",
                "name": "Table",
                "entity_type": "surface",
                "shape": "cube",
                "position": [1.2, 0.0, -0.15],
                "dimensions": [1.8, 1.2, 0.3],
                "appearance": {"color": [0.42, 0.25, 0.14, 1.0]},
            },
        ],
        "actions": [
            {
                "action_id": "pick-up-cup",
                "operation": "pick_up",
                "sequence_order": 0,
                "start_time_seconds": 0.3,
                "end_time_seconds": 0.8,
                "target_entity_id": "CUP",
                "source_entity_id": "PERSON",
                "postconditions": ["held_by:PERSON"],
            },
            {
                "action_id": "move-person",
                "operation": "move",
                "sequence_order": 1,
                "start_time_seconds": 0.8,
                "end_time_seconds": 1.8,
                "target_entity_id": "PERSON",
                "parameters": {"destination_position": [1.0, 0.0, 0.55]},
            },
            {
                "action_id": "pour-water",
                "operation": "pour",
                "sequence_order": 2,
                "start_time_seconds": 1.8,
                "end_time_seconds": 2.5,
                "target_entity_id": "WATER",
                "source_entity_id": "CUP",
                "destination_entity_id": "GLASS",
                "parameters": {
                    "start_position": [1.45, 0.0, 0.82],
                    "destination_position": [1.45, 0.0, 0.3],
                },
                "preconditions": ["contained_by:CUP"],
                "postconditions": ["transferred_to:GLASS"],
            },
            {
                "action_id": "place-cup",
                "operation": "place",
                "sequence_order": 3,
                "start_time_seconds": 2.5,
                "end_time_seconds": 3.1,
                "target_entity_id": "CUP",
                "destination_entity_id": "TABLE",
                "preconditions": ["held_by:PERSON"],
                "postconditions": ["placed_on:TABLE"],
                "parameters": {
                    "start_position": [1.45, 0.0, 0.72],
                    "destination_position": [1.2, 0.0, 0.21],
                },
            },
        ],
    }
    return _storyboard(
        title="Everyday character interaction",
        action="A person picks up a cup, pours water into a glass, then places the cup on a table.",
        specification=specification,
    )


def coordinated_mechanism_storyboard() -> Storyboard:
    specification = {
        "scene_id": "MECHANISM",
        "duration_seconds": 4,
        "resolution": [480, 270],
        "frame_rate": 12,
        "environment": {"entity_id": "ENV", "name": "Environment"},
        "camera": {
            "shot_type": "Three-quarter view",
            "position": [5.0, -7.0, 3.5],
            "target": [0.0, 0.0, 0.0],
        },
        "entities": [
            {"entity_id": "ENV", "name": "Environment", "entity_type": "environment"},
            {
                "entity_id": "CRANK",
                "name": "Crank",
                "entity_type": "mechanism",
                "shape": "cylinder",
                "position": [-0.8, 0.0, 0.0],
                "orientation": [0.0, 0.0, 0.0],
                "dimensions": [0.8, 0.25, 0.8],
                "appearance": {"color": [0.72, 0.74, 0.78, 1.0], "metallic": 0.75},
            },
            {
                "entity_id": "SLIDER",
                "name": "Slider",
                "entity_type": "mechanism",
                "shape": "cube",
                "position": [0.0, 0.0, 0.0],
                "dimensions": [0.48, 0.48, 0.48],
                "appearance": {"color": [0.88, 0.36, 0.12, 1.0], "metallic": 0.2},
            },
            {
                "entity_id": "ROD",
                "name": "Connecting rod",
                "entity_type": "mechanism",
                "shape": "cube",
                "position": [-0.4, 0.0, 0.0],
                "dimensions": [0.9, 0.12, 0.12],
                "appearance": {"color": [0.34, 0.38, 0.44, 1.0], "metallic": 0.55},
            },
        ],
        "actions": [
            {
                "action_id": "rotate-crank",
                "operation": "rotate",
                "sequence_order": 0,
                "start_time_seconds": 0.5,
                "end_time_seconds": 3.5,
                "target_entity_id": "CRANK",
                "easing": "linear",
                "execution_mode": "parallel",
                "parallel_group": "mechanism-cycle",
                "parameters": {"destination_orientation": [0.0, 0.0, 6.283185307]},
            },
            {
                "action_id": "translate-slider",
                "operation": "move",
                "sequence_order": 1,
                "start_time_seconds": 0.5,
                "end_time_seconds": 3.5,
                "target_entity_id": "SLIDER",
                "easing": "bezier",
                "execution_mode": "parallel",
                "parallel_group": "mechanism-cycle",
                "parameters": {"destination_position": [0.8, 0.0, 0.0]},
            },
            {
                "action_id": "move-rod",
                "operation": "move",
                "sequence_order": 2,
                "start_time_seconds": 0.5,
                "end_time_seconds": 3.5,
                "target_entity_id": "ROD",
                "execution_mode": "parallel",
                "parallel_group": "mechanism-cycle",
                "parameters": {"destination_position": [0.4, 0.0, 0.0]},
            },
        ],
    }
    return _storyboard(
        title="Coordinated mechanical animation",
        action="A crank rotates while the slider and connecting rod move together.",
        specification=specification,
    )


def interaction_storyboards() -> tuple[Storyboard, ...]:
    return (
        industrial_automation_storyboard(),
        everyday_interaction_storyboard(),
        coordinated_mechanism_storyboard(),
    )
