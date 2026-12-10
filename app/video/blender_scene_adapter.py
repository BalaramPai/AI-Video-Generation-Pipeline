from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from app.video.blender import (
    BlenderLight,
    BlenderObject,
    BlenderSceneSpecification,
)
from app.video.action_scheduler import schedule_scene_actions
from app.video.scene_spec import (
    ActionRegistry,
    DEFAULT_ACTION_REGISTRY,
    SceneAction,
    SceneEntity,
    SceneSpecification,
)


OperationHandler = Callable[
    [SceneAction, SceneEntity, int, int],
    tuple[Mapping[str, object], ...],
]


class BlenderOperationRegistry:
    def __init__(self) -> None:
        self._handlers: dict[str, OperationHandler] = {}

    def register(
        self,
        operation: str,
        handler: OperationHandler,
    ) -> None:
        normalized = operation.strip().casefold()
        if not normalized:
            raise ValueError("Blender operation name must not be empty.")
        if normalized in self._handlers:
            raise ValueError(
                f"Blender operation {normalized!r} is already registered."
            )
        self._handlers[normalized] = handler

    def get(self, operation: str) -> OperationHandler:
        try:
            return self._handlers[operation.casefold()]
        except KeyError as exc:
            raise ValueError(
                f"Blender has no generic handler for operation "
                f"{operation!r}; use a registered specialized builder or "
                "add an operation adapter."
            ) from exc


def _vector(
    value: Any,
    *,
    name: str,
) -> tuple[float, float, float]:
    if (
        not isinstance(value, (list, tuple))
        or len(value) != 3
        or any(isinstance(item, bool) or not isinstance(item, (int, float))
               for item in value)
        or any(
            not math.isfinite(float(item))
            for item in value
            if isinstance(item, (int, float)) and not isinstance(item, bool)
        )
    ):
        raise ValueError(f"{name} must be a three-number vector.")
    return tuple(float(item) for item in value)


def _keyframes_for(
    start: int,
    end: int,
    interpolation: str = "BEZIER",
    **channels: object,
) -> tuple[Mapping[str, object], ...]:
    initial = {"frame": start, "interpolation": interpolation}
    final = {"frame": end, "interpolation": interpolation}
    for channel, values in channels.items():
        initial[channel] = values[0]
        final[channel] = values[1]
    return initial, final


def _interpolation(action: SceneAction) -> str:
    easing = (action.easing or "bezier").casefold()
    return "LINEAR" if easing == "linear" else "BEZIER"


def _move(
    action: SceneAction,
    entity: SceneEntity,
    start: int,
    end: int,
) -> tuple[Mapping[str, object], ...]:
    if entity.position is None:
        raise ValueError(
            f"Move action {action.action_id!r} needs the entity's initial "
            "position in the scene specification."
        )
    destination = _vector(
        action.parameters.get("destination_position"),
        name=f"Action {action.action_id} destination_position",
    )
    initial_position = _vector(
        action.parameters.get("start_position", entity.position),
        name=f"Action {action.action_id} start_position",
    )
    return _keyframes_for(
        start,
        end,
        interpolation=_interpolation(action),
        location=(initial_position, destination),
    )


def _rotate(
    action: SceneAction,
    entity: SceneEntity,
    start: int,
    end: int,
) -> tuple[Mapping[str, object], ...]:
    if entity.orientation is None:
        raise ValueError(
            f"Rotate action {action.action_id!r} needs the entity's initial "
            "orientation in the scene specification."
        )
    destination = _vector(
        action.parameters.get("destination_orientation"),
        name=f"Action {action.action_id} destination_orientation",
    )
    return _keyframes_for(
        start,
        end,
        interpolation=_interpolation(action),
        rotation_euler=(entity.orientation, destination),
    )


def _scale(
    action: SceneAction,
    _entity: SceneEntity,
    start: int,
    end: int,
) -> tuple[Mapping[str, object], ...]:
    initial = _vector(
        action.parameters.get("initial_scale", (1.0, 1.0, 1.0)),
        name=f"Action {action.action_id} initial_scale",
    )
    destination = _vector(
        action.parameters.get("destination_scale"),
        name=f"Action {action.action_id} destination_scale",
    )
    return _keyframes_for(
        start,
        end,
        interpolation=_interpolation(action),
        scale=(initial, destination),
    )


def _follow_path(
    action: SceneAction,
    entity: SceneEntity,
    start: int,
    end: int,
) -> tuple[Mapping[str, object], ...]:
    path = action.parameters.get("path")
    if (
        not isinstance(path, (list, tuple))
        or len(path) < 2
        or entity.position is None
    ):
        raise ValueError(
            f"Action {action.action_id!r} follow_path needs at least two "
            "path positions and an initial entity position."
        )
    points = [_vector(point, name=f"Action {action.action_id} path") for point in path]
    if points[0] != entity.position:
        raise ValueError(
            f"Action {action.action_id!r} path must begin at the entity's "
            "declared initial position."
        )
    duration_frames = end - start
    if duration_frames < len(points) - 1:
        raise ValueError(
            f"Action {action.action_id!r} path has more segments than "
            "available animation frames."
        )
    return tuple(
        {
            "frame": round(start + index * duration_frames / (len(points) - 1)),
            "location": point,
            "interpolation": _interpolation(action),
        }
        for index, point in enumerate(points)
    )


def _move_operation(
    action: SceneAction,
    entity: SceneEntity,
    start: int,
    end: int,
) -> tuple[Mapping[str, object], ...]:
    if "path" in action.parameters:
        return _follow_path(action, entity, start, end)
    return _move(action, entity, start, end)


def _camera_keyframes(
    action: SceneAction,
    scene: SceneSpecification,
    start: int,
    end: int,
    *,
    initial_position: tuple[float, float, float] | None = None,
    initial_target: tuple[float, float, float] | None = None,
    initial_lens_mm: float | None = None,
) -> tuple[Mapping[str, object], ...]:
    initial_position = initial_position or scene.camera.position
    initial_target = initial_target or scene.camera.target
    if initial_position is None or initial_target is None:
        raise ValueError(
            f"Camera action {action.action_id!r} needs initial camera "
            "position and target."
        )
    initial_position = _vector(
        initial_position,
        name=f"Camera action {action.action_id} initial position",
    )
    initial_target = _vector(
        initial_target,
        name=f"Camera action {action.action_id} initial target",
    )
    destination_position = action.parameters.get(
        "destination_position",
        initial_position,
    )
    destination_target = action.parameters.get(
        "destination_target",
        initial_target,
    )
    if action.operation.casefold() == "camera_move" and (
        "destination_position" not in action.parameters
    ):
        raise ValueError(
            f"Camera move {action.action_id!r} needs destination_position."
        )
    if action.operation.casefold() == "camera_focus" and (
        "destination_target" not in action.parameters
    ):
        raise ValueError(
            f"Camera focus {action.action_id!r} needs destination_target."
        )
    initial_lens = initial_lens_mm or scene.camera.lens_mm or 50.0
    destination_lens = action.parameters.get(
        "destination_lens_mm",
        initial_lens,
    )
    if (
        isinstance(destination_lens, bool)
        or not isinstance(destination_lens, (int, float))
        or not math.isfinite(float(destination_lens))
        or float(destination_lens) <= 0
    ):
        raise ValueError(
            f"Camera action {action.action_id!r} destination_lens_mm "
            "must be a positive finite number."
        )
    return _keyframes_for(
        start,
        end,
        interpolation=_interpolation(action),
        location=(
            initial_position,
            _vector(
                destination_position,
                name=f"Camera action {action.action_id} destination position",
            ),
        ),
        target=(
            initial_target,
            _vector(
                destination_target,
                name=f"Camera action {action.action_id} destination target",
            ),
        ),
        lens_mm=(initial_lens, float(destination_lens)),
    )


def _visibility(
    hide_at_start: bool,
) -> OperationHandler:
    def handle(
        _action: SceneAction,
        _entity: SceneEntity,
        start: int,
        end: int,
    ) -> tuple[Mapping[str, object], ...]:
        return (
            {"frame": start, "hide_render": hide_at_start},
            {"frame": end, "hide_render": not hide_at_start},
        )

    return handle


DEFAULT_BLENDER_OPERATIONS = BlenderOperationRegistry()
DEFAULT_BLENDER_OPERATIONS.register("move", _move)
DEFAULT_BLENDER_OPERATIONS.register("translate", _move_operation)
DEFAULT_BLENDER_OPERATIONS.register("follow_path", _follow_path)
DEFAULT_BLENDER_OPERATIONS.register("push", _move_operation)
DEFAULT_BLENDER_OPERATIONS.register("pull", _move_operation)
DEFAULT_BLENDER_OPERATIONS.register("enter", _move_operation)
DEFAULT_BLENDER_OPERATIONS.register("exit", _move_operation)
DEFAULT_BLENDER_OPERATIONS.register("flow", _move_operation)
DEFAULT_BLENDER_OPERATIONS.register("settle", _move_operation)
DEFAULT_BLENDER_OPERATIONS.register("rise", _move_operation)
DEFAULT_BLENDER_OPERATIONS.register("pour", _move_operation)
DEFAULT_BLENDER_OPERATIONS.register("transfer", _move_operation)
DEFAULT_BLENDER_OPERATIONS.register("place", _move_operation)
DEFAULT_BLENDER_OPERATIONS.register("collect", _move_operation)
DEFAULT_BLENDER_OPERATIONS.register("rotate", _rotate)
DEFAULT_BLENDER_OPERATIONS.register("scale", _scale)
DEFAULT_BLENDER_OPERATIONS.register("fill", _scale)
DEFAULT_BLENDER_OPERATIONS.register("drain", _scale)
DEFAULT_BLENDER_OPERATIONS.register("appear", _visibility(True))
DEFAULT_BLENDER_OPERATIONS.register("disappear", _visibility(False))


def _blender_primitive(shape: str | None, entity_id: str) -> str:
    if shape is None:
        raise ValueError(
            f"Scene entity {entity_id!r} has no declared shape. "
            "Deterministic Blender construction requires explicit geometry."
        )
    primitives = {
        "box": "cube",
        "cube": "cube",
        "sphere": "uv_sphere",
        "uv_sphere": "uv_sphere",
        "cylinder": "cylinder",
        "plane": "plane",
        "wave_surface": "wave_surface",
        "asset": "asset",
    }
    try:
        return primitives[shape.casefold()]
    except KeyError as exc:
        raise ValueError(
            f"Scene entity {entity_id!r} uses unsupported generic shape "
            f"{shape!r}."
        ) from exc


def blender_specification_from_scene(
    scene: SceneSpecification,
    *,
    operation_registry: BlenderOperationRegistry = DEFAULT_BLENDER_OPERATIONS,
    action_registry: ActionRegistry = DEFAULT_ACTION_REGISTRY,
) -> BlenderSceneSpecification:
    if scene.execution_status != "ready":
        raise ValueError(
            f"Scene {scene.scene_id!r} is {scene.execution_status}; resolve "
            "its compilation issues before deterministic Blender execution."
        )
    if scene.camera.position is None or scene.camera.target is None:
        raise ValueError(
            f"Scene {scene.scene_id!r} needs explicit camera position and "
            "target for generic Blender execution."
        )

    schedule = schedule_scene_actions(
        scene,
        action_registry=action_registry,
    )
    if schedule.execution_status != "ready":
        raise ValueError(
            f"Scene {scene.scene_id!r} action schedule needs review: "
            + "; ".join(issue.message for issue in schedule.issues)
        )
    entity_by_id = {entity.entity_id: entity for entity in scene.entities}
    keyframes: dict[str, list[Mapping[str, object]]] = {
        entity_id: [] for entity_id in entity_by_id
    }
    camera_keyframes: list[Mapping[str, object]] = []
    camera_position = scene.camera.position
    camera_target = scene.camera.target
    camera_lens_mm = scene.camera.lens_mm or 50.0
    positions = {
        entity.entity_id: entity.position
        for entity in scene.entities
        if entity.position is not None
    }
    orientations = {
        entity.entity_id: entity.orientation
        for entity in scene.entities
        if entity.orientation is not None
    }
    for scheduled in schedule.actions:
        action = scheduled.action
        if action.operation.casefold() in {"camera_move", "camera_focus"}:
            action_camera_keyframes = _camera_keyframes(
                action,
                scene,
                scheduled.start_frame,
                scheduled.end_frame,
                initial_position=camera_position,
                initial_target=camera_target,
                initial_lens_mm=camera_lens_mm,
            )
            camera_keyframes.extend(action_camera_keyframes)
            final_camera_keyframe = action_camera_keyframes[-1]
            camera_position = _vector(
                final_camera_keyframe["location"],
                name=f"Camera action {action.action_id} final position",
            )
            camera_target = _vector(
                final_camera_keyframe["target"],
                name=f"Camera action {action.action_id} final target",
            )
            camera_lens_mm = float(final_camera_keyframe["lens_mm"])
            continue
        target_id = action.target_entity_id
        if target_id is None:
            continue
        definition = action_registry.definition(action.operation)
        if not definition.visual_effect:
            continue
        if definition.relationship_effect not in {"none", "place", "transfer"}:
            continue
        if (
            definition.relationship_effect == "place"
            and "destination_position" not in action.parameters
        ):
            continue
        handler = operation_registry.get(action.operation)
        entity = entity_by_id[target_id].model_copy(
            update={
                "position": positions.get(target_id),
                "orientation": orientations.get(target_id),
            }
        )
        action_keyframes = handler(
            action,
            entity,
            scheduled.start_frame,
            scheduled.end_frame,
        )
        keyframes[target_id].extend(action_keyframes)
        if "location" in definition.transform_channels and action_keyframes:
            final_location = action_keyframes[-1].get("location")
            if final_location is not None:
                positions[target_id] = tuple(final_location)
        if (
            "rotation_euler" in definition.transform_channels
            and action_keyframes
        ):
            final_rotation = action_keyframes[-1].get("rotation_euler")
            if final_rotation is not None:
                orientations[target_id] = tuple(final_rotation)

    relationship_entities = {
        item.entity_id for item in schedule.relationship_transitions
    }
    for entity in scene.entities:
        entity_keyframes = keyframes[entity.entity_id]
        if not entity_keyframes and entity.entity_id not in relationship_entities:
            continue
        first_frame = min(
            (int(item["frame"]) for item in entity_keyframes),
            default=1,
        )
        if entity_keyframes and first_frame <= 1:
            continue
        channels = {
            channel
            for item in entity_keyframes
            for channel in ("location", "rotation_euler", "scale")
            if channel in item
        }
        if entity.entity_id in relationship_entities:
            channels.update(("location", "rotation_euler", "scale"))
        initial_keyframe: dict[str, object] = {
            "frame": 1,
            "interpolation": "CONSTANT",
        }
        if "location" in channels and entity.position is not None:
            initial_keyframe["location"] = entity.position
        if "rotation_euler" in channels:
            initial_keyframe["rotation_euler"] = (
                entity.orientation or (0.0, 0.0, 0.0)
            )
        if "scale" in channels:
            initial_keyframe["scale"] = (1.0, 1.0, 1.0)
        if len(initial_keyframe) > 2:
            entity_keyframes.insert(0, initial_keyframe)

    objects_by_id = {
        entity.entity_id: entity
        for entity in scene.entities
        if entity.entity_type != "environment" or entity.shape is not None
    }

    objects: list[BlenderObject] = []
    for entity_id, entity in objects_by_id.items():
        if entity.position is None or entity.dimensions is None:
            raise ValueError(
                f"Scene entity {entity.entity_id!r} needs explicit position "
                "and dimensions for generic Blender execution."
            )
        appearance = entity.appearance
        color_value = appearance.get("color", (0.55, 0.58, 0.62, 1.0))
        if (
            not isinstance(color_value, (list, tuple))
            or len(color_value) != 4
        ):
            raise ValueError(
                f"Scene entity {entity.entity_id!r} appearance.color must be "
                "an RGBA vector."
            )
        asset_path = (
            str(Path(entity.asset_uri).expanduser())
            if entity.asset_uri is not None
            else None
        )
        primitive = _blender_primitive(entity.shape, entity.entity_id)
        if primitive == "asset" and asset_path is None:
            raise ValueError(
                f"Scene entity {entity.entity_id!r} declares shape 'asset' "
                "but has no asset_uri."
            )
        objects.append(
            BlenderObject(
                name=entity.name,
                object_id=entity_id,
                description=str(
                    entity.visual_properties.get("description", "")
                ),
                primitive=primitive,
                location=entity.position,
                rotation_euler=entity.orientation or (0.0, 0.0, 0.0),
                dimensions=entity.dimensions,
                color=tuple(float(value) for value in color_value),
                metallic=float(appearance.get("metallic", 0.0)),
                roughness=float(appearance.get("roughness", 0.5)),
                material_alpha=float(appearance.get("alpha", color_value[3])),
                transmission=float(appearance.get("transmission", 0.0)),
                smooth_shading=bool(appearance.get("smooth_shading", False)),
                asset_path=asset_path,
                keyframes=tuple(keyframes[entity_id]),
            )
        )
    if not objects:
        raise ValueError(
            f"Scene {scene.scene_id!r} has no renderable entities."
        )

    blender_relationships = []
    for entity in objects_by_id.values():
        for relationship in entity.relationships:
            if relationship.target_entity_id not in objects_by_id:
                raise ValueError(
                    f"Relationship parent {relationship.target_entity_id!r} "
                    "has no renderable geometry."
                )
            blender_relationships.append(
                {
                    "operation": "initial",
                    "entity_id": entity.entity_id,
                    "parent_entity_id": relationship.target_entity_id,
                    "relation": relationship.relation,
                    "frame": 1,
                    "sequence_order": -1,
                }
            )
    for transition in schedule.relationship_transitions:
        if transition.entity_id not in objects_by_id:
            raise ValueError(
                f"Relationship child {transition.entity_id!r} has no "
                "renderable geometry."
            )
        if (
            transition.parent_entity_id is not None
            and transition.parent_entity_id not in objects_by_id
        ):
            raise ValueError(
                f"Relationship parent {transition.parent_entity_id!r} has "
                "no renderable geometry."
            )
        blender_relationships.append(
            {
                "operation": transition.operation,
                "entity_id": transition.entity_id,
                "parent_entity_id": transition.parent_entity_id,
                "relation": transition.relation,
                "frame": transition.frame,
                "action_id": transition.action_id,
                "sequence_order": next(
                    item.action.sequence_order
                    for item in schedule.actions
                    if item.action.action_id == transition.action_id
                ),
            }
        )

    return BlenderSceneSpecification(
        scene_id=scene.scene_id,
        description=scene.visual_description,
        genre=scene.genre,
        visual_style=scene.visual_style,
        objects=tuple(objects),
        camera_location=scene.camera.position,
        camera_target=scene.camera.target,
        camera_lens_mm=scene.camera.lens_mm or 50.0,
        camera_keyframes=tuple(camera_keyframes),
        resolution=scene.resolution,
        frame_rate=scene.frame_rate,
        frame_start=1,
        frame_end=max(1, round(scene.duration_seconds * scene.frame_rate)),
        lights=(BlenderLight(),),
        relationship_keyframes=tuple(blender_relationships),
        action_events=tuple(
            {
                "action_id": item.action.action_id,
                "operation": item.action.operation,
                "start_frame": item.start_frame,
                "end_frame": item.end_frame,
                "target_entity_id": item.action.target_entity_id,
                "source_entity_id": item.action.source_entity_id,
                "destination_entity_id": item.action.destination_entity_id,
                "execution_status": item.execution_status,
            }
            for item in schedule.actions
        ),
    )
