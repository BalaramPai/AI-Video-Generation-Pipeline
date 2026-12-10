from __future__ import annotations

import math
import re
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Mapping

from app.storyboard.models import Scene, Storyboard
from app.video.backends.registry import BackendRegistry, BackendRoute
from app.video.scene_spec import SceneLayer, SceneSpecification, compile_scene


@dataclass(frozen=True)
class LayerExecutionPlan:
    layer: SceneLayer
    backend_route: BackendRoute

    def to_dict(self) -> dict[str, object]:
        return {
            "layer": self.layer.model_dump(mode="json"),
            "backend_route": self.backend_route.to_dict(),
        }


@dataclass(frozen=True)
class SceneExecutionPlan:
    scene_id: str
    genre: str | None
    objective: str
    visual_content: str
    object_relationships: tuple[str, ...]
    object_ids: tuple[str, ...]
    character_requirements: tuple[str, ...]
    camera_requirements: Mapping[str, str | None]
    motion_requirements: tuple[str, ...]
    geometry_requirements: tuple[str, ...]
    physical_constraints: tuple[str, ...]
    visual_style: str
    continuity_requirements: Mapping[str, str | None]
    reference_requirements: tuple[str, ...]
    required_reference_capabilities: tuple[str, ...]
    duration_seconds: int
    aspect_ratio: str
    required_capabilities: tuple[str, ...]
    backend_configuration: Mapping[str, object]
    preferred_reference_backend: str | None
    backend_route: BackendRoute
    auxiliary_routes: Mapping[str, BackendRoute]
    layer_routes: Mapping[str, BackendRoute]
    registered_visual_context: str = ""
    scene_specification: SceneSpecification | None = None

    def to_dict(self) -> dict[str, object]:
        result = asdict(self)
        result["backend_route"] = self.backend_route.to_dict()
        result["auxiliary_routes"] = {
            group: route.to_dict()
            for group, route in self.auxiliary_routes.items()
        }
        result["layer_routes"] = {
            layer_id: route.to_dict()
            for layer_id, route in self.layer_routes.items()
        }
        result["scene_specification"] = (
            self.scene_specification.model_dump(mode="json")
            if self.scene_specification is not None
            else None
        )
        return result


def _scene_planning_config(
    storyboard: Storyboard,
    scene_id: str,
) -> Mapping[str, Any]:
    planning_config = storyboard.genre_config.get("scene_planning", {})
    if not isinstance(planning_config, Mapping):
        raise ValueError("genre_config.scene_planning must be an object.")
    scene_config = planning_config.get(scene_id, {})
    if not isinstance(scene_config, Mapping):
        raise ValueError(
            f"scene_planning entry for {scene_id!r} must be an object."
        )
    return scene_config


def _text_tuple(*values: str) -> tuple[str, ...]:
    return tuple(value.strip() for value in values if value.strip())


def _camera_motion_requested(scene: SceneSpecification) -> bool:
    movement = scene.camera.movement.strip().casefold()
    if not movement:
        return False
    active_motion = re.search(
        r"\b(?:move|moves|moving|dolly|pan|panning|tilt|tilting|zoom|"
        r"track|tracking|crane|truck|orbit(?:s|ing)?|glide|gliding|"
        r"sweep|sweeping|push|pushing|pull|pulling|follow|following)\b",
        movement,
    )
    if active_motion:
        return True
    static_motion = re.search(
        r"\b(?:locked|static|stationary|fixed|still|steady|holds?|"
        r"no camera movement|no movement)\b",
        movement,
    )
    return static_motion is None


_CAMERA_ACTIONS = {"camera_move", "camera_focus"}


def _structured_blender_requirements(
    scene: SceneSpecification,
) -> tuple[str, ...]:
    if scene.layers or scene.execution_status != "ready":
        return ()
    renderable_entities = [
        entity
        for entity in scene.entities
        if entity.entity_type != "environment" or entity.shape is not None
    ]
    if not renderable_entities or any(
        entity.shape is None
        or entity.position is None
        or entity.dimensions is None
        for entity in renderable_entities
    ):
        return ()
    if scene.camera.position is None or scene.camera.target is None:
        return ()
    if scene.actions and any(
        action.start_time_seconds is None
        or action.end_time_seconds is None
        for action in scene.actions
    ):
        return ()
    requirements = {"geometry.3d", "geometry.deterministic"}
    if scene.actions:
        requirements.add("animation.keyframes")
    if any(
        action.operation.casefold() in _CAMERA_ACTIONS
        for action in scene.actions
    ):
        requirements.add("camera.animation")
    return tuple(sorted(requirements))


def plan_scene(
    storyboard: Storyboard,
    scene: Scene,
    backend_registry: BackendRegistry,
    *,
    preferred_backend: str | None = None,
    default_backend: str | None = None,
    strict_preference: bool = False,
    registered_visual_context: str = "",
) -> SceneExecutionPlan:
    locations = {location.id: location for location in storyboard.locations}
    characters = {character.id: character for character in storyboard.characters}
    props = {prop.id: prop for prop in storyboard.props}
    try:
        location = locations[scene.location_id]
    except KeyError as exc:
        raise ValueError(
            f"Scene {scene.id!r} references unknown location "
            f"{scene.location_id!r}."
        ) from exc

    config = _scene_planning_config(storyboard, scene.id)
    scene_specification = compile_scene(storyboard, scene)
    camera_actions = [
        action
        for action in scene_specification.actions
        if action.operation.casefold() in _CAMERA_ACTIONS
    ]
    prompted_camera_motion = (
        _camera_motion_requested(scene_specification)
        and not camera_actions
    )
    structured_requirements = _structured_blender_requirements(
        scene_specification
    )
    required_capabilities_value = config.get(
        "required_capabilities",
        ("video.render",),
    )
    if (
        not isinstance(required_capabilities_value, (list, tuple))
        or not all(
            isinstance(value, str) and value.strip()
            for value in required_capabilities_value
        )
    ):
        raise ValueError(
            f"Scene {scene.id!r} required_capabilities must be a list of "
            "non-empty strings."
        )
    all_required_capabilities = (
        set(required_capabilities_value) | set(structured_requirements)
    )
    if prompted_camera_motion:
        all_required_capabilities.add("camera.prompted_motion")
    if camera_actions and not scene_specification.layers:
        all_required_capabilities.add("camera.animation")
    if any(
        action.operation.casefold() in {"collide", "float"}
        for action in scene_specification.actions
    ):
        all_required_capabilities.add("physics.simulation")
    required_capabilities = tuple(sorted(all_required_capabilities))

    configured_override = config.get("backend")
    if preferred_backend is not None:
        selected_backend = preferred_backend
        selection_reason = "Selected by explicit scene backend override."
    elif configured_override is not None:
        selected_backend = configured_override
        selection_reason = "Selected by storyboard scene backend configuration."
    elif structured_requirements:
        selected_backend = "blender"
        selection_reason = (
            "Selected Blender because the Scene IR declares renderable "
            "geometry and executable deterministic requirements: "
            + ", ".join(structured_requirements)
        )
    elif prompted_camera_motion:
        selected_backend = default_backend
        selection_reason = (
            "Required a video backend with prompted camera-motion support "
            "because the storyboard describes camera movement without "
            "structured Blender camera keyframes."
        )
    else:
        selected_backend = default_backend
        selection_reason = (
            f"Selected configured default backend {default_backend!r}; "
            "the storyboard does not declare enough structured geometry "
            "to justify deterministic 3D routing."
            if default_backend is not None
            else (
                "Selected the first capability-compatible backend; the "
                "available metadata does not distinguish equivalent routes."
            )
        )
    if selected_backend is not None and not isinstance(selected_backend, str):
        raise ValueError(
            f"Scene {scene.id!r} backend preference must be a string."
        )
    fallback_backends = config.get("fallback_backends", ())
    if not isinstance(fallback_backends, (list, tuple)) or not all(
        isinstance(value, str) and value.strip()
        for value in fallback_backends
    ):
        raise ValueError(
            f"Scene {scene.id!r} fallback_backends must be a list of "
            "non-empty backend IDs."
        )
    route = None
    preference_error = None
    if selected_backend is not None:
        try:
            route = backend_registry.route(
                required_capabilities,
                backend_type="video",
                preferred_backend=selected_backend,
                aspect_ratio=storyboard.project.aspect_ratio,
                duration_seconds=scene.duration_seconds,
                output_format=".mp4",
            )
        except ValueError as exc:
            preference_error = exc
    if route is None and selected_backend is not None and not strict_preference:
        for fallback_backend in fallback_backends:
            try:
                route = backend_registry.route(
                    required_capabilities,
                    backend_type="video",
                    preferred_backend=fallback_backend,
                    aspect_ratio=storyboard.project.aspect_ratio,
                    duration_seconds=scene.duration_seconds,
                    output_format=".mp4",
                )
                route = BackendRoute(
                    backend_id=route.backend_id,
                    backend_type=route.backend_type,
                    required_capabilities=route.required_capabilities,
                    capabilities_used=route.capabilities_used,
                    reason=(
                        f"Preferred backend {selected_backend!r} could not "
                        f"execute this scene; selected configured fallback "
                        f"{route.backend_id!r}."
                    ),
                    alternatives=route.alternatives,
                )
                break
            except ValueError:
                continue
    if route is None and selected_backend == default_backend and not strict_preference:
        try:
            route = backend_registry.route(
                required_capabilities,
                backend_type="video",
                aspect_ratio=storyboard.project.aspect_ratio,
                duration_seconds=scene.duration_seconds,
                output_format=".mp4",
            )
            route = BackendRoute(
                backend_id=route.backend_id,
                backend_type=route.backend_type,
                required_capabilities=route.required_capabilities,
                capabilities_used=route.capabilities_used,
                reason=(
                    f"{selection_reason} Default backend "
                    f"{selected_backend!r} does not meet "
                    "this scene's requirements; selected an available "
                    "capability-compatible backend."
                ),
                alternatives=route.alternatives,
            )
        except ValueError:
            pass
    if route is not None and preference_error is None:
        route = replace(route, reason=selection_reason)
    if route is None:
        if preference_error is not None:
            raise preference_error
        route = backend_registry.route(
            required_capabilities,
            backend_type="video",
            aspect_ratio=storyboard.project.aspect_ratio,
            duration_seconds=scene.duration_seconds,
            output_format=".mp4",
        )
    raw_capability_groups = config.get("capability_groups", {})
    if not isinstance(raw_capability_groups, Mapping):
        raise ValueError(
            f"Scene {scene.id!r} capability_groups must be an object."
        )
    capability_groups: dict[str, tuple[str, ...]] = {}
    group_preferences: dict[str, str] = {}
    group_backend_types: dict[str, str] = {}
    for group, group_config in raw_capability_groups.items():
        if not isinstance(group, str) or not group.strip():
            raise ValueError("Capability group names must be non-empty strings.")
        if not isinstance(group_config, Mapping):
            raise ValueError(
                f"Capability group {group!r} must be an object."
            )
        group_capabilities = group_config.get("required_capabilities", ())
        if not isinstance(group_capabilities, (list, tuple)) or not all(
            isinstance(value, str) and value.strip()
            for value in group_capabilities
        ):
            raise ValueError(
                f"Capability group {group!r} must define a list of "
                "required_capabilities."
            )
        capability_groups[group] = tuple(group_capabilities)
        backend_type = group_config.get("backend_type")
        if backend_type is not None:
            if not isinstance(backend_type, str) or not backend_type.strip():
                raise ValueError(
                    f"Capability group {group!r} backend_type must be a "
                    "non-empty string."
                )
            group_backend_types[group] = backend_type
        group_backend = group_config.get("backend")
        if group_backend is not None:
            if not isinstance(group_backend, str) or not group_backend.strip():
                raise ValueError(
                    f"Capability group {group!r} backend must be a "
                    "non-empty string."
                )
            group_preferences[group] = group_backend
    auxiliary_routes = backend_registry.route_combination(
        capability_groups,
        preferred_backends=group_preferences,
        backend_types=group_backend_types,
        aspect_ratio=storyboard.project.aspect_ratio,
    )
    if scene_specification.layers and auxiliary_routes:
        raise ValueError(
            f"Scene {scene.id!r} cannot combine legacy capability_groups "
            "with explicit scene layers; express each route as a layer."
        )
    layer_routes: dict[str, BackendRoute] = {}
    if scene_specification.layers:
        base_layers = [
            layer
            for layer in scene_specification.layers
            if layer.role.casefold() == "base"
        ]
        if len(base_layers) != 1:
            raise ValueError(
                f"Layered scene {scene.id!r} must define exactly one base "
                f"layer; found {len(base_layers)}."
            )
        unsupported_roles = [
            layer.layer_id
            for layer in scene_specification.layers
            if layer.role.casefold() not in {"base", "overlay"}
        ]
        if unsupported_roles:
            raise ValueError(
                "The current layer compositor supports only base and overlay "
                "roles; unsupported layers: "
                + ", ".join(unsupported_roles)
                + "."
            )
        for layer in scene_specification.layers:
            is_local = layer.source_uri is not None
            is_overlay = layer.role.casefold() == "overlay"
            layer_camera_actions = (
                set(layer.action_ids) & {action.action_id for action in camera_actions}
                if layer.action_ids
                else {action.action_id for action in camera_actions}
            )
            defaults: set[str]
            if is_local:
                defaults = {"media.local_input"}
                if is_overlay:
                    defaults.add("video.alpha_composite")
            elif is_overlay and layer.layer_type == "animation":
                defaults = {
                    "video.render",
                    "animation.keyframes",
                    "render.alpha_video",
                }
            elif is_overlay:
                raise ValueError(
                    f"Overlay layer {layer.layer_id!r} needs a local "
                    "source_uri or a transparent animation backend."
                )
            elif layer.layer_type == "image":
                raise ValueError(
                    f"Base image layer {layer.layer_id!r} needs a local "
                    "source_uri."
                )
            else:
                defaults = {
                    "video.render",
                    "video.image_to_video",
                    "reference.first_frame",
                }
            if (
                not is_local
                and not is_overlay
                and _camera_motion_requested(scene_specification)
            ):
                defaults.add("camera.prompted_motion")
            if (
                is_overlay
                and layer.layer_type == "animation"
                and layer_camera_actions
            ):
                defaults.add("camera.animation")
            if (
                is_overlay
                and layer.layer_type == "animation"
                and layer.entity_ids
            ):
                layer_entities = [
                    entity
                    for entity in scene_specification.entities
                    if entity.entity_id in layer.entity_ids
                ]
                renderable_layer_entities = [
                    entity
                    for entity in layer_entities
                    if entity.entity_type != "environment"
                    or entity.shape is not None
                ]
                if renderable_layer_entities and all(
                    entity.shape is not None
                    and entity.position is not None
                    and entity.dimensions is not None
                    for entity in renderable_layer_entities
                ):
                    defaults.update(
                        {"geometry.3d", "geometry.deterministic"}
                    )
            if (
                is_overlay
                and layer.layer_type == "animation"
                and layer.action_ids
            ):
                selected_layer_actions = [
                    action
                    for action in scene_specification.actions
                    if action.action_id in layer.action_ids
                ]
                if any(
                    action.operation.casefold() in {"collide", "float"}
                    for action in selected_layer_actions
                ):
                    defaults.add("physics.simulation")
            requirements = set(layer.required_capabilities) | defaults
            if layer.input_references:
                requirements.add("reference.multiple_images")
            preferred_layer_backend = layer.backend_id
            if preferred_layer_backend is None:
                preferred_layer_backend = (
                    "ffmpeg"
                    if is_local
                    else route.backend_id
                    if not is_overlay
                    else None
                )
            if is_local:
                source_suffix = Path(layer.source_uri or "").suffix.casefold()
                if source_suffix not in {
                    ".mp4",
                    ".mkv",
                    ".mov",
                    ".webm",
                    ".avi",
                    ".png",
                    ".jpg",
                    ".jpeg",
                    ".webp",
                }:
                    raise ValueError(
                        f"Layer {layer.layer_id!r} has an unsupported local "
                        f"media format {source_suffix or '(none)'}."
                    )
            layer_duration = (
                layer.duration_seconds
                if layer.duration_seconds is not None
                else (
                    layer.end_time_seconds - layer.start_time_seconds
                    if layer.end_time_seconds is not None
                    else scene.duration_seconds - layer.start_time_seconds
                )
            )
            output_format = (
                ".mov"
                if (
                    not is_local
                    and is_overlay
                    and layer.layer_type == "animation"
                )
                else ".mp4"
            )
            layer_route = backend_registry.route(
                requirements,
                backend_type="video",
                preferred_backend=preferred_layer_backend,
                aspect_ratio=layer.aspect_ratio or storyboard.project.aspect_ratio,
                duration_seconds=max(1, math.ceil(layer_duration)),
                output_format=output_format,
                resolution=layer.resolution or scene_specification.resolution,
            )
            if layer.backend_id is not None:
                reason = (
                    "Selected by explicit layer backend configuration; "
                    "it satisfies required capabilities: "
                    + ", ".join(sorted(requirements))
                    + "."
                )
            elif is_local:
                reason = (
                    "Selected FFmpeg because the layer uses a local media "
                    "source and requires: "
                    + ", ".join(sorted(requirements))
                    + "."
                )
            elif is_overlay:
                reason = (
                    f"Selected {layer_route.backend_id} because it supports "
                    "the overlay's required capabilities: "
                    + ", ".join(sorted(requirements))
                    + "."
                )
            else:
                reason = (
                    f"Selected {layer_route.backend_id} for the generated "
                    "base layer because it supports: "
                    + ", ".join(sorted(requirements))
                    + f". Scene route: {route.reason}"
                )
            layer_routes[layer.layer_id] = replace(
                layer_route,
                reason=reason,
            )
        if camera_actions:
            unassigned_camera_actions = [
                action.action_id
                for action in camera_actions
                if not any(
                    (
                        not layer.action_ids
                        or action.action_id in layer.action_ids
                    )
                    and "camera.animation"
                    in layer_routes[layer.layer_id].capabilities_used
                    for layer in scene_specification.layers
                )
            ]
            if unassigned_camera_actions:
                raise ValueError(
                    f"Scene {scene.id!r} defines structured camera motion "
                    "but no executable layer is routed with camera.animation "
                    "for action(s): "
                    + ", ".join(unassigned_camera_actions)
                    + "."
                )
        elif _camera_motion_requested(scene_specification):
            generated_camera_layers = [
                layer
                for layer in scene_specification.layers
                if layer.role.casefold() == "base"
                and layer.layer_type == "video"
                and layer.source_uri is None
                and "camera.prompted_motion"
                in layer_routes[layer.layer_id].capabilities_used
            ]
            if not generated_camera_layers:
                raise ValueError(
                    f"Scene {scene.id!r} describes camera movement but has "
                    "no generated video layer capable of prompted camera "
                    "motion or structured camera_move/camera_focus actions."
                )
            has_3d_overlay = any(
                layer.role.casefold() == "overlay"
                and layer.layer_type == "animation"
                and any(
                    (
                        not layer.entity_ids
                        or entity.entity_id in layer.entity_ids
                    )
                    and entity.shape is not None
                    for entity in scene_specification.entities
                )
                for layer in scene_specification.layers
            )
            if has_3d_overlay:
                raise ValueError(
                    f"Scene {scene.id!r} combines prompted camera motion "
                    "with a deterministic 3D overlay; define explicit "
                    "camera_move/camera_focus actions and assign them to "
                    "the overlay to keep the layers aligned."
                )
        route = layer_routes[base_layers[0].layer_id]

    related_props = []
    for prop_id in scene.prop_ids:
        prop = props.get(prop_id)
        if prop is None:
            raise ValueError(
                f"Scene {scene.id!r} references unknown prop {prop_id!r}."
            )
        related_props.append(
            f"{prop.name}: {prop.continuity_anchor or prop.description}"
        )
    character_requirements = []
    for character_id in scene.character_ids:
        character = characters.get(character_id)
        if character is None:
            raise ValueError(
                f"Scene {scene.id!r} references unknown character "
                f"{character_id!r}."
            )
        character_requirements.append(
            f"{character.name}: {character.appearance.physical_description}"
        )

    camera = {
        "shot_type": scene.camera.shot_type,
        "angle": scene.camera.angle,
        "movement": scene.camera.movement,
        "lens": scene.camera.lens,
    }
    continuity = {
        "previous_scene_id": scene.previous_scene_id,
        "starting_state": scene.continuity.required_start_state,
        "ending_state": scene.continuity.ending_state,
    }
    constraints = _text_tuple(
        scene.blocking,
        scene.negative_prompt,
    )
    geometry = config.get("geometry_requirements", ())
    motion = config.get("motion_requirements", ())
    references = config.get("reference_requirements", ())
    backend_configuration = config.get("backend_configuration", {})
    if not isinstance(backend_configuration, Mapping):
        raise ValueError(
            f"Scene {scene.id!r} backend_configuration must be an object."
        )
    reference_backend = config.get("reference_backend")
    if reference_backend is not None and (
        not isinstance(reference_backend, str) or not reference_backend.strip()
    ):
        raise ValueError(
            f"Scene {scene.id!r} reference_backend must be a non-empty ID."
        )
    reference_capabilities = config.get("reference_capabilities", ())
    if not isinstance(reference_capabilities, (list, tuple)) or not all(
        isinstance(value, str) and value.strip()
        for value in reference_capabilities
    ):
        raise ValueError(
            f"Scene {scene.id!r} reference_capabilities must be a list of "
            "non-empty strings."
        )
    configured_object_ids = config.get("object_ids", ())
    if not isinstance(configured_object_ids, (list, tuple)) or not all(
        isinstance(value, str) and value.strip()
        for value in configured_object_ids
    ):
        raise ValueError(
            f"Scene {scene.id!r} object_ids must be a list of non-empty IDs."
        )
    object_ids = {
        *scene.character_ids,
        *scene.prop_ids,
        *(value.strip() for value in configured_object_ids),
    }
    blender_configuration = backend_configuration.get("blender", {})
    if isinstance(blender_configuration, Mapping):
        blender_objects = blender_configuration.get("objects", ())
        if isinstance(blender_objects, (list, tuple)):
            for blender_object in blender_objects:
                if isinstance(blender_object, Mapping):
                    object_id = blender_object.get("object_id")
                    if object_id is not None:
                        if not isinstance(object_id, str) or not object_id.strip():
                            raise ValueError(
                                f"Scene {scene.id!r} Blender object IDs must "
                                "be non-empty strings."
                            )
                        object_ids.add(object_id.strip())
    for field_name, value in (
        ("geometry_requirements", geometry),
        ("motion_requirements", motion),
        ("reference_requirements", references),
    ):
        if not isinstance(value, (list, tuple)) or not all(
            isinstance(item, str) and item.strip() for item in value
        ):
            raise ValueError(
                f"Scene {scene.id!r} {field_name} must be a list of "
                "non-empty strings."
            )

    return SceneExecutionPlan(
        scene_id=scene.id,
        genre=storyboard.video_type,
        objective=scene.action,
        visual_content=scene.visual_description,
        object_relationships=tuple(related_props),
        object_ids=tuple(sorted(object_ids)),
        character_requirements=tuple(character_requirements),
        camera_requirements=camera,
        motion_requirements=tuple(motion),
        geometry_requirements=tuple(geometry),
        physical_constraints=constraints,
        visual_style="; ".join(
            value
            for value in (
                storyboard.project.visual_style,
                location.visual_style,
            )
            if value
        ),
        continuity_requirements=continuity,
        reference_requirements=tuple(references),
        required_reference_capabilities=tuple(
            sorted(set(reference_capabilities))
        ),
        duration_seconds=scene.duration_seconds,
        aspect_ratio=storyboard.project.aspect_ratio,
        required_capabilities=required_capabilities,
        backend_configuration=dict(backend_configuration),
        preferred_reference_backend=reference_backend,
        backend_route=route,
        auxiliary_routes=auxiliary_routes,
        layer_routes=layer_routes,
        registered_visual_context=registered_visual_context,
        scene_specification=scene_specification,
    )


def plan_storyboard(
    storyboard: Storyboard,
    backend_registry: BackendRegistry,
    *,
    backend_overrides: Mapping[str, str] | None = None,
    default_backend: str | None = None,
    registered_contexts: Mapping[str, str] | None = None,
) -> tuple[SceneExecutionPlan, ...]:
    overrides = dict(backend_overrides or {})
    contexts = dict(registered_contexts or {})
    scene_ids = {scene.id for scene in storyboard.scenes}
    unknown_scene_ids = set(overrides) - scene_ids
    if unknown_scene_ids:
        raise ValueError(
            "Backend overrides reference unknown scenes: "
            + ", ".join(sorted(unknown_scene_ids))
        )
    return tuple(
        plan_scene(
            storyboard,
            scene,
            backend_registry,
            preferred_backend=overrides.get(scene.id),
            default_backend=default_backend,
            strict_preference=scene.id in overrides,
            registered_visual_context=contexts.get(scene.id, ""),
        )
        for scene in storyboard.scenes
    )
