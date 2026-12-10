from __future__ import annotations

import math
import re
from typing import Any, Literal, Mapping

from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.storyboard.models import Scene, Storyboard


class SceneModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class SceneRelationship(SceneModel):
    relation: str = Field(min_length=1)
    target_entity_id: str = Field(min_length=1)
    evidence: str = ""


class ActionDefinition(SceneModel):
    operation: str
    aliases: tuple[str, ...] = ()
    requires_target: bool = True
    requires_source: bool = False
    requires_destination: bool = False
    relationship_effect: Literal[
        "attach",
        "detach",
        "place",
        "transfer",
        "none",
    ] = "none"
    transform_channels: tuple[str, ...] = ()
    visual_effect: bool = True


class SceneEntity(SceneModel):
    entity_id: str = Field(min_length=1)
    name: str = Field(min_length=1)
    entity_type: str = Field(min_length=1)
    visual_properties: dict[str, Any] = Field(default_factory=dict)
    initial_state: dict[str, Any] = Field(default_factory=dict)
    position: tuple[float, float, float] | None = None
    orientation: tuple[float, float, float] | None = None
    dimensions: tuple[float, float, float] | None = None
    shape: str | None = None
    appearance: dict[str, Any] = Field(default_factory=dict)
    asset_uri: str | None = None
    relationships: list[SceneRelationship] = Field(default_factory=list)

    @model_validator(mode="after")
    def dimensions_are_positive(self) -> SceneEntity:
        for field_name in ("position", "orientation", "dimensions"):
            vector = getattr(self, field_name)
            if vector is not None and any(
                not math.isfinite(value) for value in vector
            ):
                raise ValueError(
                    f"Entity {field_name} coordinates must be finite."
                )
        if self.dimensions is not None and any(
            value <= 0 for value in self.dimensions
        ):
            raise ValueError("Entity dimensions must be positive.")
        return self


class SceneAction(SceneModel):
    action_id: str = Field(min_length=1)
    operation: str = Field(min_length=1)
    sequence_order: int = Field(ge=0)
    start_time_seconds: float | None = Field(default=None, ge=0)
    end_time_seconds: float | None = Field(default=None, gt=0)
    duration_seconds: float | None = Field(default=None, gt=0)
    target_entity_id: str | None = None
    source_entity_id: str | None = None
    destination_entity_id: str | None = None
    parameters: dict[str, Any] = Field(default_factory=dict)
    easing: str | None = None
    execution_mode: Literal["sequential", "parallel"] = "sequential"
    parallel_group: str | None = None
    dependencies: list[str] = Field(default_factory=list)
    preconditions: list[str] = Field(default_factory=list)
    postconditions: list[str] = Field(default_factory=list)
    expected_result: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def timing_is_consistent(self) -> SceneAction:
        for value in (
            self.start_time_seconds,
            self.end_time_seconds,
            self.duration_seconds,
        ):
            if value is not None and not math.isfinite(value):
                raise ValueError("Action timing values must be finite.")
        if (self.start_time_seconds is None) != (
            self.end_time_seconds is None
        ):
            raise ValueError(
                "Action timing must define both start and end times."
            )
        if (
            self.start_time_seconds is not None
            and self.end_time_seconds is not None
            and self.end_time_seconds <= self.start_time_seconds
        ):
            raise ValueError("Action end time must follow its start time.")
        if (
            self.start_time_seconds is not None
            and self.end_time_seconds is not None
            and self.duration_seconds is not None
            and abs(
                (self.end_time_seconds - self.start_time_seconds)
                - self.duration_seconds
            )
            > 1e-6
        ):
            raise ValueError(
                "Action duration must match its start and end times."
            )
        if self.easing is not None and self.easing.casefold() not in {
            "linear",
            "bezier",
            "smooth",
            "ease_in",
            "ease_out",
            "ease_in_out",
        }:
            raise ValueError(f"Unsupported action easing {self.easing!r}.")
        if any(not value.strip() for value in self.preconditions):
            raise ValueError("Action preconditions must not be empty strings.")
        if any(not value.strip() for value in self.postconditions):
            raise ValueError("Action postconditions must not be empty strings.")
        return self


class SceneState(SceneModel):
    summary: str = ""
    entity_states: dict[str, Any] = Field(default_factory=dict)


class SceneEnvironment(SceneModel):
    entity_id: str = Field(min_length=1)
    name: str = Field(min_length=1)
    description: str = ""
    visual_style: str = ""
    lighting: str = ""


class SceneCamera(SceneModel):
    shot_type: str = ""
    angle: str = ""
    movement: str = ""
    lens: str | None = None
    position: tuple[float, float, float] | None = None
    target: tuple[float, float, float] | None = None
    lens_mm: float | None = Field(default=None, gt=0)

    @model_validator(mode="after")
    def camera_coordinates_are_finite(self) -> SceneCamera:
        for vector in (self.position, self.target):
            if vector is not None and any(
                not math.isfinite(value) for value in vector
            ):
                raise ValueError("Camera coordinates must be finite.")
        if self.lens_mm is not None and not math.isfinite(self.lens_mm):
            raise ValueError("Camera lens must be finite.")
        return self


class SceneCompilationIssue(SceneModel):
    severity: Literal["info", "warning", "error"]
    code: str = Field(min_length=1)
    message: str = Field(min_length=1)
    action_id: str | None = None
    entity_id: str | None = None


class SceneLayer(SceneModel):
    layer_id: str = Field(min_length=1)
    layer_type: Literal["video", "image", "animation"]
    role: str = Field(default="overlay", min_length=1)
    backend_id: str | None = None
    required_capabilities: list[str] = Field(default_factory=list)
    generation_requirements: dict[str, Any] = Field(default_factory=dict)
    z_order: int = 0
    start_time_seconds: float = Field(default=0.0, ge=0)
    end_time_seconds: float | None = Field(default=None, gt=0)
    duration_seconds: float | None = Field(default=None, gt=0)
    resolution: tuple[int, int] | None = None
    aspect_ratio: str | None = None
    position: tuple[float, float] = (0.0, 0.0)
    scale: tuple[float, float] = (1.0, 1.0)
    opacity: float = Field(default=1.0, ge=0, le=1)
    source_uri: str | None = None
    input_references: list[str] = Field(default_factory=list)
    dependencies: list[str] = Field(default_factory=list)
    entity_ids: list[str] = Field(default_factory=list)
    action_ids: list[str] = Field(default_factory=list)
    execution_status: Literal[
        "pending",
        "planned",
        "running",
        "completed",
        "failed",
        "requires_review",
    ] = "pending"
    output_artifacts: list[str] = Field(default_factory=list)
    diagnostics: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_layer_values(self) -> SceneLayer:
        for field_name, vector in (
            ("position", self.position),
            ("scale", self.scale),
        ):
            if len(vector) != 2 or any(
                not math.isfinite(value) for value in vector
            ):
                raise ValueError(f"Layer {field_name} must contain two finite numbers.")
        if any(value <= 0 for value in self.scale):
            raise ValueError("Layer scale values must be positive.")
        if any(value < 0 or value > 1 for value in self.position):
            raise ValueError(
                "Layer position values must be normalized to the [0, 1] range."
            )
        if self.resolution is not None and (
            len(self.resolution) != 2
            or any(value <= 0 for value in self.resolution)
        ):
            raise ValueError("Layer resolution dimensions must be positive.")
        if self.end_time_seconds is not None and (
            self.end_time_seconds <= self.start_time_seconds
        ):
            raise ValueError("Layer end time must follow its start time.")
        if (
            self.duration_seconds is not None
            and self.end_time_seconds is not None
            and abs(
                self.end_time_seconds
                - self.start_time_seconds
                - self.duration_seconds
            )
            > 1e-6
        ):
            raise ValueError(
                "Layer duration must match its start and end times."
            )
        if self.backend_id is not None and not self.backend_id.strip():
            raise ValueError("Layer backend_id must not be empty.")
        if any(not item.strip() for item in self.required_capabilities):
            raise ValueError("Layer capabilities must not be empty strings.")
        if len(set(self.dependencies)) != len(self.dependencies):
            raise ValueError("Layer dependencies must be unique.")
        if self.layer_id in self.dependencies:
            raise ValueError("A layer cannot depend on itself.")
        return self


def _validate_layer_dependencies(layers: list[SceneLayer]) -> None:
    by_id = {layer.layer_id: layer for layer in layers}
    visiting: set[str] = set()
    visited: set[str] = set()

    def visit(layer_id: str) -> None:
        if layer_id in visiting:
            raise ValueError("Scene layer dependencies contain a cycle.")
        if layer_id in visited:
            return
        visiting.add(layer_id)
        for dependency in by_id[layer_id].dependencies:
            visit(dependency)
        visiting.remove(layer_id)
        visited.add(layer_id)

    for layer_id in by_id:
        visit(layer_id)


class SceneSpecification(SceneModel):
    schema_version: int = Field(default=1, ge=1)
    scene_id: str = Field(min_length=1)
    duration_seconds: float = Field(gt=0)
    resolution: tuple[int, int] = (1280, 720)
    frame_rate: int = Field(default=24, gt=0)
    visual_description: str = ""
    narrative_action: str = ""
    visual_constraints: list[str] = Field(default_factory=list)
    shot_intent: str = ""
    visual_continuity: str = ""
    negative_prompt: str = ""
    genre: str | None = None
    visual_style: str = ""
    environment: SceneEnvironment
    camera: SceneCamera
    lighting: dict[str, Any] = Field(default_factory=dict)
    dependencies: list[str] = Field(default_factory=list)
    entry_state: SceneState = Field(default_factory=SceneState)
    exit_state: SceneState = Field(default_factory=SceneState)
    entities: list[SceneEntity] = Field(default_factory=list)
    actions: list[SceneAction] = Field(default_factory=list)
    layers: list[SceneLayer] = Field(default_factory=list)
    issues: list[SceneCompilationIssue] = Field(default_factory=list)
    execution_status: Literal[
        "ready",
        "review_required",
        "blocked",
    ] = "ready"

    @model_validator(mode="after")
    def validate_references_and_status(self) -> SceneSpecification:
        if not math.isfinite(self.duration_seconds):
            raise ValueError("Scene duration must be finite.")
        entity_ids = [entity.entity_id for entity in self.entities]
        if len(entity_ids) != len(set(entity_ids)):
            raise ValueError("Scene entity IDs must be unique.")
        if any(value <= 0 for value in self.resolution):
            raise ValueError("Scene resolution dimensions must be positive.")
        known_entities = set(entity_ids)
        if len(set(self.dependencies)) != len(self.dependencies):
            raise ValueError("Scene dependencies must be unique.")
        if self.scene_id in self.dependencies:
            raise ValueError("A scene cannot depend on itself.")
        if self.environment.entity_id not in known_entities:
            raise ValueError(
                "The scene environment must refer to a declared entity."
            )
        for entity in self.entities:
            unknown_relationships = {
                relation.target_entity_id
                for relation in entity.relationships
            } - known_entities
            if unknown_relationships:
                raise ValueError(
                    "Entity relationships reference unknown IDs: "
                    + ", ".join(sorted(unknown_relationships))
                )

        action_ids = [action.action_id for action in self.actions]
        if len(action_ids) != len(set(action_ids)):
            raise ValueError("Scene action IDs must be unique.")
        sequence_orders = [
            action.sequence_order for action in self.actions
        ]
        if len(sequence_orders) != len(set(sequence_orders)):
            raise ValueError("Scene action sequence_order values must be unique.")
        known_actions = set(action_ids)
        layer_ids = [layer.layer_id for layer in self.layers]
        if len(layer_ids) != len(set(layer_ids)):
            raise ValueError("Scene layer IDs must be unique.")
        known_layers = set(layer_ids)
        for layer in self.layers:
            if set(layer.dependencies) - known_layers:
                raise ValueError(
                    f"Layer {layer.layer_id!r} depends on unknown layers: "
                    + ", ".join(sorted(set(layer.dependencies) - known_layers))
                )
            if set(layer.entity_ids) - known_entities:
                raise ValueError(
                    f"Layer {layer.layer_id!r} references unknown entities: "
                    + ", ".join(sorted(set(layer.entity_ids) - known_entities))
                )
            if set(layer.action_ids) - known_actions:
                raise ValueError(
                    f"Layer {layer.layer_id!r} references unknown actions: "
                    + ", ".join(sorted(set(layer.action_ids) - known_actions))
                )
            effective_duration = (
                layer.duration_seconds
                if layer.duration_seconds is not None
                else self.duration_seconds - layer.start_time_seconds
            )
            if layer.end_time_seconds is not None:
                effective_duration = (
                    layer.end_time_seconds - layer.start_time_seconds
                )
            if (
                layer.start_time_seconds + effective_duration
                > self.duration_seconds + 1e-6
            ):
                raise ValueError(
                    f"Layer {layer.layer_id!r} extends beyond the scene duration."
                )
        _validate_layer_dependencies(self.layers)
        if (
            set(self.entry_state.entity_states) - known_entities
            or set(self.exit_state.entity_states) - known_entities
        ):
            raise ValueError(
                "Scene entry/exit state references unknown entity IDs."
            )
        for action in self.actions:
            for entity_id in (
                action.target_entity_id,
                action.source_entity_id,
                action.destination_entity_id,
            ):
                if entity_id is not None and entity_id not in known_entities:
                    raise ValueError(
                        f"Action {action.action_id!r} references unknown "
                        f"entity {entity_id!r}."
                    )
            unknown_dependencies = set(action.dependencies) - known_actions
            if unknown_dependencies:
                raise ValueError(
                    f"Action {action.action_id!r} depends on unknown actions: "
                    + ", ".join(sorted(unknown_dependencies))
                )
            if (
                action.end_time_seconds is not None
                and action.end_time_seconds > self.duration_seconds
            ):
                raise ValueError(
                    f"Action {action.action_id!r} extends beyond the scene."
                )
            if (
                action.start_time_seconds is not None
                and action.start_time_seconds > self.duration_seconds
            ):
                raise ValueError(
                    f"Action {action.action_id!r} starts beyond the scene."
                )
        action_by_id = {action.action_id: action for action in self.actions}
        visiting: set[str] = set()
        visited: set[str] = set()

        def visit(action_id: str) -> None:
            if action_id in visiting:
                raise ValueError("Scene action dependencies contain a cycle.")
            if action_id in visited:
                return
            visiting.add(action_id)
            for dependency in action_by_id[action_id].dependencies:
                visit(dependency)
            visiting.remove(action_id)
            visited.add(action_id)

        for action_id in action_by_id:
            visit(action_id)
        for action in self.actions:
            for dependency in action.dependencies:
                if (
                    action_by_id[dependency].sequence_order
                    > action.sequence_order
                ):
                    raise ValueError(
                        f"Action {action.action_id!r} depends on a later "
                        "sequence step."
                    )
                if (
                    action.start_time_seconds is not None
                    and action_by_id[dependency].end_time_seconds is not None
                    and action_by_id[dependency].end_time_seconds
                    > action.start_time_seconds
                ):
                    raise ValueError(
                        f"Action {action.action_id!r} starts before its "
                        "dependency completes."
                    )

        existing_issue_keys = {
            (issue.code, issue.action_id) for issue in self.issues
        }
        for action in self.actions:
            if (
                action.start_time_seconds is None
                and ("action_timing_unspecified", action.action_id)
                not in existing_issue_keys
            ):
                self.issues.append(
                    SceneCompilationIssue(
                        severity="warning",
                        code="action_timing_unspecified",
                        message=(
                            f"Operation {action.operation!r} has no explicit "
                            "timing; keyframe times must be reviewed."
                        ),
                        action_id=action.action_id,
                    )
                )
            if (
                action.target_entity_id is None
                and action.operation
                not in {"camera_move", "camera_focus"}
                and ("action_target_ambiguous", action.action_id)
                not in existing_issue_keys
            ):
                self.issues.append(
                    SceneCompilationIssue(
                        severity="warning",
                        code="action_target_ambiguous",
                        message=(
                            f"Operation {action.operation!r} has no target "
                            "entity."
                        ),
                        action_id=action.action_id,
                    )
                )
        self.execution_status = (
            "blocked"
            if any(issue.severity == "error" for issue in self.issues)
            else (
                "review_required"
                if any(issue.severity == "warning" for issue in self.issues)
                else "ready"
            )
        )
        return self


class ActionRegistry:
    def __init__(self) -> None:
        self._aliases: dict[str, str] = {}
        self._definitions: dict[str, ActionDefinition] = {}

    def register(
        self,
        operation: str,
        *aliases: str,
        requires_target: bool = True,
        requires_source: bool = False,
        requires_destination: bool = False,
        relationship_effect: Literal[
            "attach",
            "detach",
            "place",
            "transfer",
            "none",
        ] = "none",
        transform_channels: tuple[str, ...] = (),
        visual_effect: bool = True,
    ) -> None:
        normalized = operation.strip().casefold()
        if not normalized:
            raise ValueError("Action operation must not be empty.")
        if normalized in self._definitions:
            raise ValueError(f"Action operation {normalized!r} is registered.")
        names = {normalized, *(alias.strip().casefold() for alias in aliases)}
        if any(not name for name in names):
            raise ValueError("Action aliases must not be empty.")
        duplicate = names & self._aliases.keys()
        if duplicate:
            raise ValueError(
                "Action aliases are already registered: "
                + ", ".join(sorted(duplicate))
            )
        self._definitions[normalized] = ActionDefinition(
            operation=normalized,
            aliases=tuple(aliases),
            requires_target=requires_target,
            requires_source=requires_source,
            requires_destination=requires_destination,
            relationship_effect=relationship_effect,
            transform_channels=transform_channels,
            visual_effect=visual_effect,
        )
        for name in names:
            self._aliases[name] = normalized

    def aliases(self) -> Mapping[str, str]:
        return dict(self._aliases)

    def contains(self, operation: str) -> bool:
        return operation.casefold() in self._definitions

    def definition(self, operation: str) -> ActionDefinition:
        try:
            return self._definitions[operation.casefold()]
        except KeyError as exc:
            raise ValueError(
                f"Unknown scene action operation {operation!r}."
            ) from exc

    def definitions(self) -> Mapping[str, ActionDefinition]:
        return dict(self._definitions)


def default_action_registry() -> ActionRegistry:
    registry = ActionRegistry()
    for operation, aliases, options in (
        ("move", (
            "moves",
            "moved",
            "moving",
            "carry",
            "carries",
            "carried",
            "carrying",
            "hands",
            "handed",
            "passes",
            "passed",
        ), {"transform_channels": ("location",)}),
        ("translate", ("translates", "translated"), {"transform_channels": ("location",)}),
        ("rotate", ("rotates", "rotated", "turn", "turns", "turned", "spin", "spins"), {"transform_channels": ("rotation_euler",)}),
        ("scale", ("scales", "scaled", "grows", "shrink", "shrinks"), {"transform_channels": ("scale",)}),
        ("appear", ("appears", "appeared", "emerges", "emerge"), {}),
        ("disappear", ("disappears", "vanishes", "vanish"), {}),
        ("transform", ("transforms", "transformed", "changes into"), {}),
        ("enter", ("enters", "entered"), {"transform_channels": ("location",)}),
        ("exit", ("exits", "leaves"), {"transform_channels": ("location",)}),
        ("follow_path", ("follows", "follows a path"), {"transform_channels": ("location",)}),
        ("pick_up", ("picks up", "pick up", "picked up"), {"requires_source": True, "relationship_effect": "attach"}),
        ("release", ("releases", "released"), {"relationship_effect": "detach"}),
        ("attach", ("attaches", "attached"), {"requires_source": True, "relationship_effect": "attach"}),
        ("detach", ("detaches", "detached"), {"relationship_effect": "detach"}),
        ("place", ("places", "placed"), {"requires_destination": True, "relationship_effect": "place", "transform_channels": ("location",)}),
        ("push", ("pushes", "pushed"), {"requires_source": True, "transform_channels": ("location",)}),
        ("pull", ("pulls", "pulled"), {"requires_source": True, "transform_channels": ("location",)}),
        ("pour", ("pours", "pouring"), {"requires_source": True, "requires_destination": True, "relationship_effect": "transfer", "transform_channels": ("location",)}),
        ("transfer", ("transfers", "transferred"), {"requires_source": True, "requires_destination": True, "relationship_effect": "transfer", "transform_channels": ("location",)}),
        ("interact", ("interacts with", "interacts"), {"requires_source": True, "visual_effect": False}),
        ("change_material", ("changes material", "change material"), {}),
        ("change_color", ("changes color", "change color"), {}),
        ("fill", ("fills", "filling"), {"transform_channels": ("scale",)}),
        ("drain", ("drains", "draining"), {"transform_channels": ("scale",)}),
        ("flow", ("flows", "pumps"), {"transform_channels": ("location",)}),
        ("settle", ("settles", "settling"), {"transform_channels": ("location",)}),
        ("rise", ("rises", "rising"), {"transform_channels": ("location",)}),
        ("float", ("floats", "floating"), {}),
        ("collide", ("collides", "colliding"), {}),
        ("collect", ("collects", "collected"), {"requires_source": True, "requires_destination": True, "relationship_effect": "transfer", "transform_channels": ("location",)}),
        ("emit_particles", ("emits particles", "emit particles"), {}),
        ("camera_move", ("camera moves", "camera pans", "camera pushes"), {"requires_target": False}),
        ("camera_focus", ("camera focuses", "camera focuses on"), {"requires_target": False}),
    ):
        registry.register(operation, *aliases, **options)
    return registry


DEFAULT_ACTION_REGISTRY = default_action_registry()


_TRANSITIVE_OPERATIONS = {
    "attach",
    "collect",
    "flow",
    "move",
    "push",
    "pull",
    "pick_up",
    "pour",
    "transfer",
    "transform",
    "interact",
}


def _scene_config(storyboard: Storyboard, scene_id: str) -> Mapping[str, Any]:
    planning = storyboard.genre_config.get("scene_planning", {})
    if not isinstance(planning, Mapping):
        raise ValueError("genre_config.scene_planning must be an object.")
    config = planning.get(scene_id, {})
    if not isinstance(config, Mapping):
        raise ValueError(
            f"scene_planning entry for {scene_id!r} must be an object."
        )
    return config


def _explicit_scene_specification(
    storyboard: Storyboard,
    scene: Scene,
) -> SceneSpecification | None:
    payload = _scene_config(storyboard, scene.id).get(
        "scene_specification"
    )
    if payload is None:
        return None
    if not isinstance(payload, Mapping):
        raise ValueError(
            f"Scene {scene.id!r} scene_specification must be an object."
        )
    specification = SceneSpecification.model_validate(payload)
    if specification.scene_id != scene.id:
        raise ValueError(
            f"Scene specification ID {specification.scene_id!r} does not "
            f"match storyboard scene {scene.id!r}."
        )
    if specification.duration_seconds != scene.duration_seconds:
        raise ValueError(
            f"Scene specification duration does not match scene {scene.id!r}."
        )
    return specification


def _scene_entities(
    storyboard: Storyboard,
    scene: Scene,
) -> tuple[SceneEnvironment, list[SceneEntity]]:
    locations = {item.id: item for item in storyboard.locations}
    characters = {item.id: item for item in storyboard.characters}
    props = {item.id: item for item in storyboard.props}
    try:
        location = locations[scene.location_id]
    except KeyError as exc:
        raise ValueError(
            f"Scene {scene.id!r} references unknown location "
            f"{scene.location_id!r}."
        ) from exc

    environment = SceneEnvironment(
        entity_id=location.id,
        name=location.name,
        description=location.description,
        visual_style=location.visual_style,
        lighting=location.lighting,
    )
    entities = [
        SceneEntity(
            entity_id=location.id,
            name=location.name,
            entity_type="environment",
            visual_properties={
                "description": location.description,
                "visual_style": location.visual_style,
                "continuity_anchor": location.continuity_anchor,
            },
        )
    ]
    expected_start = scene.continuity.expected_start

    def initial_state(entity_id: str) -> dict[str, Any]:
        if expected_start is None:
            return {}
        description = expected_start.object_states.get(entity_id)
        return {"description": description} if description else {}

    for character_id in scene.character_ids:
        try:
            character = characters[character_id]
        except KeyError as exc:
            raise ValueError(
                f"Scene {scene.id!r} references unknown character "
                f"{character_id!r}."
            ) from exc
        entities.append(
            SceneEntity(
                entity_id=character.id,
                name=character.name,
                entity_type="character",
                initial_state=initial_state(character.id),
                visual_properties={
                    "role": character.role,
                    "appearance": character.appearance.model_dump(mode="json"),
                },
            )
        )
    for prop_id in scene.prop_ids:
        try:
            prop = props[prop_id]
        except KeyError as exc:
            raise ValueError(
                f"Scene {scene.id!r} references unknown prop {prop_id!r}."
            ) from exc
        entities.append(
            SceneEntity(
                entity_id=prop.id,
                name=prop.name,
                entity_type="object",
                initial_state=initial_state(prop.id),
                visual_properties={
                    "description": prop.description,
                    "continuity_anchor": prop.continuity_anchor,
                },
            )
        )
    return environment, entities


def _entity_mentions(
    text: str,
    entities: list[SceneEntity],
) -> list[tuple[int, int, str]]:
    mentions: list[tuple[int, int, str]] = []
    for entity in entities:
        for label in (entity.name, entity.entity_id):
            if not label:
                continue
            pattern = re.compile(
                rf"(?<!\w){re.escape(label)}(?!\w)",
                re.IGNORECASE,
            )
            mentions.extend(
                (match.start(), match.end(), entity.entity_id)
                for match in pattern.finditer(text)
            )
    return sorted(mentions)


def _extract_actions(
    storyboard: Storyboard,
    scene: Scene,
    entities: list[SceneEntity],
    registry: ActionRegistry,
) -> tuple[list[SceneAction], list[SceneCompilationIssue]]:
    aliases = registry.aliases()
    patterns = [
        (
            re.compile(rf"(?<!\w){re.escape(alias)}(?!\w)", re.IGNORECASE),
            operation,
        )
        for alias, operation in sorted(
            aliases.items(),
            key=lambda item: (-len(item[0]), item[0]),
        )
    ]
    matches = sorted(
        (
            (match.start(), match.end(), operation)
            for pattern, operation in patterns
            for match in pattern.finditer(scene.action)
        ),
        key=lambda item: (item[0], -item[1]),
    )
    unique_matches: list[tuple[int, int, str]] = []
    occupied_until = -1
    for start, end, operation in matches:
        if start < occupied_until:
            continue
        unique_matches.append((start, end, operation))
        occupied_until = end

    if not unique_matches:
        return [], [
            SceneCompilationIssue(
                severity="warning",
                code="action_not_recognized",
                message=(
                    "No registered operation was found in the scene action; "
                    "the natural-language action remains for review."
                ),
            )
        ]

    actions: list[SceneAction] = []
    issues: list[SceneCompilationIssue] = []
    for order, (start, end, operation) in enumerate(unique_matches):
        mentions = _entity_mentions(scene.action, entities)
        before = [mention for mention in mentions if mention[1] <= start]
        after = [mention for mention in mentions if mention[0] >= end]
        source_id = None
        destination_id = None
        target_id = None
        definition = registry.definition(operation)
        if operation == "place" and after:
            target_id = after[0][2]
            destination_match = re.search(
                r"\b(?:on|in|into|onto|at)\s+([^,.]+)",
                scene.action[end:],
                re.IGNORECASE,
            )
            if destination_match:
                destination_text = destination_match.group(1).strip()
                destination_entity = next(
                    (
                        entity
                        for entity in entities
                        if re.search(
                            rf"(?<!\w){re.escape(entity.name)}(?!\w)",
                            destination_text,
                            re.IGNORECASE,
                        )
                    ),
                    None,
                )
                if destination_entity is not None:
                    destination_id = destination_entity.entity_id
        elif (
            operation in _TRANSITIVE_OPERATIONS
            or definition.relationship_effect == "detach"
            or (operation == "rotate" and before and after)
        ) and after:
            target_id = after[0][2]
            if (
                definition.requires_source
                or definition.relationship_effect == "detach"
                or (operation == "rotate" and before)
            ) and before:
                source_id = before[-1][2]
            destination_match = re.search(
                r"\b(?:to|into|onto|on|in|at)\s+([^,.]+)",
                scene.action[end:],
                re.IGNORECASE,
            )
            if destination_match:
                destination_text = destination_match.group(1).strip()
                destination_entity = next(
                    (
                        entity
                        for entity in entities
                        if re.search(
                            rf"(?<!\w){re.escape(entity.name)}(?!\w)",
                            destination_text,
                            re.IGNORECASE,
                        )
                    ),
                    None,
                )
                if destination_entity is not None:
                    destination_id = destination_entity.entity_id
        elif before:
            target_id = before[-1][2]
        elif len({item[2] for item in mentions}) == 1:
            target_id = mentions[0][2]
        action_id = f"{scene.id}.action-{order + 1}"
        postconditions = []
        if definition.relationship_effect == "attach" and source_id is not None:
            postconditions.append(
                f"{'held_by' if operation == 'pick_up' else 'attached_to'}:"
                f"{source_id}"
            )
        elif definition.relationship_effect == "detach":
            postconditions.append("free")
        elif (
            definition.relationship_effect == "place"
            and destination_id is not None
        ):
            postconditions.append(f"placed_on:{destination_id}")
        elif (
            definition.relationship_effect == "transfer"
            and destination_id is not None
        ):
            postconditions.append(f"transferred_to:{destination_id}")
        actions.append(
            SceneAction(
                action_id=action_id,
                operation=operation,
                sequence_order=order,
                target_entity_id=target_id,
                source_entity_id=source_id,
                destination_entity_id=destination_id,
                postconditions=postconditions,
            )
        )
        if target_id is None:
            issues.append(
                SceneCompilationIssue(
                    severity="warning",
                    code="action_target_ambiguous",
                    message=(
                        f"Could not reliably identify the target entity for "
                        f"operation {operation!r}; confirm it before "
                        "deterministic execution."
                    ),
                    action_id=action_id,
                )
            )
        if definition.requires_source and source_id is None:
            issues.append(
                SceneCompilationIssue(
                    severity="warning",
                    code="action_source_ambiguous",
                    message=(
                        f"Could not reliably identify the source entity for "
                        f"operation {operation!r}."
                    ),
                    action_id=action_id,
                )
            )
        if definition.requires_destination and destination_id is None:
            issues.append(
                SceneCompilationIssue(
                    severity="warning",
                    code="action_destination_ambiguous",
                    message=(
                        f"Could not reliably identify the destination entity "
                        f"for operation {operation!r}."
                    ),
                    action_id=action_id,
                )
            )
        issues.append(
            SceneCompilationIssue(
                severity="warning",
                code="action_timing_unspecified",
                message=(
                    f"Operation {operation!r} has no explicit timing; the "
                    "compiler did not invent keyframe times."
                ),
                action_id=action_id,
            )
        )
    return actions, issues


def compile_scene(
    storyboard: Storyboard,
    scene: Scene,
    *,
    action_registry: ActionRegistry = DEFAULT_ACTION_REGISTRY,
) -> SceneSpecification:
    explicit = _explicit_scene_specification(storyboard, scene)
    if explicit is not None:
        payload = explicit.model_dump(mode="python")
        for action in explicit.actions:
            if not action_registry.contains(action.operation):
                payload["issues"].append(
                    SceneCompilationIssue(
                        severity="warning",
                        code="operation_not_registered",
                        message=(
                            f"Operation {action.operation!r} is not "
                            "registered with the active scene compiler."
                        ),
                        action_id=action.action_id,
                    ).model_dump(mode="python")
                )
        return SceneSpecification.model_validate(payload)

    environment, entities = _scene_entities(storyboard, scene)
    actions, issues = _extract_actions(
        storyboard,
        scene,
        entities,
        action_registry,
    )
    scene_planning = _scene_config(storyboard, scene.id)
    expected_start = scene.continuity.expected_start
    expected_end = scene.continuity.expected_end
    specification = SceneSpecification(
        scene_id=scene.id,
        duration_seconds=scene.duration_seconds,
        resolution=scene_planning.get("resolution", (1280, 720)),
        frame_rate=scene_planning.get("frame_rate", 24),
        visual_description=scene.visual_description,
        narrative_action=scene.action,
        visual_constraints=[
            value
            for value in (
                scene.blocking,
                scene.negative_prompt,
                scene.initial_image_negative_prompt,
            )
            if value
        ],
        shot_intent=scene.shot_intent,
        visual_continuity=scene.visual_continuity,
        negative_prompt=scene.negative_prompt,
        genre=storyboard.video_type,
        visual_style="; ".join(
            value
            for value in (
                storyboard.project.visual_style,
                environment.visual_style,
            )
            if value
        ),
        environment=environment,
        camera=SceneCamera(
            shot_type=scene.camera.shot_type,
            angle=scene.camera.angle,
            movement=scene.camera.movement,
            lens=scene.camera.lens,
        ),
        lighting={"description": environment.lighting},
        dependencies=(
            [scene.previous_scene_id]
            if scene.previous_scene_id is not None
            else []
        ),
        entry_state=SceneState(
            summary=(
                expected_start.summary
                if expected_start is not None and expected_start.summary
                else scene.continuity.required_start_state
            ),
            entity_states=(
                dict(expected_start.object_states)
                if expected_start is not None
                else {}
            ),
        ),
        exit_state=SceneState(
            summary=(
                expected_end.summary
                if expected_end is not None and expected_end.summary
                else scene.continuity.ending_state
            ),
            entity_states=(
                dict(expected_end.object_states)
                if expected_end is not None
                else {}
            ),
        ),
        entities=entities,
        actions=actions,
        layers=scene_planning.get("layers", []),
        issues=issues,
    )
    configured_style = scene_planning.get("visual_style")
    if configured_style is not None:
        if not isinstance(configured_style, str):
            raise ValueError(
                f"Scene {scene.id!r} visual_style must be a string."
            )
        specification.visual_style = configured_style
    return specification


def compile_storyboard(
    storyboard: Storyboard,
    *,
    action_registry: ActionRegistry = DEFAULT_ACTION_REGISTRY,
) -> tuple[SceneSpecification, ...]:
    return tuple(
        compile_scene(
            storyboard,
            scene,
            action_registry=action_registry,
        )
        for scene in storyboard.scenes
    )
