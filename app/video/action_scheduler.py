from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from app.video.scene_spec import (
    ActionRegistry,
    DEFAULT_ACTION_REGISTRY,
    SceneAction,
    SceneCompilationIssue,
    SceneSpecification,
)


class ActionSchedulingError(ValueError):
    pass


@dataclass(frozen=True)
class ScheduledAction:
    action: SceneAction
    start_frame: int
    end_frame: int
    execution_status: Literal["scheduled"] = "scheduled"


@dataclass(frozen=True)
class RelationshipTransition:
    operation: Literal["attach", "detach", "place", "transfer"]
    entity_id: str
    parent_entity_id: str | None
    relation: str
    frame: int
    action_id: str
    previous_parent_entity_id: str | None = None


@dataclass(frozen=True)
class SceneActionSchedule:
    actions: tuple[ScheduledAction, ...]
    relationship_transitions: tuple[RelationshipTransition, ...]
    issues: tuple[SceneCompilationIssue, ...]
    execution_status: Literal["ready", "review_required"]


_RELATION_ALIASES = {
    "attached_to": "attached_to",
    "parent_child": "attached_to",
    "held_by": "held_by",
    "carried_by": "carried_by",
    "placed_on": "placed_on",
    "transferred_to": "transferred_to",
    "contained_by": "attached_to",
}


def _initial_relationships(
    scene: SceneSpecification,
) -> tuple[dict[str, tuple[str, str]], dict[str, str]]:
    parents: dict[str, tuple[str, str]] = {}
    for entity in scene.entities:
        for relationship in entity.relationships:
            relation = _RELATION_ALIASES.get(
                relationship.relation.casefold()
            )
            if relation is None:
                raise ActionSchedulingError(
                    f"Entity {entity.entity_id!r} has unsupported initial "
                    f"relationship {relationship.relation!r}."
                )
            if entity.entity_id in parents:
                raise ActionSchedulingError(
                    f"Entity {entity.entity_id!r} has multiple parent "
                    "relationships."
                )
            parents[entity.entity_id] = (
                relationship.target_entity_id,
                relation,
            )
    for entity_id in parents:
        visited: set[str] = set()
        current = entity_id
        while current in parents:
            if current in visited:
                raise ActionSchedulingError(
                    "Initial entity relationships contain a parent cycle."
                )
            visited.add(current)
            current = parents[current][0]
    return parents, {}


def _check_condition(
    condition: str,
    entity_id: str,
    parents: dict[str, tuple[str, str]],
    *,
    action_id: str,
    phase: str,
) -> None:
    value = condition.strip()
    normalized = value.casefold()
    current = parents.get(entity_id)
    if normalized in {"free", "detached", "not_attached"}:
        matches = current is None
    elif ":" in value:
        relation, parent_id = value.split(":", 1)
        relation = relation.casefold()
        matches = current == (
            parent_id,
            _RELATION_ALIASES.get(relation, relation),
        )
    else:
        raise ActionSchedulingError(
            f"Action {action_id!r} has unsupported {phase}condition "
            f"{condition!r}; use free or relation:ENTITY_ID."
        )
    if not matches:
        actual = (
            f"{current[1]}:{current[0]}" if current is not None else "free"
        )
        raise ActionSchedulingError(
            f"Action {action_id!r} {phase}condition {condition!r} failed "
            f"for entity {entity_id!r}; current relationship is {actual}."
        )


def schedule_scene_actions(
    scene: SceneSpecification,
    *,
    action_registry: ActionRegistry = DEFAULT_ACTION_REGISTRY,
) -> SceneActionSchedule:
    entities = {entity.entity_id: entity for entity in scene.entities}
    parents, _ = _initial_relationships(scene)
    indexed = sorted(scene.actions, key=lambda item: item.sequence_order)
    issues: list[SceneCompilationIssue] = []
    scheduled: list[ScheduledAction] = []

    for action in indexed:
        if not action_registry.contains(action.operation):
            raise ActionSchedulingError(
                f"Action {action.action_id!r} uses unsupported operation "
                f"{action.operation!r}."
            )
        if action.start_time_seconds is None or action.end_time_seconds is None:
            issues.append(
                SceneCompilationIssue(
                    severity="warning",
                    code="action_timing_unspecified",
                    message=(
                        f"Action {action.action_id!r} requires explicit "
                        "start and end times; scheduler did not infer them."
                    ),
                    action_id=action.action_id,
                )
            )
            continue
        definition = action_registry.definition(action.operation)
        if definition.requires_target and action.target_entity_id is None:
            raise ActionSchedulingError(
                f"Action {action.action_id!r} requires target_entity_id."
            )
        if definition.requires_source and action.source_entity_id is None:
            raise ActionSchedulingError(
                f"Action {action.action_id!r} requires source_entity_id."
            )
        if (
            definition.requires_destination
            and action.destination_entity_id is None
        ):
            raise ActionSchedulingError(
                f"Action {action.action_id!r} requires destination_entity_id."
            )
        for entity_id in (
            action.target_entity_id,
            action.source_entity_id,
            action.destination_entity_id,
        ):
            if entity_id is not None and entity_id not in entities:
                raise ActionSchedulingError(
                    f"Action {action.action_id!r} references missing entity "
                    f"{entity_id!r}."
                )
        last_frame = max(
            1,
            round(scene.duration_seconds * scene.frame_rate),
        )
        start_frame = min(
            last_frame,
            round(action.start_time_seconds * scene.frame_rate) + 1,
        )
        end_frame = min(
            last_frame,
            round(action.end_time_seconds * scene.frame_rate) + 1,
        )
        if end_frame <= start_frame:
            raise ActionSchedulingError(
                f"Action {action.action_id!r} is shorter than one frame."
            )
        scheduled.append(
            ScheduledAction(
                action=action,
                start_frame=start_frame,
                end_frame=end_frame,
            )
        )

    for current_index, current in enumerate(scheduled):
        action = current.action
        for previous in scheduled[:current_index]:
            earlier = previous.action
            overlaps = (
                current.start_frame < previous.end_frame
                and previous.start_frame < current.end_frame
            )
            if not overlaps:
                continue
            same_parallel_group = (
                action.execution_mode == "parallel"
                and earlier.execution_mode == "parallel"
                and action.parallel_group is not None
                and action.parallel_group == earlier.parallel_group
            )
            if not same_parallel_group:
                raise ActionSchedulingError(
                    f"Actions {earlier.action_id!r} and {action.action_id!r} "
                    "overlap without a shared parallel_group."
                )
            current_definition = action_registry.definition(action.operation)
            earlier_definition = action_registry.definition(earlier.operation)
            if (
                action.target_entity_id == earlier.target_entity_id
                and set(current_definition.transform_channels)
                & set(earlier_definition.transform_channels)
            ):
                raise ActionSchedulingError(
                    f"Parallel actions {earlier.action_id!r} and "
                    f"{action.action_id!r} animate the same entity channel."
                )

    transitions: list[RelationshipTransition] = []
    transfer_origins: dict[str, tuple[str, str]] = {}
    place_origins: dict[str, tuple[str, str] | None] = {}
    events = []
    for item in scheduled:
        events.append(
            (item.start_frame, 1, item.action.sequence_order, "start", item)
        )
        events.append(
            (item.end_frame, 0, item.action.sequence_order, "end", item)
        )
    events.sort(key=lambda event: event[:3])
    for frame, _, _, phase, item in events:
        action = item.action
        target = action.target_entity_id
        if target is None:
            continue
        if phase == "start":
            for condition in action.preconditions:
                _check_condition(
                    condition,
                    target,
                    parents,
                    action_id=action.action_id,
                    phase="pre",
                )
            definition = action_registry.definition(action.operation)
            if definition.relationship_effect in {"place", "transfer"}:
                current_parent = parents.get(target)
                if definition.relationship_effect == "transfer" and (
                    current_parent is None
                    or current_parent[0] != action.source_entity_id
                ):
                    raise ActionSchedulingError(
                        f"Action {action.action_id!r} transfers {target!r} "
                        f"from {action.source_entity_id!r}, but its current "
                        "parent does not match that source."
                    )
                if definition.relationship_effect == "transfer":
                    transfer_origins[action.action_id] = current_parent
                else:
                    place_origins[action.action_id] = current_parent
                if current_parent is not None:
                    del parents[target]
                    transitions.append(
                        RelationshipTransition(
                            operation="detach",
                            entity_id=target,
                            parent_entity_id=current_parent[0],
                            relation=current_parent[1],
                            frame=item.start_frame,
                            action_id=action.action_id,
                        )
                    )
            continue

        definition = action_registry.definition(action.operation)
        effect = definition.relationship_effect
        if effect in {"attach", "place", "transfer"}:
            parent_id = (
                action.source_entity_id
                if effect == "attach"
                else action.destination_entity_id
            )
            if parent_id is None:
                raise ActionSchedulingError(
                    f"Action {action.action_id!r} needs a parent entity for "
                    f"the {effect} relationship."
                )
            if target == parent_id:
                raise ActionSchedulingError(
                    f"Action {action.action_id!r} cannot relate an entity to "
                    "itself."
                )
            previous_relationship = parents.get(target)
            if effect == "attach" and previous_relationship is not None:
                raise ActionSchedulingError(
                    f"Action {action.action_id!r} cannot attach already "
                    f"related entity {target!r}; detach it first."
                )
            if effect == "transfer":
                previous = transfer_origins.get(action.action_id)
                if previous is None:
                    raise ActionSchedulingError(
                        f"Action {action.action_id!r} transfers {target!r} "
                        "without an active source relationship."
                    )
            elif effect == "place":
                previous_relationship = place_origins.get(action.action_id)
            cursor = parent_id
            while cursor in parents:
                cursor = parents[cursor][0]
                if cursor == target:
                    raise ActionSchedulingError(
                        f"Action {action.action_id!r} would create a "
                        "relationship cycle."
                    )
            relation = {
                "attach": "held_by"
                if action.operation == "pick_up"
                else "attached_to",
                "place": "placed_on",
                "transfer": "transferred_to",
            }[effect]
            parents[target] = (parent_id, relation)
            transitions.append(
                RelationshipTransition(
                    operation=effect,
                    entity_id=target,
                    parent_entity_id=parent_id,
                    relation=relation,
                    frame=frame,
                    action_id=action.action_id,
                    previous_parent_entity_id=(
                        transfer_origins[action.action_id][0]
                        if effect == "transfer"
                        else previous_relationship[0]
                        if previous_relationship is not None
                        else None
                    ),
                )
            )
        elif effect == "detach":
            current_parent = parents.get(target)
            if current_parent is None:
                raise ActionSchedulingError(
                    f"Action {action.action_id!r} cannot detach free entity "
                    f"{target!r}."
                )
            if (
                action.source_entity_id is not None
                and current_parent[0] != action.source_entity_id
            ):
                raise ActionSchedulingError(
                    f"Action {action.action_id!r} tries to detach entity "
                    f"{target!r} from {action.source_entity_id!r}, but its "
                    f"parent is {current_parent[0]!r}."
                )
            del parents[target]
            transitions.append(
                RelationshipTransition(
                    operation="detach",
                    entity_id=target,
                    parent_entity_id=current_parent[0],
                    relation=current_parent[1],
                    frame=frame,
                    action_id=action.action_id,
                )
            )

        for condition in action.postconditions:
            _check_condition(
                condition,
                target,
                parents,
                action_id=action.action_id,
                phase="post",
            )

    return SceneActionSchedule(
        actions=tuple(scheduled),
        relationship_transitions=tuple(transitions),
        issues=tuple(issues),
        execution_status=(
            "review_required" if issues else "ready"
        ),
    )
