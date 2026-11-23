from __future__ import annotations

from collections.abc import Iterable

from app.storyboard.models import Scene


def downstream_scene_ids(
    scenes: Iterable[Scene],
    changed_scene_id: str,
    *,
    include_changed_scene: bool = True,
) -> tuple[str, ...]:
    scene_list = tuple(scenes)
    scene_ids = {scene.id for scene in scene_list}
    if changed_scene_id not in scene_ids:
        raise ValueError(f"Unknown scene ID {changed_scene_id!r}.")

    affected = {changed_scene_id} if include_changed_scene else set()
    frontier = {changed_scene_id}
    while frontier:
        dependents = {
            scene.id
            for scene in scene_list
            if scene.id not in affected
            and scene.previous_scene_id in frontier
        }
        affected.update(dependents)
        frontier = dependents
    return tuple(scene.id for scene in scene_list if scene.id in affected)


def mark_manifest_scenes_stale(
    manifest: dict,
    scene_ids: Iterable[str],
    *,
    reason: str,
    changed_scene_id: str,
) -> None:
    scene_records = manifest.get("scenes")
    if not isinstance(scene_records, dict):
        raise ValueError("Run manifest has no scene records.")
    for scene_id in scene_ids:
        record = scene_records.get(scene_id)
        if not isinstance(record, dict):
            continue
        record["is_stale"] = True
        record["stale_reason"] = reason
        stale_sources = set(record.get("stale_due_to_scene_ids", ()))
        stale_sources.add(changed_scene_id)
        record["stale_due_to_scene_ids"] = sorted(stale_sources)
