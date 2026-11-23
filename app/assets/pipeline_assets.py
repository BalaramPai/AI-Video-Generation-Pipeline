from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Iterable, Literal, Mapping

from app.assets.models import (
    AssetRelationship,
    AssetVersion,
    ObjectType,
    RegisteredObject,
)
from app.assets.registry import AssetRegistry
from app.storyboard.models import Storyboard


def _scene_planning(storyboard: Storyboard) -> Mapping[str, Any]:
    value = storyboard.genre_config.get("scene_planning", {})
    return value if isinstance(value, Mapping) else {}


def _file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _add_object(
    registry: AssetRegistry,
    project_id: str,
    object_id: str,
    name: str,
    description: str,
    object_type: ObjectType,
    scene_ids: set[str],
    *,
    source: Literal["manual", "storyboard", "blender", "imported"] = "storyboard",
    visual_specification: Mapping[str, Any] | None = None,
) -> None:
    registry.register_object(
        RegisteredObject.model_validate(
            {
                "object_id": object_id,
                "project_id": project_id,
                "name": name,
                "description": description,
                "object_type": object_type,
                "scene_ids": tuple(sorted(scene_ids)),
                "source": source,
                "visual_specification": dict(visual_specification or {}),
            }
        ),
        update_existing=True,
    )


def sync_storyboard_objects(
    storyboard: Storyboard,
    registry: AssetRegistry,
) -> tuple[str, dict[str, tuple[str, ...]]]:
    requested_project_id = storyboard.genre_config.get("project_id")
    if requested_project_id is not None and not isinstance(
        requested_project_id,
        str,
    ):
        raise ValueError("genre_config.project_id must be a string.")
    project_id = registry.resolve_project_id(
        storyboard.project.title,
        requested_project_id,
    )
    scenes_by_object: dict[str, set[str]] = {}
    scene_object_ids: dict[str, set[str]] = {
        scene.id: {
            *scene.character_ids,
            *scene.prop_ids,
            scene.location_id,
        }
        for scene in storyboard.scenes
    }
    for scene in storyboard.scenes:
        config = _scene_planning(storyboard).get(scene.id, {})
        if not isinstance(config, Mapping):
            continue
        configured_ids = config.get("object_ids", ())
        if isinstance(configured_ids, (list, tuple)):
            scene_object_ids[scene.id].update(
                item.strip()
                for item in configured_ids
                if isinstance(item, str) and item.strip()
            )
        blender_config = config.get("backend_configuration", {})
        if isinstance(blender_config, Mapping):
            blender_spec = blender_config.get("blender", {})
            if isinstance(blender_spec, Mapping):
                blender_objects = blender_spec.get("objects", ())
                if isinstance(blender_objects, (list, tuple)):
                    for blender_object in blender_objects:
                        if (
                            isinstance(blender_object, Mapping)
                            and isinstance(
                                blender_object.get("object_id"),
                                str,
                            )
                            and blender_object["object_id"].strip()
                        ):
                            scene_object_ids[scene.id].add(
                                blender_object["object_id"].strip()
                            )
        configured_objects = config.get("objects", ())
        if not isinstance(configured_objects, (list, tuple)):
            raise ValueError(
                f"Scene {scene.id!r} planned objects must be a list."
            )
        for item in configured_objects:
            if (
                isinstance(item, Mapping)
                and isinstance(item.get("object_id"), str)
                and item["object_id"].strip()
            ):
                scene_object_ids[scene.id].add(item["object_id"].strip())
    for scene_id, object_ids in scene_object_ids.items():
        for object_id in object_ids:
            scenes_by_object.setdefault(object_id, set()).add(scene_id)

    character_scenes: dict[str, set[str]] = {}
    prop_scenes: dict[str, set[str]] = {}
    location_scenes: dict[str, set[str]] = {}
    for scene in storyboard.scenes:
        for object_id in scene.character_ids:
            character_scenes.setdefault(object_id, set()).add(scene.id)
        for object_id in scene.prop_ids:
            prop_scenes.setdefault(object_id, set()).add(scene.id)
        location_scenes.setdefault(scene.location_id, set()).add(scene.id)
    for character in storyboard.characters:
        _add_object(
            registry,
            project_id,
            character.id,
            character.name,
            character.role
            or character.appearance.physical_description,
            "character",
            character_scenes.get(character.id, set()),
            visual_specification=character.appearance.model_dump(mode="json"),
        )
    for prop in storyboard.props:
        _add_object(
            registry,
            project_id,
            prop.id,
            prop.name,
            prop.continuity_anchor or prop.description,
            "prop",
            prop_scenes.get(prop.id, set()),
            visual_specification={
                "description": prop.description,
                "continuity_anchor": prop.continuity_anchor,
            },
        )
    for location in storyboard.locations:
        _add_object(
            registry,
            project_id,
            location.id,
            location.name,
            location.continuity_anchor or location.description,
            "location",
            location_scenes.get(location.id, set()),
            visual_specification={
                "lighting": location.lighting,
                "visual_style": location.visual_style,
                "continuity_anchor": location.continuity_anchor,
            },
        )

    for scene in storyboard.scenes:
        config = _scene_planning(storyboard).get(scene.id, {})
        if not isinstance(config, Mapping):
            continue
        blender_config = config.get("backend_configuration", {})
        blender_spec = (
            blender_config.get("blender", {})
            if isinstance(blender_config, Mapping)
            else {}
        )
        blender_objects = (
            blender_spec.get("objects", ())
            if isinstance(blender_spec, Mapping)
            else ()
        )
        if isinstance(blender_objects, (list, tuple)):
            for item in blender_objects:
                if not isinstance(item, Mapping):
                    continue
                object_id = item.get("object_id")
                if not isinstance(object_id, str) or not object_id.strip():
                    continue
                _add_object(
                    registry,
                    project_id,
                    object_id.strip(),
                    str(item.get("name", object_id)),
                    str(item.get("description", "")),
                    "blender_object",
                    {scene.id},
                    source="blender",
                    visual_specification=dict(item),
                )
                if item.get("primitive") == "asset":
                    asset_path = item.get("asset_path")
                    if not isinstance(asset_path, str) or not asset_path.strip():
                        raise ValueError(
                            f"Blender object {object_id!r} must define an "
                            "asset_path."
                        )
                    register_file_asset(
                        registry,
                        project_id=project_id,
                        logical_key=f"blender_model:{object_id.strip()}",
                        asset_type="blender_model",
                        name=str(item.get("name", object_id)),
                        description=str(item.get("description", "")),
                        file_path=asset_path,
                        version=1,
                        scene_ids=(scene.id,),
                        object_ids=(object_id.strip(),),
                        generation_backend="blender",
                        approval_status="pending",
                        metadata={
                            "scene_id": scene.id,
                            "object_id": object_id.strip(),
                        },
                    )
        configured_objects = config.get("objects", ())
        if not isinstance(configured_objects, (list, tuple)):
            raise ValueError(
                f"Scene {scene.id!r} planned objects must be a list."
            )
        for item in configured_objects:
            if not isinstance(item, Mapping):
                raise ValueError(
                    f"Scene {scene.id!r} planned objects must be objects."
                )
            object_id = item.get("object_id")
            if not isinstance(object_id, str) or not object_id.strip():
                raise ValueError(
                    f"Scene {scene.id!r} planned objects must have object_id."
                )
            visual_specification = item.get("visual_specification", {})
            if not isinstance(visual_specification, Mapping):
                raise ValueError(
                    f"Scene {scene.id!r} visual_specification must be an object."
                )
            _add_object(
                registry,
                project_id,
                object_id.strip(),
                str(item.get("name", object_id)),
                str(item.get("description", "")),
                str(item.get("object_type", "generic")),
                {scene.id},
                source="storyboard",
                visual_specification=dict(visual_specification),
            )
        for object_id in scene_object_ids[scene.id]:
            if registry.get_object(project_id, object_id) is None:
                _add_object(
                    registry,
                    project_id,
                    object_id,
                    object_id.replace("_", " "),
                    "",
                    "generic",
                    {scene.id},
                )

    scene_dependencies = {
        scene.id: (
            (scene.previous_scene_id,)
            if scene.previous_scene_id is not None
            else ()
        )
        for scene in storyboard.scenes
    }
    registry.set_scene_graph(
        project_id,
        scene_dependencies,
        {
            object_id: scene_ids
            for object_id, scene_ids in scenes_by_object.items()
        },
    )
    return project_id, {
        scene_id: tuple(sorted(object_ids))
        for scene_id, object_ids in scene_object_ids.items()
    }


def scene_prompt_context(
    registry: AssetRegistry,
    project_id: str,
    scene_id: str,
    object_ids: tuple[str, ...] | None = None,
    *,
    maximum_objects: int = 12,
    maximum_annotations: int = 8,
) -> str:
    objects = registry.search_objects(project_id=project_id, scene_id=scene_id)
    if object_ids is not None:
        requested = set(object_ids)
        objects = [
            item for item in objects if item.get("object_id") in requested
        ]
    object_lines = []
    for item in objects[:maximum_objects]:
        description = item.get("description")
        object_lines.append(
            f"{item['object_id']} is {item['name']}"
            + (f" ({description})" if description else "")
        )
    labels = []
    seen_asset_ids = set()
    for asset in registry.search_assets(
        project_id=project_id,
        scene_id=scene_id,
        asset_type="reference_image",
        approval_status="approved",
    ):
        if asset["asset_id"] in seen_asset_ids:
            continue
        seen_asset_ids.add(asset["asset_id"])
        for annotation in registry.search_annotations(
            project_id=project_id,
            asset_id=str(asset["asset_id"]),
            approval_status="approved",
            asset_version=int(asset["version"]),
        ):
            annotation_object_id = annotation.get("object_id")
            if (
                object_ids is not None
                and annotation_object_id is not None
                and annotation_object_id not in set(object_ids)
            ):
                continue
            category = annotation.get("object_category")
            anchor = annotation.get("anchor_coordinates")
            position = (
                f" at normalized position "
                f"({anchor['x']:.2f}, {anchor['y']:.2f})"
                if isinstance(anchor, Mapping)
                and isinstance(anchor.get("x"), (int, float))
                and isinstance(anchor.get("y"), (int, float))
                else ""
            )
            labels.append(
                f"{annotation_object_id or 'unlinked'}: "
                f"{annotation['label']}"
                + (f" [{category}]" if category else "")
                + (
                    f" ({annotation['description']})"
                    if annotation.get("description")
                    else ""
                )
                + position
            )
    sections = []
    if object_lines:
        sections.append("Registered scene objects: " + "; ".join(object_lines))
    if labels:
        sections.append(
            "Approved visual labels: "
            + "; ".join(labels[:maximum_annotations])
        )
    return " ".join(sections)


def scene_object_visual_context(
    registry: AssetRegistry,
    project_id: str,
    scene_id: str,
    object_ids: Iterable[str],
    *,
    maximum_annotations_per_object: int = 4,
) -> dict[str, str]:
    reference_assets = registry.search_assets(
        project_id=project_id,
        scene_id=scene_id,
        asset_type="reference_image",
        approval_status="approved",
    )
    result: dict[str, str] = {}
    for object_id in dict.fromkeys(object_ids):
        registered = registry.get_object(project_id, object_id)
        if registered is None or registered.status != "active":
            continue
        details = [registered.description] if registered.description else []
        annotations_added = 0
        for asset in reference_assets:
            for annotation in registry.search_annotations(
                project_id=project_id,
                asset_id=str(asset["asset_id"]),
                object_id=object_id,
                approval_status="approved",
                asset_version=int(asset["version"]),
            ):
                if annotations_added >= maximum_annotations_per_object:
                    break
                observation = str(annotation.get("label", "")).strip()
                description = str(annotation.get("description", "")).strip()
                details.append(
                    observation
                    + (f": {description}" if description else "")
                )
                annotations_added += 1
            if annotations_added >= maximum_annotations_per_object:
                break
        if details:
            result[object_id] = "; ".join(details)
    return result


def approved_reference_images(
    registry: AssetRegistry,
    project_id: str,
    object_ids: tuple[str, ...],
    *,
    exclude_paths: Iterable[str | Path] = (),
) -> tuple[Path, ...]:
    excluded = {str(Path(path).resolve()) for path in exclude_paths}
    results = []
    seen_hashes = set()
    for object_id in object_ids:
        candidates = registry.search_assets(
            project_id=project_id,
            object_id=object_id,
            asset_type="reference_image",
            approval_status="approved",
            include_history=True,
        )
        candidates.sort(
            key=lambda item: (
                str(item.get("created_at", "")),
                int(item.get("version", 0)),
            ),
            reverse=True,
        )
        for item in candidates:
            path = item.get("file_location")
            digest = item.get("content_hash")
            if (
                not isinstance(path, str)
                or not Path(path).is_file()
                or str(Path(path).resolve()) in excluded
                or digest in seen_hashes
            ):
                continue
            results.append(Path(path))
            seen_hashes.add(digest)
            break
    return tuple(results)


def video_reference_images(
    registry: AssetRegistry,
    project_id: str,
    object_ids: tuple[str, ...],
    *,
    backend_features: Iterable[str],
    maximum_reference_images: int | None,
    first_frame_path: str | Path,
    continuity_reference_paths: Iterable[str | Path] = (),
) -> tuple[str, ...]:
    if (
        "reference.multiple_images" not in set(backend_features)
        or maximum_reference_images is None
    ):
        return ()
    selected = [str(Path(path).resolve()) for path in continuity_reference_paths]
    candidates = approved_reference_images(
        registry,
        project_id,
        object_ids,
        exclude_paths=(first_frame_path, *selected),
    )
    selected_hashes = {
        _file_hash(Path(path))
        for path in (str(Path(first_frame_path).resolve()), *selected)
        if Path(path).is_file()
    }
    for path in candidates:
        digest = _file_hash(path)
        if digest in selected_hashes:
            continue
        selected.append(str(path))
        selected_hashes.add(digest)
        if len(selected) >= maximum_reference_images:
            break
    return tuple(selected[:maximum_reference_images])


def register_file_asset(
    registry: AssetRegistry,
    *,
    project_id: str,
    logical_key: str,
    asset_type: str,
    name: str,
    description: str,
    file_path: str | Path,
    version: int,
    scene_ids: tuple[str, ...],
    object_ids: tuple[str, ...],
    generation_backend: str | None,
    approval_status: str,
    metadata: Mapping[str, Any] | None = None,
    relationships: tuple[AssetRelationship, ...] = (),
) -> AssetVersion:
    path = Path(file_path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Cannot index missing asset file: {path}")
    digest = _file_hash(path)
    current = registry.get_asset_by_key(project_id, logical_key)
    if current is not None and current.content_hash == digest:
        if current.approval_status == approval_status:
            return current
        version = max(version, current.version + 1)
    elif current is not None:
        version = max(version, current.version + 1)
    return registry.register_asset(
        AssetVersion(
            project_id=project_id,
            scene_ids=scene_ids,
            asset_type=asset_type,
            name=name,
            description=description,
            file_location=str(path),
            content_hash=digest,
            version=version,
            generation_backend=generation_backend,
            approval_status=approval_status,
            relationships=relationships,
            object_ids=object_ids,
            logical_key=logical_key,
            metadata=dict(metadata or {}),
        ),
        logical_key=logical_key,
    )

