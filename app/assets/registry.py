from __future__ import annotations

import copy
import hashlib
import json
import os
import re
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping

from app.assets.models import AssetVersion, RegisteredObject, VisualAnnotation


_DEFAULT_REGISTRY_PATH = os.getenv(
    "AI_VIDEO_ASSET_REGISTRY",
    "outputs/asset_registry.json",
)
_SEMANTIC_OBJECT_FIELDS = {
    "name",
    "description",
    "object_type",
    "visual_specification",
}


def _object_key(project_id: str, object_id: str) -> str:
    return f"{project_id}::{object_id}"


def _asset_key(project_id: str, logical_key: str) -> str:
    return f"{project_id}::{logical_key}"


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json_atomic(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".tmp",
    )
    temporary_path = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as file:
            json.dump(value, file, indent=2, ensure_ascii=False)
            file.write("\n")
            file.flush()
            os.fsync(file.fileno())
        last_error: PermissionError | None = None
        for attempt in range(4):
            try:
                os.replace(temporary_path, path)
                break
            except PermissionError as exc:
                last_error = exc
                if attempt == 3:
                    raise
                time.sleep(0.05 * (attempt + 1))
        if last_error is not None and temporary_path.exists():
            raise last_error
    finally:
        temporary_path.unlink(missing_ok=True)


def _document_template() -> dict[str, Any]:
    return {
        "schema_version": 1,
        "projects": {},
        "objects": {},
        "assets": {},
        "asset_keys": {},
        "annotations": {},
    }


def _slug(value: str) -> str:
    normalized = re.sub(r"[^a-z0-9]+", "-", value.casefold()).strip("-")
    return normalized[:48] or "project"


class AssetRegistry:
    """Persistent JSON registry for project objects, assets, and annotations."""

    def __init__(self, path: str | Path | None = None) -> None:
        self.path = Path(path or _DEFAULT_REGISTRY_PATH).expanduser().resolve()

    def _load(self) -> dict[str, Any]:
        if not self.path.is_file():
            return _document_template()
        try:
            document = json.loads(self.path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ValueError(f"Asset registry is invalid JSON: {self.path}") from exc
        if not isinstance(document, dict) or document.get("schema_version") != 1:
            raise ValueError(
                f"Asset registry has an unsupported schema: {self.path}"
            )
        for collection in (
            "projects",
            "objects",
            "assets",
            "asset_keys",
            "annotations",
        ):
            if not isinstance(document.get(collection), dict):
                raise ValueError(
                    f"Asset registry collection {collection!r} is invalid."
                )
        return document

    def _mutate(
        self,
        operation: Callable[[dict[str, Any]], Any],
    ) -> Any:
        document = self._load()
        result = operation(document)
        _write_json_atomic(self.path, document)
        return result

    def document(self) -> dict[str, Any]:
        return self._load()

    def resolve_project_id(
        self,
        project_name: str,
        project_id: str | None = None,
    ) -> str:
        name = project_name.strip()
        if not name:
            raise ValueError("Project name must not be blank.")

        def operation(document: dict[str, Any]) -> str:
            if project_id is not None:
                resolved = project_id.strip()
                if not resolved:
                    raise ValueError("Project ID must not be blank.")
                existing = document["projects"].get(resolved)
                if existing is not None and existing.get("name") != name:
                    existing["aliases"] = sorted(
                        set(existing.get("aliases", ())) | {name}
                    )
                else:
                    document["projects"].setdefault(
                        resolved,
                        {
                            "project_id": resolved,
                            "name": name,
                            "aliases": [],
                            "scene_dependencies": {},
                            "object_scenes": {},
                            "updated_at": datetime.now(timezone.utc).isoformat(),
                        },
                    )
                return resolved
            for existing_id, record in document["projects"].items():
                if name.casefold() in {
                    str(record.get("name", "")).casefold(),
                    *(
                        str(alias).casefold()
                        for alias in record.get("aliases", ())
                    ),
                }:
                    return existing_id
            digest = hashlib.sha256(name.casefold().encode("utf-8")).hexdigest()[:10]
            resolved = f"project_{_slug(name)}_{digest}"
            document["projects"][resolved] = {
                "project_id": resolved,
                "name": name,
                "aliases": [],
                "scene_dependencies": {},
                "object_scenes": {},
                "updated_at": datetime.now(timezone.utc).isoformat(),
            }
            return resolved

        return self._mutate(operation)

    def set_scene_graph(
        self,
        project_id: str,
        scene_dependencies: Mapping[str, Iterable[str]],
        object_scenes: Mapping[str, Iterable[str]],
    ) -> None:
        def operation(document: dict[str, Any]) -> None:
            project = document["projects"].get(project_id)
            if project is None:
                raise ValueError(f"Unknown project ID {project_id!r}.")
            project["scene_dependencies"] = {
                scene_id: sorted(set(dependencies))
                for scene_id, dependencies in scene_dependencies.items()
            }
            project["object_scenes"] = {
                object_id: sorted(set(scene_ids))
                for object_id, scene_ids in object_scenes.items()
            }
            project["updated_at"] = datetime.now(timezone.utc).isoformat()

        self._mutate(operation)

    def register_object(
        self,
        value: RegisteredObject,
        *,
        update_existing: bool = False,
    ) -> RegisteredObject:
        key = _object_key(value.project_id, value.object_id)

        def operation(document: dict[str, Any]) -> RegisteredObject:
            if value.project_id not in document["projects"]:
                raise ValueError(
                    f"Unknown project ID {value.project_id!r}."
                )
            existing = document["objects"].get(key)
            if existing is None:
                for entry in document["objects"].values():
                    current = entry.get("current", {})
                    if (
                        current.get("project_id") == value.project_id
                        and value.object_id in current.get("aliases", ())
                    ):
                        raise ValueError(
                            f"Object ID {value.object_id!r} is already an "
                            "alias of another object."
                        )
                serialized = value.model_dump(mode="json")
                document["objects"][key] = {
                    "current": serialized,
                    "versions": [serialized],
                    "audit": [
                        {
                            "version": value.version,
                            "action": "created",
                            "source": value.source,
                            "at": value.created_at.isoformat(),
                        }
                    ],
                }
                return value

            current = RegisteredObject.model_validate(existing["current"])
            if current.status != "active":
                raise ValueError(
                    f"Object ID {value.object_id!r} is merged and cannot be "
                    "synchronized as a separate object."
                )
            if (
                current.name != value.name
                or current.object_type != value.object_type
            ) and not update_existing:
                raise ValueError(
                    f"Object ID {value.object_id!r} is already registered "
                    "with a different name or type."
                )
            updates = {
                "scene_ids": (
                    tuple(sorted(set(value.scene_ids)))
                    if update_existing
                    else tuple(
                        sorted(set(current.scene_ids) | set(value.scene_ids))
                    )
                )
            }
            if update_existing:
                updates.update(
                    {
                        "name": value.name,
                        "description": value.description,
                        "object_type": value.object_type,
                        "aliases": tuple(
                            sorted(set(current.aliases) | set(value.aliases))
                        ),
                        "tags": tuple(
                            sorted(set(current.tags) | set(value.tags))
                        ),
                        "visual_specification": value.visual_specification,
                        "source": value.source,
                    }
                )
            revised = self._revise_object_in_document(
                document,
                key,
                current,
                updates,
                reason="storyboard synchronization",
            )
            changed_fields = {
                field
                for field in _SEMANTIC_OBJECT_FIELDS
                if getattr(current, field) != getattr(revised, field)
            }
            if changed_fields:
                self._invalidate_object_in_document(
                    document,
                    value.project_id,
                    value.object_id,
                    "Object identity or visual specification changed.",
                )
            return revised

        return self._mutate(operation)

    def update_object(
        self,
        project_id: str,
        object_id: str,
        updates: Mapping[str, Any],
    ) -> dict[str, Any]:
        allowed = {
            "name",
            "description",
            "object_type",
            "aliases",
            "tags",
            "scene_ids",
            "visual_specification",
            "source",
        }
        unknown = set(updates) - allowed
        if unknown:
            raise ValueError(
                "Unsupported object fields: " + ", ".join(sorted(unknown))
            )
        key = _object_key(project_id, object_id)

        def operation(document: dict[str, Any]) -> dict[str, Any]:
            entry = document["objects"].get(key)
            if entry is None:
                raise ValueError(
                    f"Object ID {object_id!r} is not registered."
                )
            current = RegisteredObject.model_validate(entry["current"])
            updated = self._revise_object_in_document(
                document,
                key,
                current,
                updates,
                reason="manual object update",
            )
            changed_fields = {
                field
                for field in _SEMANTIC_OBJECT_FIELDS
                if getattr(current, field) != getattr(updated, field)
            }
            affected = ()
            if changed_fields:
                affected = self._invalidate_object_in_document(
                    document,
                    project_id,
                    object_id,
                    "Object identity or visual specification changed.",
                )
            return {
                "object": updated.model_dump(mode="json"),
                "semantic_change": bool(changed_fields),
                "changed_fields": sorted(changed_fields),
                "affected_scene_ids": list(affected),
            }

        return self._mutate(operation)

    def merge_objects(
        self,
        project_id: str,
        source_object_id: str,
        target_object_id: str,
        *,
        reviewer: str,
        reason: str,
    ) -> dict[str, Any]:
        if source_object_id == target_object_id:
            raise ValueError("Source and target object IDs must differ.")
        if not reviewer.strip() or not reason.strip():
            raise ValueError("A reviewer and merge reason are required.")

        def operation(document: dict[str, Any]) -> dict[str, Any]:
            source_key = _object_key(project_id, source_object_id)
            target_key = _object_key(project_id, target_object_id)
            source_entry = document["objects"].get(source_key)
            target_entry = document["objects"].get(target_key)
            if source_entry is None or target_entry is None:
                raise ValueError("Both object IDs must exist in the project.")
            source = RegisteredObject.model_validate(source_entry["current"])
            target = RegisteredObject.model_validate(target_entry["current"])
            if source.status != "active" or target.status != "active":
                raise ValueError("Only active objects can be merged.")

            revised_target = self._revise_object_in_document(
                document,
                target_key,
                target,
                {
                    "scene_ids": tuple(
                        sorted(set(target.scene_ids) | set(source.scene_ids))
                    ),
                    "aliases": tuple(
                        sorted(
                            set(target.aliases)
                            | set(source.aliases)
                            | {source.object_id}
                        )
                    ),
                },
                reason=(
                    f"merged {source_object_id} into {target_object_id} by "
                    f"{reviewer}: {reason}"
                ),
            )
            revised_source = self._revise_object_in_document(
                document,
                source_key,
                source,
                {
                    "status": "merged",
                    "merged_into": target_object_id,
                },
                reason=(
                    f"merged into {target_object_id} by {reviewer}: {reason}"
                ),
            )

            for entry_key, entry in document["objects"].items():
                if entry_key in {source_key, target_key}:
                    continue
                current = RegisteredObject.model_validate(entry["current"])
                if (
                    current.project_id == project_id
                    and current.status == "merged"
                    and current.merged_into == source_object_id
                ):
                    self._revise_object_in_document(
                        document,
                        entry_key,
                        current,
                        {"merged_into": target_object_id},
                        reason=(
                            f"merge target redirected to {target_object_id} "
                            f"by {reviewer}: {reason}"
                        ),
                    )

            for entry in document["annotations"].values():
                current = VisualAnnotation.model_validate(entry["current"])
                if current.project_id != project_id:
                    continue
                updates = {}
                if current.object_id == source_object_id:
                    updates["object_id"] = target_object_id
                if current.proposed_object_id == source_object_id:
                    updates["proposed_object_id"] = target_object_id
                if not updates:
                    continue
                self._revise_annotation_fields(
                    entry,
                    current,
                    updates,
                    reason=(
                        f"object merged into {target_object_id} by "
                        f"{reviewer}: {reason}"
                    ),
                )

            for entry in document["assets"].values():
                current = AssetVersion.model_validate(entry["current"])
                if (
                    current.project_id != project_id
                    or source_object_id not in current.object_ids
                ):
                    continue
                revised = current.model_copy(
                    update={
                        "object_ids": tuple(
                            sorted(
                                (set(current.object_ids) - {source_object_id})
                                | {target_object_id}
                            )
                        ),
                        "version": current.version + 1,
                        "metadata": {
                            **current.metadata,
                            "identity_merge": {
                                "source_object_id": source_object_id,
                                "target_object_id": target_object_id,
                                "reviewer": reviewer,
                                "reason": reason,
                            },
                        },
                    }
                )
                serialized = revised.model_dump(mode="json")
                entry["versions"].append(serialized)
                entry["current"] = serialized

            project = document["projects"][project_id]
            object_scenes = project.setdefault("object_scenes", {})
            target_scenes = set(object_scenes.get(target_object_id, ()))
            target_scenes.update(object_scenes.get(source_object_id, ()))
            if target_scenes:
                object_scenes[target_object_id] = sorted(target_scenes)
            object_scenes.pop(source_object_id, None)
            self._invalidate_scenes_in_document(
                document,
                project_id,
                source.scene_ids,
                f"Object {source_object_id} was merged into {target_object_id}.",
                changed_object_id=source_object_id,
            )
            return {
                "source": revised_source.model_dump(mode="json"),
                "target": revised_target.model_dump(mode="json"),
            }

        return self._mutate(operation)

    def split_object(
        self,
        project_id: str,
        source_object_id: str,
        new_object: RegisteredObject,
        annotation_ids: Iterable[str],
        *,
        reviewer: str,
        reason: str,
    ) -> RegisteredObject:
        selected_annotation_ids = tuple(dict.fromkeys(annotation_ids))
        if not selected_annotation_ids:
            raise ValueError("Select at least one annotation to split.")
        if not reviewer.strip() or not reason.strip():
            raise ValueError("A reviewer and split reason are required.")
        if (
            new_object.project_id != project_id
            or new_object.object_id == source_object_id
            or new_object.status != "active"
        ):
            raise ValueError("The new split object has an invalid identity.")

        def operation(document: dict[str, Any]) -> RegisteredObject:
            source_key = _object_key(project_id, source_object_id)
            source_entry = document["objects"].get(source_key)
            if source_entry is None:
                raise ValueError(
                    f"Object ID {source_object_id!r} is not registered."
                )
            source = RegisteredObject.model_validate(source_entry["current"])
            if source.status != "active":
                raise ValueError("A merged object cannot be split.")
            new_key = _object_key(project_id, new_object.object_id)
            if new_key in document["objects"]:
                raise ValueError(
                    f"Object ID {new_object.object_id!r} already exists."
                )
            for item in document["objects"].values():
                current = item.get("current", {})
                if (
                    current.get("project_id") == project_id
                    and new_object.object_id in current.get("aliases", ())
                ):
                    raise ValueError(
                        f"Object ID {new_object.object_id!r} is already an "
                        "alias of another object."
                    )

            selected_entries = []
            selected_scenes = set()
            for annotation_id in selected_annotation_ids:
                entry = document["annotations"].get(annotation_id)
                if entry is None:
                    raise ValueError(
                        f"Annotation ID {annotation_id!r} is not registered."
                    )
                current = VisualAnnotation.model_validate(entry["current"])
                if (
                    current.project_id != project_id
                    or current.object_id != source_object_id
                ):
                    raise ValueError(
                        f"Annotation {annotation_id!r} is not linked to "
                        f"object {source_object_id!r}."
                    )
                selected_entries.append((entry, current))
                if current.scene_id:
                    selected_scenes.add(current.scene_id)

            created = new_object.model_copy(
                update={
                    "scene_ids": tuple(
                        sorted(set(new_object.scene_ids) | selected_scenes)
                    )
                }
            )
            serialized_object = created.model_dump(mode="json")
            document["objects"][new_key] = {
                "current": serialized_object,
                "versions": [serialized_object],
                "audit": [
                    {
                        "version": created.version,
                        "action": "split_from",
                        "source_object_id": source_object_id,
                        "reviewer": reviewer,
                        "reason": reason,
                        "at": datetime.now(timezone.utc).isoformat(),
                    }
                ],
            }
            for entry, current in selected_entries:
                self._revise_annotation_fields(
                    entry,
                    current,
                    {"object_id": created.object_id},
                    reason=f"object split by {reviewer}: {reason}",
                )

            selected_asset_ids = {
                current.asset_id for _, current in selected_entries
            }
            for asset_id in selected_asset_ids:
                entry = document["assets"][asset_id]
                current = AssetVersion.model_validate(entry["current"])
                revised = current.model_copy(
                    update={
                        "object_ids": tuple(
                            sorted(
                                set(current.object_ids) | {created.object_id}
                            )
                        ),
                        "version": current.version + 1,
                        "metadata": {
                            **current.metadata,
                            "identity_split": {
                                "source_object_id": source_object_id,
                                "new_object_id": created.object_id,
                                "reviewer": reviewer,
                                "reason": reason,
                            },
                        },
                    }
                )
                serialized = revised.model_dump(mode="json")
                entry["versions"].append(serialized)
                entry["current"] = serialized

            project = document["projects"][project_id]
            object_scenes = project.setdefault("object_scenes", {})
            object_scenes[created.object_id] = list(created.scene_ids)
            self._invalidate_scenes_in_document(
                document,
                project_id,
                created.scene_ids,
                f"Object {source_object_id} was split into {created.object_id}.",
                changed_object_id=created.object_id,
            )
            return created

        return self._mutate(operation)

    @staticmethod
    def _revise_annotation_fields(
        entry: dict[str, Any],
        current: VisualAnnotation,
        updates: Mapping[str, Any],
        *,
        reason: str,
    ) -> VisualAnnotation:
        candidate = current.model_dump(mode="python")
        candidate.update(updates)
        candidate["version"] = current.version + 1
        candidate["updated_at"] = datetime.now(timezone.utc)
        revised = VisualAnnotation.model_validate(candidate)
        serialized = revised.model_dump(mode="json")
        entry["current"] = serialized
        entry["versions"].append(serialized)
        entry.setdefault("audit", []).append(
            {
                "version": revised.version,
                "reason": reason,
                "changed_fields": sorted(updates),
                "reviewed_by": revised.reviewed_by,
                "at": revised.updated_at.isoformat(),
            }
        )
        return revised

    def _revise_object_in_document(
        self,
        document: dict[str, Any],
        key: str,
        current: RegisteredObject,
        updates: Mapping[str, Any],
        *,
        reason: str,
    ) -> RegisteredObject:
        candidate = current.model_dump(mode="python")
        candidate.update(updates)
        candidate["version"] = current.version + 1
        candidate["updated_at"] = datetime.now(timezone.utc)
        revised = RegisteredObject.model_validate(candidate)
        if revised == current:
            return current
        entry = document["objects"][key]
        entry["versions"].append(
            {
                "version": current.version,
                "data": current.model_dump(mode="json"),
                "reason": reason,
                "archived_at": datetime.now(timezone.utc).isoformat(),
            }
        )
        entry["current"] = revised.model_dump(mode="json")
        entry.setdefault("audit", []).append(
            {
                "version": revised.version,
                "action": "revised",
                "reason": reason,
                "at": revised.updated_at.isoformat(),
            }
        )
        return revised

    def register_asset(
        self,
        value: AssetVersion,
        *,
        logical_key: str | None = None,
    ) -> AssetVersion:
        if value.file_location is not None:
            file_path = Path(value.file_location).expanduser().resolve()
            if not file_path.is_file():
                raise FileNotFoundError(
                    f"Asset file was not found: {file_path}"
                )
            content_hash = _sha256_file(file_path)
            if value.content_hash is not None and value.content_hash != content_hash:
                raise ValueError("Asset content hash does not match its file.")
            value = value.model_copy(
                update={
                    "file_location": str(file_path),
                    "content_hash": content_hash,
                }
            )
        selected_logical_key = logical_key or value.logical_key

        def operation(document: dict[str, Any]) -> AssetVersion:
            if value.project_id not in document["projects"]:
                raise ValueError(f"Unknown project ID {value.project_id!r}.")
            if selected_logical_key:
                lookup_key = _asset_key(value.project_id, selected_logical_key)
                registered_id = document["asset_keys"].get(lookup_key)
                asset_id = registered_id or value.asset_id
                document["asset_keys"][lookup_key] = asset_id
            else:
                lookup_key = None
                asset_id = value.asset_id
            existing = document["assets"].get(asset_id)
            version_entry = value.model_dump(mode="json")
            version_entry["asset_id"] = asset_id
            version_entry["logical_key"] = selected_logical_key
            if existing is None:
                version_entry["version"] = max(value.version, 1)
                document["assets"][asset_id] = {
                    "current": version_entry,
                    "versions": [version_entry],
                }
                return AssetVersion.model_validate(version_entry)
            current = AssetVersion.model_validate(existing["current"])
            if value.version <= current.version:
                match = next(
                    (
                        item
                        for item in existing["versions"]
                        if item.get("version") == value.version
                    ),
                    None,
                )
                if match is not None and match.get("content_hash") == value.content_hash:
                    return AssetVersion.model_validate(match)
                raise ValueError(
                    f"Asset version {value.version} already exists with "
                    "different content."
                )
            version_entry["version"] = value.version
            existing["versions"].append(version_entry)
            existing["current"] = version_entry
            if (
                current.asset_type == "reference_image"
                and version_entry["approval_status"] == "approved"
                and current.content_hash != version_entry["content_hash"]
            ):
                self._invalidate_scenes_in_document(
                    document,
                    value.project_id,
                    value.scene_ids,
                    "An approved scene reference changed.",
                    changed_object_id=None,
                )
            elif (
                current.asset_type == "blender_model"
                and current.content_hash != version_entry["content_hash"]
            ):
                self._invalidate_scenes_in_document(
                    document,
                    value.project_id,
                    value.scene_ids,
                    "A referenced Blender model changed.",
                    changed_object_id=None,
                )
            return AssetVersion.model_validate(version_entry)

        return self._mutate(operation)

    def set_asset_approval(
        self,
        asset_id: str,
        version: int,
        approval_status: str,
    ) -> AssetVersion:
        if approval_status not in {"pending", "approved", "rejected"}:
            raise ValueError("Invalid asset approval status.")

        def operation(document: dict[str, Any]) -> AssetVersion:
            entry = document["assets"].get(asset_id)
            if entry is None:
                raise ValueError(f"Unknown asset ID {asset_id!r}.")
            selected = next(
                (
                    item
                    for item in entry["versions"]
                    if item.get("version") == version
                ),
                None,
            )
            if selected is None:
                raise ValueError(
                    f"Asset {asset_id!r} has no version {version}."
                )
            previous_status = selected.get("approval_status")
            if previous_status == approval_status:
                return AssetVersion.model_validate(selected)
            selected["approval_status"] = approval_status
            if entry["current"].get("version") == version:
                entry["current"] = selected
            if previous_status != "approved" and approval_status == "approved":
                self._invalidate_scenes_in_document(
                    document,
                    str(selected["project_id"]),
                    selected.get("scene_ids", ()),
                    "An asset was approved for use.",
                    changed_object_id=None,
                )
            return AssetVersion.model_validate(selected)

        return self._mutate(operation)

    def link_assets(
        self,
        asset_id: str,
        target_asset_id: str,
        relation_type: str,
        *,
        object_id: str | None = None,
    ) -> AssetVersion:
        source = self.get_asset(asset_id)
        target = self.get_asset(target_asset_id)
        if source is None:
            raise ValueError(f"Unknown asset ID {asset_id!r}.")
        if target is None:
            raise ValueError(f"Unknown asset ID {target_asset_id!r}.")
        if source.project_id != target.project_id:
            raise ValueError("Related assets must belong to the same project.")
        if object_id is not None and self.get_object(
            source.project_id,
            object_id,
        ) is None:
            raise ValueError(f"Unknown object ID {object_id!r}.")
        from app.assets.models import AssetRelationship

        relationship = AssetRelationship(
            relation_type=relation_type,
            target_asset_id=target_asset_id,
            object_id=object_id,
        )
        if relationship in source.relationships:
            return source
        revised = source.model_copy(
            update={
                "version": source.version + 1,
                "relationships": (*source.relationships, relationship),
                "created_at": datetime.now(timezone.utc),
            }
        )
        return self.register_asset(
            revised,
            logical_key=source.logical_key,
        )

    def store_annotation(self, value: VisualAnnotation) -> VisualAnnotation:
        return self.store_annotations((value,))[0]

    def store_annotations(
        self,
        values: Iterable[VisualAnnotation],
    ) -> list[VisualAnnotation]:
        annotations = tuple(values)
        if not annotations:
            return []

        def operation(document: dict[str, Any]) -> list[VisualAnnotation]:
            annotation_ids = [item.annotation_id for item in annotations]
            if len(set(annotation_ids)) != len(annotation_ids):
                raise ValueError("Annotation IDs in a batch must be unique.")
            persisted_annotations = []
            for value in annotations:
                if value.annotation_id in document["annotations"]:
                    raise ValueError(
                        f"Annotation ID {value.annotation_id!r} already exists."
                    )
                asset = document["assets"].get(value.asset_id)
                if asset is None:
                    raise ValueError(
                        f"Annotation asset {value.asset_id!r} is not registered."
                    )
                asset_value = AssetVersion.model_validate(asset["current"])
                if asset_value.project_id != value.project_id:
                    raise ValueError(
                        "Annotation and asset must belong to the same project."
                    )
                if (
                    value.asset_version is not None
                    and value.asset_version != asset_value.version
                ):
                    raise ValueError(
                        f"Annotation asset version {value.asset_version} is "
                        f"not current (version {asset_value.version})."
                    )
                for object_id in (
                    value.object_id,
                    value.proposed_object_id,
                    *(
                        relationship.target_object_id
                        for relationship in value.suggested_relationships
                    ),
                ):
                    if object_id is None:
                        continue
                    object_entry = document["objects"].get(
                        _object_key(value.project_id, object_id)
                    )
                    if object_entry is None:
                        raise ValueError(
                            f"Object ID {object_id!r} is not registered."
                        )
                    if object_entry["current"].get("status", "active") != "active":
                        raise ValueError(
                            f"Object ID {object_id!r} is not active."
                        )
                persisted_annotations.append(
                    value.model_copy(
                        update={"asset_version": asset_value.version}
                    )
                )
            for value in persisted_annotations:
                serialized = value.model_dump(mode="json")
                document["annotations"][value.annotation_id] = {
                    "current": serialized,
                    "versions": [serialized],
                    "audit": [
                        {
                            "version": value.version,
                            "action": "created",
                            "source": value.source,
                            "at": value.created_at.isoformat(),
                        }
                    ],
                }
            return persisted_annotations

        return self._mutate(operation)

    def revise_annotation(
        self,
        annotation_id: str,
        updates: Mapping[str, Any],
        *,
        reason: str,
    ) -> dict[str, Any]:
        immutable = {
            "annotation_id",
            "asset_id",
            "asset_version",
            "project_id",
            "version",
            "created_at",
        }
        if immutable.intersection(updates):
            raise ValueError(
                "Annotation identity, asset, project and creation time "
                "cannot be edited."
            )

        def operation(document: dict[str, Any]) -> dict[str, Any]:
            entry = document["annotations"].get(annotation_id)
            if entry is None:
                raise ValueError(
                    f"Annotation ID {annotation_id!r} is not registered."
                )
            current = VisualAnnotation.model_validate(entry["current"])
            candidate = current.model_dump(mode="python")
            candidate.update(updates)
            candidate["version"] = current.version + 1
            candidate["updated_at"] = datetime.now(timezone.utc)
            revised = VisualAnnotation.model_validate(candidate)
            for object_id in (
                revised.object_id,
                revised.proposed_object_id,
                *(
                    relationship.target_object_id
                    for relationship in revised.suggested_relationships
                ),
            ):
                if object_id is None:
                    continue
                object_entry = document["objects"].get(
                    _object_key(revised.project_id, object_id)
                )
                if object_entry is None:
                    raise ValueError(
                        f"Object ID {object_id!r} is not registered."
                    )
                if object_entry["current"].get("status", "active") != "active":
                    raise ValueError(f"Object ID {object_id!r} is not active.")
            serialized = revised.model_dump(mode="json")
            entry["current"] = serialized
            entry["versions"].append(serialized)
            entry.setdefault("audit", []).append(
                {
                    "version": revised.version,
                    "reason": reason,
                    "changed_fields": sorted(
                        field
                        for field in updates
                        if getattr(current, field, None)
                        != getattr(revised, field, None)
                    ),
                    "reviewed_by": revised.reviewed_by,
                    "at": revised.updated_at.isoformat(),
                }
            )
            semantic_fields = {"object_id", "label", "description"}
            changed_semantics = any(
                getattr(current, field) != getattr(revised, field)
                for field in semantic_fields
            )
            approval_changed = (
                current.approval_status != revised.approval_status
                and (
                    current.approval_status == "approved"
                    or revised.approval_status == "approved"
                )
            )
            affected: tuple[str, ...] = ()
            if changed_semantics or approval_changed:
                asset_entry = document["assets"][current.asset_id]["current"]
                changed_scenes = (
                    (current.scene_id,)
                    if current.scene_id is not None
                    else asset_entry.get("scene_ids", ())
                )
                affected = self._invalidate_scenes_in_document(
                    document,
                    current.project_id,
                    changed_scenes,
                    "Approved annotation semantics changed.",
                    changed_object_id=current.object_id,
                )
            return {
                "annotation": serialized,
                "semantic_change": changed_semantics or approval_changed,
                "changed_fields": sorted(
                    field
                    for field in updates
                    if getattr(current, field, None)
                    != getattr(revised, field, None)
                ),
                "affected_scene_ids": list(affected),
            }

        return self._mutate(operation)

    def _invalidate_object_in_document(
        self,
        document: dict[str, Any],
        project_id: str,
        object_id: str,
        reason: str,
    ) -> tuple[str, ...]:
        entry = document["objects"].get(_object_key(project_id, object_id))
        if not entry:
            return ()
        current = entry["current"]
        return self._invalidate_scenes_in_document(
            document,
            project_id,
            current.get("scene_ids", ()),
            reason,
            changed_object_id=object_id,
        )

    def _invalidate_scenes_in_document(
        self,
        document: dict[str, Any],
        project_id: str,
        changed_scene_ids: Iterable[str],
        reason: str,
        *,
        changed_object_id: str | None,
    ) -> tuple[str, ...]:
        project = document["projects"].get(project_id)
        if project is None:
            return ()
        dependencies = project.get("scene_dependencies", {})
        affected = {scene_id for scene_id in changed_scene_ids if scene_id}
        frontier = set(affected)
        while frontier:
            newly_affected = {
                scene_id
                for scene_id, upstream_ids in dependencies.items()
                if scene_id not in affected
                and set(upstream_ids).intersection(frontier)
            }
            affected.update(newly_affected)
            frontier = newly_affected
        for entry in document["assets"].values():
            current = entry.get("current", {})
            if (
                current.get("project_id") != project_id
                or current.get("asset_type") != "video_clip"
                or not affected.intersection(current.get("scene_ids", ()))
            ):
                continue
            current["is_stale"] = True
            current["metadata"] = dict(current.get("metadata", {}))
            current["metadata"]["stale_reason"] = reason
            if changed_object_id:
                current["metadata"]["stale_object_id"] = changed_object_id
            self._mark_run_manifest_stale(current, affected, reason, changed_object_id)
            entry["current"] = current
            for version in entry.get("versions", []):
                if version.get("version") == current.get("version"):
                    version.update(
                        {
                            "is_stale": True,
                            "metadata": current["metadata"],
                        }
                    )
        return tuple(sorted(affected))

    @staticmethod
    def _mark_run_manifest_stale(
        video_asset: Mapping[str, Any],
        affected_scene_ids: set[str],
        reason: str,
        changed_object_id: str | None,
    ) -> None:
        manifest_path_value = video_asset.get("metadata", {}).get(
            "run_manifest_path"
        )
        if not isinstance(manifest_path_value, str):
            return
        manifest_path = Path(manifest_path_value)
        if not manifest_path.is_file():
            return
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"Video run manifest is invalid: {manifest_path}"
            ) from exc
        if not isinstance(manifest, dict) or not isinstance(
            manifest.get("scenes"),
            dict,
        ):
            raise ValueError(
                f"Video run manifest has no scene records: {manifest_path}"
            )
        stale_ids = set(manifest.get("potentially_stale_scenes", ()))
        for scene_id in affected_scene_ids:
            record = manifest["scenes"].get(scene_id)
            if not isinstance(record, dict):
                continue
            record["is_stale"] = True
            record["stale_reason"] = reason
            if changed_object_id:
                stale_sources = set(record.get("stale_due_to_object_ids", ()))
                stale_sources.add(changed_object_id)
                record["stale_due_to_object_ids"] = sorted(stale_sources)
            stale_ids.add(scene_id)
        manifest["potentially_stale_scenes"] = sorted(stale_ids)
        manifest["final_composition_is_stale"] = True
        _write_json_atomic(manifest_path, manifest)

    def get_object(
        self,
        project_id: str,
        object_id: str,
    ) -> RegisteredObject | None:
        entry = self._load()["objects"].get(_object_key(project_id, object_id))
        return (
            RegisteredObject.model_validate(entry["current"])
            if isinstance(entry, dict)
            else None
        )

    def object_history(
        self,
        project_id: str,
        object_id: str,
    ) -> list[dict[str, Any]]:
        entry = self._load()["objects"].get(_object_key(project_id, object_id))
        if not isinstance(entry, dict):
            raise ValueError(f"Object ID {object_id!r} is not registered.")
        return copy.deepcopy(entry["versions"])

    def object_audit(
        self,
        project_id: str,
        object_id: str,
    ) -> list[dict[str, Any]]:
        entry = self._load()["objects"].get(_object_key(project_id, object_id))
        if not isinstance(entry, dict):
            raise ValueError(f"Object ID {object_id!r} is not registered.")
        return copy.deepcopy(entry.get("audit", []))

    def get_asset(self, asset_id: str) -> AssetVersion | None:
        entry = self._load()["assets"].get(asset_id)
        return (
            AssetVersion.model_validate(entry["current"])
            if isinstance(entry, dict)
            else None
        )

    def get_asset_by_key(
        self,
        project_id: str,
        logical_key: str,
    ) -> AssetVersion | None:
        document = self._load()
        asset_id = document["asset_keys"].get(
            _asset_key(project_id, logical_key)
        )
        if asset_id is None:
            return None
        entry = document["assets"].get(asset_id)
        return (
            AssetVersion.model_validate(entry["current"])
            if isinstance(entry, dict)
            else None
        )

    def asset_history(self, asset_id: str) -> list[dict[str, Any]]:
        entry = self._load()["assets"].get(asset_id)
        if not isinstance(entry, dict):
            raise ValueError(f"Asset ID {asset_id!r} is not registered.")
        return copy.deepcopy(entry["versions"])

    def annotation(self, annotation_id: str) -> VisualAnnotation | None:
        entry = self._load()["annotations"].get(annotation_id)
        return (
            VisualAnnotation.model_validate(entry["current"])
            if isinstance(entry, dict)
            else None
        )

    def annotation_history(self, annotation_id: str) -> list[dict[str, Any]]:
        entry = self._load()["annotations"].get(annotation_id)
        if not isinstance(entry, dict):
            raise ValueError(
                f"Annotation ID {annotation_id!r} is not registered."
            )
        return copy.deepcopy(entry["versions"])

    def annotation_audit(self, annotation_id: str) -> list[dict[str, Any]]:
        entry = self._load()["annotations"].get(annotation_id)
        if not isinstance(entry, dict):
            raise ValueError(
                f"Annotation ID {annotation_id!r} is not registered."
            )
        return copy.deepcopy(entry.get("audit", []))

    def search_assets(
        self,
        *,
        project_id: str | None = None,
        scene_id: str | None = None,
        asset_type: str | None = None,
        object_id: str | None = None,
        label: str | None = None,
        backend: str | None = None,
        approval_status: str | None = None,
        version: int | None = None,
        include_history: bool = False,
        query: str | None = None,
    ) -> list[dict[str, Any]]:
        document = self._load()
        results = []
        for entry in document["assets"].values():
            candidates = (
                entry.get("versions", [])
                if include_history
                else [entry.get("current", {})]
            )
            for record in candidates:
                if project_id and record.get("project_id") != project_id:
                    continue
                if scene_id and scene_id not in record.get("scene_ids", ()):
                    continue
                if asset_type and record.get("asset_type") != asset_type:
                    continue
                if object_id and object_id not in record.get("object_ids", ()):
                    continue
                if label and label.casefold() not in {
                    str(item).casefold()
                    for item in (
                        *record.get("labels", ()),
                        *record.get("tags", ()),
                    )
                }:
                    continue
                if backend and record.get("generation_backend") != backend:
                    continue
                if approval_status and record.get("approval_status") != approval_status:
                    continue
                if version is not None and record.get("version") != version:
                    continue
                if query:
                    searchable = " ".join(
                        str(item)
                        for item in (
                            record.get("name", ""),
                            record.get("description", ""),
                            *record.get("labels", ()),
                            *record.get("tags", ()),
                        )
                    )
                    if query.casefold() not in searchable.casefold():
                        continue
                results.append(copy.deepcopy(record))
        return results

    def search_objects(
        self,
        *,
        project_id: str | None = None,
        scene_id: str | None = None,
        object_id: str | None = None,
        label: str | None = None,
        query: str | None = None,
        include_merged: bool = False,
    ) -> list[dict[str, Any]]:
        results = []
        for entry in self._load()["objects"].values():
            record = entry.get("current", {})
            if not include_merged and record.get("status", "active") != "active":
                continue
            if project_id and record.get("project_id") != project_id:
                continue
            if scene_id and scene_id not in record.get("scene_ids", ()):
                continue
            if object_id and record.get("object_id") != object_id:
                continue
            if label and label.casefold() not in {
                str(item).casefold()
                for item in (*record.get("aliases", ()), *record.get("tags", ()))
            } | {str(record.get("name", "")).casefold()}:
                continue
            if query and query.casefold() not in " ".join(
                str(item)
                for item in (
                    record.get("name", ""),
                    record.get("description", ""),
                    *record.get("aliases", ()),
                    *record.get("tags", ()),
                )
            ).casefold():
                continue
            results.append(copy.deepcopy(record))
        return results

    def search_annotations(
        self,
        *,
        project_id: str | None = None,
        scene_id: str | None = None,
        asset_id: str | None = None,
        object_id: str | None = None,
        label: str | None = None,
        approval_status: str | None = None,
        asset_version: int | None = None,
    ) -> list[dict[str, Any]]:
        results = []
        for entry in self._load()["annotations"].values():
            record = entry.get("current", {})
            if project_id and record.get("project_id") != project_id:
                continue
            if scene_id and record.get("scene_id") != scene_id:
                continue
            if asset_id and record.get("asset_id") != asset_id:
                continue
            if (
                asset_version is not None
                and record.get("asset_version") != asset_version
            ):
                continue
            if object_id and record.get("object_id") != object_id:
                continue
            if label and label.casefold() not in str(record.get("label", "")).casefold():
                continue
            if approval_status and record.get("approval_status") != approval_status:
                continue
            results.append(copy.deepcopy(record))
        return results

    def dependent_scenes(
        self,
        project_id: str,
        object_id: str,
    ) -> tuple[str, ...]:
        document = self._load()
        object_record = document["objects"].get(
            _object_key(project_id, object_id)
        )
        if not object_record:
            raise ValueError(f"Object ID {object_id!r} is not registered.")
        project = document["projects"][project_id]
        dependencies = project.get("scene_dependencies", {})
        affected = set(object_record["current"].get("scene_ids", ()))
        frontier = set(affected)
        while frontier:
            newly_affected = {
                scene_id
                for scene_id, upstream_ids in dependencies.items()
                if scene_id not in affected
                and set(upstream_ids).intersection(frontier)
            }
            affected.update(newly_affected)
            frontier = newly_affected
        return tuple(sorted(affected))

    def asset_relationships(
        self,
        project_id: str,
        object_id: str,
    ) -> list[dict[str, Any]]:
        results = []
        for entry in self._load()["assets"].values():
            record = entry.get("current", {})
            if (
                record.get("project_id") == project_id
                and object_id in record.get("object_ids", ())
            ):
                results.append(copy.deepcopy(record))
        return results

    def mark_scenes_stale(
        self,
        project_id: str,
        scene_ids: Iterable[str],
        *,
        reason: str,
        changed_object_id: str | None = None,
    ) -> tuple[str, ...]:
        def operation(document: dict[str, Any]) -> tuple[str, ...]:
            return self._invalidate_scenes_in_document(
                document,
                project_id,
                scene_ids,
                reason,
                changed_object_id=changed_object_id,
            )

        return self._mutate(operation)

