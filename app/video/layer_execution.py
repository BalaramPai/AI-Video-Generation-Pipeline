from __future__ import annotations

import hashlib
import json
import re
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from PIL import Image, ImageOps

from app.video.blender import (
    BlenderBackend,
    BlenderSceneSpecification,
)
from app.video.blender_scene_adapter import blender_specification_from_scene
from app.video.composer import (
    VideoOverlay,
    composite_video_layers,
    create_still_video,
    extract_first_frame,
)
from app.video.scene_spec import SceneLayer, SceneSpecification


_IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp"}
_VIDEO_SUFFIXES = {".mp4", ".mkv", ".mov", ".webm", ".avi"}


def local_layer_source(layer: SceneLayer) -> Path | None:
    if layer.source_uri is None:
        return None
    source = Path(layer.source_uri).expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(
            f"Layer {layer.layer_id!r} source was not found: {source}"
        )
    if source.suffix.casefold() not in _IMAGE_SUFFIXES | _VIDEO_SUFFIXES:
        raise ValueError(
            f"Layer {layer.layer_id!r} has unsupported media format "
            f"{source.suffix!r}."
        )
    return source


def topological_layer_order(
    layers: Sequence[SceneLayer],
) -> tuple[SceneLayer, ...]:
    by_id = {layer.layer_id: layer for layer in layers}
    ordered: list[SceneLayer] = []
    visited: set[str] = set()

    def visit(layer_id: str) -> None:
        if layer_id in visited:
            return
        layer = by_id[layer_id]
        for dependency in layer.dependencies:
            visit(dependency)
        visited.add(layer_id)
        ordered.append(layer)

    for layer in layers:
        visit(layer.layer_id)
    return tuple(ordered)


def blender_specification_for_layer(
    scene: SceneSpecification,
    layer: SceneLayer,
) -> BlenderSceneSpecification:
    selected_ids = set(layer.entity_ids)
    entities = []
    for entity in scene.entities:
        if selected_ids and entity.entity_id not in selected_ids:
            if entity.entity_id != scene.environment.entity_id:
                continue
        entities.append(
            entity.model_copy(
                update={
                    "relationships": [
                        relation
                        for relation in entity.relationships
                        if not selected_ids
                        or relation.target_entity_id in selected_ids
                    ]
                }
            )
        )
    available_ids = {entity.entity_id for entity in entities}
    selected_actions = []
    for action in scene.actions:
        if layer.action_ids and action.action_id not in layer.action_ids:
            continue
        referenced_ids = {
            value
            for value in (
                action.target_entity_id,
                action.source_entity_id,
                action.destination_entity_id,
            )
            if value is not None
        }
        if referenced_ids.issubset(available_ids):
            selected_actions.append(action)
    filtered_scene = SceneSpecification.model_validate(
        scene.model_dump(
            mode="python",
            exclude={"entities", "actions", "layers"},
        )
        | {
            "entities": entities,
            "actions": selected_actions,
            "layers": [],
        }
    )
    specification = blender_specification_from_scene(filtered_scene)
    resolution = layer.resolution or scene.resolution
    return replace(
        specification,
        resolution=resolution,
        frame_rate=scene.frame_rate,
        frame_start=1,
        frame_end=max(1, round(scene.duration_seconds * scene.frame_rate)),
        transparent_background=layer.role.casefold() == "overlay",
    )


def _file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def layer_fingerprint(
    layer: SceneLayer,
    backend_id: str,
    *,
    prompt: str,
    scene_image_path: Path,
    dependency_fingerprints: Mapping[str, str],
) -> str:
    layer_data = layer.model_dump(mode="json")
    for key in ("execution_status", "output_artifacts", "diagnostics"):
        layer_data.pop(key, None)
    input_hashes = {}
    source = local_layer_source(layer)
    if source is not None:
        input_hashes["source_uri"] = _file_hash(source)
    for index, value in enumerate(layer.input_references):
        reference = Path(value).expanduser().resolve()
        if not reference.is_file():
            raise FileNotFoundError(
                f"Layer {layer.layer_id!r} input reference was not found: "
                f"{reference}"
            )
        input_hashes[f"input_reference_{index}"] = _file_hash(reference)
    if source is None and layer.role.casefold() == "base":
        input_hashes["scene_image"] = _file_hash(scene_image_path)
    payload = {
        "layer": layer_data,
        "backend_id": backend_id,
        "prompt": prompt,
        "input_hashes": input_hashes,
        "dependency_fingerprints": dict(sorted(dependency_fingerprints.items())),
    }
    encoded = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _artifact_path(
    output_directory: Path,
    scene_number: int,
    layer: SceneLayer,
    suffix: str,
) -> Path:
    safe_id = re.sub(r"[^A-Za-z0-9._-]+", "_", layer.layer_id).strip("._")
    stem = f"scene_{scene_number:03d}_layer_{safe_id or 'layer'}"
    candidate = output_directory / f"{stem}{suffix}"
    version = 2
    while candidate.exists():
        candidate = output_directory / f"{stem}_v{version:03d}{suffix}"
        version += 1
    return candidate


def _scene_output_path(
    output_directory: Path,
    scene_number: int,
    requested_path: Path,
) -> Path:
    if not requested_path.exists():
        return requested_path
    version = 2
    while True:
        candidate = output_directory / (
            f"scene_{scene_number:03d}_hybrid_v{version:03d}.mp4"
        )
        if not candidate.exists():
            return candidate
        version += 1


def _saved_artifact(record: Mapping[str, Any], fingerprint: str) -> Path | None:
    if (
        record.get("status") != "completed"
        or record.get("fingerprint") != fingerprint
        or not isinstance(record.get("artifact_path"), str)
        or not isinstance(record.get("artifact_sha256"), str)
    ):
        return None
    artifact = Path(record["artifact_path"]).expanduser()
    if (
        not artifact.is_file()
        or _file_hash(artifact) != record["artifact_sha256"]
    ):
        return None
    return artifact


def execute_scene_layers(
    *,
    scene: SceneSpecification,
    layer_routes: Mapping[str, Any],
    output_directory: Path,
    scene_number: int,
    requested_scene_output: Path,
    scene_image_path: Path,
    motion_prompt: str,
    aspect_ratio: str,
    blender_backend: BlenderBackend | None,
    base_blender_specification: BlenderSceneSpecification | None,
    generate_video: Callable[..., str],
    record_generation_result: Callable[..., None],
    before_paid_request: Callable[[str, str, str, bool], None] | None,
    cancellation_check: Callable[[], bool] | None,
    scene_manifest: dict[str, Any],
    persist: Callable[[], None],
) -> tuple[Path, dict[str, Any]]:
    layers = scene.layers
    base_layers = [layer for layer in layers if layer.role.casefold() == "base"]
    if len(base_layers) != 1:
        raise ValueError(
            f"Scene {scene.scene_id!r} requires exactly one base layer."
        )
    unsupported_backends = {
        route.backend_id
        for route in layer_routes.values()
        if route.backend_id not in {"runway", "veo", "ffmpeg", "blender"}
    }
    if unsupported_backends:
        raise ValueError(
            "No layer executor is registered for backend(s): "
            + ", ".join(sorted(unsupported_backends))
            + "."
        )
    records_value = scene_manifest.setdefault("layers", {})
    if not isinstance(records_value, dict):
        raise ValueError("Scene manifest layer records are invalid.")
    records: dict[str, Any] = records_value
    ordered_layers = topological_layer_order(layers)
    fingerprints: dict[str, str] = {}
    artifacts: dict[str, Path] = {}
    attempt_started = datetime.now(timezone.utc).isoformat()

    for layer in ordered_layers:
        if cancellation_check is not None and cancellation_check():
            raise RuntimeError(
                f"Workflow cancellation requested before layer {layer.layer_id}."
            )
        route = layer_routes[layer.layer_id]
        dependency_fingerprints = {
            dependency: fingerprints[dependency]
            for dependency in layer.dependencies
        }
        prompt_value = layer.generation_requirements.get("prompt")
        layer_prompt = (
            prompt_value.strip()
            if isinstance(prompt_value, str) and prompt_value.strip()
            else motion_prompt
        )
        fingerprint = layer_fingerprint(
            layer,
            route.backend_id,
            prompt=layer_prompt,
            scene_image_path=scene_image_path,
            dependency_fingerprints=dependency_fingerprints,
        )
        fingerprints[layer.layer_id] = fingerprint
        record_value = records.setdefault(layer.layer_id, {})
        if not isinstance(record_value, dict):
            raise ValueError(
                f"Layer manifest entry {layer.layer_id!r} is invalid."
            )
        record = record_value
        previous_fingerprint = record.get("fingerprint")
        record.update(
            {
                "layer_id": layer.layer_id,
                "role": layer.role,
                "layer_type": layer.layer_type,
                "backend": route.backend_id,
                "backend_route": route.to_dict(),
                "z_order": layer.z_order,
                "start_time_seconds": layer.start_time_seconds,
                "end_time_seconds": layer.end_time_seconds,
                "position": list(layer.position),
                "scale": list(layer.scale),
                "opacity": layer.opacity,
                "fingerprint": fingerprint,
            }
        )
        if (
            previous_fingerprint == fingerprint
            and record.get("provider_request_state") == "outcome_unknown"
        ):
            pending_value = record.get("pending_output_path")
            pending_path = (
                Path(pending_value)
                if isinstance(pending_value, str)
                else None
            )
            task_path = (
                pending_path.with_name(
                    f"{pending_path.stem}.runway-task.json"
                )
                if pending_path is not None
                else None
            )
            task_is_resumable = False
            if (
                route.backend_id == "runway"
                and task_path is not None
                and task_path.is_file()
            ):
                task_state = json.loads(task_path.read_text(encoding="utf-8"))
                task_is_resumable = (
                    isinstance(task_state, dict)
                    and task_state.get("status") == "submitted"
                )
            if not task_is_resumable:
                raise RuntimeError(
                    f"Layer {layer.layer_id!r} may have an in-flight "
                    f"{route.backend_id} request. The pipeline will not "
                    "submit a duplicate automatically; inspect provider "
                    "history before resetting this layer."
                )
        pending_output_value = record.get("pending_output_path")
        if (
            previous_fingerprint == fingerprint
            and record.get("provider_request_state") == "completed"
            and isinstance(pending_output_value, str)
        ):
            pending_output = Path(pending_output_value)
            if pending_output.is_file() and pending_output.stat().st_size > 0:
                pending_hash = _file_hash(pending_output)
                record.update(
                    {
                        "status": "completed",
                        "artifact_path": str(pending_output.resolve()),
                        "artifact_sha256": pending_hash,
                        "completed_at": datetime.now(timezone.utc).isoformat(),
                        "execution_status": "completed",
                        "resumed": True,
                    }
                )
                artifacts[layer.layer_id] = pending_output
                persist()
                continue
        saved = _saved_artifact(record, fingerprint)
        if saved is not None:
            record["status"] = "completed"
            record["resumed"] = True
            artifacts[layer.layer_id] = saved
            persist()
            continue

        attempts = record.setdefault("attempts", [])
        if not isinstance(attempts, list):
            raise ValueError(
                f"Layer {layer.layer_id!r} attempts must be a list."
            )
        attempt = {
            "attempt": len(attempts) + 1,
            "started_at": attempt_started,
            "status": "running",
        }
        attempts.append(attempt)
        record.update(
            {
                "status": "running",
                "resumed": False,
                "error": None,
            }
        )
        persist()
        try:
            if cancellation_check is not None and cancellation_check():
                raise RuntimeError(
                    f"Workflow cancellation requested before layer "
                    f"{layer.layer_id}."
                )
            source = local_layer_source(layer)
            if source is not None:
                if layer.role.casefold() == "base" and source.suffix.casefold() in _IMAGE_SUFFIXES:
                    artifact = _artifact_path(
                        output_directory,
                        scene_number,
                        layer,
                        ".mp4",
                    )
                    create_still_video(
                        source,
                        artifact,
                        duration_seconds=scene.duration_seconds,
                        frame_rate=scene.frame_rate,
                        resolution=layer.resolution or scene.resolution,
                    )
                else:
                    artifact = source
            elif route.backend_id == "blender":
                if blender_backend is None:
                    raise RuntimeError(
                        "Blender layer selected but Blender is unavailable."
                    )
                if layer.role.casefold() == "base":
                    if base_blender_specification is None:
                        raise ValueError(
                            "Blender base layer has no valid scene specification."
                        )
                    specification = base_blender_specification
                    suffix = ".mp4"
                else:
                    specification = replace(
                        blender_specification_for_layer(scene, layer),
                        transparent_background=True,
                    )
                    suffix = ".mov"
                artifact = _artifact_path(
                    output_directory,
                    scene_number,
                    layer,
                    suffix,
                )
                blender_backend.render(
                    specification,
                    artifact,
                    output_type="animation",
                )
            elif layer.role.casefold() == "base":
                if not scene_image_path.is_file():
                    raise FileNotFoundError(
                        f"Scene first frame is missing: {scene_image_path}"
                    )
                pending_path_value = record.get("pending_output_path")
                pending_artifact = (
                    Path(pending_path_value)
                    if (
                        previous_fingerprint == fingerprint
                        and isinstance(pending_path_value, str)
                    )
                    else None
                )
                pending_task_state = (
                    pending_artifact.with_name(
                        f"{pending_artifact.stem}.runway-task.json"
                    )
                    if pending_artifact is not None
                    else None
                )
                if (
                    pending_artifact is not None
                    and not pending_artifact.exists()
                    and pending_task_state is not None
                    and pending_task_state.is_file()
                ):
                    artifact = pending_artifact
                else:
                    artifact = _artifact_path(
                        output_directory,
                        scene_number,
                        layer,
                        ".mp4",
                    )
                task_state = artifact.with_name(
                    f"{artifact.stem}.runway-task.json"
                )
                record["pending_output_path"] = str(artifact.resolve())
                if route.backend_id in {"runway", "veo"}:
                    record["provider_request_state"] = "in_progress"
                persist()
                if (
                    route.backend_id in {"runway", "veo"}
                    and before_paid_request is not None
                ):
                    before_paid_request(
                        scene.scene_id,
                        route.backend_id,
                        "video",
                        not task_state.is_file(),
                    )

                def record_layer_result(result, first_frame):
                    record_generation_result(result, first_frame)
                    record.update(
                        {
                            "provider_task_id": result.generation_id,
                            "provider": result.provider,
                            "estimated_cost_credits": result.metadata.get(
                                "estimated_cost_credits"
                            ),
                            "final_cost_credits": result.metadata.get(
                                "final_cost_credits"
                            ),
                            "provider_metadata": dict(result.metadata),
                            "provider_request_state": "completed",
                        }
                    )
                    persist()

                generate_video(
                    image_path=str(scene_image_path),
                    prompt=layer_prompt,
                    output_path=str(artifact),
                    duration_seconds=layer.duration_seconds
                    or scene.duration_seconds,
                    aspect_ratio=layer.aspect_ratio or aspect_ratio,
                    reference_images=tuple(layer.input_references),
                    target_frame_rate=None,
                    target_frame_count=None,
                    normalize_output=False,
                    on_generation_result=record_layer_result,
                    provider_name=route.backend_id,
                )
            else:
                raise ValueError(
                    f"Layer {layer.layer_id!r} uses unsupported generated "
                    f"backend {route.backend_id!r}."
                )
            if not artifact.is_file() or artifact.stat().st_size <= 0:
                raise RuntimeError(
                    f"Layer {layer.layer_id!r} produced no usable artifact."
                )
            artifact_hash = _file_hash(artifact)
            record.update(
                {
                    "status": "completed",
                    "artifact_path": str(artifact.resolve()),
                    "artifact_sha256": artifact_hash,
                    "completed_at": datetime.now(timezone.utc).isoformat(),
                    "execution_status": "completed",
                }
            )
            attempt.update(
                {
                    "status": "completed",
                    "completed_at": record["completed_at"],
                    "artifact_path": record["artifact_path"],
                    "artifact_sha256": artifact_hash,
                }
            )
            artifacts[layer.layer_id] = artifact
            persist()
        except Exception as exc:
            message = f"{type(exc).__name__}: {exc}"
            record.update(
                {
                    "status": "failed",
                    "error": message,
                    "failed_at": datetime.now(timezone.utc).isoformat(),
                    **(
                        {"provider_request_state": "outcome_unknown"}
                        if route.backend_id in {"runway", "veo"}
                        and record.get("provider_request_state")
                        == "in_progress"
                        else {}
                    ),
                }
            )
            attempt.update({"status": "failed", "error": message})
            persist()
            raise

    base_layer = base_layers[0]
    base_artifact = artifacts[base_layer.layer_id]
    overlay_layers = [
        layer
        for layer in layers
        if layer.role.casefold() == "overlay"
    ]
    overlays = [
        VideoOverlay(
            path=artifacts[layer.layer_id],
            start_time_seconds=layer.start_time_seconds,
            end_time_seconds=layer.end_time_seconds
            or (
                layer.start_time_seconds + layer.duration_seconds
                if layer.duration_seconds is not None
                else scene.duration_seconds
            ),
            position=layer.position,
            scale=layer.scale,
            opacity=layer.opacity,
            z_order=layer.z_order,
        )
        for layer in overlay_layers
    ]
    composite_path = _scene_output_path(
        output_directory,
        scene_number,
        requested_scene_output,
    )
    composite_fingerprint = hashlib.sha256(
        json.dumps(
            {
                "layers": fingerprints,
                "duration": scene.duration_seconds,
                "resolution": scene.resolution,
                "frame_rate": scene.frame_rate,
                "overlays": [
                    {
                        "layer_id": layer.layer_id,
                        "z_order": layer.z_order,
                        "start": layer.start_time_seconds,
                        "end": layer.end_time_seconds,
                        "position": layer.position,
                        "scale": layer.scale,
                        "opacity": layer.opacity,
                    }
                    for layer in overlay_layers
                ],
            },
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()
    existing_composite = scene_manifest.get("composite")
    if isinstance(existing_composite, Mapping):
        existing_path = existing_composite.get("path")
        existing_hash = existing_composite.get("sha256")
        existing_file = (
            Path(existing_path)
            if isinstance(existing_path, str)
            else None
        )
        if (
            existing_composite.get("fingerprint") == composite_fingerprint
            and existing_file is not None
            and existing_file.is_file()
            and isinstance(existing_hash, str)
            and _file_hash(existing_file) == existing_hash
        ):
            return existing_file, dict(existing_composite)
    composite_info = composite_video_layers(
        base_artifact,
        overlays,
        composite_path,
        resolution=scene.resolution,
        frame_rate=scene.frame_rate,
        duration_seconds=scene.duration_seconds,
    )
    composite_record = {
        "path": str(composite_path.resolve()),
        "sha256": _file_hash(composite_path),
        "frame_rate": str(composite_info.frame_rate),
        "frame_count": composite_info.frame_count,
        "resolution": [composite_info.width, composite_info.height],
        "pixel_format": composite_info.pixel_format,
        "audio_codec": composite_info.audio_codec,
        "fingerprint": composite_fingerprint,
    }
    scene_manifest["composite"] = composite_record
    scene_manifest["execution_mode"] = "layered"
    scene_manifest["provider"] = "hybrid"
    scene_manifest["primary_backend"] = layer_routes[
        base_layer.layer_id
    ].backend_id
    persist()
    return composite_path, composite_record


def prepare_local_base_first_frame(
    layer: SceneLayer,
    output_path: Path,
    *,
    resolution: tuple[int, int],
) -> Path:
    source = local_layer_source(layer)
    if source is None:
        raise ValueError(
            f"Layer {layer.layer_id!r} has no local media source."
        )
    if source.suffix.casefold() in _IMAGE_SUFFIXES:
        if output_path.exists():
            raise FileExistsError(
                f"Refusing to overwrite preserved first frame: {output_path}"
            )
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with Image.open(source) as image:
            normalized = ImageOps.pad(
                image.convert("RGB"),
                resolution,
                method=Image.Resampling.LANCZOS,
                color=(0, 0, 0),
            )
            normalized.save(output_path)
        return output_path
    return extract_first_frame(source, output_path, resolution=resolution)

