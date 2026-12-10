from __future__ import annotations

import json
import shutil
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from app.storyboard.models import Scene, Storyboard
from app.video.backends import create_backend_registry
from app.video.blender import (
    BlenderBackend,
    blender_specification_for_scene,
)
from app.video.composer import (
    calculate_scene_frame_counts,
    concatenate_clips,
    normalize_video_clip,
    probe_video,
)
from app.video.dependencies import (
    downstream_scene_ids,
    mark_manifest_scenes_stale,
)
from app.video.frame_extractor import extract_last_frames
from app.video.pipeline import (
    _build_motion_prompt,
    _selected_video_model,
    _sha256_file,
    _validate_scene_image,
    _write_run_manifest,
    generate_scene_video,
)
from app.video.planning import plan_scene
from app.video.providers.base import VideoGenerationResult
from app.video.reference_pipeline import load_approved_scene_references


ImageReviewCallback = Callable[[Scene, Path], bool]


def _read_generation_run(
    storyboard: Storyboard,
    run_directory: str | Path,
) -> tuple[Path, Path, dict]:
    run_path = Path(run_directory).resolve()
    if not run_path.is_dir():
        raise FileNotFoundError(f"Run directory was not found: {run_path}")
    manifest_path = run_path / "generation_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Run manifest was not found: {manifest_path}")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Run manifest is invalid: {manifest_path}") from exc
    if (
        not isinstance(manifest, dict)
        or manifest.get("operation") == "scene_reference_preparation"
    ):
        raise ValueError("Selected directory is not a video generation run.")
    snapshot_path = Path(str(manifest.get("storyboard_snapshot", "")))
    if (
        snapshot_path.resolve() != (run_path / "storyboard.json").resolve()
        or not snapshot_path.is_file()
        or _sha256_file(snapshot_path) != manifest.get("storyboard_sha256")
    ):
        raise ValueError(
            "Run storyboard snapshot is missing or its hash does not match."
        )
    saved_storyboard = json.loads(snapshot_path.read_text(encoding="utf-8"))
    if saved_storyboard != storyboard.model_dump(mode="json"):
        raise ValueError(
            "The supplied storyboard does not match the saved run snapshot."
        )
    records = manifest.get("scenes")
    if not isinstance(records, dict):
        raise ValueError("Run manifest has no scene records.")
    for scene in storyboard.scenes:
        record = records.get(scene.id)
        if not isinstance(record, dict) or record.get("status") != "completed":
            raise ValueError(
                f"Scene {scene.id!r} is not completed; scene regeneration "
                "requires a completed run."
            )
        active_path = _resolve_run_artifact_path(
            run_path,
            record.get(
                "active_video_path",
                record.get("returned_video_clip"),
            ),
            scene_id=scene.id,
        )
        expected_hash = record.get(
            "active_video_sha256",
            record.get("video_clip_sha256"),
        )
        if not isinstance(expected_hash, str) or _sha256_file(active_path) != expected_hash:
            raise ValueError(
                f"Active video hash does not match the run manifest for "
                f"{scene.id!r}."
            )
    return run_path, manifest_path, manifest


def _resolve_run_artifact_path(
    run_path: Path,
    value: object,
    *,
    scene_id: str,
    label: str = "active video",
) -> Path:
    if not isinstance(value, str) or not value:
        raise ValueError(f"Scene {scene_id!r} has no active video path.")
    candidate = Path(value).expanduser()
    if candidate.is_absolute():
        resolved = candidate.resolve()
        if resolved.parent != run_path or not resolved.is_file():
            raise FileNotFoundError(
                f"{label.capitalize()} for scene {scene_id!r} is missing or outside "
                "the run directory."
            )
        return resolved
    for resolved in (
        candidate.resolve(),
        (run_path / candidate).resolve(),
        (run_path / candidate.name).resolve(),
    ):
        if resolved.parent == run_path and resolved.is_file():
            return resolved
    raise FileNotFoundError(
        f"{label.capitalize()} for scene {scene_id!r} is missing or outside "
        "the run directory."
    )


def _next_video_version(record: dict, run_path: Path, scene_number: int) -> int:
    versions = record.get("video_versions", [])
    if not isinstance(versions, list):
        raise ValueError("Scene video_versions must be a list.")
    attempts = record.get("regeneration_attempts", [])
    if not isinstance(attempts, list):
        raise ValueError("Scene regeneration_attempts must be a list.")
    current_versions = [
        int(item["version"])
        for item in versions
        if isinstance(item, dict) and isinstance(item.get("version"), int)
    ]
    current_versions.extend(
        int(item["version"])
        for item in attempts
        if isinstance(item, dict) and isinstance(item.get("version"), int)
    )
    version = max(current_versions, default=0) + 1
    while (
        (run_path / f"scene_{scene_number:03d}_v{version:03d}.mp4").exists()
        or (
            run_path
            / f"scene_{scene_number:03d}_v{version:03d}_raw.mp4"
        ).exists()
        or list(
            run_path.glob(
                f"scene_{scene_number:03d}_first_frame_v{version:03d}.*"
            )
        )
        or (
            run_path
            / f"scene_{scene_number:03d}_video_prompt_v{version:03d}.txt"
        ).exists()
        or (
            run_path
            / (
                f"scene_{scene_number:03d}_regeneration_end_frames_"
                f"v{version:03d}"
            )
        ).exists()
    ):
        version += 1
    return version


def _active_scene_clip(record: dict, run_path: Path) -> Path:
    value = record.get("active_video_path", record.get("returned_video_clip"))
    return _resolve_run_artifact_path(
        run_path,
        value,
        scene_id=str(record.get("scene_id", "unknown")),
    )


def regenerate_scene_video(
    storyboard: Storyboard,
    run_directory: str | Path,
    scene_id: str,
    *,
    backend_override: str | None = None,
    scene_reference_run_dir: str | Path | None = None,
    image_review_callback: ImageReviewCallback | None = None,
    continuity_review_callback: Callable[[Scene, Scene, Path], bool] | None = None,
    before_paid_request: Callable[[str, str, str, bool], None] | None = None,
) -> dict[str, object]:
    run_path, manifest_path, manifest = _read_generation_run(
        storyboard,
        run_directory,
    )
    from app.assets.pipeline_assets import (
        register_file_asset,
        sync_storyboard_objects,
    )
    from app.assets.registry import AssetRegistry

    asset_registry = AssetRegistry()
    asset_project_id, indexed_scene_objects = sync_storyboard_objects(
        storyboard,
        asset_registry,
    )
    scene_index = next(
        (
            index
            for index, scene in enumerate(storyboard.scenes)
            if scene.id == scene_id
        ),
        None,
    )
    if scene_index is None:
        raise ValueError(f"Unknown scene ID {scene_id!r}.")
    scene = storyboard.scenes[scene_index]
    record = manifest["scenes"][scene_id]
    previous_backend = record.get("provider")
    if not isinstance(previous_backend, str):
        raise ValueError(f"Scene {scene_id!r} has no recorded backend.")
    selected_backend = (
        backend_override.strip().lower()
        if backend_override is not None
        else previous_backend
    )
    registry = create_backend_registry()
    plan = plan_scene(
        storyboard,
        scene,
        registry,
        preferred_backend=selected_backend,
        default_backend=selected_backend,
        strict_preference=True,
    )
    if plan.backend_route.backend_id == "blender":
        blender_backend = BlenderBackend()
        blender_specification = blender_specification_for_scene(
            plan.backend_configuration,
            scene_id=scene.id,
            description=scene.visual_description,
            genre=plan.genre,
            visual_style=plan.visual_style,
            duration_seconds=scene.duration_seconds,
            aspect_ratio=storyboard.project.aspect_ratio,
            scene_specification=plan.scene_specification,
        )
    else:
        blender_backend = None
        blender_specification = None

    scene_references: dict[str, dict[str, object]] = {}
    if scene_reference_run_dir is not None:
        scene_references = load_approved_scene_references(
            storyboard,
            scene_reference_run_dir,
        )
        for referenced_scene_id, reference in scene_references.items():
            register_file_asset(
                asset_registry,
                project_id=asset_project_id,
                logical_key=f"reference:{referenced_scene_id}",
                asset_type="reference_image",
                name=(
                    f"{storyboard.project.title} "
                    f"{referenced_scene_id} reference"
                ),
                description=next(
                    item.visual_description
                    for item in storyboard.scenes
                    if item.id == referenced_scene_id
                ),
                file_path=str(reference["path"]),
                version=int(reference["version"]),
                scene_ids=(referenced_scene_id,),
                object_ids=indexed_scene_objects[referenced_scene_id],
                generation_backend=str(reference.get("source", "imported")),
                approval_status="approved",
                metadata={
                    "reference_run_id": Path(
                        scene_reference_run_dir
                    ).resolve().name,
                    "source_reference_version": reference["version"],
                },
            )

    scene_number = scene_index + 1
    version = _next_video_version(record, run_path, scene_number)
    raw_video_path = run_path / (
        f"scene_{scene_number:03d}_v{version:03d}_raw.mp4"
    )
    output_video_path = run_path / (
        f"scene_{scene_number:03d}_v{version:03d}.mp4"
    )
    first_frame_suffix = (
        Path(str(scene_references[scene_id]["path"])).suffix
        if scene_id in scene_references
        else Path(
            str(record.get("first_frame_image_path", ".png"))
        ).suffix
        or ".png"
    )
    first_frame_path = run_path / (
        f"scene_{scene_number:03d}_first_frame_v{version:03d}"
        f"{first_frame_suffix}"
    )
    if (
        raw_video_path.exists()
        or output_video_path.exists()
        or first_frame_path.exists()
    ):
        raise FileExistsError(
            f"Regeneration version {version} already has preserved evidence."
        )

    previous_scene_id = scene.previous_scene_id
    predecessor_frame: Path | None = None
    is_stale = record.get("is_stale") is True
    previous_record = None
    if scene_index > 0 and previous_scene_id is not None:
        previous_record = manifest["scenes"].get(previous_scene_id)
        if not isinstance(previous_record, dict):
            raise ValueError(
                f"Previous scene {previous_scene_id!r} is not recorded."
            )
        if previous_record.get("is_stale") is True:
            raise ValueError(
                f"Cannot regenerate {scene_id!r} while its previous scene "
                f"{previous_scene_id!r} is stale."
            )
    if (
        scene_index > 0
        and previous_scene_id is not None
        and is_stale
        and selected_backend != "blender"
    ):
        assert previous_record is not None
        predecessor_video = _active_scene_clip(previous_record, run_path)
        predecessor_frames = extract_last_frames(
            video_path=str(predecessor_video),
            output_dir=str(
                run_path
                / f"scene_{scene_number:03d}_regeneration_end_frames_v{version:03d}"
            ),
        )
        if not predecessor_frames:
            raise ValueError(
                f"No valid ending frame could be extracted from "
                f"{previous_scene_id!r}."
            )
        predecessor_frame = Path(predecessor_frames[-1])
        if continuity_review_callback is not None:
            previous_scene = next(
                item
                for item in storyboard.scenes
                if item.id == previous_scene_id
            )
            if not continuity_review_callback(
                previous_scene,
                scene,
                predecessor_frame,
            ):
                raise RuntimeError(
                    f"Predecessor frame for {scene_id!r} was rejected."
                )

    if scene_id in scene_references:
        selected_reference = scene_references[scene_id]
        selected_reference_path = Path(str(selected_reference["path"]))
        shutil.copyfile(selected_reference_path, first_frame_path)
        if _sha256_file(first_frame_path) != selected_reference["sha256"]:
            raise ValueError("Approved scene reference changed during copy.")
        reference_metadata = {
            "run_directory": str(
                Path(scene_reference_run_dir).resolve()
            ),
            "version": selected_reference["version"],
            "path": str(selected_reference_path),
            "sha256": selected_reference["sha256"],
            "approval_status": "approved",
        }
    elif predecessor_frame is not None:
        shutil.copyfile(predecessor_frame, first_frame_path)
        reference_metadata = {
            "source_scene_id": previous_scene_id,
            "source_video_path": str(
                _active_scene_clip(
                    manifest["scenes"][previous_scene_id],
                    run_path,
                )
            ),
            "path": str(predecessor_frame),
            "sha256": _sha256_file(predecessor_frame),
            "approval_status": "derived_from_active_ending_frame",
        }
    else:
        original_first_frame_value = record.get("first_frame_image_path")
        if not isinstance(original_first_frame_value, str):
            raise ValueError(
                f"Scene {scene_id!r} has no recorded first-frame image."
            )
        original_first_frame = _resolve_run_artifact_path(
            run_path,
            original_first_frame_value,
            scene_id=scene_id,
            label="recorded first-frame image",
        )
        original_hash = record.get("first_frame_image_sha256")
        if (
            not original_first_frame.is_file()
            or not isinstance(original_hash, str)
            or _sha256_file(original_first_frame) != original_hash
        ):
            raise ValueError(
                f"Recorded first-frame image for {scene_id!r} is missing or "
                "changed."
            )
        shutil.copyfile(original_first_frame, first_frame_path)
        reference_metadata = {
            "path": str(original_first_frame),
            "sha256": original_hash,
            "approval_status": "reused_recorded_first_frame",
        }

    width, height, image_format = _validate_scene_image(
        first_frame_path,
        storyboard.project.aspect_ratio,
    )
    first_frame_hash = _sha256_file(first_frame_path)
    saved_prompt_value = record.get("video_prompt")
    if not isinstance(saved_prompt_value, str) or not saved_prompt_value:
        prompt_path_value = record.get("video_prompt_path")
        if not isinstance(prompt_path_value, str):
            raise ValueError(f"Scene {scene_id!r} has no saved video prompt.")
        saved_prompt_value = Path(prompt_path_value).read_text(
            encoding="utf-8"
        )
    prompt_diagnostics: dict[str, object] = {}
    if selected_backend == previous_backend:
        prompt = saved_prompt_value
    else:
        prompt = _build_motion_prompt(
            storyboard,
            scene,
            prompt_diagnostics,
            provider_name=selected_backend,
            model_name=_selected_video_model(selected_backend),
            registered_context=str(
                manifest.get("registered_scene_contexts", {}).get(
                    scene_id,
                    "",
                )
            )
            if isinstance(manifest.get("registered_scene_contexts", {}), dict)
            else "",
        )
    prompt_path = run_path / (
        f"scene_{scene_number:03d}_video_prompt_v{version:03d}.txt"
    )
    prompt_path.write_text(prompt, encoding="utf-8")

    active_first_clip = _active_scene_clip(
        manifest["scenes"][storyboard.scenes[0].id],
        run_path,
    )
    first_clip_info = probe_video(active_first_clip)
    frame_rate = first_clip_info.frame_rate
    frame_counts = calculate_scene_frame_counts(
        [item.duration_seconds for item in storyboard.scenes],
        frame_rate,
    )
    attempt_id = str(uuid.uuid4())
    attempt = {
        "attempt_id": attempt_id,
        "version": version,
        "status": (
            "awaiting_review"
            if image_review_callback is not None
            else "generating"
        ),
        "backend": selected_backend,
        "first_frame_image_path": str(first_frame_path),
        "first_frame_image_sha256": first_frame_hash,
        "reference": reference_metadata,
        "video_prompt_path": str(prompt_path),
        "video_prompt_sha256": _sha256_file(prompt_path),
        "output_path": str(output_video_path),
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    attempts = record.setdefault("regeneration_attempts", [])
    attempts.append(attempt)
    _write_run_manifest(manifest_path, manifest)
    if image_review_callback is not None:
        if not image_review_callback(scene, first_frame_path):
            attempt.update(
                {
                    "status": "review_rejected",
                    "completed_at_utc": datetime.now(timezone.utc).isoformat(),
                }
            )
            _write_run_manifest(manifest_path, manifest)
            raise RuntimeError(
                f"First-frame review rejected scene {scene_id!r}; no video "
                "request was made."
            )
        attempt["status"] = "generating"
        _write_run_manifest(manifest_path, manifest)

    provider_result: VideoGenerationResult | None = None

    def capture_result(
        result: VideoGenerationResult,
        provider_input: Path,
    ) -> None:
        nonlocal provider_result
        if provider_input.resolve() != first_frame_path.resolve():
            raise RuntimeError(
                "The video provider used a different first-frame image than "
                "the selected regeneration input."
            )
        provider_result = result

    try:
        if selected_backend == "blender":
            if blender_backend is None or blender_specification is None:
                raise RuntimeError("Blender backend was not initialized.")
            render_result = blender_backend.render(
                blender_specification,
                raw_video_path,
                output_type="animation",
            )
            generation_id = (
                f"{manifest['run_id']}:{scene_id}:"
                f"{_sha256_file(Path(render_result.output_path))[:12]}"
            )
            provider_metadata = {
                **render_result.metadata,
                "scene_specification": render_result.metadata.get(
                    "scene_specification"
                ),
            }
            provider_result = VideoGenerationResult(
                video_path=Path(render_result.output_path),
                provider="blender",
                generation_id=generation_id,
                duration_seconds=scene.duration_seconds,
                metadata=provider_metadata,
            )
        else:
            reference_images: tuple[str, ...] = ()
            route_features = registry.get(selected_backend).features
            if (
                predecessor_frame is not None
                and "reference.multiple_images" in route_features
                and scene_id in scene_references
            ):
                reference_images = (str(predecessor_frame),)
            if (
                selected_backend in {"runway", "veo"}
                and before_paid_request is not None
            ):
                before_paid_request(
                    scene_id,
                    selected_backend,
                    "video",
                    True,
                )
            generate_scene_video(
                image_path=str(first_frame_path),
                prompt=prompt,
                output_path=str(raw_video_path),
                duration_seconds=scene.duration_seconds,
                aspect_ratio=storyboard.project.aspect_ratio,
                reference_images=reference_images,
                target_frame_rate=None,
                target_frame_count=None,
                normalize_output=False,
                on_generation_result=capture_result,
                provider_name=selected_backend,
            )
            if provider_result is None:
                provider_result = VideoGenerationResult(
                    video_path=raw_video_path,
                    provider=selected_backend,
                    generation_id=f"{attempt_id}:{selected_backend}",
                    duration_seconds=scene.duration_seconds,
                )
        if not raw_video_path.is_file() or raw_video_path.stat().st_size == 0:
            raise ValueError(
                f"Backend {selected_backend!r} did not create a readable "
                "video output."
            )
        normalize_video_clip(
            raw_video_path,
            output_video_path,
            target_frame_rate=frame_rate,
            target_frame_count=frame_counts[scene_index],
            target_aspect_ratio=storyboard.project.aspect_ratio,
        )
        output_info = probe_video(output_video_path)
        if (
            output_info.frame_rate != frame_rate
            or output_info.frame_count != frame_counts[scene_index]
        ):
            raise ValueError(
                f"Regenerated scene {scene_id!r} failed normalized timing "
                "validation."
            )
        output_hash = _sha256_file(output_video_path)
    except Exception as exc:
        attempt.update(
            {
                "status": "failed",
                "error": f"{type(exc).__name__}: {exc}",
                "completed_at_utc": datetime.now(timezone.utc).isoformat(),
            }
        )
        _write_run_manifest(manifest_path, manifest)
        raise

    if provider_result is None:
        raise RuntimeError("Video backend completed without a result.")
    video_version = {
        "version": version,
        "path": str(output_video_path),
        "sha256": output_hash,
        "provider": provider_result.provider,
        "provider_task_id": provider_result.generation_id,
        "provider_generation_metadata": dict(provider_result.metadata),
        "estimated_cost_credits": provider_result.metadata.get(
            "estimated_cost_credits"
        ),
        "final_cost_credits": provider_result.metadata.get(
            "final_cost_credits"
        ),
        "first_frame_image_path": str(first_frame_path),
        "first_frame_image_sha256": first_frame_hash,
        "first_frame_image_format": image_format,
        "first_frame_image_dimensions": [width, height],
        "video_prompt_path": str(prompt_path),
        "video_prompt_sha256": _sha256_file(prompt_path),
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "completed",
    }
    video_versions = record.setdefault("video_versions", [])
    if not video_versions:
        previous_version = record.get("active_video_version", 1)
        video_versions.append(
            {
                "version": previous_version,
                "path": str(_active_scene_clip(record, run_path)),
                "sha256": record.get(
                    "active_video_sha256",
                    record.get("video_clip_sha256"),
                ),
                "provider": previous_backend,
                "provider_task_id": record.get("provider_task_id"),
                "status": "completed",
                "legacy_manifest_entry": True,
            }
        )
    video_versions.append(video_version)
    record["active_video_version"] = version
    record["active_video_path"] = str(output_video_path)
    record["active_video_sha256"] = output_hash
    record["active_video_provider"] = selected_backend
    record["active_video_provider_task_id"] = provider_result.generation_id
    record["provider"] = selected_backend
    record["provider_task_id"] = provider_result.generation_id
    record["model"] = _selected_video_model(selected_backend)
    record["active_video_generation_metadata"] = dict(
        provider_result.metadata
    )
    record["active_video_estimated_cost_credits"] = provider_result.metadata.get(
        "estimated_cost_credits"
    )
    record["active_video_final_cost_credits"] = provider_result.metadata.get(
        "final_cost_credits"
    )
    record["active_first_frame_image_path"] = str(first_frame_path)
    record["active_first_frame_image_sha256"] = first_frame_hash
    record["active_first_frame_image_format"] = image_format
    record["active_first_frame_image_dimensions"] = [width, height]
    record["first_frame_image_path"] = str(first_frame_path)
    record["first_frame_image_sha256"] = first_frame_hash
    record["active_scene_reference"] = reference_metadata
    if scene_id in scene_references:
        record["scene_reference"] = reference_metadata
    record["active_video_prompt_path"] = str(prompt_path)
    record["active_video_prompt"] = prompt
    record["active_video_prompt_diagnostics"] = prompt_diagnostics
    record["is_stale"] = False
    record.pop("stale_reason", None)
    record.pop("stale_due_to_scene_ids", None)
    record["regenerated_at_utc"] = datetime.now(timezone.utc).isoformat()
    attempt.update(
        {
            "status": "completed",
            "sha256": output_hash,
            "provider_task_id": provider_result.generation_id,
            "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        }
    )
    downstream = downstream_scene_ids(
        storyboard.scenes,
        scene_id,
        include_changed_scene=False,
    )
    mark_manifest_scenes_stale(
        manifest,
        downstream,
        reason=f"Upstream scene {scene_id!r} was regenerated.",
        changed_scene_id=scene_id,
    )
    manifest["status"] = "scene_regenerated"
    manifest["final_composition_is_stale"] = True
    manifest["potentially_stale_scenes"] = [
        item.id
        for item in storyboard.scenes
        if manifest["scenes"][item.id].get("is_stale") is True
    ]

    from app.assets.models import AssetRelationship

    asset_registry.mark_scenes_stale(
        asset_project_id,
        (scene_id,),
        reason=f"Upstream scene {scene_id!r} was regenerated.",
    )
    source_reference_asset = asset_registry.get_asset_by_key(
        asset_project_id,
        f"reference:{scene_id}",
    )
    image_asset = register_file_asset(
        asset_registry,
        project_id=asset_project_id,
        logical_key=f"image:{manifest['run_id']}:{scene_id}",
        asset_type="generated_image",
        name=f"{storyboard.project.title} {scene_id} first frame",
        description=scene.visual_description,
        file_path=first_frame_path,
        version=version,
        scene_ids=(scene_id,),
        object_ids=indexed_scene_objects[scene_id],
        generation_backend=(
            "scene_reference"
            if scene_id in scene_references
            else "continuity"
        ),
        approval_status=(
            "approved"
            if reference_metadata.get("approval_status") == "approved"
            else "pending"
        ),
        metadata={
            "run_id": manifest["run_id"],
            "run_manifest_path": str(manifest_path.resolve()),
            "scene_id": scene_id,
            "first_frame_image_sha256": first_frame_hash,
        },
        relationships=(
            (
                AssetRelationship(
                    relation_type="copied_from",
                    target_asset_id=source_reference_asset.asset_id,
                ),
            )
            if source_reference_asset is not None
            and scene_id in scene_references
            else ()
        ),
    )
    video_asset = register_file_asset(
        asset_registry,
        project_id=asset_project_id,
        logical_key=f"video:{manifest['run_id']}:{scene_id}",
        asset_type="video_clip",
        name=f"{storyboard.project.title} {scene_id} video",
        description=scene.action,
        file_path=output_video_path,
        version=version,
        scene_ids=(scene_id,),
        object_ids=indexed_scene_objects[scene_id],
        generation_backend=selected_backend,
        approval_status="pending",
        metadata={
            "run_id": manifest["run_id"],
            "run_manifest_path": str(manifest_path.resolve()),
            "scene_id": scene_id,
            "provider_task_id": provider_result.generation_id,
            "first_frame_asset_id": image_asset.asset_id,
            "estimated_cost_credits": video_version[
                "estimated_cost_credits"
            ],
            "final_cost_credits": video_version["final_cost_credits"],
        },
        relationships=(
            AssetRelationship(
                relation_type="uses_first_frame",
                target_asset_id=image_asset.asset_id,
            ),
        ),
    )
    record["asset_ids"] = {
        "first_frame": image_asset.asset_id,
        "video": video_asset.asset_id,
    }

    final_video_path: Path | None = None
    if not manifest["potentially_stale_scenes"]:
        active_clips = [
            str(_active_scene_clip(manifest["scenes"][item.id], run_path))
            for item in storyboard.scenes
        ]
        existing_compositions = manifest.get("composition_versions", [])
        if not isinstance(existing_compositions, list):
            raise ValueError("Manifest composition_versions must be a list.")
        composition_version = max(
            (
                int(item["version"])
                for item in existing_compositions
                if isinstance(item, dict)
                and isinstance(item.get("version"), int)
            ),
            default=0,
        ) + 1
        base_final = run_path / "final_video.mp4"
        if base_final.exists() or manifest.get("final_composition") is not None:
            final_video_path = run_path / (
                f"final_video_v{composition_version:03d}.mp4"
            )
            while final_video_path.exists():
                composition_version += 1
                final_video_path = run_path / (
                    f"final_video_v{composition_version:03d}.mp4"
                )
        else:
            final_video_path = base_final
        if final_video_path.exists():
            raise FileExistsError(
                f"Refusing to overwrite preserved composition: "
                f"{final_video_path}"
            )
        concatenate_clips(
            clip_paths=active_clips,
            output_path=str(final_video_path),
            scene_durations_seconds=[
                item.duration_seconds for item in storyboard.scenes
            ],
            frame_rate=frame_rate,
        )
        if (
            not final_video_path.is_file()
            or final_video_path.stat().st_size == 0
        ):
            raise ValueError(
                "FFmpeg composition did not produce a readable output."
            )
        composition_record = {
            "version": composition_version,
            "path": str(final_video_path),
            "sha256": _sha256_file(final_video_path),
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "scene_video_versions": {
                item.id: manifest["scenes"][item.id].get(
                    "active_video_version",
                    1,
                )
                for item in storyboard.scenes
            },
        }
        manifest.setdefault("composition_versions", []).append(
            composition_record
        )
        manifest["final_composition"] = composition_record
        manifest["final_composition_is_stale"] = False
        manifest["status"] = "completed"
    _write_run_manifest(manifest_path, manifest)
    return {
        "scene_id": scene_id,
        "video_version": version,
        "video_path": str(output_video_path),
        "sha256": output_hash,
        "backend": selected_backend,
        "provider_task_id": provider_result.generation_id,
        "is_stale": record["is_stale"],
        "potentially_stale_scenes": manifest["potentially_stale_scenes"],
        "final_video_path": (
            str(final_video_path) if final_video_path is not None else None
        ),
    }
