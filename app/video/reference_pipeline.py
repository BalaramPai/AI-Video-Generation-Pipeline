from __future__ import annotations

import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from app.assets.image_generator import (
    append_scene_image_context,
    generate_scene_image,
)
from app.config import IMAGE_PROVIDER, VIDEO_PROVIDER
from app.storyboard.models import Scene, Storyboard
from app.video.backends import create_backend_registry
from app.video.blender import blender_specification_for_scene, BlenderBackend
from app.video.pipeline import (
    ImageGenerationApprovalCallback,
    _create_run_directory,
    _sha256_file,
    _validate_scene_image,
    _write_run_manifest,
    preflight_storyboard,
)
from app.video.planning import SceneExecutionPlan, plan_storyboard
from app.video.references import (
    SceneReferenceStore,
    build_scene_reference_contact_sheet,
)
from app.video.dependencies import downstream_scene_ids


ReferenceReviewCallback = Callable[[Scene, Path], bool]
_REFERENCE_BACKEND_ALIASES = {
    "blender": "image:blender",
    "grok": "image:grok",
    "image:grok": "image:grok",
    "stable_diffusion": "image:stable_diffusion",
    "image:stable_diffusion": "image:stable_diffusion",
}


def _reference_backend_id(
    backend: str,
    scene_plan: SceneExecutionPlan,
) -> str:
    selected = backend.strip().lower()
    if selected in _REFERENCE_BACKEND_ALIASES:
        return _REFERENCE_BACKEND_ALIASES[selected]
    if selected.startswith("image:"):
        return selected
    raise ValueError(
        f"Unsupported scene reference backend {backend!r} for "
        f"{scene_plan.scene_id!r}."
    )


def _validate_reference_run(
    storyboard: Storyboard,
    run_directory: str | Path,
) -> tuple[Path, dict[str, object]]:
    run_path = Path(run_directory).resolve()
    manifest_path = run_path / "generation_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"Scene-reference run manifest was not found: {manifest_path}"
        )
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"Scene-reference run manifest is invalid: {manifest_path}"
        ) from exc
    if (
        not isinstance(manifest, dict)
        or manifest.get("operation") != "scene_reference_preparation"
    ):
        raise ValueError(
            "The selected run is not a scene-reference preparation run."
        )
    snapshot_path = Path(str(manifest.get("storyboard_snapshot", "")))
    if (
        snapshot_path.resolve() != (run_path / "storyboard.json").resolve()
        or not snapshot_path.is_file()
        or _sha256_file(snapshot_path) != manifest.get("storyboard_sha256")
    ):
        raise ValueError(
            "Scene-reference storyboard snapshot is missing or changed."
        )
    saved_storyboard = json.loads(snapshot_path.read_text(encoding="utf-8"))
    if saved_storyboard != storyboard.model_dump(mode="json"):
        raise ValueError(
            "The supplied storyboard does not match the scene-reference run."
        )
    return run_path, manifest


def prepare_scene_reference_run(
    storyboard: Storyboard,
    *,
    output_dir: str | Path = Path("outputs"),
    run_id: str | None = None,
    image_review_callback: ReferenceReviewCallback | None = None,
    image_generation_approval_callback: (
        ImageGenerationApprovalCallback | None
    ) = None,
    reference_backend_overrides: dict[str, str] | None = None,
    imported_reference_images: dict[str, str | Path] | None = None,
    image_prompts_required: bool = True,
) -> Path:
    preflight = (
        preflight_storyboard(storyboard)
        if image_prompts_required
        else preflight_storyboard(storyboard, image_prompts_required=False)
    )
    from app.assets.pipeline_assets import (
        register_file_asset,
        scene_object_visual_context,
        scene_prompt_context,
        sync_storyboard_objects,
    )
    from app.assets.registry import AssetRegistry

    asset_registry = AssetRegistry()
    asset_project_id, indexed_scene_objects = sync_storyboard_objects(
        storyboard,
        asset_registry,
    )
    scene_contexts = {
        scene.id: scene_prompt_context(
            asset_registry,
            asset_project_id,
            scene.id,
            indexed_scene_objects[scene.id],
        )
        for scene in storyboard.scenes
    }
    blender_object_contexts = {
        scene.id: scene_object_visual_context(
            asset_registry,
            asset_project_id,
            scene.id,
            indexed_scene_objects[scene.id],
        )
        for scene in storyboard.scenes
    }
    registry = create_backend_registry()
    plans = plan_storyboard(
        storyboard,
        registry,
        default_backend=VIDEO_PROVIDER,
        registered_contexts=scene_contexts,
    )
    plans_by_scene = {plan.scene_id: plan for plan in plans}
    overrides = dict(reference_backend_overrides or {})
    imported_images = dict(imported_reference_images or {})
    scene_ids = {scene.id for scene in storyboard.scenes}
    unknown_ids = (set(overrides) | set(imported_images)) - scene_ids
    if unknown_ids:
        raise ValueError(
            "Scene-reference options contain unknown scene IDs: "
            + ", ".join(sorted(unknown_ids))
        )
    backend_ids: dict[str, str] = {}
    for scene in storyboard.scenes:
        scene_plan = plans_by_scene[scene.id]
        if scene.id in imported_images:
            backend_ids[scene.id] = "user_import"
            continue
        requested_backend = (
            overrides.get(scene.id)
            or scene_plan.preferred_reference_backend
        )
        if requested_backend is not None:
            backend_id = _reference_backend_id(
                requested_backend,
                scene_plan,
            )
            required_capabilities = (
                scene_plan.required_reference_capabilities
                or (
                    ("image.render", "geometry.3d", "render.still")
                    if backend_id == "image:blender"
                    else ("image.generate",)
                )
            )
            registry.route(
                required_capabilities,
                backend_type="image",
                preferred_backend=backend_id,
                aspect_ratio=storyboard.project.aspect_ratio,
                output_format=".png",
            )
        elif scene_plan.required_reference_capabilities:
            route = registry.route(
                scene_plan.required_reference_capabilities,
                backend_type="image",
                aspect_ratio=storyboard.project.aspect_ratio,
                output_format=".png",
            )
            backend_id = route.backend_id
        else:
            backend_id = _reference_backend_id(
                (
                    "blender"
                    if scene_plan.backend_route.backend_id == "blender"
                    else IMAGE_PROVIDER
                ),
                scene_plan,
            )
            required_capabilities = (
                ("image.render", "geometry.3d", "render.still")
                if backend_id == "image:blender"
                else ("image.generate",)
            )
            registry.route(
                required_capabilities,
                backend_type="image",
                preferred_backend=backend_id,
                aspect_ratio=storyboard.project.aspect_ratio,
                output_format=".png",
            )
        if (
            backend_id == "image:grok"
            and image_generation_approval_callback is None
        ):
            raise ValueError(
                f"Grok scene-reference generation for {scene.id!r} requires "
                "an explicit paid image-generation approval callback."
            )
        backend_ids[scene.id] = backend_id
    run_id, run_directory = _create_run_directory(
        Path(output_dir),
        run_id,
    )
    snapshot_path = run_directory / "storyboard.json"
    snapshot_path.write_text(
        storyboard.model_dump_json(indent=2),
        encoding="utf-8",
    )
    manifest_path = run_directory / "generation_manifest.json"
    manifest = {
        "schema_version": 1,
        "operation": "scene_reference_preparation",
        "run_id": run_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "image_provider": IMAGE_PROVIDER,
        "scene_reference_backends": backend_ids,
        "asset_registry_project_id": asset_project_id,
        "storyboard_snapshot": str(snapshot_path),
        "storyboard_sha256": _sha256_file(snapshot_path),
        "status": "preparing",
        "scenes": {},
        "contact_sheet": None,
    }
    _write_run_manifest(manifest_path, manifest)
    reference_store = SceneReferenceStore(run_directory)

    for index, scene in enumerate(storyboard.scenes):
        backend_id = backend_ids[scene.id]
        imported_image = imported_images.get(scene.id)
        image_suffix = (
            Path(imported_image).suffix.casefold()
            if imported_image is not None
            else ".png"
        )
        image_path = run_directory / (
            f"scene_{index + 1:03d}_reference{image_suffix}"
        )
        prompt_path = run_directory / (
            f"scene_{index + 1:03d}_reference_prompt.txt"
        )
        metadata_path = run_directory / (
            f"scene_{index + 1:03d}_reference_generation.json"
        )
        prompt = (
            preflight.initial_image_prompt
            if index == 0
            else preflight.scene_image_prompts[index]
        )
        prompt, context_added = append_scene_image_context(
            prompt,
            scene_contexts[scene.id],
        )
        record: dict[str, object] = {
            "scene_id": scene.id,
            "status": "preparing",
            "image_path": str(image_path),
            "prompt_path": str(prompt_path),
            "provider": (
                "user_import" if imported_image is not None else backend_id
            ),
            "provider_task_id": None,
            "sha256": None,
            "approval_status": "pending",
            "approved_visual_context_added": context_added,
        }
        manifest["scenes"][scene.id] = record
        prompt_path.write_text(prompt, encoding="utf-8")
        _write_run_manifest(manifest_path, manifest)

        request_parameters = None
        if backend_id == "image:grok" and imported_image is None:
            from app.assets.runway_image_provider import (
                runway_image_request_parameters,
            )

            request_parameters = runway_image_request_parameters(
                prompt,
                storyboard.project.aspect_ratio,
            )
            if not image_generation_approval_callback(
                scene,
                prompt,
                image_path,
                request_parameters,
            ):
                record["status"] = "image_generation_approval_declined"
                manifest["status"] = "declined"
                _write_run_manifest(manifest_path, manifest)
                raise RuntimeError(
                    "Paid scene-reference generation was declined; no image "
                    "request was made."
                )
            record["image_generation_approval_status"] = "approved"
            record["request_parameters"] = request_parameters
            _write_run_manifest(manifest_path, manifest)

        try:
            backend_metadata: dict[str, object] = {}
            if imported_image is not None:
                source_image = Path(imported_image).expanduser().resolve()
                if not source_image.is_file():
                    raise FileNotFoundError(
                        f"Imported reference image was not found: "
                        f"{source_image}"
                    )
                shutil.copyfile(source_image, image_path)
                backend_metadata["source_image_path"] = str(source_image)
            elif backend_id == "image:blender":
                scene_plan = plans_by_scene[scene.id]
                specification = blender_specification_for_scene(
                    scene_plan.backend_configuration,
                    scene_id=scene.id,
                    description=scene.visual_description,
                    genre=scene_plan.genre,
                    visual_style=scene_plan.visual_style,
                    duration_seconds=scene.duration_seconds,
                    aspect_ratio=storyboard.project.aspect_ratio,
                    approved_object_context=blender_object_contexts[scene.id],
                    scene_specification=scene_plan.scene_specification,
                )
                render_result = BlenderBackend().render(
                    specification,
                    image_path,
                    output_type="still",
                )
                backend_metadata.update(render_result.metadata)
            else:
                provider_name = backend_id.removeprefix("image:")
                generate_scene_image(
                    prompt=prompt,
                    output_path=str(image_path),
                    aspect_ratio=storyboard.project.aspect_ratio,
                    metadata_path=(
                        metadata_path
                        if backend_id == "image:grok"
                        else None
                    ),
                    provider_name=provider_name,
                )
                if metadata_path.is_file():
                    backend_metadata.update(
                        json.loads(metadata_path.read_text(encoding="utf-8"))
                    )
            width, height, image_format = _validate_scene_image(
                image_path,
                storyboard.project.aspect_ratio,
            )
            if image_review_callback is None:
                approval_status = "pending"
            else:
                approval_status = (
                    "approved"
                    if image_review_callback(scene, image_path)
                    else "rejected"
                )
            reference = reference_store.record(
                scene.id,
                image_path,
                source=(
                    "user_import"
                    if imported_image is not None
                    else backend_id
                ),
                approval_status=approval_status,
                metadata={
                    "prompt_path": str(prompt_path),
                    "request_parameters": request_parameters,
                    "backend_metadata": backend_metadata,
                },
            )
            indexed_asset = register_file_asset(
                asset_registry,
                project_id=asset_project_id,
                logical_key=f"reference:{scene.id}",
                asset_type="reference_image",
                name=f"{storyboard.project.title} {scene.id} reference",
                description=scene.visual_description,
                file_path=image_path,
                version=int(reference["version"]),
                scene_ids=(scene.id,),
                object_ids=indexed_scene_objects[scene.id],
                generation_backend=(
                    "user_import" if imported_image is not None else backend_id
                ),
                approval_status=approval_status,
                metadata={
                    "reference_run_id": run_id,
                    "reference_manifest_path": str(manifest_path.resolve()),
                    "source_reference_version": reference["version"],
                    "source": (
                        "user_import"
                        if imported_image is not None
                        else backend_id
                    ),
                },
            )
            record.update(
                {
                    "status": "completed",
                    "sha256": reference["sha256"],
                    "format": image_format,
                    "dimensions": [width, height],
                    "approval_status": approval_status,
                    "reference_version": reference["version"],
                    "active_reference_version": (
                        reference["version"]
                        if approval_status == "approved"
                        else None
                    ),
                    "asset_id": indexed_asset.asset_id,
                    "asset_index_version": indexed_asset.version,
                    "backend_metadata": backend_metadata,
                    "generation_metadata_path": (
                        str(metadata_path)
                        if metadata_path.is_file()
                        else None
                    ),
                }
            )
            _write_run_manifest(manifest_path, manifest)
        except Exception as exc:
            record["status"] = "failed"
            record["error"] = f"{type(exc).__name__}: {exc}"
            manifest["status"] = "failed"
            _write_run_manifest(manifest_path, manifest)
            raise

    contact_sheet_path = build_scene_reference_contact_sheet(
        {
            scene.id: manifest["scenes"][scene.id]["image_path"]
            for scene in storyboard.scenes
        },
        run_directory / "scene_reference_contact_sheet.png",
    )
    manifest["contact_sheet"] = {
        "path": str(contact_sheet_path),
        "sha256": _sha256_file(contact_sheet_path),
    }
    manifest["status"] = "references_prepared"
    _write_run_manifest(manifest_path, manifest)
    return run_directory


def load_approved_scene_references(
    storyboard: Storyboard,
    run_directory: str | Path,
) -> dict[str, dict[str, object]]:
    run_path, manifest = _validate_reference_run(
        storyboard,
        run_directory,
    )
    if manifest.get("status") != "references_prepared":
        raise ValueError(
            "The selected run is not a successfully prepared scene-reference "
            "run."
        )

    store = SceneReferenceStore(run_path)
    references = {}
    for scene in storyboard.scenes:
        reference = store.latest_approved(scene.id)
        if reference is None:
            raise ValueError(
                f"Scene {scene.id!r} has no active approved reference."
            )
        references[scene.id] = reference
    return references


def review_scene_references(
    storyboard: Storyboard,
    run_directory: str | Path,
    *,
    review_callback: ReferenceReviewCallback,
) -> dict[str, str]:
    run_path, manifest = _validate_reference_run(storyboard, run_directory)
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
    manifest["asset_registry_project_id"] = asset_project_id
    store = SceneReferenceStore(run_path)
    results = {}
    changed_scenes = set()
    for scene in storyboard.scenes:
        reference = (
            store.latest_pending(scene.id)
            or store.active_reference(scene.id)
        )
        if reference is None:
            raise ValueError(
                f"Scene {scene.id!r} has no active reference to review."
            )
        if reference["approval_status"] == "approved":
            results[scene.id] = "approved"
            continue
        accepted = review_callback(
            scene,
            Path(str(reference["path"])),
        )
        status = "approved" if accepted else "rejected"
        store.set_approval(scene.id, int(reference["version"]), status)
        results[scene.id] = status
        scene_record = manifest["scenes"][scene.id]
        asset_id = scene_record.get("asset_id")
        asset_index_version = scene_record.get("asset_index_version")
        if not isinstance(asset_id, str) or not isinstance(
            asset_index_version,
            int,
        ):
            indexed_asset = register_file_asset(
                asset_registry,
                project_id=asset_project_id,
                logical_key=f"reference:{scene.id}",
                asset_type="reference_image",
                name=f"{storyboard.project.title} {scene.id} reference",
                description=scene.visual_description,
                file_path=str(reference["path"]),
                version=int(reference["version"]),
                scene_ids=(scene.id,),
                object_ids=indexed_scene_objects[scene.id],
                generation_backend=str(reference.get("source", "imported")),
                approval_status=str(reference["approval_status"]),
                metadata={
                    "reference_run_id": run_path.name,
                    "reference_manifest_path": str(
                        (run_path / "generation_manifest.json").resolve()
                    ),
                    "source_reference_version": reference["version"],
                },
            )
            asset_id = indexed_asset.asset_id
            asset_index_version = indexed_asset.version
            scene_record["asset_id"] = asset_id
            scene_record["asset_index_version"] = asset_index_version
        asset_registry.set_asset_approval(
            asset_id,
            asset_index_version,
            status,
        )
        scene_record["latest_reference_approval_status"] = status
        if status == "approved":
            scene_record["approval_status"] = "approved"
            scene_record["active_reference_version"] = reference["version"]
            scene_record["active_reference_sha256"] = reference["sha256"]
            scene_record["active_reference_path"] = reference["path"]
            for version_record in scene_record.get("reference_versions", []):
                if (
                    isinstance(version_record, dict)
                    and version_record.get("version") == reference["version"]
                ):
                    version_record["approval_status"] = "approved"
                    break
            changed_scenes.add(scene.id)
    if changed_scenes:
        potentially_stale = set(manifest.get("potentially_stale_scenes", ()))
        for scene_id in changed_scenes:
            potentially_stale.update(
                downstream_scene_ids(storyboard.scenes, scene_id)
            )
        manifest["potentially_stale_scenes"] = [
            scene.id
            for scene in storyboard.scenes
            if scene.id in potentially_stale
        ]
        active_references = {}
        for scene in storyboard.scenes:
            active = store.active_reference(scene.id)
            if active is not None:
                active_references[scene.id] = active["path"]
        contact_sheet_version = (
            int(manifest.get("contact_sheet_version", 0)) + 1
        )
        contact_sheet_path = run_path / (
            f"scene_reference_contact_sheet_v{contact_sheet_version:03d}.png"
        )
        while contact_sheet_path.exists():
            contact_sheet_version += 1
            contact_sheet_path = run_path / (
                "scene_reference_contact_sheet_"
                f"v{contact_sheet_version:03d}.png"
            )
        contact_sheet_path = build_scene_reference_contact_sheet(
            active_references,
            contact_sheet_path,
        )
        manifest["contact_sheet"] = {
            "path": str(contact_sheet_path),
            "sha256": _sha256_file(contact_sheet_path),
        }
        manifest["contact_sheet_version"] = contact_sheet_version
        manifest["updated_at_utc"] = datetime.now(timezone.utc).isoformat()
        _write_run_manifest(
            run_path / "generation_manifest.json",
            manifest,
        )
    return results


def regenerate_scene_reference(
    storyboard: Storyboard,
    run_directory: str | Path,
    scene_id: str,
    *,
    reference_backend: str | None = None,
    imported_image_path: str | Path | None = None,
    image_review_callback: ReferenceReviewCallback | None = None,
    image_generation_approval_callback: (
        ImageGenerationApprovalCallback | None
    ) = None,
) -> dict[str, object]:
    preflight = preflight_storyboard(storyboard)
    run_path, manifest = _validate_reference_run(storyboard, run_directory)
    if manifest.get("status") != "references_prepared":
        raise ValueError(
            "Only a completed scene-reference run can be regenerated."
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
    from app.assets.pipeline_assets import (
        scene_object_visual_context,
        scene_prompt_context,
        sync_storyboard_objects,
    )
    from app.assets.registry import AssetRegistry

    asset_registry = AssetRegistry()
    asset_project_id, indexed_scene_objects = sync_storyboard_objects(
        storyboard,
        asset_registry,
    )
    scene_contexts = {
        current_scene.id: scene_prompt_context(
            asset_registry,
            asset_project_id,
            current_scene.id,
            indexed_scene_objects[current_scene.id],
        )
        for current_scene in storyboard.scenes
    }
    blender_object_contexts = {
        current_scene.id: scene_object_visual_context(
            asset_registry,
            asset_project_id,
            current_scene.id,
            indexed_scene_objects[current_scene.id],
        )
        for current_scene in storyboard.scenes
    }
    registry = create_backend_registry()
    plans = plan_storyboard(
        storyboard,
        registry,
        default_backend=VIDEO_PROVIDER,
        registered_contexts=scene_contexts,
    )
    scene_plan = next(plan for plan in plans if plan.scene_id == scene_id)
    requested_backend = reference_backend or scene_plan.preferred_reference_backend
    if requested_backend is not None:
        backend_id = _reference_backend_id(requested_backend, scene_plan)
    elif scene_plan.required_reference_capabilities:
        backend_id = registry.route(
            scene_plan.required_reference_capabilities,
            backend_type="image",
            aspect_ratio=storyboard.project.aspect_ratio,
            output_format=".png",
        ).backend_id
    else:
        backend_id = _reference_backend_id(
            (
                "blender"
                if scene_plan.backend_route.backend_id == "blender"
                else IMAGE_PROVIDER
            ),
            scene_plan,
        )
    source_image = (
        Path(imported_image_path).expanduser().resolve()
        if imported_image_path is not None
        else None
    )
    if source_image is None:
        required_capabilities = (
            scene_plan.required_reference_capabilities
            or (
                ("image.render", "geometry.3d", "render.still")
                if backend_id == "image:blender"
                else ("image.generate",)
            )
        )
        registry.route(
            required_capabilities,
            backend_type="image",
            preferred_backend=backend_id,
            aspect_ratio=storyboard.project.aspect_ratio,
            output_format=".png",
        )
    if (
        backend_id == "image:grok"
        and source_image is None
        and image_generation_approval_callback is None
    ):
        raise ValueError(
            "Grok scene-reference regeneration requires an explicit paid "
            "image-generation approval callback."
        )

    reference_store = SceneReferenceStore(run_path)
    version = reference_store.next_version(scene_id)
    source_suffix = (
        source_image.suffix.casefold()
        if source_image is not None
        else ".png"
    )
    image_path = run_path / (
        f"scene_{scene_index + 1:03d}_reference_v{version:03d}"
        f"{source_suffix}"
    )
    if image_path.exists():
        raise FileExistsError(
            f"Refusing to overwrite preserved reference image: {image_path}"
        )
    prompt = (
        preflight.initial_image_prompt
        if scene_index == 0
        else preflight.scene_image_prompts[scene_index]
    )
    prompt, context_added = append_scene_image_context(
        prompt,
        scene_contexts[scene.id],
    )
    prompt_path = image_path.with_name(
        f"{image_path.stem}_prompt.txt"
    )
    metadata_path = image_path.with_name(
        f"{image_path.stem}_generation.json"
    )
    prompt_path.write_text(prompt, encoding="utf-8")
    request_parameters = None
    if backend_id == "image:grok" and source_image is None:
        from app.assets.runway_image_provider import (
            runway_image_request_parameters,
        )

        request_parameters = runway_image_request_parameters(
            prompt,
            storyboard.project.aspect_ratio,
        )
        if not image_generation_approval_callback(
            scene,
            prompt,
            image_path,
            request_parameters,
        ):
            raise RuntimeError(
                "Paid scene-reference regeneration was declined; no image "
                "request was made."
            )

    backend_metadata: dict[str, object] = {}
    if source_image is not None:
        if not source_image.is_file():
            raise FileNotFoundError(
                f"Imported reference image was not found: {source_image}"
            )
        shutil.copyfile(source_image, image_path)
        backend_id = "user_import"
        source = "user_import"
        backend_metadata["source_image_path"] = str(source_image)
    elif backend_id == "image:blender":
        specification = blender_specification_for_scene(
            scene_plan.backend_configuration,
            scene_id=scene.id,
            description=scene.visual_description,
            genre=scene_plan.genre,
            visual_style=scene_plan.visual_style,
            duration_seconds=scene.duration_seconds,
            aspect_ratio=storyboard.project.aspect_ratio,
            approved_object_context=blender_object_contexts[scene.id],
            scene_specification=scene_plan.scene_specification,
        )
        render_result = BlenderBackend().render(
            specification,
            image_path,
            output_type="still",
        )
        backend_metadata.update(render_result.metadata)
        source = backend_id
    else:
        provider_name = backend_id.removeprefix("image:")
        generate_scene_image(
            prompt=prompt,
            output_path=str(image_path),
            aspect_ratio=storyboard.project.aspect_ratio,
            metadata_path=(
                metadata_path if backend_id == "image:grok" else None
            ),
            provider_name=provider_name,
        )
        if metadata_path.is_file():
            backend_metadata.update(
                json.loads(metadata_path.read_text(encoding="utf-8"))
            )
        source = backend_id

    width, height, image_format = _validate_scene_image(
        image_path,
        storyboard.project.aspect_ratio,
    )
    approval_status = "pending"
    if image_review_callback is not None:
        approval_status = (
            "approved"
            if image_review_callback(scene, image_path)
            else "rejected"
        )
    reference = reference_store.record(
        scene_id,
        image_path,
        source=source,
        approval_status=approval_status,
        metadata={
            "prompt_path": str(prompt_path),
            "approved_visual_context_added": context_added,
            "request_parameters": request_parameters,
            "backend_metadata": backend_metadata,
        },
        activate=approval_status == "approved",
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
    indexed_asset = register_file_asset(
        asset_registry,
        project_id=asset_project_id,
        logical_key=f"reference:{scene_id}",
        asset_type="reference_image",
        name=f"{storyboard.project.title} {scene_id} reference",
        description=scene.visual_description,
        file_path=image_path,
        version=version,
        scene_ids=(scene_id,),
        object_ids=indexed_scene_objects[scene_id],
        generation_backend=source,
        approval_status=approval_status,
        metadata={
            "reference_run_id": run_path.name,
            "reference_manifest_path": str(
                (run_path / "generation_manifest.json").resolve()
            ),
            "source_reference_version": version,
            "source": source,
        },
    )

    scene_manifest = manifest["scenes"][scene_id]
    versions = scene_manifest.setdefault("reference_versions", [])
    if not isinstance(versions, list):
        raise ValueError(
            f"Reference versions for {scene_id!r} must be a list."
        )
    if not versions:
        original_version = scene_manifest.get("reference_version")
        original_path = scene_manifest.get("image_path")
        original_sha256 = scene_manifest.get("sha256")
        if (
            isinstance(original_version, int)
            and isinstance(original_path, str)
            and isinstance(original_sha256, str)
        ):
            versions.append(
                {
                    "version": original_version,
                    "path": original_path,
                    "sha256": original_sha256,
                    "backend": scene_manifest.get("provider"),
                    "approval_status": scene_manifest.get(
                        "approval_status",
                        "pending",
                    ),
                    "legacy_manifest_entry": True,
                }
            )
    versions.append(
        {
            "version": version,
            "path": str(image_path),
            "sha256": reference["sha256"],
            "format": image_format,
            "dimensions": [width, height],
            "backend": source,
            "approval_status": approval_status,
            "asset_id": indexed_asset.asset_id,
            "asset_index_version": indexed_asset.version,
            "prompt_path": str(prompt_path),
            "metadata_path": (
                str(metadata_path) if metadata_path.is_file() else None
            ),
        }
    )
    scene_manifest["latest_reference_version"] = version
    scene_manifest["latest_reference_path"] = str(image_path)
    scene_manifest["latest_reference_sha256"] = reference["sha256"]
    scene_manifest["latest_reference_approval_status"] = approval_status
    scene_manifest["asset_id"] = indexed_asset.asset_id
    scene_manifest["asset_index_version"] = indexed_asset.version

    if approval_status == "approved":
        scene_manifest.update(
            {
                "active_reference_version": version,
                "active_reference_path": str(image_path),
                "active_reference_sha256": reference["sha256"],
                "approval_status": "approved",
            }
        )
        potentially_stale = set(
            manifest.get("potentially_stale_scenes", ())
        )
        potentially_stale.update(
            downstream_scene_ids(storyboard.scenes, scene_id)
        )
        manifest["potentially_stale_scenes"] = [
            item.id
            for item in storyboard.scenes
            if item.id in potentially_stale
        ]

    active_references = {}
    for item in storyboard.scenes:
        active = (
            reference_store.latest_approved(item.id)
            or reference_store.active_reference(item.id)
        )
        if active is not None:
            active_references[item.id] = active["path"]
    contact_sheet_version = (
        int(manifest.get("contact_sheet_version", 0)) + 1
    )
    contact_sheet_path = build_scene_reference_contact_sheet(
        active_references,
        run_path
        / f"scene_reference_contact_sheet_v{contact_sheet_version:03d}.png",
    )
    manifest["contact_sheet"] = {
        "path": str(contact_sheet_path),
        "sha256": _sha256_file(contact_sheet_path),
    }
    manifest["contact_sheet_version"] = contact_sheet_version
    manifest["updated_at_utc"] = datetime.now(timezone.utc).isoformat()
    _write_run_manifest(
        run_path / "generation_manifest.json",
        manifest,
    )
    return {
        "scene_id": scene_id,
        "version": version,
        "path": str(image_path),
        "sha256": reference["sha256"],
        "approval_status": approval_status,
        "backend": source,
        "potentially_stale_scenes": manifest.get(
            "potentially_stale_scenes",
            [],
        ),
        "contact_sheet": str(contact_sheet_path),
    }
