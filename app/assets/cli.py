from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

from app.assets.annotations import AnnotationService
from app.assets.models import AssetRelationship, AssetVersion, RegisteredObject
from app.assets.pipeline_assets import (
    register_file_asset,
    sync_storyboard_objects,
)
from app.assets.registry import AssetRegistry
from app.assets.vision import create_vision_analyzer


def _json(value: object) -> None:
    print(json.dumps(value, indent=2, ensure_ascii=False))


def _pairs(values: Sequence[str], option: str) -> tuple[tuple[str, str], ...]:
    pairs = []
    for value in values:
        key, separator, item = value.partition("=")
        if not separator or not key.strip() or not item.strip():
            raise ValueError(f"{option} values must use NAME=VALUE.")
        pairs.append((key.strip(), item.strip()))
    return tuple(pairs)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m app.main assets",
        description="Search and manage the persistent visual asset index.",
    )
    parser.add_argument(
        "--registry",
        help="Registry JSON path (defaults to AI_VIDEO_ASSET_REGISTRY or outputs/asset_registry.json).",
    )
    commands = parser.add_subparsers(dest="command", required=True)

    sync = commands.add_parser("sync-storyboard")
    sync.add_argument("storyboard")

    object_search = commands.add_parser("search-objects")
    object_search.add_argument("--project-id")
    object_search.add_argument("--scene-id")
    object_search.add_argument("--object-id")
    object_search.add_argument("--label")
    object_search.add_argument("--query")
    object_search.add_argument("--include-merged", action="store_true")

    add_object = commands.add_parser("add-object")
    add_object.add_argument("project_id")
    add_object.add_argument("object_id")
    add_object.add_argument("name")
    add_object.add_argument("--description", default="")
    add_object.add_argument(
        "--object-type",
        choices=("character", "prop", "blender_object", "location", "generic"),
        default="generic",
    )
    add_object.add_argument("--scene-id", action="append", default=[])
    add_object.add_argument("--alias", action="append", default=[])
    add_object.add_argument("--tag", action="append", default=[])

    update_object = commands.add_parser("update-object")
    update_object.add_argument("project_id")
    update_object.add_argument("object_id")
    update_object.add_argument("--name")
    update_object.add_argument("--description")
    update_object.add_argument("--object-type")
    update_object.add_argument("--scene-id", action="append")
    update_object.add_argument("--alias", action="append")
    update_object.add_argument("--tag", action="append")
    update_object.add_argument("--visual-specification-json")

    object_history = commands.add_parser("object-history")
    object_history.add_argument("project_id")
    object_history.add_argument("object_id")

    object_audit = commands.add_parser("object-audit")
    object_audit.add_argument("project_id")
    object_audit.add_argument("object_id")

    merge_objects = commands.add_parser("merge-objects")
    merge_objects.add_argument("project_id")
    merge_objects.add_argument("source_object_id")
    merge_objects.add_argument("target_object_id")
    merge_objects.add_argument("--reviewer", required=True)
    merge_objects.add_argument("--reason", required=True)

    split_object = commands.add_parser("split-object")
    split_object.add_argument("project_id")
    split_object.add_argument("source_object_id")
    split_object.add_argument("--new-object-json", required=True)
    split_object.add_argument("--annotation-id", action="append", required=True)
    split_object.add_argument("--reviewer", required=True)
    split_object.add_argument("--reason", required=True)

    asset_search = commands.add_parser("search-assets")
    asset_search.add_argument("--project-id")
    asset_search.add_argument("--scene-id")
    asset_search.add_argument("--asset-type")
    asset_search.add_argument("--object-id")
    asset_search.add_argument("--label")
    asset_search.add_argument("--backend")
    asset_search.add_argument(
        "--approval-status",
        choices=("pending", "approved", "rejected"),
    )
    asset_search.add_argument("--query")
    asset_search.add_argument("--include-history", action="store_true")

    register_asset = commands.add_parser("register-asset")
    register_asset.add_argument("project_id")
    register_asset.add_argument("logical_key")
    register_asset.add_argument("asset_type")
    register_asset.add_argument("file_path")
    register_asset.add_argument("--name", required=True)
    register_asset.add_argument("--description", default="")
    register_asset.add_argument("--scene-id", action="append", default=[])
    register_asset.add_argument("--object-id", action="append", default=[])
    register_asset.add_argument("--backend")
    register_asset.add_argument("--version", type=int, default=1)
    register_asset.add_argument(
        "--approval-status",
        choices=("pending", "approved", "rejected"),
        default="pending",
    )
    register_asset.add_argument("--relationship", action="append", default=[])

    asset_history = commands.add_parser("asset-history")
    asset_history.add_argument("asset_id")

    link_assets = commands.add_parser("link-assets")
    link_assets.add_argument("asset_id")
    link_assets.add_argument("target_asset_id")
    link_assets.add_argument("relation_type")
    link_assets.add_argument("--object-id")

    set_asset_approval = commands.add_parser("set-asset-approval")
    set_asset_approval.add_argument("asset_id")
    set_asset_approval.add_argument("version", type=int)
    set_asset_approval.add_argument(
        "approval_status",
        choices=("pending", "approved", "rejected"),
    )

    dependencies = commands.add_parser("dependencies")
    dependencies.add_argument("project_id")
    dependencies.add_argument("object_id")

    relationships = commands.add_parser("relationships")
    relationships.add_argument("project_id")
    relationships.add_argument("object_id")

    annotation_search = commands.add_parser("search-annotations")
    annotation_search.add_argument("--project-id")
    annotation_search.add_argument("--scene-id")
    annotation_search.add_argument("--asset-id")
    annotation_search.add_argument("--object-id")
    annotation_search.add_argument("--label")
    annotation_search.add_argument(
        "--approval-status",
        choices=("pending", "approved", "rejected"),
    )

    add_annotation = commands.add_parser("add-annotation")
    add_annotation.add_argument(
        "--annotation-json",
        required=True,
        help="JSON object defining a VisualAnnotation.",
    )

    suggest = commands.add_parser("suggest-annotations")
    suggest.add_argument("asset_id")

    compare = commands.add_parser("compare-assets")
    compare.add_argument("first_asset_id")
    compare.add_argument("second_asset_id")
    compare.add_argument("--first-version", type=int)
    compare.add_argument("--second-version", type=int)

    validate = commands.add_parser("validate-run")
    validate.add_argument("run_directory")
    validate.add_argument(
        "--mode",
        choices=("manual", "deterministic", "ai", "both"),
        default="deterministic",
    )
    validate.add_argument("--scene-id", action="append")
    validate.add_argument(
        "--sampling-strategy",
        choices=("first_last", "timestamps", "periodic"),
    )
    validate.add_argument("--timestamp", type=float, action="append")
    validate.add_argument("--interval-seconds", type=float)
    validate.add_argument("--max-frames", type=int)
    validate.add_argument("--vision-provider")

    review_ui = commands.add_parser("review-ui")
    review_ui.add_argument("--host", default="127.0.0.1")
    review_ui.add_argument("--port", type=int, default=8765)
    review_ui.add_argument("--allow-remote", action="store_true")
    review_ui.add_argument("--run-directory")

    edit_annotation = commands.add_parser("edit-annotation")
    edit_annotation.add_argument("annotation_id")
    edit_annotation.add_argument(
        "--updates-json",
        required=True,
        help="JSON object containing editable annotation fields.",
    )

    review_annotation = commands.add_parser("review-annotation")
    review_annotation.add_argument("annotation_id")
    review_annotation.add_argument(
        "decision",
        choices=("approve", "reject"),
    )
    review_annotation.add_argument("--reviewer")

    annotation_history = commands.add_parser("annotation-history")
    annotation_history.add_argument("annotation_id")

    render = commands.add_parser("render-annotations")
    render.add_argument("asset_id")
    render.add_argument("--output-path")
    render.add_argument("--approved-only", action="store_true")

    return parser


def main(argv: Sequence[str] | None = None) -> None:
    parser = _build_parser()
    args = parser.parse_args(argv)
    registry = AssetRegistry(args.registry)
    service = AnnotationService(registry)

    try:
        if args.command == "sync-storyboard":
            from app.storyboard.io import load_storyboard_file

            storyboard = load_storyboard_file(args.storyboard)
            project_id, objects = sync_storyboard_objects(
                storyboard,
                registry,
            )
            _json(
                {
                    "project_id": project_id,
                    "object_count": len(
                        registry.search_objects(project_id=project_id)
                    ),
                    "scene_object_ids": objects,
                }
            )
        elif args.command == "search-objects":
            _json(
                registry.search_objects(
                    project_id=args.project_id,
                    scene_id=args.scene_id,
                    object_id=args.object_id,
                    label=args.label,
                    query=args.query,
                    include_merged=args.include_merged,
                )
            )
        elif args.command == "add-object":
            project = registry.document()["projects"].get(args.project_id)
            if project is None:
                raise ValueError(
                    f"Unknown project ID {args.project_id!r}; sync a storyboard first."
                )
            _json(
                registry.register_object(
                    RegisteredObject(
                        project_id=args.project_id,
                        object_id=args.object_id,
                        name=args.name,
                        description=args.description,
                        object_type=args.object_type,
                        scene_ids=tuple(args.scene_id),
                        aliases=tuple(args.alias),
                        tags=tuple(args.tag),
                        source="manual",
                    )
                ).model_dump(mode="json")
            )
        elif args.command == "update-object":
            updates = {
                key: value
                for key, value in (
                    ("name", args.name),
                    ("description", args.description),
                    ("object_type", args.object_type),
                    ("scene_ids", tuple(args.scene_id) if args.scene_id is not None else None),
                    ("aliases", tuple(args.alias) if args.alias is not None else None),
                    ("tags", tuple(args.tag) if args.tag is not None else None),
                )
                if value is not None
            }
            if args.visual_specification_json is not None:
                specification = json.loads(args.visual_specification_json)
                if not isinstance(specification, dict):
                    raise ValueError(
                        "--visual-specification-json must be a JSON object."
                    )
                updates["visual_specification"] = specification
            _json(
                registry.update_object(
                    args.project_id,
                    args.object_id,
                    updates,
                )
            )
        elif args.command == "object-history":
            _json(registry.object_history(args.project_id, args.object_id))
        elif args.command == "object-audit":
            _json(registry.object_audit(args.project_id, args.object_id))
        elif args.command == "merge-objects":
            _json(
                registry.merge_objects(
                    args.project_id,
                    args.source_object_id,
                    args.target_object_id,
                    reviewer=args.reviewer,
                    reason=args.reason,
                )
            )
        elif args.command == "split-object":
            payload = json.loads(args.new_object_json)
            if not isinstance(payload, dict):
                raise ValueError("--new-object-json must be a JSON object.")
            _json(
                registry.split_object(
                    args.project_id,
                    args.source_object_id,
                    RegisteredObject.model_validate(payload),
                    args.annotation_id,
                    reviewer=args.reviewer,
                    reason=args.reason,
                ).model_dump(mode="json")
            )
        elif args.command == "search-assets":
            _json(
                registry.search_assets(
                    project_id=args.project_id,
                    scene_id=args.scene_id,
                    asset_type=args.asset_type,
                    object_id=args.object_id,
                    label=args.label,
                    backend=args.backend,
                    approval_status=args.approval_status,
                    query=args.query,
                    include_history=args.include_history,
                )
            )
        elif args.command == "register-asset":
            relationships = tuple(
                AssetRelationship(
                    relation_type=relation_type,
                    target_asset_id=target_asset_id,
                )
                for relation_type, target_asset_id in _pairs(
                    args.relationship,
                    "--relationship",
                )
            )
            _json(
                register_file_asset(
                    registry,
                    project_id=args.project_id,
                    logical_key=args.logical_key,
                    asset_type=args.asset_type,
                    name=args.name,
                    description=args.description,
                    file_path=args.file_path,
                    version=args.version,
                    scene_ids=tuple(args.scene_id),
                    object_ids=tuple(args.object_id),
                    generation_backend=args.backend,
                    approval_status=args.approval_status,
                    relationships=relationships,
                ).model_dump(mode="json")
            )
        elif args.command == "asset-history":
            _json(registry.asset_history(args.asset_id))
        elif args.command == "link-assets":
            _json(
                registry.link_assets(
                    args.asset_id,
                    args.target_asset_id,
                    args.relation_type,
                    object_id=args.object_id,
                ).model_dump(mode="json")
            )
        elif args.command == "set-asset-approval":
            _json(
                registry.set_asset_approval(
                    args.asset_id,
                    args.version,
                    args.approval_status,
                ).model_dump(mode="json")
            )
        elif args.command == "dependencies":
            _json(
                {
                    "project_id": args.project_id,
                    "object_id": args.object_id,
                    "dependent_scenes": registry.dependent_scenes(
                        args.project_id,
                        args.object_id,
                    ),
                }
            )
        elif args.command == "relationships":
            _json(
                registry.asset_relationships(
                    args.project_id,
                    args.object_id,
                )
            )
        elif args.command == "search-annotations":
            _json(
                registry.search_annotations(
                    project_id=args.project_id,
                    scene_id=args.scene_id,
                    asset_id=args.asset_id,
                    object_id=args.object_id,
                    label=args.label,
                    approval_status=args.approval_status,
                )
            )
        elif args.command == "add-annotation":
            payload = json.loads(args.annotation_json)
            if not isinstance(payload, dict):
                raise ValueError("--annotation-json must be a JSON object.")
            _json(service.add(payload).model_dump(mode="json"))
        elif args.command == "suggest-annotations":
            analyzer = create_vision_analyzer()
            _json(
                [
                    item.model_dump(mode="json")
                    for item in service.suggest(
                        args.asset_id,
                        analyzer=analyzer,
                    )
                ]
            )
        elif args.command == "compare-assets":
            first = registry.get_asset(args.first_asset_id)
            second = registry.get_asset(args.second_asset_id)
            if args.first_version is not None:
                first = next(
                    (
                        AssetVersion.model_validate(item)
                        for item in registry.asset_history(args.first_asset_id)
                        if item.get("version") == args.first_version
                    ),
                    None,
                )
            if args.second_version is not None:
                second = next(
                    (
                        AssetVersion.model_validate(item)
                        for item in registry.asset_history(args.second_asset_id)
                        if item.get("version") == args.second_version
                    ),
                    None,
                )
            if first is None or second is None:
                raise ValueError("Both asset IDs and requested versions must exist.")
            if first.project_id != second.project_id:
                raise ValueError("Compared assets must belong to one project.")
            if first.file_location is None or second.file_location is None:
                raise ValueError("Both assets must have image files.")
            analyzer = create_vision_analyzer()
            if analyzer is None:
                raise ValueError(
                    "Visual comparison is disabled; set VISION_PROVIDER."
                )
            from pathlib import Path

            result = analyzer.compare_images(
                Path(first.file_location),
                Path(second.file_location),
                [
                    RegisteredObject.model_validate(item)
                    for item in registry.search_objects(
                        project_id=first.project_id,
                    )
                ],
            )
            _json(result.model_dump(mode="json"))
        elif args.command == "validate-run":
            from app.config import (
                VISUAL_VALIDATION_MAX_FRAMES,
                VISUAL_VALIDATION_SAMPLING_INTERVAL_SECONDS,
                VISUAL_VALIDATION_SAMPLING_STRATEGY,
            )
            from app.storyboard.io import load_storyboard_file
            from app.video.frame_sampling import VideoFrameSamplingConfig
            from app.video.validation import validate_run

            run_directory = Path(args.run_directory).expanduser().resolve()
            storyboard = load_storyboard_file(run_directory / "storyboard.json")
            sampling = None
            if any(
                item is not None
                for item in (
                    args.sampling_strategy,
                    args.timestamp,
                    args.interval_seconds,
                    args.max_frames,
                )
            ):
                if args.timestamp and args.interval_seconds is not None:
                    raise ValueError(
                        "--timestamp and --interval-seconds cannot be combined."
                    )
                strategy = args.sampling_strategy
                if args.timestamp:
                    strategy = "timestamps"
                elif args.interval_seconds is not None:
                    strategy = "periodic"
                strategy = strategy or VISUAL_VALIDATION_SAMPLING_STRATEGY
                sampling = VideoFrameSamplingConfig(
                    strategy=strategy,
                    timestamps_seconds=tuple(args.timestamp or ()),
                    interval_seconds=(
                        args.interval_seconds
                        if args.interval_seconds is not None
                        else (
                            VISUAL_VALIDATION_SAMPLING_INTERVAL_SECONDS
                            if strategy == "periodic"
                            else None
                        )
                    ),
                    max_frames=(
                        args.max_frames
                        if args.max_frames is not None
                        else VISUAL_VALIDATION_MAX_FRAMES
                    ),
                )
            analyzer = (
                create_vision_analyzer(args.vision_provider)
                if args.mode in {"ai", "both"}
                else None
            )
            result = validate_run(
                storyboard,
                run_directory,
                mode=args.mode,
                scene_ids=args.scene_id,
                sampling_config=sampling,
                analyzer=analyzer,
                registry=registry,
            )
            _json(result.model_dump(mode="json"))
        elif args.command == "review-ui":
            from app.assets.review_server import serve_review_ui

            serve_review_ui(
                registry,
                host=args.host,
                port=args.port,
                allow_remote=args.allow_remote,
                run_directory=args.run_directory,
            )
            return
        elif args.command == "edit-annotation":
            updates = json.loads(args.updates_json)
            if not isinstance(updates, dict):
                raise ValueError("--updates-json must be a JSON object.")
            _json(service.edit(args.annotation_id, updates))
        elif args.command == "review-annotation":
            decision = (
                service.approve(
                    args.annotation_id,
                    reviewer=args.reviewer,
                )
                if args.decision == "approve"
                else service.reject(
                    args.annotation_id,
                    reviewer=args.reviewer,
                )
            )
            _json(decision)
        elif args.command == "annotation-history":
            _json(
                {
                    "versions": service.versions(args.annotation_id),
                    "audit": service.audit(args.annotation_id),
                }
            )
        elif args.command == "render-annotations":
            _json(
                {
                    "preview_path": str(
                        service.render(
                            args.asset_id,
                            args.output_path,
                            include_pending=not args.approved_only,
                        )
                    )
                }
            )
    except (OSError, ValueError, TypeError, json.JSONDecodeError) as exc:
        print(f"Asset operation failed: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
