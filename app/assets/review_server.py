from __future__ import annotations

import hashlib
import json
import mimetypes
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote, urlsplit

from app.assets.annotations import AnnotationService
from app.assets.models import AssetVersion, RegisteredObject
from app.assets.registry import AssetRegistry
from app.assets.vision import create_vision_analyzer


_MAX_REQUEST_BYTES = 1024 * 1024
_LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}


def _jsonable(value: Any) -> Any:
    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json")
    return value


def create_review_handler(
    registry: AssetRegistry,
    service: AnnotationService,
    *,
    run_directory: str | Path | None = None,
) -> type[BaseHTTPRequestHandler]:
    run_path = (
        Path(run_directory).expanduser().resolve()
        if run_directory is not None
        else None
    )

    class ReviewHandler(BaseHTTPRequestHandler):
        server_version = "AIVisualReview/1.0"

        def do_GET(self) -> None:
            if self._reject_untrusted_host():
                return
            parsed = urlsplit(self.path)
            route = parsed.path.rstrip("/") or "/"
            query = parse_qs(parsed.query)
            try:
                if route == "/":
                    page = Path(__file__).with_name("review_ui.html")
                    self._send_bytes(
                        page.read_bytes(),
                        "text/html; charset=utf-8",
                    )
                elif route == "/api/projects":
                    projects = registry.document()["projects"]
                    self._send_json(list(projects.values()))
                elif route == "/api/scenes":
                    project_id = self._required_query(query, "project_id")
                    document = registry.document()
                    project = document["projects"].get(project_id)
                    if project is None:
                        raise ValueError(f"Unknown project ID {project_id!r}.")
                    scene_ids = set()
                    for values in project.get("object_scenes", {}).values():
                        scene_ids.update(values)
                    for asset in registry.search_assets(
                        project_id=project_id,
                    ):
                        scene_ids.update(asset.get("scene_ids", ()))
                    self._send_json(sorted(scene_ids))
                elif route == "/api/assets":
                    project_id = self._required_query(query, "project_id")
                    scene_id = self._optional_query(query, "scene_id")
                    assets = registry.search_assets(
                        project_id=project_id,
                        scene_id=scene_id,
                        asset_type="reference_image",
                    )
                    assets.extend(
                        registry.search_assets(
                            project_id=project_id,
                            scene_id=scene_id,
                            asset_type="generated_image",
                        )
                    )
                    self._send_json(
                        [
                            item
                            for item in assets
                            if item.get("file_location")
                            and Path(str(item["file_location"])).is_file()
                        ]
                    )
                elif route == "/api/objects":
                    project_id = self._required_query(query, "project_id")
                    scene_id = self._optional_query(query, "scene_id")
                    self._send_json(
                        registry.search_objects(
                            project_id=project_id,
                            scene_id=scene_id,
                        )
                    )
                elif route.startswith("/api/assets/"):
                    self._get_asset_route(route, query)
                elif route.startswith("/api/annotations/"):
                    self._get_annotation_route(route)
                elif route == "/api/run":
                    if run_path is None:
                        raise ValueError(
                            "Start the review UI with --run-directory to "
                            "inspect a production run."
                        )
                    from app.workflow.orchestrator import build_run_overview

                    self._send_json(
                        build_run_overview(
                            run_path,
                            registry=registry,
                        ).model_dump(mode="json")
                    )
                elif route == "/api/validation":
                    if run_path is None:
                        raise ValueError(
                            "Start the review UI with --run-directory to "
                            "review validation results."
                        )
                    from app.video.validation import validation_state_for_run

                    self._send_json(validation_state_for_run(run_path))
                elif route.startswith("/api/validation/frames/"):
                    if run_path is None:
                        raise ValueError(
                            "Start the review UI with --run-directory to "
                            "view validation evidence."
                        )
                    from app.video.validation import evidence_image_for_sample

                    sample_id = unquote(
                        route.removeprefix("/api/validation/frames/")
                    )
                    image_path = evidence_image_for_sample(
                        run_path,
                        sample_id,
                    )
                    self._send_bytes(
                        image_path.read_bytes(),
                        mimetypes.guess_type(image_path.name)[0]
                        or "application/octet-stream",
                    )
                else:
                    self._send_error(404, "Not found.")
            except (OSError, ValueError, TypeError, KeyError) as exc:
                self._send_error(400, str(exc))

        def do_POST(self) -> None:
            if self._reject_untrusted_host():
                return
            parsed = urlsplit(self.path)
            route = parsed.path.rstrip("/")
            try:
                payload = self._read_json()
                if route == "/api/analyze":
                    asset_id = self._required_string(payload, "asset_id")
                    analyzer = create_vision_analyzer()
                    if analyzer is None:
                        raise ValueError(
                            "Visual analysis is disabled. Set "
                            "VISION_PROVIDER to a configured provider; "
                            "manual annotation remains available."
                        )
                    suggestions = service.suggest(
                        asset_id,
                        analyzer=analyzer,
                    )
                    self._send_json(
                        [item.model_dump(mode="json") for item in suggestions]
                    )
                elif route == "/api/compare":
                    first = self._asset_image(
                        self._required_string(payload, "first_asset_id"),
                        self._optional_int(payload, "first_version"),
                    )
                    second = self._asset_image(
                        self._required_string(payload, "second_asset_id"),
                        self._optional_int(payload, "second_version"),
                    )
                    if first.project_id != second.project_id:
                        raise ValueError(
                            "Compared assets must belong to one project."
                        )
                    analyzer = create_vision_analyzer()
                    if analyzer is None:
                        raise ValueError(
                            "Visual comparison is disabled. Set "
                            "VISION_PROVIDER to a configured provider."
                        )
                    objects = self._project_objects(first.project_id)
                    result = analyzer.compare_images(
                        first.file_location,
                        second.file_location,
                        objects,
                    )
                    self._send_json(result.model_dump(mode="json"))
                elif route == "/api/annotations":
                    annotation = service.add(payload)
                    self._send_json(annotation.model_dump(mode="json"))
                elif route == "/api/objects/merge":
                    result = registry.merge_objects(
                        self._required_string(payload, "project_id"),
                        self._required_string(payload, "source_object_id"),
                        self._required_string(payload, "target_object_id"),
                        reviewer=self._required_string(payload, "reviewer"),
                        reason=self._required_string(payload, "reason"),
                    )
                    self._send_json(result)
                elif route == "/api/objects/split":
                    new_object_data = payload.get("new_object")
                    if not isinstance(new_object_data, dict):
                        raise ValueError("new_object must be an object.")
                    annotation_ids = payload.get("annotation_ids")
                    if not isinstance(annotation_ids, list) or not all(
                        isinstance(item, str) for item in annotation_ids
                    ):
                        raise ValueError("annotation_ids must be a string list.")
                    new_object = RegisteredObject.model_validate(new_object_data)
                    result = registry.split_object(
                        self._required_string(payload, "project_id"),
                        self._required_string(payload, "source_object_id"),
                        new_object,
                        annotation_ids,
                        reviewer=self._required_string(payload, "reviewer"),
                        reason=self._required_string(payload, "reason"),
                    )
                    self._send_json(result.model_dump(mode="json"))
                elif route.startswith("/api/assets/") and route.endswith(
                    "/render"
                ):
                    asset_id = unquote(route.split("/")[3])
                    output_path = self._preview_path(asset_id)
                    preview = service.render(asset_id, output_path)
                    self._send_json({"preview_path": str(preview)})
                elif route.startswith("/api/annotations/"):
                    self._post_annotation_route(route, payload)
                elif route == "/api/validation/compare":
                    if run_path is None:
                        raise ValueError(
                            "Start the review UI with --run-directory to "
                            "compare validation evidence."
                        )
                    from app.video.validation import compare_validation_evidence

                    self._send_json(
                        compare_validation_evidence(
                            run_path,
                            self._required_string(
                                payload,
                                "first_sample_id",
                            ),
                            self._required_string(
                                payload,
                                "second_sample_id",
                            ),
                            registry=registry,
                        )
                    )
                elif route == "/api/workflow/final-approval":
                    if run_path is None:
                        raise ValueError(
                            "Start the review UI with --run-directory to "
                            "approve a production workflow."
                        )
                    manifest_path = run_path / "generation_manifest.json"
                    manifest = json.loads(
                        manifest_path.read_text(encoding="utf-8")
                    )
                    workflow = manifest.get("workflow", {})
                    workflow_id = (
                        workflow.get("workflow_id")
                        if isinstance(workflow, dict)
                        else None
                    )
                    if not isinstance(workflow_id, str):
                        raise ValueError(
                            "This run is not attached to a production workflow."
                        )
                    approve = payload.get("approve")
                    if not isinstance(approve, bool):
                        raise ValueError("approve must be a boolean.")
                    from app.workflow.orchestrator import WorkflowCoordinator

                    state = WorkflowCoordinator(
                        run_path.parent,
                        registry=registry,
                    ).approve_final(
                        workflow_id,
                        reviewer=self._required_string(payload, "reviewer"),
                        reason=self._required_string(payload, "reason"),
                        approve=approve,
                    )
                    self._send_json(state.model_dump(mode="json"))
                elif route.startswith("/api/validation/findings/"):
                    if run_path is None:
                        raise ValueError(
                            "Start the review UI with --run-directory to "
                            "review validation findings."
                        )
                    parts = route.split("/")
                    if len(parts) != 6:
                        raise ValueError("Unknown validation operation.")
                    finding_id = unquote(parts[4])
                    action = parts[5]
                    from app.video.validation import (
                        request_validation_regeneration,
                        review_validation_finding,
                    )

                    if action == "decision":
                        from app.video.validation_models import (
                            ValidationReviewEvent,
                        )

                        event = ValidationReviewEvent.model_validate(
                            {
                                "decision": payload.get("decision"),
                                "reviewer": payload.get("reviewer"),
                                "reason": payload.get("reason"),
                            }
                        )
                        self._send_json(
                            review_validation_finding(
                                run_path,
                                finding_id,
                                decision=event.decision,
                                reviewer=event.reviewer,
                                reason=event.reason,
                            )
                        )
                    elif action == "request-regeneration":
                        manifest = json.loads(
                            (run_path / "generation_manifest.json").read_text(
                                encoding="utf-8"
                            )
                        )
                        workflow = manifest.get("workflow", {})
                        workflow_id = (
                            workflow.get("workflow_id")
                            if isinstance(workflow, dict)
                            else None
                        )
                        if isinstance(workflow_id, str):
                            from app.workflow.orchestrator import (
                                WorkflowCoordinator,
                            )

                            result = WorkflowCoordinator(
                                run_path.parent,
                                registry=registry,
                            ).request_regeneration(
                                workflow_id,
                                finding_id,
                                reviewer=self._required_string(
                                    payload,
                                    "reviewer",
                                ),
                                reason=self._required_string(
                                    payload,
                                    "reason",
                                ),
                            )
                        else:
                            result = request_validation_regeneration(
                                run_path,
                                finding_id,
                                reviewer=self._required_string(
                                    payload,
                                    "reviewer",
                                ),
                                reason=self._required_string(payload, "reason"),
                            )
                        self._send_json(result)
                    else:
                        raise ValueError("Unknown validation operation.")
                else:
                    self._send_error(404, "Not found.")
            except (OSError, ValueError, TypeError, KeyError) as exc:
                self._send_error(400, str(exc))

        def _get_asset_route(self, route: str, query: dict[str, list[str]]) -> None:
            parts = route.split("/")
            if len(parts) != 5:
                raise ValueError("Unknown asset route.")
            asset_id = unquote(parts[3])
            operation = parts[4]
            asset = registry.get_asset(asset_id)
            if asset is None:
                raise ValueError(f"Unknown asset ID {asset_id!r}.")
            if operation == "annotations":
                self._send_json(
                    registry.search_annotations(
                        project_id=asset.project_id,
                        asset_id=asset_id,
                        asset_version=asset.version,
                    )
                )
                return
            if operation == "history":
                self._send_json(registry.asset_history(asset_id))
                return
            if operation != "image" or asset.file_location is None:
                raise ValueError(f"Image asset {asset_id!r} is unavailable.")
            kind = self._optional_query(query, "kind") or "original"
            if kind == "original":
                path = Path(asset.file_location)
            elif kind == "preview":
                path = service.render(asset_id, self._preview_path(asset_id))
            else:
                raise ValueError("Image kind must be original or preview.")
            self._send_bytes(
                path.read_bytes(),
                mimetypes.guess_type(path.name)[0]
                or "application/octet-stream",
            )

        def _get_annotation_route(self, route: str) -> None:
            parts = route.split("/")
            if len(parts) == 5 and parts[4] == "history":
                annotation_id = unquote(parts[3])
                self._send_json(
                    {
                        "versions": service.versions(annotation_id),
                        "audit": service.audit(annotation_id),
                    }
                )
                return
            raise ValueError("Unknown annotation route.")

        def _post_annotation_route(
            self,
            route: str,
            payload: dict[str, Any],
        ) -> None:
            parts = route.split("/")
            if len(parts) != 5:
                raise ValueError("Unknown annotation operation.")
            annotation_id = unquote(parts[3])
            action = parts[4]
            if action == "edit":
                self._send_json(
                    service.edit(
                        annotation_id,
                        self._required_mapping(payload, "updates"),
                    )
                )
            elif action == "approve":
                self._send_json(
                    service.approve(
                        annotation_id,
                        reviewer=self._optional_string(payload, "reviewer"),
                    )
                )
            elif action == "reject":
                self._send_json(
                    service.reject(
                        annotation_id,
                        reviewer=self._optional_string(payload, "reviewer"),
                    )
                )
            elif action == "link-object":
                self._send_json(
                    service.link_object(
                        annotation_id,
                        self._required_string(payload, "object_id"),
                        reviewer=self._optional_string(payload, "reviewer"),
                    )
                )
            elif action == "create-object":
                created = service.create_object_for_annotation(
                    annotation_id,
                    object_id=self._required_string(payload, "object_id"),
                    name=self._optional_string(payload, "name"),
                    reviewer=self._optional_string(payload, "reviewer"),
                )
                self._send_json(created.model_dump(mode="json"))
            else:
                raise ValueError("Unknown annotation operation.")

        def _asset_image(
            self,
            asset_id: str,
            version: int | None = None,
        ) -> AssetVersion:
            asset = registry.get_asset(asset_id)
            if version is not None:
                asset = next(
                    (
                        AssetVersion.model_validate(item)
                        for item in registry.asset_history(asset_id)
                        if item.get("version") == version
                    ),
                    None,
                )
            if (
                asset is None
                or asset.file_location is None
                or asset.asset_type
                not in {"reference_image", "generated_image"}
            ):
                raise ValueError(f"Image asset {asset_id!r} is unavailable.")
            if not Path(asset.file_location).is_file():
                raise FileNotFoundError(asset.file_location)
            return asset

        def _project_objects(self, project_id: str) -> list[RegisteredObject]:
            return [
                RegisteredObject.model_validate(item)
                for item in registry.search_objects(project_id=project_id)
            ]

        def _preview_path(self, asset_id: str) -> Path:
            directory = registry.path.parent / ".annotation_previews"
            filename = hashlib.sha256(asset_id.encode("utf-8")).hexdigest()
            return directory / f"{filename}.png"

        def _read_json(self) -> dict[str, Any]:
            try:
                size = int(self.headers.get("Content-Length", "0"))
            except ValueError as exc:
                raise ValueError("Invalid Content-Length header.") from exc
            if size <= 0 or size > _MAX_REQUEST_BYTES:
                raise ValueError(
                    f"Request body must be between 1 and "
                    f"{_MAX_REQUEST_BYTES} bytes."
                )
            try:
                payload = json.loads(self.rfile.read(size))
            except json.JSONDecodeError as exc:
                raise ValueError("Request body must be valid JSON.") from exc
            if not isinstance(payload, dict):
                raise ValueError("Request body must be a JSON object.")
            return payload

        @staticmethod
        def _required_query(
            query: dict[str, list[str]],
            key: str,
        ) -> str:
            values = query.get(key, [])
            if not values or not values[0].strip():
                raise ValueError(f"Query parameter {key!r} is required.")
            return values[0]

        @staticmethod
        def _optional_query(
            query: dict[str, list[str]],
            key: str,
        ) -> str | None:
            values = query.get(key, [])
            return values[0] if values else None

        @staticmethod
        def _required_string(payload: dict[str, Any], key: str) -> str:
            value = payload.get(key)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{key} must be a non-empty string.")
            return value.strip()

        @staticmethod
        def _optional_string(
            payload: dict[str, Any],
            key: str,
        ) -> str | None:
            value = payload.get(key)
            if value is None:
                return None
            if not isinstance(value, str):
                raise ValueError(f"{key} must be a string.")
            return value.strip() or None

        @staticmethod
        def _optional_int(payload: dict[str, Any], key: str) -> int | None:
            value = payload.get(key)
            if value is None:
                return None
            if not isinstance(value, int) or isinstance(value, bool):
                raise ValueError(f"{key} must be an integer.")
            return value

        @staticmethod
        def _required_mapping(
            payload: dict[str, Any],
            key: str,
        ) -> dict[str, Any]:
            value = payload.get(key)
            if not isinstance(value, dict):
                raise ValueError(f"{key} must be an object.")
            return value

        def _send_json(self, value: Any, status: int = 200) -> None:
            body = json.dumps(
                _jsonable(value),
                ensure_ascii=False,
                separators=(",", ":"),
            ).encode("utf-8")
            self._send_bytes(body, "application/json; charset=utf-8", status)

        def _send_error(self, status: int, message: str) -> None:
            self._send_json({"error": message}, status)

        def _reject_untrusted_host(self) -> bool:
            allowed_hosts = getattr(self.server, "allowed_hosts", None)
            if allowed_hosts is None:
                return False
            host_header = self.headers.get("Host", "")
            hostname = urlsplit(f"//{host_header}").hostname
            if hostname in allowed_hosts:
                return False
            self._send_error(403, "Untrusted Host header.")
            return True

        def _send_bytes(
            self,
            body: bytes,
            content_type: str,
            status: int = 200,
        ) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: Any) -> None:
            del format, args

    return ReviewHandler


def serve_review_ui(
    registry: AssetRegistry,
    *,
    host: str = "127.0.0.1",
    port: int = 8765,
    allow_remote: bool = False,
    run_directory: str | Path | None = None,
) -> None:
    if host not in _LOOPBACK_HOSTS and not allow_remote:
        raise ValueError(
            "The review UI binds to loopback by default. Use "
            "--allow-remote only on a trusted network."
        )
    if not 0 <= port <= 65535:
        raise ValueError("Review UI port must be between 0 and 65535.")
    resolved_run_directory = (
        Path(run_directory).expanduser().resolve()
        if run_directory is not None
        else None
    )
    if (
        resolved_run_directory is not None
        and not (
            resolved_run_directory / "generation_manifest.json"
        ).is_file()
    ):
        raise FileNotFoundError(
            "Validation run manifest was not found in "
            f"{resolved_run_directory}."
        )
    service = AnnotationService(registry)
    server = ThreadingHTTPServer(
        (host, port),
        create_review_handler(
            registry,
            service,
            run_directory=resolved_run_directory,
        ),
    )
    server.allowed_hosts = None if allow_remote else _LOOPBACK_HOSTS
    print(f"Annotation review UI: http://{host}:{server.server_port}/")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


__all__ = [
    "create_review_handler",
    "serve_review_ui",
]
