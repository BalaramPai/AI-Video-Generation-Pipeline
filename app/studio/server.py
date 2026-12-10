"""HTTP API and static UI for the production studio (standard library only)."""
from __future__ import annotations

import json
import logging
import mimetypes
import queue
import re
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable
from urllib.parse import parse_qs, unquote, urlsplit

from app.studio.errors import StudioError
from app.studio.service import MAX_REFERENCE_BYTES, StudioService
from app.studio.storyboard_service import MAX_STORYBOARD_BYTES


logger = logging.getLogger("app.studio.server")

WEB_ROOT = Path(__file__).with_name("web")
MAX_JSON_BYTES = 1024 * 1024
_LOOPBACK = {"127.0.0.1", "localhost", "::1"}
_ID = r"([A-Za-z0-9_\-]{1,64})"
_STATIC_TYPES = {
    ".js": "text/javascript; charset=utf-8",
    ".mjs": "text/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".html": "text/html; charset=utf-8",
    ".svg": "image/svg+xml",
}

Handler = Callable[["_Request"], None]


class _Request:
    def __init__(
        self,
        handler: "StudioHandler",
        match: re.Match[str],
        query: dict[str, list[str]],
    ) -> None:
        self.handler = handler
        self.match = match
        self.query = query

    def group(self, index: int) -> str:
        return self.match.group(index)

    def param(self, name: str, default: str | None = None) -> str | None:
        values = self.query.get(name)
        return values[0] if values else default

    def json_body(self) -> dict[str, Any]:
        raw = self.handler.read_body(MAX_JSON_BYTES)
        if not raw:
            return {}
        self.handler.require_content_type("application/json")
        try:
            value = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise StudioError(
                "invalid_json", f"The request body is not valid JSON: {exc}"
            ) from exc
        if not isinstance(value, dict):
            raise StudioError(
                "invalid_json", "The request body must be a JSON object."
            )
        return value

    def send(self, payload: Any, status: int = 200) -> None:
        self.handler.send_json(payload, status)


def build_server(
    service: StudioService,
    host: str = "127.0.0.1",
    port: int = 8765,
) -> ThreadingHTTPServer:
    routes = _routes(service)
    allowed_hosts = set(_LOOPBACK) | {host}

    class StudioHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        server_version = "AIVideoStudio/1.0"

        # -- plumbing ---------------------------------------------------

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            logger.info("%s %s", self.address_string(), format % args)

        def send_json(self, payload: Any, status: int = 200) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(body)

        def read_body(self, limit: int) -> bytes:
            length_text = self.headers.get("Content-Length")
            if length_text is None:
                return b""
            try:
                length = int(length_text)
            except ValueError as exc:
                raise StudioError("bad_request", "Invalid Content-Length.") from exc
            if length < 0:
                raise StudioError("bad_request", "Invalid Content-Length.")
            if length > limit:
                # Drain (bounded) so the client reliably receives the 413.
                remaining = min(length, 64 * 1024 * 1024)
                while remaining > 0:
                    chunk = self.rfile.read(min(65536, remaining))
                    if not chunk:
                        break
                    remaining -= len(chunk)
                self.close_connection = True
                raise StudioError(
                    "payload_too_large",
                    f"The request body exceeds {limit // (1024 * 1024) or 1} MB.",
                    status=413,
                )
            self._body_consumed = True
            return self.rfile.read(length) if length else b""

        def _discard_unread_body(self) -> None:
            """Keep-alive safety: a handler that ignores its request body must
            not leave it on the socket, or it is parsed as the next request."""
            if getattr(self, "_body_consumed", False):
                return
            try:
                length = int(self.headers.get("Content-Length") or 0)
            except ValueError:
                length = 0
            if length <= 0:
                return
            if length > MAX_JSON_BYTES:
                self.close_connection = True
                return
            try:
                self.rfile.read(length)
            except OSError:
                self.close_connection = True

        def require_content_type(self, expected: str) -> None:
            actual = (self.headers.get("Content-Type") or "").split(";")[0].strip().lower()
            if actual != expected:
                raise StudioError(
                    "unsupported_media_type",
                    f"Content-Type must be {expected}.",
                    status=415,
                )

        def _check_host(self) -> None:
            header = (self.headers.get("Host") or "").strip()
            name = header.rsplit(":", 1)[0] if not header.endswith("]") else header
            name = name.strip("[]")
            if name not in allowed_hosts:
                raise StudioError(
                    "forbidden_host", "Untrusted Host header.", status=403
                )

        def _check_origin(self) -> None:
            origin = self.headers.get("Origin")
            if not origin:
                return
            netloc = urlsplit(origin).netloc
            if netloc != (self.headers.get("Host") or ""):
                raise StudioError(
                    "forbidden_origin",
                    "Cross-origin requests are not allowed.",
                    status=403,
                )

        # -- dispatch ----------------------------------------------------

        def _dispatch(self, method: str) -> None:
            self._body_consumed = False
            try:
                self._dispatch_inner(method)
            finally:
                self._discard_unread_body()

        def _dispatch_inner(self, method: str) -> None:
            try:
                self._check_host()
                parsed = urlsplit(self.path)
                path = parsed.path
                if method != "GET":
                    self._check_origin()
                if method == "GET" and not path.startswith("/api/"):
                    self._serve_static(path)
                    return
                query = parse_qs(parsed.query)
                for route_method, pattern, handler in routes:
                    if route_method != method:
                        continue
                    match = pattern.fullmatch(path)
                    if match:
                        handler(_Request(self, match, query))
                        return
                raise StudioError("not_found", "Unknown endpoint.", status=404)
            except StudioError as exc:
                self._send_error_payload(exc)
            except (BrokenPipeError, ConnectionResetError):
                self.close_connection = True
            except Exception:  # noqa: BLE001
                logger.exception("Unhandled error for %s %s", method, self.path)
                self._send_error_payload(
                    StudioError(
                        "internal_error",
                        "An unexpected error occurred; see the studio log.",
                        status=500,
                    )
                )

        def _send_error_payload(self, exc: StudioError) -> None:
            try:
                self.send_json(exc.to_payload(), exc.status)
            except (BrokenPipeError, ConnectionResetError):
                self.close_connection = True

        def do_GET(self) -> None:  # noqa: N802
            self._dispatch("GET")

        def do_POST(self) -> None:  # noqa: N802
            self._dispatch("POST")

        def do_PUT(self) -> None:  # noqa: N802
            self._dispatch("PUT")

        def do_PATCH(self) -> None:  # noqa: N802
            self._dispatch("PATCH")

        def do_DELETE(self) -> None:  # noqa: N802
            self._dispatch("DELETE")

        # -- static files / media ----------------------------------------

        def _serve_static(self, path: str) -> None:
            relative = "index.html" if path in {"", "/"} else unquote(path.lstrip("/"))
            if relative.startswith("static/"):
                relative = relative[len("static/"):]
            target = (WEB_ROOT / relative).resolve()
            if (
                WEB_ROOT.resolve() not in target.parents
                or not target.is_file()
                or "tests" in target.relative_to(WEB_ROOT.resolve()).parts
            ):
                raise StudioError("not_found", "Not found.", status=404)
            body = target.read_bytes()
            self.send_response(200)
            self.send_header(
                "Content-Type",
                _STATIC_TYPES.get(
                    target.suffix, mimetypes.guess_type(target.name)[0] or "application/octet-stream"
                ),
            )
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-cache")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(body)

        def send_file(self, path: Path, content_type: str | None = None,
                      download_name: str | None = None) -> None:
            size = path.stat().st_size
            content_type = content_type or (
                mimetypes.guess_type(path.name)[0] or "application/octet-stream"
            )
            start, end, status = 0, size - 1, 200
            range_header = self.headers.get("Range")
            if range_header:
                match = re.fullmatch(r"bytes=(\d*)-(\d*)", range_header.strip())
                if not match or (not match.group(1) and not match.group(2)):
                    self.send_response(416)
                    self.send_header("Content-Range", f"bytes */{size}")
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                if match.group(1):
                    start = int(match.group(1))
                    if match.group(2):
                        end = min(int(match.group(2)), size - 1)
                else:
                    start = max(size - int(match.group(2)), 0)
                if start > end or start >= size:
                    self.send_response(416)
                    self.send_header("Content-Range", f"bytes */{size}")
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                status = 206
            length = end - start + 1
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(length))
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Cache-Control", "private, max-age=0, must-revalidate")
            if status == 206:
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            if download_name:
                self.send_header(
                    "Content-Disposition", f'attachment; filename="{download_name}"'
                )
            self.end_headers()
            try:
                with path.open("rb") as handle:
                    handle.seek(start)
                    remaining = length
                    while remaining > 0:
                        chunk = handle.read(min(65536, remaining))
                        if not chunk:
                            break
                        self.wfile.write(chunk)
                        remaining -= len(chunk)
            except (BrokenPipeError, ConnectionResetError):
                self.close_connection = True

        def stream_events(self, project_id: str | None, after_id: int) -> None:
            channel, entry = service.events.subscribe(project_id, after_id)
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True
            try:
                self.wfile.write(b"retry: 2000\n\n")
                self.wfile.flush()
                while not server_state["stopping"].is_set():
                    try:
                        event = channel.get(timeout=10)
                        payload = json.dumps(event, ensure_ascii=False)
                        self.wfile.write(
                            f"id: {event['id']}\nevent: {event['type']}\n"
                            f"data: {payload}\n\n".encode("utf-8")
                        )
                    except queue.Empty:
                        self.wfile.write(b": keepalive\n\n")
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, OSError):
                pass
            finally:
                service.events.unsubscribe(entry)

    server_state = {"stopping": threading.Event()}

    class Server(ThreadingHTTPServer):
        daemon_threads = True
        allow_reuse_address = True

        def shutdown(self) -> None:  # type: ignore[override]
            server_state["stopping"].set()
            super().shutdown()

    return Server((host, port), StudioHandler)


def _routes(service: StudioService) -> list[tuple[str, re.Pattern[str], Handler]]:
    table: list[tuple[str, re.Pattern[str], Handler]] = []

    def route(method: str, pattern: str):
        compiled = re.compile(pattern)

        def decorator(function: Handler) -> Handler:
            table.append((method, compiled, function))
            return function

        return decorator

    P = rf"/api/projects/{_ID}"
    C = rf"{P}/clips/{_ID}"
    G = rf"{C}/generations/{_ID}"

    @route("GET", r"/api/health")
    def health(req: _Request) -> None:
        req.send({"status": "ok", "mock_mode": service.config.mock_providers})

    @route("GET", r"/api/projects")
    def list_projects(req: _Request) -> None:
        req.send({"projects": service.list_projects()})

    @route("POST", r"/api/projects")
    def create_project(req: _Request) -> None:
        req.send(service.create_project(str(req.json_body().get("name", ""))), 201)

    @route("GET", P)
    def get_project(req: _Request) -> None:
        req.send(service.get_project(req.group(1)))

    @route("PATCH", P)
    def rename_project(req: _Request) -> None:
        req.send(
            service.rename_project(req.group(1), str(req.json_body().get("name", "")))
        )

    @route("POST", r"/api/storyboards/validate")
    def validate_only(req: _Request) -> None:
        req.handler.require_content_type("application/json")
        data = req.handler.read_body(MAX_STORYBOARD_BYTES + 1024)
        req.send(service.validate_storyboard(data))

    @route("POST", rf"{P}/storyboard")
    def upload_storyboard(req: _Request) -> None:
        req.handler.require_content_type("application/json")
        data = req.handler.read_body(MAX_STORYBOARD_BYTES + 1024)
        req.send(
            service.upload_storyboard(
                req.group(1), data, req.param("filename") or "storyboard.json"
            ),
            201,
        )

    @route("GET", rf"{P}/storyboard")
    def storyboard_detail(req: _Request) -> None:
        req.send(service.storyboard_detail(req.group(1)))

    @route("GET", rf"{P}/storyboard/original")
    def storyboard_original(req: _Request) -> None:
        data = service.original_storyboard_bytes(req.group(1))
        req.handler.send_response(200)
        req.handler.send_header("Content-Type", "application/json")
        req.handler.send_header("Content-Length", str(len(data)))
        req.handler.send_header(
            "Content-Disposition", 'attachment; filename="storyboard.original.json"'
        )
        req.handler.end_headers()
        req.handler.wfile.write(data)

    @route("GET", rf"{P}/storyboard/working")
    def storyboard_working(req: _Request) -> None:
        data = service.working_storyboard_json(req.group(1)).encode("utf-8")
        req.handler.send_response(200)
        req.handler.send_header("Content-Type", "application/json")
        req.handler.send_header("Content-Length", str(len(data)))
        req.handler.send_header(
            "Content-Disposition", 'attachment; filename="storyboard.working.json"'
        )
        req.handler.end_headers()
        req.handler.wfile.write(data)

    @route("POST", rf"{P}/breakdown/revert")
    def revert_breakdown(req: _Request) -> None:
        req.send(service.revert_breakdown(req.group(1)))

    @route("POST", rf"{P}/breakdown/reorder")
    def reorder(req: _Request) -> None:
        order = req.json_body().get("order")
        if not isinstance(order, list) or not all(isinstance(i, str) for i in order):
            raise StudioError("invalid_order", "order must be a list of clip IDs.", status=422)
        req.send(service.reorder_clips(req.group(1), order))

    @route("POST", rf"{P}/breakdown/merge")
    def merge(req: _Request) -> None:
        body = req.json_body()
        first, second = body.get("first"), body.get("second")
        if not isinstance(first, str) or not isinstance(second, str):
            raise StudioError("invalid_merge", "first and second clip IDs are required.", status=422)
        req.send(service.merge_clips(req.group(1), first, second))

    @route("PATCH", C)
    def update_clip(req: _Request) -> None:
        req.send(service.update_clip(req.group(1), req.group(2), req.json_body()))

    @route("POST", rf"{C}/split")
    def split(req: _Request) -> None:
        req.send(
            service.split_clip(
                req.group(1), req.group(2), req.json_body().get("at_seconds")
            )
        )

    @route("POST", rf"{C}/revert")
    def revert_clip(req: _Request) -> None:
        req.send(service.revert_clip(req.group(1), req.group(2)))

    @route("POST", rf"{C}/backend")
    def set_backend(req: _Request) -> None:
        body = req.json_body()
        backend_id = body.get("backend_id")
        req.send(
            service.set_backend(
                req.group(1),
                req.group(2),
                str(body.get("mode", "")),
                backend_id if isinstance(backend_id, str) else None,
                model_id=(
                    body.get("model_id")
                    if isinstance(body.get("model_id"), str)
                    else None
                ),
            )
        )

    @route("PUT", rf"{C}/video-prompt")
    def set_video_prompt(req: _Request) -> None:
        body = req.json_body()
        text = body.get("text")
        req.send(
            service.set_video_prompt(
                req.group(1), req.group(2), text if isinstance(text, str) else None
            )
        )

    @route("POST", rf"{C}/direction")
    def refine_direction(req: _Request) -> None:
        body = req.json_body()
        text = body.get("text")
        req.send(
            service.refine_direction(
                req.group(1),
                req.group(2),
                text if isinstance(text, str) else None,
                reset=bool(body.get("reset")),
            )
        )

    @route("GET", rf"{C}/options")
    def options(req: _Request) -> None:
        req.send(service.clip_options(req.group(1), req.group(2)))

    @route("PUT", rf"{C}/reference")
    def put_reference(req: _Request) -> None:
        content_type = (req.handler.headers.get("Content-Type") or "").split(";")[0].strip().lower()
        if content_type not in {"image/png", "image/jpeg", "image/webp"}:
            raise StudioError(
                "unsupported_media_type",
                "Content-Type must be image/png, image/jpeg or image/webp.",
                status=415,
            )
        data = req.handler.read_body(MAX_REFERENCE_BYTES + 1024)
        req.send(
            service.set_reference(
                req.group(1), req.group(2), data, req.param("filename") or "reference"
            )
        )

    @route("DELETE", rf"{C}/reference")
    def delete_reference(req: _Request) -> None:
        req.send(service.clear_reference(req.group(1), req.group(2)))

    @route("GET", rf"{C}/reference")
    def get_reference(req: _Request) -> None:
        req.handler.send_file(service.reference_artifact(req.group(1), req.group(2)))

    @route("POST", rf"{C}/generate")
    def generate(req: _Request) -> None:
        body = req.json_body()
        request_id = body.get("request_id")
        req.send(
            service.generate(
                req.group(1),
                req.group(2),
                request_id=request_id if isinstance(request_id, str) and len(request_id) <= 64 else None,
                confirm_paid=body.get("confirm_paid") is True,
                confirm_reopen=body.get("confirm_reopen") is True,
                acknowledge_first_frame=body.get("acknowledge_first_frame") is True,
                confirm_repeat=body.get("confirm_repeat") is True,
            ),
            202,
        )

    @route("PUT", rf"{P}/audio/(music|voiceover)")
    def put_audio(req: _Request) -> None:
        content_type = (req.handler.headers.get("Content-Type") or "").split(";")[0].strip().lower()
        from app.studio.audio import MAX_AUDIO_BYTES

        data = req.handler.read_body(MAX_AUDIO_BYTES + 1024)
        req.send(service.upload_audio(
            req.group(1), req.group(2), data, req.param("filename") or req.group(2), content_type
        ))

    @route("DELETE", rf"{P}/audio/(music|voiceover)")
    def delete_audio(req: _Request) -> None:
        req.send(service.remove_audio(req.group(1), req.group(2)))

    @route("PATCH", rf"{P}/audio")
    def patch_audio(req: _Request) -> None:
        req.send(service.set_audio_settings(req.group(1), req.json_body()))

    @route("POST", rf"{G}/quality")
    def reanalyse(req: _Request) -> None:
        req.send(service.reanalyse(req.group(1), req.group(2), req.group(3)))

    @route("GET", rf"{P}/continuity")
    def continuity(req: _Request) -> None:
        req.send(service.continuity_report(req.group(1)))

    @route("POST", rf"{G}/approve")
    def approve(req: _Request) -> None:
        req.send(
            service.approve(
                req.group(1), req.group(2), req.group(3),
                str(req.json_body().get("note", ""))[:500],
            )
        )

    @route("POST", rf"{G}/reject")
    def reject(req: _Request) -> None:
        req.send(
            service.reject(
                req.group(1), req.group(2), req.group(3),
                str(req.json_body().get("note", ""))[:500],
            )
        )

    @route("POST", rf"{G}/cancel")
    def cancel(req: _Request) -> None:
        req.send(service.cancel_generation(req.group(1), req.group(2), req.group(3)))

    @route("POST", rf"{G}/resume")
    def resume(req: _Request) -> None:
        req.send(
            service.resume_generation(
                req.group(1), req.group(2), req.group(3),
                confirm_paid=req.json_body().get("confirm_paid") is True,
            ),
            202,
        )

    @route("GET", rf"{G}/video")
    def generation_video(req: _Request) -> None:
        path = service.generation_artifact(
            req.group(1), req.group(2), req.group(3), "video"
        )
        req.handler.send_file(path, "video/mp4")

    @route("GET", rf"{G}/thumbnail")
    def generation_thumbnail(req: _Request) -> None:
        path = service.generation_artifact(
            req.group(1), req.group(2), req.group(3), "thumbnail"
        )
        req.handler.send_file(path, "image/jpeg")

    @route("POST", rf"{C}/reopen")
    def reopen(req: _Request) -> None:
        req.send(service.reopen(req.group(1), req.group(2)))

    @route("POST", rf"{C}/dismiss-flags")
    def dismiss(req: _Request) -> None:
        req.send(service.dismiss_flags(req.group(1), req.group(2)))

    @route("POST", rf"{P}/compile")
    def compile_project(req: _Request) -> None:
        request_id = req.json_body().get("request_id")
        req.send(
            service.compile(
                req.group(1),
                request_id=request_id if isinstance(request_id, str) else None,
            ),
            202,
        )

    @route("GET", rf"{P}/compilations/{_ID}/video")
    def compilation_video(req: _Request) -> None:
        path = service.compilation_artifact(req.group(1), req.group(2))
        req.handler.send_file(path, "video/mp4")

    # -- image-first reference stage ------------------------------------
    R = rf"{P}/references"
    S = rf"{R}/{_ID}"

    @route("GET", R)
    def references(req: _Request) -> None:
        req.send(service.references.view(req.group(1), req.param("provider")))

    @route("POST", rf"{R}/prepare")
    def prepare_references(req: _Request) -> None:
        req.send(service.references.prepare(req.group(1)))

    def _generate_refs(req: _Request, slot_ids: list[str] | None) -> None:
        body = req.json_body()
        request_id = body.get("request_id")
        provider = body.get("provider")
        prompt = body.get("prompt")
        negative = body.get("negative_prompt")
        req.send(
            service.references.generate(
                req.group(1),
                slot_ids,
                provider_id=provider if isinstance(provider, str) else None,
                confirm_paid=body.get("confirm_paid") is True,
                request_id=(
                    request_id
                    if isinstance(request_id, str) and len(request_id) <= 64
                    else None
                ),
                prompt=prompt if isinstance(prompt, str) else None,
                negative_prompt=negative if isinstance(negative, str) else None,
                include_optional=body.get("include_optional") is True,
            ),
            202,
        )

    @route("POST", rf"{R}/generate")
    def generate_references(req: _Request) -> None:
        _generate_refs(req, None)

    @route("POST", rf"{S}/generate")
    def generate_reference(req: _Request) -> None:
        _generate_refs(req, [req.group(2)])

    @route("PATCH", S)
    def patch_reference_slot(req: _Request) -> None:
        req.send(
            service.references.update_slot(req.group(1), req.group(2), req.json_body())
        )

    @route("POST", rf"{S}/skip")
    def skip_reference(req: _Request) -> None:
        body = req.json_body()
        req.send(
            service.references.set_skipped(
                req.group(1),
                req.group(2),
                body.get("skipped", True) is not False,
                str(body.get("reason", ""))[:300],
            )
        )

    @route("PUT", rf"{S}/upload")
    def upload_reference_version(req: _Request) -> None:
        content_type = (req.handler.headers.get("Content-Type") or "").split(";")[0].strip().lower()
        if content_type not in {"image/png", "image/jpeg", "image/webp"}:
            raise StudioError(
                "unsupported_media_type",
                "Content-Type must be image/png, image/jpeg or image/webp.",
                status=415,
            )
        data = req.handler.read_body(MAX_REFERENCE_BYTES + 1024)
        req.send(
            service.references.upload(
                req.group(1), req.group(2), data, req.param("filename") or "upload"
            )
        )

    @route("POST", rf"{S}/versions/{_ID}/approve")
    def approve_reference(req: _Request) -> None:
        req.send(
            service.references.approve(req.group(1), req.group(2), req.group(3))
        )

    @route("POST", rf"{S}/versions/{_ID}/cancel")
    def cancel_reference(req: _Request) -> None:
        req.send(service.references.cancel(req.group(1), req.group(2), req.group(3)))

    @route("POST", rf"{S}/use-previous-end-frame")
    def chain_reference(req: _Request) -> None:
        req.send(service.references.use_previous_end_frame(req.group(1), req.group(2)))

    @route("POST", rf"{S}/unapprove")
    def unapprove_reference(req: _Request) -> None:
        req.send(service.references.unapprove(req.group(1), req.group(2)))

    @route("GET", rf"{S}/versions/{_ID}/image")
    def reference_image(req: _Request) -> None:
        req.handler.send_file(
            service.references.artifact(req.group(1), req.group(2), req.group(3))
        )

    @route("GET", r"/api/events")
    def events(req: _Request) -> None:
        project_id = req.param("project_id")
        if project_id:
            service.store.validate_project_id(project_id)
        try:
            after = int(req.handler.headers.get("Last-Event-ID") or req.param("after") or 0)
        except ValueError:
            after = 0
        req.handler.stream_events(project_id, after)

    return table
