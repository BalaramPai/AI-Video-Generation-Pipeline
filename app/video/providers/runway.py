import base64
import hashlib
import json
import logging
import mimetypes
import random
import shutil
import time
from contextlib import nullcontext
from decimal import Decimal, InvalidOperation
from pathlib import Path
from threading import Event
from typing import Any, Sequence
from urllib.parse import quote, urljoin, urlsplit

import httpx

from app.video.providers.base import (
    VideoGenerationCancelled,
    VideoGenerationProvider,
    VideoGenerationResult,
    VideoGenerationTimeout,
    VideoProviderCapabilities,
    VideoProviderError,
)


from app.video.providers.runway_models import RUNWAY_VIDEO_MODELS, get_model

logger = logging.getLogger(__name__)

RUNWAY_API_BASE = "https://api.dev.runwayml.com"
RUNWAY_API_VERSION = "2024-11-06"
RUNWAY_PROMPT_MAX_CHARACTERS = 1000
# Per-model contracts live in runway_models; these tables are derived from it
# for existing callers.
_RUNWAY_MODELS = {
    model_id: (spec.duration_min, spec.duration_max)
    for model_id, spec in RUNWAY_VIDEO_MODELS.items()
}
RUNWAY_MODEL_PROMPT_MAX_CHARACTERS = {
    model_id: spec.prompt_max for model_id, spec in RUNWAY_VIDEO_MODELS.items()
}
_GEN45_RATIOS = {
    "16:9": "1280:720",
    "9:16": "720:1280",
    "4:3": "1104:832",
    "3:4": "832:1104",
    "1:1": "960:960",
    "21:9": "1584:672",
}
_GROK_RATIOS = ("1:1", "16:9", "9:16", "4:3", "3:4", "3:2", "2:3")
_ALLOWED_IMAGE_TYPES = {"image/jpeg", "image/png", "image/webp"}
_MAX_DATA_URI_BYTES = 5 * 1024 * 1024
_TERMINAL_FAILURE_STATES = {"FAILED", "CANCELLED", "CANCELED"}


def _utf16_length(value: str) -> int:
    return len(value.encode("utf-16-le")) // 2


def _fit_runway_prompt(prompt: str, model: str = "gen4.5") -> str:
    normalized = " ".join(prompt.split())
    character_count = _utf16_length(normalized)
    maximum_characters = RUNWAY_MODEL_PROMPT_MAX_CHARACTERS.get(model)
    if maximum_characters is None:
        raise ValueError(f"Unsupported Runway prompt model: {model!r}.")
    if character_count > maximum_characters:
        raise ValueError(
            f"Runway prompt is {character_count} UTF-16 characters; the "
            f"maximum for {model} is {maximum_characters}. Prompt text will "
            "not be truncated by the provider adapter."
        )
    return normalized


def _credit_value(value: object) -> int | float | None:
    if not isinstance(value, dict):
        return None
    credits = value.get("credits")
    if isinstance(credits, bool) or not isinstance(credits, (int, float)):
        return None
    return credits


def _image_data_uri(image_path: Path) -> str:
    path = Path(image_path)
    if not path.is_file():
        raise FileNotFoundError(f"Runway image input not found: {path}")

    mime_type, _ = mimetypes.guess_type(path.name)
    if mime_type not in _ALLOWED_IMAGE_TYPES:
        raise ValueError(
            f"Unsupported image format for Runway: {path.suffix or 'unknown'}"
        )

    data_uri = (
        f"data:{mime_type};base64,"
        f"{base64.b64encode(path.read_bytes()).decode('ascii')}"
    )
    if len(data_uri.encode("utf-8")) > _MAX_DATA_URI_BYTES:
        raise ValueError("Runway image data URI exceeds the 5 MiB input limit.")
    return data_uri


class RunwayVideoGenerationProvider(VideoGenerationProvider):
    name = "runway"
    capabilities = VideoProviderCapabilities(
        text_to_video=False,
        image_to_video=True,
        reference_images=False,
        first_frame=True,
        last_frame=False,
        video_extension=False,
        supported_aspect_ratios=tuple(_GEN45_RATIOS),
    )

    def __init__(
        self,
        *,
        api_secret: str | None,
        model: str = "gen4.5",
        poll_interval_seconds: float = 5,
        timeout_seconds: float = 900,
        client: httpx.Client | None = None,
        api_base: str = RUNWAY_API_BASE,
    ) -> None:
        if not api_secret or not api_secret.strip():
            raise ValueError(
                "RUNWAYML_API_SECRET is required when VIDEO_PROVIDER=runway."
            )
        if model not in _RUNWAY_MODELS:
            allowed = ", ".join(_RUNWAY_MODELS)
            raise ValueError(
                f"Unsupported RUNWAY_MODEL={model!r}. Choose one of: {allowed}."
            )
        if poll_interval_seconds < 0:
            raise ValueError(
                "RUNWAY_POLL_INTERVAL_SECONDS must not be negative."
            )
        if timeout_seconds <= 0:
            raise ValueError("RUNWAY_TIMEOUT_SECONDS must be greater than zero.")

        self._api_secret = api_secret.strip()
        self._model = model
        self._poll_interval_seconds = poll_interval_seconds
        self._timeout_seconds = timeout_seconds
        self._client = client
        self._api_base = api_base.rstrip("/")
        self.capabilities = VideoProviderCapabilities(
            text_to_video=False,
            image_to_video=True,
            reference_images=False,
            first_frame=True,
            last_frame=get_model(model).accepts_last_frame,
            video_extension=False,
            supported_aspect_ratios=get_model(model).supported_aspect_ratios,
            minimum_duration_seconds=1,
            maximum_duration_seconds=_RUNWAY_MODELS[model][1],
            supported_output_formats=(".mp4",),
        )

    def generate_video(
        self,
        *,
        prompt: str,
        output_path: Path,
        duration_seconds: int | float | str | None = None,
        first_frame: Path | None = None,
        last_frame: Path | None = None,
        reference_images: Sequence[Path] = (),
        aspect_ratio: str = "16:9",
        cancel_event: Event | None = None,
    ) -> VideoGenerationResult:
        if not prompt.strip():
            raise ValueError("Video prompt must not be empty.")
        if first_frame is None:
            raise ValueError(
                "Runway image-to-video generation requires a first frame."
            )
        if last_frame is not None and not get_model(self._model).accepts_last_frame:
            raise ValueError(
                f"Runway model {self._model!r} does not accept a last frame; "
                "choose a model that does or remove the end-frame image."
            )
        if reference_images:
            raise ValueError(
                "Runway image-to-video does not support separate reference "
                "images; pass the continuity-adjusted first frame instead."
            )

        requested_duration = self._normalize_duration(duration_seconds)
        spec = get_model(self._model)
        minimum, maximum = spec.duration_min, spec.duration_max
        if requested_duration > maximum:
            raise ValueError(
                f"RUNWAY_MODEL={self._model!r} supports scene durations from "
                f"{minimum} to {maximum} seconds; received "
                f"{requested_duration}. Split longer projects into scenes."
            )
        generation_duration = spec.generation_duration(requested_duration)
        if aspect_ratio not in self.capabilities.supported_aspect_ratios:
            raise ValueError(
                f"RUNWAY_MODEL={self._model!r} does not support aspect ratio "
                f"{aspect_ratio!r} for image-to-video."
            )

        output = Path(output_path)
        output.parent.mkdir(parents=True, exist_ok=True)
        task_state_path = output.with_name(
            f"{output.stem}.runway-task.json"
        )
        input_snapshot_path = output.with_name(
            f"{output.stem}.runway-input{Path(first_frame).suffix}"
        )
        request_fingerprint = self._request_fingerprint(
            prompt=prompt,
            duration_seconds=requested_duration,
            aspect_ratio=aspect_ratio,
            last_frame=last_frame,
        )
        saved_task = self._load_saved_task(
            task_state_path,
            request_fingerprint,
        )
        if saved_task is not None:
            if saved_task.get("status") == "submission_pending":
                raise VideoProviderError(
                    "resume",
                    "the previous Runway submission may have reached "
                    "the provider but no task ID was received. Check "
                    "Runway task history before retrying; remove the "
                    f"pending marker {task_state_path} and its input "
                    "snapshot only after confirming that no task was "
                    "created.",
                    retryable=False,
                    provider=self.name,
                )
            saved_snapshot = Path(saved_task["input_snapshot"])
            if not saved_snapshot.is_file():
                raise VideoProviderError(
                    "resume",
                    f"saved input frame is missing: {saved_snapshot}",
                    retryable=False,
                    provider=self.name,
                )
            shutil.copyfile(saved_snapshot, first_frame)
            input_snapshot_path = saved_snapshot

        first_uri = _image_data_uri(Path(first_frame))
        payload: dict[str, object] = {
            "model": self._model,
            # Keyframes: the schema's array form with first/last positions.
            "promptImage": (
                [
                    {"uri": first_uri, "position": "first"},
                    {"uri": _image_data_uri(Path(last_frame)), "position": "last"},
                ]
                if last_frame is not None
                else first_uri
            ),
            "promptText": _fit_runway_prompt(prompt, self._model),
            "duration": generation_duration,
        }
        payload.update(spec.frame_fields(aspect_ratio))
        if spec.audio_switch:
            payload["audio"] = False  # silent clip, no-audio price

        deadline = time.monotonic() + self._timeout_seconds
        headers = {
            "Authorization": f"Bearer {self._api_secret}",
            "Content-Type": "application/json",
            "X-Runway-Version": RUNWAY_API_VERSION,
        }

        logger.info(
            "Runway image-to-video generation requested",
            extra={
                "provider": self.name,
                "model": self._model,
                "duration_seconds": requested_duration,
                "generation_duration_seconds": generation_duration,
                "aspect_ratio": aspect_ratio,
            },
        )

        client_context = (
            nullcontext(self._client)
            if self._client is not None
            else httpx.Client(timeout=min(60.0, self._timeout_seconds))
        )
        with client_context as client:
            assert client is not None
            estimated_cost_credits = None
            if saved_task is None:
                shutil.copyfile(first_frame, input_snapshot_path)
                self._save_task_state(
                    task_state_path,
                    {
                        "status": "submission_pending",
                        "model": self._model,
                        "request_fingerprint": request_fingerprint,
                        "input_snapshot": str(input_snapshot_path),
                        "estimated_cost_credits": None,
                    },
                )
                try:
                    task_id, estimated_cost_credits = self._submit(
                        client,
                        payload,
                        headers,
                    )
                except VideoProviderError as exc:
                    if exc.retryable or not exc.reason.startswith("HTTP "):
                        raise VideoProviderError(
                            "submit",
                            "the submission outcome is uncertain; a "
                            f"pending marker is saved at {task_state_path}. "
                            "Check Runway task history before retrying and "
                            "remove the marker and input snapshot only after "
                            "confirming that no task was created.",
                            retryable=False,
                            provider=self.name,
                        ) from exc
                    self._remove_task_state(
                        task_state_path,
                        input_snapshot_path,
                    )
                    raise
                self._save_task_state(
                    task_state_path,
                    {
                        "status": "submitted",
                        "task_id": task_id,
                        "model": self._model,
                        "request_fingerprint": request_fingerprint,
                        "input_snapshot": str(input_snapshot_path),
                        "estimated_cost_credits": estimated_cost_credits,
                    },
                )
                print(
                    f"Runway task {task_id} submitted for {output.name}. "
                    "Waiting for completion; the task is saved so it can "
                    "resume if this run is interrupted."
                )
            else:
                task_id = str(saved_task["task_id"])
                saved_estimated_cost = saved_task.get(
                    "estimated_cost_credits"
                )
                if (
                    not isinstance(saved_estimated_cost, bool)
                    and isinstance(saved_estimated_cost, (int, float))
                ):
                    estimated_cost_credits = saved_estimated_cost
                print(
                    f"Resuming Runway task {task_id} for {output.name}; "
                    "no new generation request will be submitted."
                )
            try:
                task = self._poll(
                    client,
                    task_id,
                    headers,
                    deadline,
                    cancel_event,
                )
                output_url = self._get_output_url(task)
                self._download_video(client, output_url, output, deadline)
            except VideoGenerationTimeout:
                print(
                    f"Runway task {task_id} did not finish polling or "
                    f"downloading before the local timeout. Its state remains "
                    f"saved in {task_state_path}; rerun with the same "
                    "storyboard and output directory to resume without "
                    "submitting another task."
                )
                raise
            except KeyboardInterrupt:
                print(
                    f"\nRunway task {task_id} may continue remotely. "
                    f"Task state is saved in {task_state_path}; rerun with "
                    "the same storyboard and output directory to resume it."
                )
                raise
            except VideoProviderError as exc:
                if exc.operation == "generation" and not exc.retryable:
                    self._remove_task_state(
                        task_state_path,
                        input_snapshot_path,
                    )
                raise
            self._remove_task_state(task_state_path, input_snapshot_path)

        return VideoGenerationResult(
            video_path=output,
            provider=self.name,
            generation_id=task_id,
            duration_seconds=generation_duration,
            metadata={
                "model": self._model,
                "aspect_ratio": aspect_ratio,
                "requested_duration_seconds": requested_duration,
                "provider_task_status": task.get("status"),
                "estimated_cost_credits": (
                    estimated_cost_credits
                    if estimated_cost_credits is not None
                    else _credit_value(task.get("estimatedCost"))
                ),
                "final_cost_credits": _credit_value(task.get("cost")),
                "request_parameters": self._request_parameters(
                    payload,
                    Path(first_frame),
                ),
            },
        )

    @staticmethod
    def _request_parameters(
        payload: dict[str, str | int],
        first_frame: Path,
    ) -> dict[str, object]:
        image_bytes = first_frame.read_bytes()
        mime_type, _ = mimetypes.guess_type(first_frame.name)
        parameters: dict[str, object] = {
            key: value
            for key, value in payload.items()
            if key != "promptImage"
        }
        parameters["promptImage"] = {
            "sha256": hashlib.sha256(image_bytes).hexdigest(),
            "mime_type": mime_type,
            "size_bytes": len(image_bytes),
            "position": "first",
        }
        prompt_image = payload.get("promptImage")
        if isinstance(prompt_image, list) and len(prompt_image) > 1:
            import base64

            last_uri = str(prompt_image[1]["uri"])
            last_bytes = base64.b64decode(last_uri.split(",", 1)[1])
            parameters["promptImage"]["last_frame_sha256"] = hashlib.sha256(
                last_bytes
            ).hexdigest()
        return parameters

    def _request_fingerprint(
        self,
        *,
        prompt: str,
        duration_seconds: int,
        aspect_ratio: str,
        last_frame: Path | None = None,
    ) -> str:
        fields: dict[str, object] = {
            "model": self._model,
            "prompt": prompt,
            "duration_seconds": duration_seconds,
            "aspect_ratio": aspect_ratio,
        }
        if last_frame is not None:
            # Only present when used, so existing task fingerprints still match.
            fields["last_frame_sha256"] = hashlib.sha256(
                Path(last_frame).read_bytes()
            ).hexdigest()
        request = json.dumps(
            fields,
            sort_keys=True,
            ensure_ascii=False,
        )
        return hashlib.sha256(request.encode("utf-8")).hexdigest()

    def _load_saved_task(
        self,
        path: Path,
        request_fingerprint: str,
    ) -> dict[str, str] | None:
        if not path.exists():
            return None
        try:
            task_state = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise VideoProviderError(
                "resume",
                f"could not read saved Runway task state {path}: {exc}",
                retryable=False,
                provider=self.name,
            ) from exc
        if not isinstance(task_state, dict):
            raise VideoProviderError(
                "resume",
                f"saved Runway task state is invalid: {path}",
                retryable=False,
                provider=self.name,
            )
        input_snapshot = task_state.get("input_snapshot")
        if task_state.get("request_fingerprint") != request_fingerprint:
            raise VideoProviderError(
                "resume",
                f"a Runway task is already saved in {path}, but the model, "
                "prompt, duration, or aspect ratio has changed. To avoid "
                "accidentally submitting a duplicate paid task, check the "
                "original task first; remove the task-state file only after "
                "you decide not to resume it.",
                retryable=False,
                provider=self.name,
            )
        if not isinstance(input_snapshot, str) or not input_snapshot.strip():
            raise VideoProviderError(
                "resume",
                f"saved Runway input-frame path is invalid: {path}",
                retryable=False,
                provider=self.name,
            )
        if task_state.get("status") == "submission_pending":
            return task_state
        task_id = task_state.get("task_id")
        if not isinstance(task_id, str) or not task_id.strip():
            raise VideoProviderError(
                "resume",
                f"saved Runway task ID is invalid: {path}",
                retryable=False,
                provider=self.name,
            )
        return task_state

    @staticmethod
    def _save_task_state(path: Path, task_state: dict[str, str]) -> None:
        temporary_path = path.with_suffix(path.suffix + ".tmp")
        try:
            temporary_path.write_text(
                json.dumps(task_state, indent=2),
                encoding="utf-8",
            )
            temporary_path.replace(path)
        finally:
            temporary_path.unlink(missing_ok=True)

    @staticmethod
    def _remove_task_state(path: Path, input_snapshot: Path) -> None:
        path.unlink(missing_ok=True)
        input_snapshot.unlink(missing_ok=True)

    @staticmethod
    def _normalize_duration(
        duration_seconds: int | float | str | None,
    ) -> int:
        if duration_seconds is None or isinstance(duration_seconds, bool):
            raise ValueError("Scene duration must be a positive whole number.")
        if not isinstance(duration_seconds, (int, float, str)):
            raise ValueError("Scene duration must be a positive whole number.")
        try:
            duration = Decimal(str(duration_seconds).strip())
        except InvalidOperation as exc:
            raise ValueError(
                "Scene duration must be a positive whole number."
            ) from exc
        if (
            not duration.is_finite()
            or duration <= 0
            or duration != duration.to_integral_value()
        ):
            raise ValueError("Scene duration must be a positive whole number.")
        return int(duration)

    def _submit(
        self,
        client: httpx.Client,
        payload: dict[str, str | int],
        headers: dict[str, str],
    ) -> tuple[str, int | float | None]:
        try:
            response = client.post(
                f"{self._api_base}/v1/image_to_video",
                headers=headers,
                json=payload,
            )
        except httpx.RequestError as exc:
            raise VideoProviderError(
                "submit",
                f"network request failed: {type(exc).__name__}",
                retryable=True,
                provider=self.name,
            ) from exc

        body = self._response_json(response, "submit")
        self._raise_for_api_error(response, body, "submit")
        task_id = body.get("id")
        if not isinstance(task_id, str) or not task_id.strip():
            raise VideoProviderError(
                "submit",
                "API response did not contain a task ID",
                retryable=False,
                provider=self.name,
            )
        logger.info(
            "Runway generation task submitted",
            extra={"provider": self.name, "generation_id": task_id},
        )
        return task_id, _credit_value(body.get("estimatedCost"))

    def _poll(
        self,
        client: httpx.Client,
        task_id: str,
        headers: dict[str, str],
        deadline: float,
        cancel_event: Event | None,
    ) -> dict[str, Any]:
        started_at = time.monotonic()
        last_status: str | None = None
        last_reported_at = started_at
        while True:
            if cancel_event is not None and cancel_event.is_set():
                raise VideoGenerationCancelled(provider=self.name)

            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise VideoGenerationTimeout(
                    self._timeout_seconds,
                    provider=self.name,
                )
            jitter = random.uniform(
                0.0,
                min(1.0, self._poll_interval_seconds * 0.1),
            )
            wait_seconds = min(
                self._poll_interval_seconds + jitter,
                remaining,
            )
            if cancel_event is not None:
                if cancel_event.wait(wait_seconds):
                    raise VideoGenerationCancelled(provider=self.name)
            elif wait_seconds:
                time.sleep(wait_seconds)

            if time.monotonic() >= deadline:
                raise VideoGenerationTimeout(
                    self._timeout_seconds,
                    provider=self.name,
                )

            try:
                response = client.get(
                    f"{self._api_base}/v1/tasks/{quote(task_id, safe='')}",
                    headers=headers,
                    timeout=min(60.0, remaining),
                )
            except httpx.RequestError as exc:
                raise VideoProviderError(
                    "poll",
                    f"network request failed: {type(exc).__name__}",
                    retryable=True,
                    provider=self.name,
                ) from exc

            body = self._response_json(response, "poll")
            self._raise_for_api_error(response, body, "poll")
            status = body.get("status")
            now = time.monotonic()
            if (
                status != last_status
                or now - last_reported_at >= 30
            ):
                elapsed = int(now - started_at)
                print(
                    f"Runway task {task_id}: {status or 'unknown'} "
                    f"({elapsed}s elapsed)."
                )
                last_status = status
                last_reported_at = now
            if status == "SUCCEEDED":
                return body
            if status in _TERMINAL_FAILURE_STATES:
                reason = body.get("failure") or "generation task failed"
                failure_code = body.get("failureCode")
                raise VideoProviderError(
                    "generation",
                    f"{status.lower()}: {reason}"
                    + (
                        f" (failure code: {failure_code})"
                        if failure_code
                        else ""
                    ),
                    retryable=False,
                    provider=self.name,
                )
            if status not in {"PENDING", "THROTTLED", "RUNNING"}:
                raise VideoProviderError(
                    "poll",
                    f"API returned an unknown task status: {status!r}",
                    retryable=False,
                    provider=self.name,
                )

    def _download_video(
        self,
        client: httpx.Client,
        url: str,
        output: Path,
        deadline: float,
    ) -> None:
        temporary_output = output.with_name(
            f".{output.stem}.runway{output.suffix}"
        )
        current_url = url
        try:
            for redirect_count in range(4):
                parsed = urlsplit(current_url)
                if parsed.scheme != "https" or not parsed.hostname:
                    raise VideoProviderError(
                        "download",
                        "API returned a non-HTTPS video URL",
                        retryable=False,
                        provider=self.name,
                    )
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise VideoGenerationTimeout(
                        self._timeout_seconds,
                        provider=self.name,
                    )
                try:
                    response = client.get(
                        current_url,
                        timeout=min(60.0, remaining),
                        follow_redirects=False,
                    )
                except httpx.RequestError as exc:
                    raise VideoProviderError(
                        "download",
                        f"network request failed: {type(exc).__name__}",
                        retryable=True,
                        provider=self.name,
                    ) from exc

                if response.is_redirect:
                    location = response.headers.get("location")
                    if not location or redirect_count == 3:
                        raise VideoProviderError(
                            "download",
                            "video download exceeded the redirect limit",
                            retryable=False,
                            provider=self.name,
                        )
                    current_url = urljoin(current_url, location)
                    continue
                if not response.is_success:
                    self._raise_for_api_error(response, {}, "download")
                if not response.content:
                    raise VideoProviderError(
                        "download",
                        "video download returned an empty response",
                        retryable=True,
                        provider=self.name,
                    )
                temporary_output.write_bytes(response.content)
                temporary_output.replace(output)
                return
        finally:
            temporary_output.unlink(missing_ok=True)

        raise VideoProviderError(
            "download",
            "video download did not complete",
            retryable=True,
            provider=self.name,
        )

    @staticmethod
    def _get_output_url(task: dict[str, Any]) -> str:
        outputs = task.get("output")
        if (
            not isinstance(outputs, list)
            or not outputs
            or not isinstance(outputs[0], str)
            or not outputs[0].strip()
        ):
            raise VideoProviderError(
                "generation",
                "successful task did not contain a video output URL",
                retryable=False,
                provider="runway",
            )
        return outputs[0]

    def _response_json(
        self,
        response: httpx.Response,
        operation: str,
    ) -> dict[str, Any]:
        try:
            body = response.json()
        except ValueError as exc:
            raise VideoProviderError(
                operation,
                "API returned malformed JSON",
                retryable=response.status_code >= 500,
                provider=self.name,
            ) from exc
        if not isinstance(body, dict):
            raise VideoProviderError(
                operation,
                "API returned a JSON value with an unexpected shape",
                retryable=False,
                provider=self.name,
            )
        return body

    def _raise_for_api_error(
    self,
    response: httpx.Response,
    body: dict[str, Any],
    operation: str,
    ) -> None:
        if response.is_success:
            return

        logger.error(
            "Runway API error | operation=%s | status=%s | response_body=%s",
            operation,
            response.status_code,
            body,
        )

        error = body.get("error")
        reason = (
            error.get("message")
            if isinstance(error, dict)
            else body.get("message")
        ) or str(body)

        raise VideoProviderError(
            operation,
            f"HTTP {response.status_code}: {reason}",
            retryable=response.status_code == 429 or response.status_code >= 500,
            provider=self.name,
        )
