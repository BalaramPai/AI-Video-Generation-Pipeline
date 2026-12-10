import json
import logging
import time
from contextlib import nullcontext
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path
from typing import Any
from urllib.parse import quote, urljoin, urlsplit

import httpx
from PIL import Image, UnidentifiedImageError


logger = logging.getLogger(__name__)

RUNWAY_API_BASE = "https://api.dev.runwayml.com"
RUNWAY_API_VERSION = "2024-11-06"
GROK_IMAGE_MODEL = "grok_imagine_image_2"
GROK_IMAGE_PROMPT_MAX_CHARACTERS = 2500
GROK_IMAGE_QUALITY = "medium"
GROK_IMAGE_RATIOS = {
    "1:1": "1024:1024",
    "16:9": "1280:720",
    "9:16": "720:1280",
    "4:3": "1152:864",
    "3:4": "864:1152",
    "3:2": "1248:832",
    "2:3": "832:1248",
}
GEN4_IMAGE_MODEL = "gen4_image"
GEN4_IMAGE_PROMPT_MAX_CHARACTERS = 1000
#: 1080p output ratios for Gen-4 Image (Runway API schema).
GEN4_IMAGE_RATIOS = {
    "16:9": "1920:1080",
    "9:16": "1080:1920",
    "1:1": "1080:1080",
    "4:3": "1440:1080",
    "3:4": "1080:1440",
}
SUPPORTED_IMAGE_MODELS = (GROK_IMAGE_MODEL, GEN4_IMAGE_MODEL)
#: Runway accepts reference images as data URIs up to 5 MiB.
_MAX_REFERENCE_URI_BYTES = 5 * 1024 * 1024 - 1024
_PENDING_STATUSES = {"PENDING", "THROTTLED", "RUNNING"}
_FAILED_STATUSES = {"FAILED", "CANCELLED", "CANCELED"}


class ImageGenerationProviderError(RuntimeError):
    def __init__(
        self,
        operation: str,
        reason: str,
        *,
        retryable: bool,
    ) -> None:
        self.operation = operation
        self.reason = reason
        self.retryable = retryable
        super().__init__(
            f"Runway image {operation} failed "
            f"({'retryable' if retryable else 'not retryable'}): {reason}"
        )


class ImageGenerationTimeout(ImageGenerationProviderError, TimeoutError):
    def __init__(self, timeout_seconds: float) -> None:
        super().__init__(
            "generation",
            f"operation did not complete within {timeout_seconds:g} seconds",
            retryable=True,
        )


def _utf16_length(value: str) -> int:
    return len(value.encode("utf-16-le")) // 2


def _reference_data_uri(path: Path) -> str:
    """A data URI for a reference image, re-encoded as JPEG when the PNG
    would exceed Runway's 5 MiB input limit (large 1080p keyframes)."""
    import base64

    path = Path(path)
    data = path.read_bytes()
    mime = "image/png" if path.suffix.lower() == ".png" else "image/jpeg"
    uri = f"data:{mime};base64,{base64.b64encode(data).decode('ascii')}"
    if len(uri) <= _MAX_REFERENCE_URI_BYTES:
        return uri
    with Image.open(BytesIO(data)) as image:
        rgb = image.convert("RGB")
        for quality in (92, 85, 75):
            buffer = BytesIO()
            rgb.save(buffer, "JPEG", quality=quality)
            uri = "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")
            if len(uri) <= _MAX_REFERENCE_URI_BYTES:
                return uri
    raise ValueError(f"Reference image {path.name} is too large for Runway (5 MiB).")


def runway_image_ratio(aspect_ratio: str, model: str = GROK_IMAGE_MODEL) -> str:
    if model == GEN4_IMAGE_MODEL:
        try:
            return GEN4_IMAGE_RATIOS[aspect_ratio]
        except KeyError as exc:
            raise ValueError(
                f"Gen-4 Image does not support storyboard aspect ratio "
                f"{aspect_ratio!r}. Choose one of: {', '.join(GEN4_IMAGE_RATIOS)}."
            ) from exc
    try:
        return GROK_IMAGE_RATIOS[aspect_ratio]
    except KeyError as exc:
        supported = ", ".join(GROK_IMAGE_RATIOS)
        raise ValueError(
            f"Grok Imagine Image 2 does not support storyboard aspect ratio "
            f"{aspect_ratio!r}. Choose one of: {supported}."
        ) from exc


def runway_image_request_parameters(
    prompt: str,
    aspect_ratio: str,
    quality: str = GROK_IMAGE_QUALITY,
    edit_from: str | Path | None = None,
    *,
    model: str = GROK_IMAGE_MODEL,
    references: list[tuple[str | Path, str]] | None = None,
) -> dict[str, Any]:
    """Request body for Grok Imagine Image 2.

    With ``edit_from`` the image is sent as a reference and ``edit`` is set,
    so the model changes that image as the prompt asks instead of drawing a
    new one (schema: referenceImages up to 3 items with ``uri``; ``edit``
    boolean). This is how consistent keyframes are made: same layout, same
    labels, same style, different state."""
    if not prompt.strip():
        raise ValueError("Image prompt must not be empty.")
    references = list(references or [])
    if model == GEN4_IMAGE_MODEL:
        return _gen4_request(prompt, aspect_ratio, edit_from, references)
    if model != GROK_IMAGE_MODEL:
        raise ValueError(f"Unsupported Runway image model {model!r}.")
    prompt_length = _utf16_length(prompt)
    if prompt_length > GROK_IMAGE_PROMPT_MAX_CHARACTERS:
        raise ValueError(
            "Grok Imagine Image 2 prompt is "
            f"{prompt_length} UTF-16 code units; the maximum is "
            f"{GROK_IMAGE_PROMPT_MAX_CHARACTERS}."
        )
    if quality not in {"low", "medium"}:
        raise ValueError(
            "Grok Imagine Image 2 quality must be 'low' or 'medium'."
        )
    payload: dict[str, Any] = {
        "model": GROK_IMAGE_MODEL,
        "promptText": prompt,
        "ratio": runway_image_ratio(aspect_ratio),
        "quality": quality,
        "outputCount": 1,
    }
    if edit_from is not None:
        payload["referenceImages"] = [{"uri": _reference_data_uri(Path(edit_from))}]
        payload["edit"] = True
    elif references:
        # Grok takes up to three untagged references; the prompt names them
        # by position ("reference image 1 is ...").
        payload["referenceImages"] = [
            {"uri": _reference_data_uri(Path(path))} for path, _tag in references[:3]
        ]
    return payload


def _gen4_request(
    prompt: str,
    aspect_ratio: str,
    edit_from: str | Path | None,
    references: list[tuple[str | Path, str]],
) -> dict[str, Any]:
    """Gen-4 Image: references are tagged and named in the prompt as @tag.
    There is no edit switch; an image to edit is the reference ``@start``."""
    if len(prompt) > GEN4_IMAGE_PROMPT_MAX_CHARACTERS:
        raise ValueError(
            f"Gen-4 Image prompt is {len(prompt)} characters; the maximum is "
            f"{GEN4_IMAGE_PROMPT_MAX_CHARACTERS}."
        )
    tagged = ([(edit_from, "start")] if edit_from is not None else []) + references
    if len(tagged) > 3:
        raise ValueError("Gen-4 Image accepts at most 3 reference images.")
    payload: dict[str, Any] = {
        "model": GEN4_IMAGE_MODEL,
        "promptText": prompt,
        "ratio": runway_image_ratio(aspect_ratio, GEN4_IMAGE_MODEL),
    }
    if tagged:
        payload["referenceImages"] = [
            {"uri": _reference_data_uri(Path(path)), "tag": tag} for path, tag in tagged
        ]
    return payload


class RunwayImageGenerationProvider:
    name = "runway"

    def __init__(
        self,
        *,
        api_secret: str | None,
        model: str = GROK_IMAGE_MODEL,
        quality: str = GROK_IMAGE_QUALITY,
        poll_interval_seconds: float = 5,
        timeout_seconds: float = 900,
        client: httpx.Client | None = None,
        api_base: str = RUNWAY_API_BASE,
    ) -> None:
        if not api_secret or not api_secret.strip():
            raise ValueError(
                "RUNWAYML_API_SECRET is required when IMAGE_PROVIDER=grok."
            )
        if model not in SUPPORTED_IMAGE_MODELS:
            raise ValueError(
                f"Unsupported Runway image model {model!r}; expected one of "
                f"{', '.join(SUPPORTED_IMAGE_MODELS)}."
            )
        if quality not in {"low", "medium"}:
            raise ValueError(
                "Grok Imagine Image 2 quality must be 'low' or 'medium'."
            )
        if poll_interval_seconds < 0:
            raise ValueError(
                "RUNWAY_IMAGE_POLL_INTERVAL_SECONDS must not be negative."
            )
        if timeout_seconds <= 0:
            raise ValueError(
                "RUNWAY_IMAGE_TIMEOUT_SECONDS must be greater than zero."
            )

        self._api_secret = api_secret.strip()
        self._model = model
        self._quality = quality
        self._poll_interval_seconds = poll_interval_seconds
        self._timeout_seconds = timeout_seconds
        self._client = client
        self._api_base = api_base.rstrip("/")

    def generate_image(
        self,
        *,
        prompt: str,
        output_path: str | Path,
        aspect_ratio: str,
        metadata_path: str | Path | None = None,
        edit_from: str | Path | None = None,
        references: list[tuple[str | Path, str]] | None = None,
    ) -> dict[str, object]:
        output = Path(output_path)
        if output.exists():
            raise FileExistsError(
                f"Refusing to overwrite generated image: {output}"
            )
        output.parent.mkdir(parents=True, exist_ok=True)
        payload = runway_image_request_parameters(
            prompt,
            aspect_ratio,
            self._quality,
            edit_from=edit_from,
            model=self._model,
            references=references,
        )
        request_parameters = dict(payload)
        if "referenceImages" in payload:
            # Record which images were sent, not the multi-megabyte data URIs.
            import hashlib

            sent = ([(edit_from, "start")] if edit_from is not None else []) + list(
                references or []
            )
            request_parameters["referenceImages"] = [
                {
                    "path": str(path),
                    "tag": tag,
                    "sha256": hashlib.sha256(Path(path).read_bytes()).hexdigest(),
                }
                for path, tag in sent[: len(payload["referenceImages"])]
            ]
        metadata: dict[str, object] = {
            "provider": self.name,
            "model": self._model,
            "request_parameters": request_parameters,
            "submitted_at_utc": datetime.now(timezone.utc).isoformat(),
            "status": "not_submitted",
        }
        headers = {
            "Authorization": "Bearer " + self._api_secret,
            "X-Runway-Version": RUNWAY_API_VERSION,
            "Content-Type": "application/json",
        }
        deadline = time.monotonic() + self._timeout_seconds
        client_context = (
            httpx.Client(timeout=min(60.0, self._timeout_seconds))
            if self._client is None
            else nullcontext(self._client)
        )
        metadata["status"] = "submitting"
        self._write_metadata(metadata_path, metadata)
        with client_context as client:
            try:
                task_response = client.post(
                    f"{self._api_base}/v1/text_to_image",
                    headers=headers,
                    json=payload,
                    timeout=min(60.0, self._timeout_seconds),
                )
            except httpx.TimeoutException as exc:
                metadata["status"] = "submission_outcome_unknown"
                metadata["error"] = (
                    "Network timed out before the API response was received."
                )
                self._write_metadata(metadata_path, metadata)
                raise ImageGenerationTimeout(self._timeout_seconds) from exc
            except httpx.RequestError as exc:
                metadata["status"] = "submission_failed"
                metadata["error"] = (
                    f"Network request failed: {type(exc).__name__}"
                )
                self._write_metadata(metadata_path, metadata)
                raise ImageGenerationProviderError(
                    "submit",
                    f"network request failed: {type(exc).__name__}",
                    retryable=True,
                ) from exc

            body = self._response_json(task_response, "submit")
            try:
                self._raise_for_api_error(task_response, body, "submit")
            except ImageGenerationProviderError as exc:
                metadata["status"] = "submission_rejected"
                metadata["error"] = str(exc)
                self._write_metadata(metadata_path, metadata)
                raise
            task_id = body.get("id")
            if not isinstance(task_id, str) or not task_id.strip():
                metadata["status"] = "malformed_submit_response"
                metadata["error"] = (
                    "API response did not contain a task ID."
                )
                self._write_metadata(metadata_path, metadata)
                raise ImageGenerationProviderError(
                    "submit",
                    "API response did not contain a task ID",
                    retryable=False,
                )

            metadata.update(
                {
                    "task_id": task_id,
                    "status": "submitted",
                    "estimated_cost_credits": self._credit_value(
                        body.get("estimatedCost")
                    ),
                }
            )
            self._write_metadata(metadata_path, metadata)
            if metadata["estimated_cost_credits"] is None:
                metadata["status"] = "malformed_submit_response"
                metadata["error"] = (
                    "API response did not contain a numeric estimated cost."
                )
                self._write_metadata(metadata_path, metadata)
                raise ImageGenerationProviderError(
                    "submit",
                    "API response did not contain a numeric estimated cost",
                    retryable=False,
                )
            logger.info(
                "Runway image generation task submitted",
                extra={
                    "provider": self.name,
                    "model": self._model,
                    "task_id": task_id,
                },
            )
            try:
                task = self._poll(client, task_id, headers, deadline)
                output_url = self._get_output_url(task)
                self._download_image(client, output_url, output, deadline)
            except Exception as exc:
                metadata["status"] = "generation_failed"
                metadata["error"] = f"{type(exc).__name__}: {exc}"
                self._write_metadata(metadata_path, metadata)
                raise

        metadata.update(
            {
                "status": "completed",
                "final_cost_credits": self._credit_value(task.get("cost")),
                "output_path": str(output),
                "completed_at_utc": datetime.now(timezone.utc).isoformat(),
            }
        )
        self._write_metadata(metadata_path, metadata)
        return metadata

    def recover_task(
        self,
        *,
        task_id: str,
        output_path: str | Path,
    ) -> dict[str, object]:
        """Fetch one existing task status and download its image if complete."""
        if not task_id or not task_id.strip():
            raise ValueError("A non-empty Runway task ID is required.")
        output = Path(output_path)
        if output.exists():
            raise FileExistsError(
                f"Refusing to overwrite generated image: {output}"
            )

        headers = {
            "Authorization": "Bearer " + self._api_secret,
            "X-Runway-Version": RUNWAY_API_VERSION,
        }
        deadline = time.monotonic() + self._timeout_seconds
        client_context = (
            httpx.Client(timeout=min(60.0, self._timeout_seconds))
            if self._client is None
            else nullcontext(self._client)
        )
        with client_context as client:
            try:
                response = client.get(
                    f"{self._api_base}/v1/tasks/{quote(task_id, safe='')}",
                    headers=headers,
                    timeout=min(60.0, self._timeout_seconds),
                )
            except httpx.TimeoutException as exc:
                raise ImageGenerationTimeout(self._timeout_seconds) from exc
            except httpx.RequestError as exc:
                raise ImageGenerationProviderError(
                    "recover",
                    f"network request failed: {type(exc).__name__}",
                    retryable=True,
                ) from exc

            body = self._response_json(response, "recover")
            self._raise_for_api_error(response, body, "recover")
            status = body.get("status")
            if not isinstance(status, str):
                raise ImageGenerationProviderError(
                    "recover",
                    "API response did not contain a task status",
                    retryable=False,
                )

            result: dict[str, object] = {
                "task_id": task_id,
                "status": status,
                "estimated_cost_credits": self._credit_value(
                    body.get("estimatedCost")
                ),
                "final_cost_credits": self._credit_value(body.get("cost")),
            }
            if status in _FAILED_STATUSES:
                failure = body.get("failure")
                if failure is not None:
                    result["failure"] = failure
                return result
            if status in _PENDING_STATUSES:
                return result
            if status != "SUCCEEDED":
                raise ImageGenerationProviderError(
                    "recover",
                    f"API returned an unknown task status: {status!r}",
                    retryable=False,
                )

            output_url = self._get_output_url(body)
            output.parent.mkdir(parents=True, exist_ok=True)
            self._download_image(client, output_url, output, deadline)
            result["output_path"] = str(output)
            return result

    @staticmethod
    def _credit_value(value: object) -> int | float | None:
        if not isinstance(value, dict):
            return None
        credits = value.get("credits")
        if isinstance(credits, bool) or not isinstance(credits, (int, float)):
            return None
        return credits

    @staticmethod
    def _write_metadata(
        path: str | Path | None,
        metadata: dict[str, object],
    ) -> None:
        if path is None:
            return
        output = Path(path)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(
            json.dumps(metadata, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    @staticmethod
    def _response_json(
        response: httpx.Response,
        operation: str,
    ) -> dict[str, Any]:
        try:
            body = response.json()
        except ValueError as exc:
            if not response.is_success:
                return {}
            raise ImageGenerationProviderError(
                operation,
                "API returned malformed JSON",
                retryable=False,
            ) from exc
        if not isinstance(body, dict):
            raise ImageGenerationProviderError(
                operation,
                "API returned a malformed response object",
                retryable=False,
            )
        return body

    @staticmethod
    def _raise_for_api_error(
        response: httpx.Response,
        body: dict[str, Any],
        operation: str,
    ) -> None:
        if response.is_success:
            return
        detail = body.get("error")
        if not isinstance(detail, str) or not detail.strip():
            detail = f"HTTP {response.status_code}"
        raise ImageGenerationProviderError(
            operation,
            detail,
            retryable=response.status_code >= 500
            or response.status_code == 429,
        )

    def _poll(
        self,
        client: httpx.Client,
        task_id: str,
        headers: dict[str, str],
        deadline: float,
    ) -> dict[str, Any]:
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise ImageGenerationTimeout(self._timeout_seconds)
            if self._poll_interval_seconds:
                time.sleep(
                    min(self._poll_interval_seconds, remaining)
                )
            if time.monotonic() >= deadline:
                raise ImageGenerationTimeout(self._timeout_seconds)
            try:
                response = client.get(
                    f"{self._api_base}/v1/tasks/{quote(task_id, safe='')}",
                    headers=headers,
                    timeout=min(60.0, remaining),
                )
            except httpx.TimeoutException as exc:
                raise ImageGenerationTimeout(self._timeout_seconds) from exc
            except httpx.RequestError as exc:
                raise ImageGenerationProviderError(
                    "poll",
                    f"network request failed: {type(exc).__name__}",
                    retryable=True,
                ) from exc
            body = self._response_json(response, "poll")
            self._raise_for_api_error(response, body, "poll")
            status = body.get("status")
            if status == "SUCCEEDED":
                return body
            if status in _FAILED_STATUSES:
                reason = body.get("failure") or "generation task failed"
                raise ImageGenerationProviderError(
                    "generation",
                    f"{str(status).lower()}: {reason}",
                    retryable=False,
                )
            if status not in _PENDING_STATUSES:
                raise ImageGenerationProviderError(
                    "poll",
                    f"API returned an unknown task status: {status!r}",
                    retryable=False,
                )

    @staticmethod
    def _get_output_url(task: dict[str, Any]) -> str:
        outputs = task.get("output")
        if (
            not isinstance(outputs, list)
            or not outputs
            or not isinstance(outputs[0], str)
        ):
            raise ImageGenerationProviderError(
                "download",
                "completed task did not contain an output image URL",
                retryable=False,
            )
        parsed = urlsplit(outputs[0])
        if parsed.scheme != "https" or not parsed.hostname:
            raise ImageGenerationProviderError(
                "download",
                "API returned a non-HTTPS image URL",
                retryable=False,
            )
        return outputs[0]

    def _download_image(
        self,
        client: httpx.Client,
        url: str,
        output: Path,
        deadline: float,
    ) -> None:
        if output.exists():
            raise FileExistsError(
                f"Refusing to overwrite generated image: {output}"
            )
        temporary_output = output.with_name(
            f".{output.stem}.runway-image{output.suffix}"
        )
        current_url = url
        try:
            for redirect_count in range(4):
                parsed = urlsplit(current_url)
                if parsed.scheme != "https" or not parsed.hostname:
                    raise ImageGenerationProviderError(
                        "download",
                        "API returned a non-HTTPS image URL",
                        retryable=False,
                    )
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise ImageGenerationTimeout(self._timeout_seconds)
                try:
                    response = client.get(
                        current_url,
                        timeout=min(60.0, remaining),
                        follow_redirects=False,
                    )
                except httpx.TimeoutException as exc:
                    raise ImageGenerationTimeout(
                        self._timeout_seconds
                    ) from exc
                except httpx.RequestError as exc:
                    raise ImageGenerationProviderError(
                        "download",
                        f"network request failed: {type(exc).__name__}",
                        retryable=True,
                    ) from exc
                if response.is_redirect:
                    location = response.headers.get("location")
                    if not location or redirect_count == 3:
                        raise ImageGenerationProviderError(
                            "download",
                            "image download exceeded the redirect limit",
                            retryable=False,
                        )
                    current_url = urljoin(current_url, location)
                    continue
                if not response.is_success:
                    self._raise_for_api_error(response, {}, "download")
                if not response.content:
                    raise ImageGenerationProviderError(
                        "download",
                        "API returned an empty image",
                        retryable=False,
                    )
                try:
                    with Image.open(BytesIO(response.content)) as image:
                        image.load()
                        converted = image.convert("RGB")
                        converted.save(temporary_output, format="PNG")
                except (OSError, UnidentifiedImageError, ValueError) as exc:
                    raise ImageGenerationProviderError(
                        "download",
                        "API returned an invalid image",
                        retryable=False,
                    ) from exc
                if output.exists():
                    raise FileExistsError(
                        f"Refusing to overwrite generated image: {output}"
                    )
                temporary_output.replace(output)
                return
        finally:
            temporary_output.unlink(missing_ok=True)
        raise ImageGenerationProviderError(
            "download",
            "image download did not complete",
            retryable=False,
        )
