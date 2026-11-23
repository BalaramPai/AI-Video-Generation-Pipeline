from __future__ import annotations

import base64
import hashlib
import json
import mimetypes
import os
import tempfile
import time
from pathlib import Path
from typing import Any, Callable, Mapping, Protocol, Sequence

from app.assets.models import (
    RegisteredObject,
    VisualAnalysisResult,
    VisualComparisonResult,
    VisualValidationAnalysisResult,
)


_SUPPORTED_IMAGE_TYPES = {"image/jpeg", "image/png", "image/webp"}


class VisionAnalyzerError(RuntimeError):
    """Raised when image analysis fails or returns invalid structured data."""


class VisionAnalyzer(Protocol):
    provider: str
    model: str

    def analyze_image(
        self,
        image_path: str | Path,
        objects: Sequence[RegisteredObject] = (),
    ) -> VisualAnalysisResult: ...

    def compare_images(
        self,
        first_image_path: str | Path,
        second_image_path: str | Path,
        objects: Sequence[RegisteredObject] = (),
    ) -> VisualComparisonResult: ...

    def validate_scene(
        self,
        images: Sequence[tuple[str, str | Path]],
        context: Mapping[str, Any],
        objects: Sequence[RegisteredObject] = (),
    ) -> VisualValidationAnalysisResult: ...


def image_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as image_file:
        for chunk in iter(lambda: image_file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _image_data_url(path: str | Path, maximum_bytes: int) -> tuple[str, str]:
    image_path = Path(path).expanduser().resolve()
    if not image_path.is_file():
        raise FileNotFoundError(f"Vision input image was not found: {image_path}")
    mime_type, _ = mimetypes.guess_type(image_path.name)
    if mime_type not in _SUPPORTED_IMAGE_TYPES:
        raise ValueError(
            "Vision analysis supports JPEG, PNG, and WebP images."
        )
    size = image_path.stat().st_size
    if size <= 0 or size > maximum_bytes:
        raise ValueError(
            f"Vision input image size must be between 1 and "
            f"{maximum_bytes} bytes."
        )
    encoded = base64.b64encode(image_path.read_bytes()).decode("ascii")
    return f"data:{mime_type};base64,{encoded}", image_sha256(image_path)


def _object_context(objects: Sequence[RegisteredObject]) -> list[dict[str, str]]:
    return [
        {
            "object_id": item.object_id,
            "name": item.name,
            "description": item.description,
            "object_type": item.object_type,
        }
        for item in objects
    ]


class _ClientResponses(Protocol):
    def create(self, **kwargs: Any) -> Any: ...


class _Client(Protocol):
    responses: _ClientResponses


class OpenAIVisionAnalyzer:
    provider = "openai"

    def __init__(
        self,
        *,
        model: str,
        api_key: str | None = None,
        timeout_seconds: float = 60,
        retry_limit: int = 1,
        maximum_image_bytes: int = 20 * 1024 * 1024,
        client: _Client | None = None,
    ) -> None:
        if not model.strip():
            raise ValueError("Vision model must not be blank.")
        if timeout_seconds <= 0:
            raise ValueError("Vision timeout must be greater than zero.")
        if retry_limit < 0:
            raise ValueError("Vision retry limit cannot be negative.")
        if maximum_image_bytes <= 0:
            raise ValueError("Maximum vision image size must be positive.")
        if client is None:
            from openai import OpenAI

            selected_key = api_key or os.getenv("OPENAI_API_KEY")
            if not selected_key:
                raise ValueError(
                    "VISION_PROVIDER=openai requires OPENAI_API_KEY."
                )
            client = OpenAI(
                api_key=selected_key,
                timeout=timeout_seconds,
                max_retries=0,
            )
        self.model = model.strip()
        self.timeout_seconds = timeout_seconds
        self.retry_limit = retry_limit
        self.maximum_image_bytes = maximum_image_bytes
        self.client = client

    @property
    def cache_identity(self) -> Mapping[str, Any]:
        return {
            "adapter_version": 2,
            "provider": self.provider,
            "model": self.model,
            "timeout_seconds": self.timeout_seconds,
            "retry_limit": self.retry_limit,
            "maximum_image_bytes": self.maximum_image_bytes,
            "image_detail": "high",
        }

    def analyze_image(
        self,
        image_path: str | Path,
        objects: Sequence[RegisteredObject] = (),
    ) -> VisualAnalysisResult:
        image_url, digest = _image_data_url(
            image_path,
            self.maximum_image_bytes,
        )
        request = {
            "model": self.model,
            "input": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "input_text",
                            "text": self._analysis_instructions(objects),
                        },
                        {
                            "type": "input_image",
                            "image_url": image_url,
                            "detail": "high",
                        },
                    ],
                }
            ],
            "text": {"format": {"type": "json_object"}},
            "max_output_tokens": 5000,
        }
        response_data = self._request(request)
        try:
            result = VisualAnalysisResult.model_validate(
                {
                    **response_data,
                    "image_hash": digest,
                    "provider": self.provider,
                    "model": self.model,
                }
            )
        except Exception as exc:
            raise VisionAnalyzerError(
                f"Vision provider returned invalid analysis data: {exc}"
            ) from exc
        return result

    def validate_scene(
        self,
        images: Sequence[tuple[str, str | Path]],
        context: Mapping[str, Any],
        objects: Sequence[RegisteredObject] = (),
    ) -> VisualValidationAnalysisResult:
        if not images:
            raise ValueError("Scene validation requires at least one image.")
        if len(images) > 12:
            raise ValueError("Scene validation accepts at most 12 images.")
        content: list[dict[str, Any]] = [
            {
                "type": "input_text",
                "text": self._validation_instructions(context, objects),
            }
        ]
        for role, image_path in images:
            if not role.strip():
                raise ValueError("Every validation image needs a role.")
            image_url, _ = _image_data_url(
                image_path,
                self.maximum_image_bytes,
            )
            content.extend(
                (
                    {
                        "type": "input_text",
                        "text": f"Image role: {role}",
                    },
                    {
                        "type": "input_image",
                        "image_url": image_url,
                        "detail": "high",
                    },
                )
            )
        response_data = self._request(
            {
                "model": self.model,
                "input": [{"role": "user", "content": content}],
                "text": {"format": {"type": "json_object"}},
                "max_output_tokens": 5000,
            }
        )
        try:
            return VisualValidationAnalysisResult.model_validate(
                {
                    **response_data,
                    "provider": self.provider,
                    "model": self.model,
                }
            )
        except Exception as exc:
            raise VisionAnalyzerError(
                "Vision provider returned invalid validation data: "
                f"{exc}"
            ) from exc

    def compare_images(
        self,
        first_image_path: str | Path,
        second_image_path: str | Path,
        objects: Sequence[RegisteredObject] = (),
    ) -> VisualComparisonResult:
        first_url, first_hash = _image_data_url(
            first_image_path,
            self.maximum_image_bytes,
        )
        second_url, second_hash = _image_data_url(
            second_image_path,
            self.maximum_image_bytes,
        )
        object_context = json.dumps(
            _object_context(objects),
            ensure_ascii=False,
            separators=(",", ":"),
        )
        request = {
            "model": self.model,
            "input": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "input_text",
                            "text": (
                                "Compare these two reference images for likely "
                                "visual consistency. Report possible changes "
                                "in appearance, missing objects, possible "
                                "duplicates, position, or style. Treat all "
                                "findings as uncertain suggestions; do not "
                                "claim pixel-perfect or physical correctness. "
                                "Use only the supplied object IDs when naming "
                                "a known object. Return one JSON object with "
                                "summary and findings. Each finding must have "
                                "category, description, object_id or null, "
                                "confidence from 0 to 1, and evidence.\n"
                                f"Known scene objects: {object_context}"
                            ),
                        },
                        {
                            "type": "input_image",
                            "image_url": first_url,
                            "detail": "high",
                        },
                        {
                            "type": "input_image",
                            "image_url": second_url,
                            "detail": "high",
                        },
                    ],
                }
            ],
            "text": {"format": {"type": "json_object"}},
            "max_output_tokens": 4000,
        }
        response_data = self._request(request)
        try:
            return VisualComparisonResult.model_validate(
                {
                    **response_data,
                    "first_image_hash": first_hash,
                    "second_image_hash": second_hash,
                    "provider": self.provider,
                    "model": self.model,
                }
            )
        except Exception as exc:
            raise VisionAnalyzerError(
                f"Vision provider returned invalid comparison data: {exc}"
            ) from exc

    def _analysis_instructions(
        self,
        objects: Sequence[RegisteredObject],
    ) -> str:
        known_objects = json.dumps(
            _object_context(objects),
            ensure_ascii=False,
            separators=(",", ":"),
        )
        return (
            "Analyze this reference image and return one JSON object with "
            "summary and objects. For every visible object include label, "
            "description, object_category, proposed_object_id (string or "
            "null), identity_assessment (new_object, likely_existing, "
            "visually_similar, or uncertain), annotation_type (label, arrow, "
            "leader_line, point, marker, bounding_box, highlight, or "
            "numbered_callout), normalized anchor_coordinates and "
            "label_coordinates (objects with x and y from 0 to 1, or null), "
            "bounding_box (x, y, width, height from 0 to 1, or null), "
            "confidence from 0 to 1, evidence, and suggested_relationships "
            "(each with relation_type, target_object_id or target_label, "
            "confidence, and evidence). Use coordinates relative to the "
            "whole image. Only propose an existing ID when visual evidence "
            "supports the identity; similar names alone are not evidence. "
            "If identity is uncertain, use uncertain and null ID. For "
            "visually similar but distinct objects, use visually_similar. "
            "Do not infer unseen details. Return an empty objects list when "
            "nothing can be identified.\n"
            f"Existing project objects: {known_objects}"
        )

    def _validation_instructions(
        self,
        context: Mapping[str, Any],
        objects: Sequence[RegisteredObject],
    ) -> str:
        return (
            "Evaluate the supplied scene images against the scene and object "
            "requirements. Each image is labeled with its role; use that role "
            "as evidence_image_role and include timestamp_seconds only when "
            "the role or context provides a timestamp. Return one JSON object "
            "with summary and findings. Each finding must include category, "
            "object_id or null, expected_condition, observed_condition, "
            "evidence_image_role, timestamp_seconds or null, confidence from "
            "0 to 1, severity (INFO, WARNING, ERROR, or CRITICAL), "
            "explanation, and recommended_action (none, review, "
            "regenerate_reference, regenerate_video, or regenerate_both). "
            "Use only known object IDs. Treat every observation as a "
            "suggestion, not certainty. Camera motion, lighting, perspective, "
            "occlusion, and intended state transitions can explain visual "
            "differences. Do not claim physical correctness, exact geometry, "
            "or precise spatial measurement from semantic image analysis. "
            "Do not infer unseen details. Return an empty findings list when "
            "there is no evidence of a discrepancy.\n"
            "Validation context:\n"
            + json.dumps(context, ensure_ascii=False, separators=(",", ":"))
            + "\nKnown objects:\n"
            + json.dumps(
                _object_context(objects),
                ensure_ascii=False,
                separators=(",", ":"),
            )
        )

    def _request(self, request: Mapping[str, Any]) -> dict[str, Any]:
        last_error: Exception | None = None
        for attempt in range(self.retry_limit + 1):
            try:
                response = self.client.responses.create(
                    **dict(request),
                    timeout=self.timeout_seconds,
                )
                output_text = getattr(response, "output_text", None)
                if not isinstance(output_text, str) or not output_text.strip():
                    raise VisionAnalyzerError(
                        "Vision provider returned no structured text."
                    )
                data = json.loads(output_text)
                if not isinstance(data, dict):
                    raise VisionAnalyzerError(
                        "Vision provider response must be a JSON object."
                    )
                return data
            except VisionAnalyzerError:
                raise
            except Exception as exc:
                last_error = exc
                status_code = getattr(exc, "status_code", None)
                retryable = (
                    isinstance(exc, TimeoutError)
                    or status_code in {429, 500, 502, 503, 504}
                    or type(exc).__name__ in {
                        "APITimeoutError",
                        "APIConnectionError",
                    }
                )
                if not retryable or attempt >= self.retry_limit:
                    break
                time.sleep(min(0.25 * (attempt + 1), 1.0))
        raise VisionAnalyzerError(
            "Vision provider request failed: "
            f"{type(last_error).__name__}: {last_error}"
        ) from last_error


class CachedVisionAnalyzer:
    def __init__(
        self,
        analyzer: VisionAnalyzer,
        cache_directory: str | Path,
    ) -> None:
        self.analyzer = analyzer
        self.cache_directory = Path(cache_directory).expanduser()
        self.provider = analyzer.provider
        self.model = analyzer.model

    def analyze_image(
        self,
        image_path: str | Path,
        objects: Sequence[RegisteredObject] = (),
    ) -> VisualAnalysisResult:
        digest = image_sha256(image_path)
        key = self._key(
            "analysis",
            {
                "image_hash": digest,
                "objects": _object_context(objects),
            },
        )
        cached = self._read(key, VisualAnalysisResult)
        if cached is not None:
            return cached
        result = self.analyzer.analyze_image(image_path, objects)
        self._write(key, result.model_dump(mode="json"))
        return result

    def compare_images(
        self,
        first_image_path: str | Path,
        second_image_path: str | Path,
        objects: Sequence[RegisteredObject] = (),
    ) -> VisualComparisonResult:
        first_hash = image_sha256(first_image_path)
        second_hash = image_sha256(second_image_path)
        key = self._key(
            "comparison",
            {
                "first_image_hash": first_hash,
                "second_image_hash": second_hash,
                "objects": _object_context(objects),
            },
        )
        cached = self._read(key, VisualComparisonResult)
        if cached is not None:
            return cached
        result = self.analyzer.compare_images(
            first_image_path,
            second_image_path,
            objects,
        )
        self._write(key, result.model_dump(mode="json"))
        return result

    def validate_scene(
        self,
        images: Sequence[tuple[str, str | Path]],
        context: Mapping[str, Any],
        objects: Sequence[RegisteredObject] = (),
    ) -> VisualValidationAnalysisResult:
        image_inputs = [
            {
                "role": role,
                "sha256": image_sha256(path),
            }
            for role, path in images
        ]
        key = self._key(
            "scene_validation",
            {
                "images": image_inputs,
                "context": context,
                "objects": _object_context(objects),
            },
        )
        cached = self._read(key, VisualValidationAnalysisResult)
        if cached is not None:
            return cached
        result = self.analyzer.validate_scene(images, context, objects)
        self._write(key, result.model_dump(mode="json"))
        return result

    def _key(self, operation: str, inputs: Mapping[str, Any]) -> str:
        configuration = getattr(
            self.analyzer,
            "cache_identity",
            {"provider": self.provider, "model": self.model},
        )
        encoded = json.dumps(
            {
                "operation": operation,
                "configuration": configuration,
                "inputs": inputs,
            },
            sort_keys=True,
            ensure_ascii=False,
            separators=(",", ":"),
        )
        return hashlib.sha256(encoded.encode("utf-8")).hexdigest()

    def _read(self, key: str, model: type[Any]) -> Any | None:
        path = self.cache_directory / f"{key}.json"
        if not path.is_file():
            return None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            return model.model_validate(data)
        except (OSError, json.JSONDecodeError, ValueError) as exc:
            raise VisionAnalyzerError(
                f"Vision cache entry is invalid: {path}: {exc}"
            ) from exc

    def _write(self, key: str, value: Mapping[str, Any]) -> None:
        self.cache_directory.mkdir(parents=True, exist_ok=True)
        path = self.cache_directory / f"{key}.json"
        descriptor, temporary_name = tempfile.mkstemp(
            dir=self.cache_directory,
            prefix=f".{key}.",
            suffix=".tmp",
        )
        temporary_path = Path(temporary_name)
        try:
            with os.fdopen(descriptor, "w", encoding="utf-8") as cache_file:
                json.dump(value, cache_file, indent=2, ensure_ascii=False)
                cache_file.write("\n")
                cache_file.flush()
                os.fsync(cache_file.fileno())
            os.replace(temporary_path, path)
        finally:
            temporary_path.unlink(missing_ok=True)


AnalyzerFactory = Callable[[], VisionAnalyzer]
_ANALYZER_FACTORIES: dict[str, AnalyzerFactory] = {}


def register_vision_analyzer(
    provider: str,
    factory: AnalyzerFactory,
) -> None:
    name = provider.strip().lower()
    if not name or name == "manual":
        raise ValueError("A vision provider needs a non-manual name.")
    if name in _ANALYZER_FACTORIES:
        raise ValueError(f"Vision provider {name!r} is already registered.")
    _ANALYZER_FACTORIES[name] = factory


def _openai_factory() -> VisionAnalyzer:
    from app.config import (
        OPENAI_API_KEY,
        VISION_MAX_IMAGE_BYTES,
        VISION_MODEL,
        VISION_RETRY_LIMIT,
        VISION_TIMEOUT_SECONDS,
    )

    return OpenAIVisionAnalyzer(
        model=VISION_MODEL,
        api_key=OPENAI_API_KEY,
        timeout_seconds=VISION_TIMEOUT_SECONDS,
        retry_limit=VISION_RETRY_LIMIT,
        maximum_image_bytes=VISION_MAX_IMAGE_BYTES,
    )


register_vision_analyzer("openai", _openai_factory)


def create_vision_analyzer(
    provider: str | None = None,
) -> CachedVisionAnalyzer | None:
    from app.config import VISION_CACHE_DIR, VISION_PROVIDER

    selected = (provider or VISION_PROVIDER).strip().lower()
    if selected == "manual":
        return None
    factory = _ANALYZER_FACTORIES.get(selected)
    if factory is None:
        raise ValueError(
            f"Unknown vision provider {selected!r}; configured providers: "
            + ", ".join(sorted(_ANALYZER_FACTORIES))
        )
    return CachedVisionAnalyzer(factory(), VISION_CACHE_DIR)
