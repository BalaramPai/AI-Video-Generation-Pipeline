from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Mapping

from app.video.backends.base import BackendCapabilities


@dataclass(frozen=True)
class BackendRoute:
    backend_id: str
    backend_type: str
    required_capabilities: tuple[str, ...]
    capabilities_used: tuple[str, ...]
    reason: str
    alternatives: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, object]:
        return {
            "backend_id": self.backend_id,
            "backend_type": self.backend_type,
            "required_capabilities": list(self.required_capabilities),
            "capabilities_used": list(self.capabilities_used),
            "reason": self.reason,
            "alternatives": list(self.alternatives),
        }


class BackendRegistry:
    def __init__(
        self,
        capabilities: Iterable[BackendCapabilities] = (),
    ) -> None:
        self._backends: dict[str, BackendCapabilities] = {}
        for descriptor in capabilities:
            self.register(descriptor)

    def register(self, descriptor: BackendCapabilities) -> None:
        if not descriptor.backend_id.strip():
            raise ValueError("Backend ID must not be empty.")
        if descriptor.backend_id in self._backends:
            raise ValueError(
                f"Backend {descriptor.backend_id!r} is already registered."
            )
        self._backends[descriptor.backend_id] = descriptor

    def get(self, backend_id: str) -> BackendCapabilities:
        try:
            return self._backends[backend_id]
        except KeyError as exc:
            raise ValueError(
                f"Unknown backend {backend_id!r}. Available backends: "
                f"{', '.join(sorted(self._backends)) or '(none)'}."
            ) from exc

    def list(self) -> tuple[BackendCapabilities, ...]:
        return tuple(self._backends[key] for key in sorted(self._backends))

    def route(
        self,
        required_capabilities: Iterable[str],
        *,
        backend_type: str | None = None,
        preferred_backend: str | None = None,
        aspect_ratio: str | None = None,
        duration_seconds: int | None = None,
        output_format: str | None = None,
        resolution: tuple[int, int] | None = None,
    ) -> BackendRoute:
        required = tuple(sorted(set(required_capabilities)))
        normalized_format = (
            output_format.casefold()
            if output_format is not None
            else None
        )

        def supports_execution(descriptor: BackendCapabilities) -> bool:
            if duration_seconds is not None:
                if (
                    descriptor.minimum_duration_seconds is not None
                    and duration_seconds
                    < descriptor.minimum_duration_seconds
                ):
                    return False
                if (
                    descriptor.maximum_duration_seconds is not None
                    and duration_seconds
                    > descriptor.maximum_duration_seconds
                ):
                    return False
            if resolution is not None and descriptor.maximum_resolution is not None:
                if (
                    resolution[0] > descriptor.maximum_resolution[0]
                    or resolution[1] > descriptor.maximum_resolution[1]
                ):
                    return False
            return not (
                normalized_format is not None
                and descriptor.supported_output_formats
                and normalized_format
                not in {
                    value.casefold()
                    for value in descriptor.supported_output_formats
                }
            )

        candidates = [
            descriptor
            for descriptor in self._backends.values()
            if descriptor.available
            and (backend_type is None or descriptor.backend_type == backend_type)
            and set(required).issubset(descriptor.features)
            and (
                aspect_ratio is None
                or not descriptor.supported_aspect_ratios
                or aspect_ratio in descriptor.supported_aspect_ratios
            )
            and supports_execution(descriptor)
        ]
        if preferred_backend is not None:
            preferred = self.get(preferred_backend)
            if not preferred.available:
                reason = preferred.unavailable_reason or "not available"
                raise ValueError(
                    f"Requested backend {preferred_backend!r} is unavailable: "
                    f"{reason}."
                )
            if backend_type is not None and preferred.backend_type != backend_type:
                raise ValueError(
                    f"Requested backend {preferred_backend!r} is not a "
                    f"{backend_type!r} backend."
                )
            missing = set(required) - preferred.features
            if (
                aspect_ratio is not None
                and preferred.supported_aspect_ratios
                and aspect_ratio not in preferred.supported_aspect_ratios
            ):
                raise ValueError(
                    f"Requested backend {preferred_backend!r} does not "
                    f"support aspect ratio {aspect_ratio!r}."
                )
            if missing:
                raise ValueError(
                    f"Requested backend {preferred_backend!r} lacks required "
                    f"capabilities: {', '.join(sorted(missing))}."
                )
            if not supports_execution(preferred):
                raise ValueError(
                    f"Requested backend {preferred_backend!r} cannot execute "
                    f"this scene's duration/output format "
                    f"({duration_seconds}s, {normalized_format or 'unspecified'})"
                    + (
                        f" or resolution {resolution[0]}x{resolution[1]}."
                        if resolution is not None
                        else "."
                    )
                )
            candidates = [
                preferred,
                *(item for item in candidates if item.backend_id != preferred_backend),
            ]
            reason = "Selected by explicit user preference."
        else:
            if not candidates:
                unavailable = [
                    item
                    for item in self._backends.values()
                    if backend_type is None or item.backend_type == backend_type
                ]
                missing = sorted(
                    {
                        capability
                        for item in unavailable
                        for capability in set(required) - item.features
                    }
                )
                execution_requirement = ""
                if duration_seconds is not None:
                    execution_requirement += (
                        f" for duration {duration_seconds} seconds"
                    )
                if resolution is not None:
                    execution_requirement += (
                        f" and resolution {resolution[0]}x{resolution[1]}"
                    )
                if normalized_format is not None:
                    execution_requirement += (
                        f" and output format {normalized_format}"
                    )
                raise ValueError(
                    "No available backend satisfies the scene requirements"
                    + (
                        f"; missing capabilities include {', '.join(missing)}."
                        if missing
                        else execution_requirement + "."
                    )
                )
            candidates.sort(key=lambda item: item.backend_id)
            reason = "Selected the first available backend satisfying all requirements."

        selected = candidates[0]
        return BackendRoute(
            backend_id=selected.backend_id,
            backend_type=selected.backend_type,
            required_capabilities=required,
            capabilities_used=tuple(
                sorted(set(required).intersection(selected.features))
            ),
            reason=reason,
            alternatives=tuple(item.backend_id for item in candidates[1:]),
        )

    def route_combination(
        self,
        requirement_groups: Mapping[str, Iterable[str]],
        *,
        preferred_backends: Mapping[str, str] | None = None,
        backend_types: Mapping[str, str] | None = None,
        aspect_ratio: str | None = None,
    ) -> dict[str, BackendRoute]:
        if not requirement_groups:
            return {}
        preferred = dict(preferred_backends or {})
        types = dict(backend_types or {})
        unknown_groups = set(preferred) - set(requirement_groups)
        unknown_groups.update(set(types) - set(requirement_groups))
        if unknown_groups:
            raise ValueError(
                "Backend preferences reference unknown capability groups: "
                + ", ".join(sorted(unknown_groups))
            )
        return {
            group: self.route(
                requirements,
                backend_type=types.get(group),
                preferred_backend=preferred.get(group),
                aspect_ratio=aspect_ratio,
                duration_seconds=None,
                output_format=None,
                resolution=None,
            )
            for group, requirements in requirement_groups.items()
        }
