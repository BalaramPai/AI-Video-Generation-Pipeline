from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Protocol


@dataclass(frozen=True)
class BackendCapabilities:
    backend_id: str
    backend_type: str
    features: frozenset[str]
    available: bool = True
    unavailable_reason: str | None = None
    supported_aspect_ratios: tuple[str, ...] = ()
    supported_output_formats: tuple[str, ...] = ()
    minimum_duration_seconds: int | None = None
    maximum_duration_seconds: int | None = None
    maximum_reference_images: int | None = None
    maximum_resolution: tuple[int, int] | None = None

    def to_dict(self) -> dict[str, object]:
        value = asdict(self)
        value["features"] = sorted(self.features)
        return value


@dataclass(frozen=True)
class BackendExecutionResult:
    backend_id: str
    output_path: str
    output_type: str
    metadata: dict[str, object]


class SceneBackend(Protocol):
    capabilities: BackendCapabilities
