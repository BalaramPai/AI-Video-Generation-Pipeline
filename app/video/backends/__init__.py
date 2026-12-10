from app.video.backends.base import (
    BackendCapabilities,
    BackendExecutionResult,
    SceneBackend,
)
from app.video.backends.registry import BackendRegistry, BackendRoute


def create_backend_registry(
    *,
    include_blender: bool = True,
    runway_model: str | None = None,
) -> BackendRegistry:
    from app.video.backends.catalog import create_backend_registry as create

    if runway_model is None:
        return create(include_blender=include_blender)
    return create(
        include_blender=include_blender,
        runway_model=runway_model,
    )


__all__ = [
    "BackendCapabilities",
    "BackendExecutionResult",
    "BackendRegistry",
    "BackendRoute",
    "SceneBackend",
    "create_backend_registry",
]
