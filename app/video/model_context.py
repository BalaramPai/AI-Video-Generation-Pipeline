"""Per-request Runway model selection.

``RUNWAY_MODEL`` from the environment remains the default. A caller that runs
one job with a specific model (e.g. the studio generating a clip with a
user-selected model) wraps the job in ``use_runway_model(model_id)``. The
override is a ContextVar, so it is local to the running thread/context:
concurrent jobs with different models cannot affect each other.
"""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from typing import Iterator

_RUNWAY_MODEL_OVERRIDE: ContextVar[str | None] = ContextVar(
    "runway_model_override", default=None
)


def runway_model_override() -> str | None:
    return _RUNWAY_MODEL_OVERRIDE.get()


def resolve_runway_model(default: str) -> str:
    """The override when set, otherwise ``default`` (the module's RUNWAY_MODEL)."""
    return _RUNWAY_MODEL_OVERRIDE.get() or default


@contextmanager
def use_runway_model(model_id: str | None) -> Iterator[None]:
    if model_id:
        from app.video.providers.runway_models import get_model

        get_model(model_id)  # validate before any work starts
    token = _RUNWAY_MODEL_OVERRIDE.set(model_id or None)
    try:
        yield
    finally:
        _RUNWAY_MODEL_OVERRIDE.reset(token)
