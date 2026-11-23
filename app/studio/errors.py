from __future__ import annotations

from typing import Any


class StudioError(Exception):
    """An expected, user-facing failure with a stable machine-readable code."""

    status = 400

    def __init__(
        self,
        code: str,
        message: str,
        *,
        status: int | None = None,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        if status is not None:
            self.status = status
        self.details = details or {}

    def to_payload(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "error": {"code": self.code, "message": self.message}
        }
        if self.details:
            payload["error"]["details"] = self.details
        return payload


class NotFound(StudioError):
    status = 404

    def __init__(self, what: str, identifier: str) -> None:
        super().__init__(
            "not_found",
            f"{what} {identifier!r} was not found.",
        )


class Conflict(StudioError):
    status = 409

    def __init__(
        self,
        code: str,
        message: str,
        *,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(code, message, details=details)
