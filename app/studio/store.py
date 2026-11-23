from __future__ import annotations

import json
import os
import re
import threading
import time
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from app.studio.errors import NotFound, StudioError
from app.studio.models import Project


_PROJECT_ID = re.compile(r"proj_[0-9a-f]{10}")


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def new_id(prefix: str, length: int = 10) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:length]}"


def atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        with temporary.open("wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        for attempt in range(8):
            try:
                os.replace(temporary, path)
                return
            except PermissionError:
                # Windows briefly denies replacement while a reader has the
                # destination open.
                if attempt == 7:
                    raise
                time.sleep(0.05 * (attempt + 1))
    finally:
        temporary.unlink(missing_ok=True)


def atomic_write_json(path: Path, value: Any) -> None:
    atomic_write_bytes(
        path,
        json.dumps(value, indent=2, ensure_ascii=False).encode("utf-8"),
    )


class ProjectStore:
    """Filesystem persistence with one directory and one lock per project."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root).expanduser().resolve()
        self.projects_root = self.root / "projects"
        self.projects_root.mkdir(parents=True, exist_ok=True)
        self._locks: dict[str, threading.RLock] = {}
        self._guard = threading.Lock()

    @staticmethod
    def validate_project_id(project_id: str) -> str:
        if not isinstance(project_id, str) or not _PROJECT_ID.fullmatch(
            project_id
        ):
            raise NotFound("Project", str(project_id)[:40])
        return project_id

    def project_dir(self, project_id: str) -> Path:
        self.validate_project_id(project_id)
        return self.projects_root / project_id

    def _lock(self, project_id: str) -> threading.RLock:
        with self._guard:
            return self._locks.setdefault(project_id, threading.RLock())

    def _document_path(self, project_id: str) -> Path:
        return self.project_dir(project_id) / "project.json"

    def exists(self, project_id: str) -> bool:
        try:
            return self._document_path(project_id).is_file()
        except StudioError:
            return False

    def create(self, name: str) -> Project:
        project_id = new_id("proj")
        now = utc_now()
        project = Project(
            project_id=project_id,
            name=name,
            created_at=now,
            updated_at=now,
            history=[
                {"at": now, "event": "project_created", "detail": name}
            ],
        )
        directory = self.project_dir(project_id)
        directory.mkdir(parents=True, exist_ok=False)
        with self._lock(project_id):
            atomic_write_json(
                self._document_path(project_id),
                project.model_dump(mode="json"),
            )
        return project

    def load(self, project_id: str) -> Project:
        path = self._document_path(project_id)
        if not path.is_file():
            raise NotFound("Project", project_id)
        last_error: Exception | None = None
        for attempt in range(5):
            try:
                return Project.model_validate_json(
                    path.read_text(encoding="utf-8")
                )
            except (PermissionError, json.JSONDecodeError) as exc:
                last_error = exc
                time.sleep(0.05 * (attempt + 1))
        raise StudioError(
            "project_unreadable",
            f"Project {project_id} could not be read: {last_error}",
            status=500,
        )

    def list_projects(self) -> list[Project]:
        projects: list[Project] = []
        for entry in sorted(self.projects_root.iterdir()):
            if not entry.is_dir() or not _PROJECT_ID.fullmatch(entry.name):
                continue
            try:
                projects.append(self.load(entry.name))
            except StudioError:
                continue
        projects.sort(key=lambda item: item.updated_at, reverse=True)
        return projects

    @contextmanager
    def locked(self, project_id: str) -> Iterator[Project]:
        """Load, mutate under an exclusive lock, and atomically persist."""
        with self._lock(project_id):
            project = self.load(project_id)
            yield project
            project.revision += 1
            project.updated_at = utc_now()
            atomic_write_json(
                self._document_path(project_id),
                project.model_dump(mode="json"),
            )

    def resolve(self, project_id: str, relative: str) -> Path:
        """Resolve a stored relative path, refusing anything outside the project."""
        base = self.project_dir(project_id).resolve()
        candidate = (base / relative).resolve()
        if base != candidate and base not in candidate.parents:
            raise StudioError(
                "path_outside_project",
                "The artifact path is outside the project workspace.",
                status=403,
            )
        return candidate

    def relative(self, project_id: str, absolute: str | Path) -> str:
        base = self.project_dir(project_id).resolve()
        path = Path(absolute).resolve()
        try:
            return path.relative_to(base).as_posix()
        except ValueError as exc:
            raise StudioError(
                "path_outside_project",
                "The artifact is outside the project workspace.",
                status=500,
            ) from exc
