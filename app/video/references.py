from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Mapping, Sequence

from PIL import Image, ImageDraw, ImageFont, UnidentifiedImageError


class SceneReferenceStore:
    """Version and approve per-scene reference images in a run directory."""

    def __init__(self, run_directory: str | Path) -> None:
        self.run_directory = Path(run_directory)
        self.run_directory.mkdir(parents=True, exist_ok=True)
        self.path = self.run_directory / "scene_references.json"

    def _load(self) -> dict:
        if not self.path.is_file():
            return {"schema_version": 1, "scenes": {}}
        try:
            value = json.loads(self.path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"Scene reference manifest is not valid JSON: {self.path}"
            ) from exc
        if not isinstance(value, dict) or not isinstance(
            value.get("scenes"), dict
        ):
            raise ValueError(
                f"Scene reference manifest has an invalid shape: {self.path}"
            )
        return value

    def _save(self, manifest: dict) -> None:
        descriptor, temporary_name = tempfile.mkstemp(
            dir=self.run_directory,
            prefix=".scene_references.",
            suffix=".tmp",
        )
        temporary_path = Path(temporary_name)
        try:
            with os.fdopen(descriptor, "w", encoding="utf-8") as file:
                file.write(json.dumps(manifest, indent=2, ensure_ascii=False))
                file.flush()
                os.fsync(file.fileno())
            os.replace(temporary_path, self.path)
        finally:
            temporary_path.unlink(missing_ok=True)

    def record(
        self,
        scene_id: str,
        image_path: str | Path,
        *,
        source: str,
        approval_status: str = "pending",
        depends_on_scene_ids: Sequence[str] = (),
        metadata: Mapping[str, object] | None = None,
        activate: bool = True,
    ) -> dict[str, object]:
        if not scene_id.strip():
            raise ValueError("Scene ID must not be empty.")
        if not source.strip():
            raise ValueError("Reference source must not be empty.")
        if approval_status not in {"pending", "approved", "rejected"}:
            raise ValueError(
                "Reference approval status must be pending, approved, "
                "or rejected."
            )
        image = Path(image_path).resolve()
        if not image.is_file():
            raise FileNotFoundError(f"Scene reference image not found: {image}")
        try:
            with Image.open(image) as candidate:
                candidate.verify()
            with Image.open(image) as candidate:
                dimensions = list(candidate.size)
                image_format = candidate.format
        except (OSError, UnidentifiedImageError, ValueError) as exc:
            raise ValueError(
                f"Scene reference is not a readable image: {image}"
            ) from exc
        digest = hashlib.sha256(image.read_bytes()).hexdigest()

        manifest = self._load()
        scenes = manifest["scenes"]
        scene_record = scenes.setdefault(
            scene_id,
            {"active_version": None, "versions": []},
        )
        versions = scene_record["versions"]
        if not isinstance(versions, list):
            raise ValueError(
                f"Reference versions for {scene_id!r} must be a list."
            )
        version = max(
            (int(record["version"]) for record in versions),
            default=0,
        ) + 1
        record: dict[str, object] = {
            "version": version,
            "path": str(image),
            "sha256": digest,
            "format": image_format,
            "dimensions": dimensions,
            "source": source,
            "approval_status": approval_status,
            "depends_on_scene_ids": sorted(set(depends_on_scene_ids)),
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "metadata": dict(metadata or {}),
        }
        versions.append(record)
        if activate:
            scene_record["active_version"] = version
        self._save(manifest)
        return record

    def next_version(self, scene_id: str) -> int:
        scene_record = self._load()["scenes"].get(scene_id, {})
        versions = scene_record.get("versions", [])
        if not isinstance(versions, list):
            raise ValueError(
                f"Reference versions for {scene_id!r} must be a list."
            )
        return max(
            (int(record["version"]) for record in versions),
            default=0,
        ) + 1

    def set_approval(
        self,
        scene_id: str,
        version: int,
        approval_status: str,
    ) -> dict[str, object]:
        if approval_status not in {"approved", "rejected"}:
            raise ValueError(
                "Approval status must be 'approved' or 'rejected'."
            )
        manifest = self._load()
        try:
            versions = manifest["scenes"][scene_id]["versions"]
        except (KeyError, TypeError) as exc:
            raise ValueError(
                f"No reference versions are recorded for {scene_id!r}."
            ) from exc
        for record in versions:
            if record.get("version") == version:
                image_path = Path(str(record["path"]))
                if (
                    not image_path.is_file()
                    or hashlib.sha256(image_path.read_bytes()).hexdigest()
                    != record.get("sha256")
                ):
                    raise ValueError(
                        "Reference image is missing or its hash changed; "
                        "approval was not updated."
                    )
                record["approval_status"] = approval_status
                if approval_status == "approved":
                    manifest["scenes"][scene_id]["active_version"] = version
                self._save(manifest)
                return record
        raise ValueError(
            f"Reference version {version} was not found for {scene_id!r}."
        )

    def latest_approved(self, scene_id: str) -> dict[str, object] | None:
        manifest = self._load()
        scene_record = manifest["scenes"].get(scene_id)
        if not isinstance(scene_record, dict):
            return None
        active_version = scene_record.get("active_version")
        record = next(
            (
                item
                for item in scene_record.get("versions", [])
                if item.get("version") == active_version
            ),
            None,
        )
        if not isinstance(record, dict) or record.get("approval_status") != "approved":
            return None
        image_path = Path(str(record["path"]))
        if (
            image_path.is_file()
            and hashlib.sha256(image_path.read_bytes()).hexdigest()
            == record.get("sha256")
        ):
            return record
        raise ValueError(
            f"Approved reference for {scene_id!r} is missing or changed."
        )

    def active_reference(self, scene_id: str) -> dict[str, object] | None:
        manifest = self._load()
        scene_record = manifest["scenes"].get(scene_id)
        if not isinstance(scene_record, dict):
            return None
        active_version = scene_record.get("active_version")
        record = next(
            (
                item
                for item in scene_record.get("versions", [])
                if item.get("version") == active_version
            ),
            None,
        )
        if not isinstance(record, dict):
            return None
        image_path = Path(str(record["path"]))
        if (
            not image_path.is_file()
            or hashlib.sha256(image_path.read_bytes()).hexdigest()
            != record.get("sha256")
        ):
            raise ValueError(
                f"Active reference for {scene_id!r} is missing or changed."
            )
        return record

    def latest_pending(self, scene_id: str) -> dict[str, object] | None:
        manifest = self._load()
        scene_record = manifest["scenes"].get(scene_id)
        if not isinstance(scene_record, dict):
            return None
        pending = [
            record
            for record in scene_record.get("versions", [])
            if record.get("approval_status") == "pending"
        ]
        if not pending:
            return None
        record = max(pending, key=lambda item: int(item["version"]))
        image_path = Path(str(record["path"]))
        if (
            not image_path.is_file()
            or hashlib.sha256(image_path.read_bytes()).hexdigest()
            != record.get("sha256")
        ):
            raise ValueError(
                f"Pending reference for {scene_id!r} is missing or changed."
            )
        return record

    def affected_scenes(self, scene_id: str) -> tuple[str, ...]:
        """Return the changed scene and transitive reference dependents."""
        scenes = self._load()["scenes"]
        affected = {scene_id}
        while True:
            newly_affected = {
                candidate_id
                for candidate_id, scene_record in scenes.items()
                if candidate_id not in affected
                and any(
                    affected.intersection(
                        record.get("depends_on_scene_ids", ())
                    )
                    for record in scene_record.get("versions", [])
                )
            }
            if not newly_affected:
                return tuple(sorted(affected))
            affected.update(newly_affected)


def build_scene_reference_contact_sheet(
    references: Mapping[str, str | Path],
    output_path: str | Path,
    *,
    columns: int = 3,
    cell_size: tuple[int, int] = (360, 250),
) -> Path:
    if not references:
        raise ValueError("At least one scene reference is required.")
    if columns <= 0 or any(value <= 0 for value in cell_size):
        raise ValueError("Contact-sheet dimensions must be positive.")
    output = Path(output_path)
    if output.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing contact sheet: {output}"
        )
    entries = []
    for scene_id, raw_path in references.items():
        path = Path(raw_path)
        if not path.is_file():
            raise FileNotFoundError(
                f"Reference for scene {scene_id!r} was not found: {path}"
            )
        try:
            with Image.open(path) as image:
                image.verify()
            with Image.open(path) as image:
                entries.append((scene_id, image.convert("RGB").copy()))
        except (OSError, UnidentifiedImageError, ValueError) as exc:
            raise ValueError(
                f"Reference for scene {scene_id!r} is unreadable: {path}"
            ) from exc

    label_height = 30
    rows = math.ceil(len(entries) / columns)
    sheet = Image.new(
        "RGB",
        (columns * cell_size[0], rows * (cell_size[1] + label_height)),
        (245, 245, 245),
    )
    draw = ImageDraw.Draw(sheet)
    for index, (scene_id, image) in enumerate(entries):
        column = index % columns
        row = index // columns
        x = column * cell_size[0]
        y = row * (cell_size[1] + label_height)
        image.thumbnail(cell_size, Image.Resampling.LANCZOS)
        image_x = x + (cell_size[0] - image.width) // 2
        image_y = y + (cell_size[1] - image.height) // 2
        sheet.paste(image, (image_x, image_y))
        draw.text(
            (x + 8, y + cell_size[1] + 5),
            scene_id,
            fill=(20, 20, 20),
            font=ImageFont.load_default(),
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(output)
    return output


def select_scene_reference(
    *,
    own_approved_reference: str | Path | None,
    predecessor_ending_frame: str | Path | None,
    preferred_source: str = "scene",
) -> tuple[Path | None, str]:
    if preferred_source not in {"scene", "predecessor"}:
        raise ValueError(
            "preferred_source must be 'scene' or 'predecessor'."
        )
    candidates = (
        (
            ("scene", own_approved_reference),
            ("predecessor", predecessor_ending_frame),
        )
        if preferred_source == "scene"
        else (
            ("predecessor", predecessor_ending_frame),
            ("scene", own_approved_reference),
        )
    )
    for source, value in candidates:
        if value is not None:
            path = Path(value)
            if not path.is_file():
                raise FileNotFoundError(
                    f"Selected {source} reference does not exist: {path}"
                )
            return path, f"Selected the {source} reference by explicit policy."
    return None, "No reference image was supplied."
