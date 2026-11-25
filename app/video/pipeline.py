import hashlib
import json
import logging
import os
import re
import shutil
import tempfile
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path
from typing import Callable, Literal, Mapping
from uuid import uuid4

from PIL import Image, UnidentifiedImageError

from app.assets.image_generator import (
    IMAGE_PROMPT_MAX_TOKENS,
    _token_count,
    _image_prompt_length,
    _image_prompt_limit,
    append_scene_image_context,
    build_scene_negative_prompt,
    build_initial_scene_negative_prompt,
    build_continuity_image_prompt,
    build_initial_scene_image_prompt,
    generate_scene_image,
    generate_scene_image_from_reference,
)
from app.video.model_context import resolve_runway_model
from app.config import (
    CONTINUITY_IMAGE_MODE,
    IMAGE_PROVIDER,
    IMAGE_TO_IMAGE_STRENGTH,
    RUNWAY_API_SECRET,
    RUNWAY_IMAGE_TIMEOUT_SECONDS,
    RUNWAY_MODEL,
    VEO_MODEL,
    VIDEO_PROVIDER,
)
from app.prompt_validation import PromptLimitError
from app.storyboard.generator import validate_storyboard_continuity
from app.storyboard.models import Scene, Storyboard
from app.video.composer import (
    calculate_scene_frame_counts,
    concatenate_clips,
    extract_first_frame,
    normalize_video_clip,
    probe_video,
)
from app.video.continuity import build_continuity_reference
from app.video.frame_extractor import extract_last_frames
from app.video.backends import create_backend_registry
from app.video.blender import (
    BlenderBackend,
    blender_specification_for_scene,
)
from app.video.genres import strategy_for_storyboard
from app.video.genres.base import GenreStrategy
from app.video.generator import generate_scene_video
from app.video.layer_execution import (
    execute_scene_layers,
    local_layer_source,
    prepare_local_base_first_frame,
)
from app.video.providers.base import VideoGenerationResult
from app.video.planning import plan_storyboard
from app.video.scene_spec import compile_scene


logger = logging.getLogger(__name__)

_PENDING_IMAGE_TASK_STATUSES = {"PENDING", "THROTTLED", "RUNNING"}
_MANIFEST_REPLACE_RETRY_DELAYS_SECONDS = (0.05, 0.1, 0.2, 0.4, 0.8)

ImageReviewCallback = Callable[[Scene, Path], bool]
ContinuityReviewCallback = Callable[[Scene, Scene, Path], bool]
WorkflowCheckpoint = Callable[[str, str | None], None]
PaidRequestGuard = Callable[[str, str, str, bool], None]
ValidationApprovalCallback = Callable[[Mapping[str, object]], bool]
ImageGenerationApprovalCallback = Callable[
    [Scene, str, Path, dict[str, str | int]],
    bool,
]


class ImageReviewDeclined(RuntimeError):
    """Raised when a user declines the pre-generation image review."""


class ImageReviewRequired(RuntimeError):
    """Raised when a required image approval callback was not provided."""


class ImageGenerationApprovalDeclined(RuntimeError):
    """Raised when paid initial-image generation is rejected."""


class ImageGenerationApprovalRequired(RuntimeError):
    """Raised when paid image generation lacks explicit approval."""


class CompositionApprovalRequired(RuntimeError):
    """Raised when validation findings have not been approved for composition."""


class ContinuityReviewDeclined(RuntimeError):
    """Raised when a selected predecessor frame is rejected."""


def _selected_video_model(provider_name: str | None = None) -> str:
    selected_provider = VIDEO_PROVIDER if provider_name is None else provider_name
    if selected_provider == "runway":
        return resolve_runway_model(RUNWAY_MODEL)
    if selected_provider == "veo":
        return VEO_MODEL
    return "local-ffmpeg"


def _write_scene_diagnostics(path: Path, diagnostics: dict) -> None:
    path.write_text(
        json.dumps(diagnostics, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def _write_run_manifest(path: Path, manifest: dict) -> None:
    temporary_descriptor, temporary_name = tempfile.mkstemp(
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".tmp",
    )
    temporary_path = Path(temporary_name)
    try:
        with os.fdopen(
            temporary_descriptor,
            "w",
            encoding="utf-8",
        ) as temporary_file:
            temporary_file.write(
                json.dumps(manifest, indent=2, ensure_ascii=False)
            )
            temporary_file.flush()
            os.fsync(temporary_file.fileno())
        for attempt in range(
            len(_MANIFEST_REPLACE_RETRY_DELAYS_SECONDS) + 1
        ):
            try:
                os.replace(temporary_path, path)
                return
            except PermissionError:
                if attempt == len(_MANIFEST_REPLACE_RETRY_DELAYS_SECONDS):
                    raise
                delay = _MANIFEST_REPLACE_RETRY_DELAYS_SECONDS[attempt]
                logger.warning(
                    "Manifest replacement was denied; retrying",
                    extra={
                        "manifest_path": str(path),
                        "attempt": attempt + 1,
                        "maximum_attempts": (
                            len(_MANIFEST_REPLACE_RETRY_DELAYS_SECONDS) + 1
                        ),
                        "retry_delay_seconds": delay,
                    },
                )
                time.sleep(delay)
    finally:
        try:
            temporary_path.unlink(missing_ok=True)
        except OSError as exc:
            logger.warning(
                "Could not remove temporary manifest file",
                extra={
                    "temporary_manifest_path": str(temporary_path),
                    "error": f"{type(exc).__name__}: {exc}",
                },
            )


def _record_image_provider_metadata(
    metadata_path: Path | None,
    diagnostics: dict,
    manifest_scene: dict,
) -> None:
    if metadata_path is None or not metadata_path.is_file():
        return
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if not isinstance(metadata, dict):
        raise ValueError(
            f"Image-generation metadata must be a JSON object: {metadata_path}"
        )
    diagnostics["image_provider_metadata"] = metadata
    diagnostics["image_provider_generation_id"] = metadata.get("task_id")
    diagnostics["image_provider_request_parameters"] = metadata.get(
        "request_parameters"
    )
    diagnostics["image_estimated_cost_credits"] = metadata.get(
        "estimated_cost_credits"
    )
    diagnostics["image_final_cost_credits"] = metadata.get(
        "final_cost_credits"
    )
    manifest_scene.update(
        {
            "image_provider_task_id": metadata.get("task_id"),
            "image_provider_request_parameters": metadata.get(
                "request_parameters"
            ),
            "image_estimated_cost_credits": metadata.get(
                "estimated_cost_credits"
            ),
            "image_final_cost_credits": metadata.get(
                "final_cost_credits"
            ),
        }
    )


def _create_run_directory(
    output_root: Path,
    run_id: str | None = None,
) -> tuple[str, Path]:
    output_root.mkdir(parents=True, exist_ok=True)
    if run_id is None:
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        run_id = f"run_{timestamp}_{uuid4().hex[:8]}"
    if (
        not run_id
        or run_id in {".", ".."}
        or Path(run_id).name != run_id
        or any(character in run_id for character in ("/", "\\"))
    ):
        raise ValueError("run_id must be a non-empty directory name.")
    run_directory = output_root / run_id
    try:
        run_directory.mkdir()
    except FileExistsError as exc:
        raise FileExistsError(
            f"Generation run directory already exists and will not be "
            f"overwritten: {run_directory}"
        ) from exc
    return run_id, run_directory


def _load_resumable_run(
    storyboard: Storyboard,
    run_directory: Path,
    motion_prompts: list[str],
) -> tuple[str, dict, int, list[str], str | None]:
    run_directory = run_directory.resolve()
    if not run_directory.is_dir():
        raise FileNotFoundError(
            f"Resume run directory was not found: {run_directory}"
        )
    manifest_path = run_directory / "generation_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"Run manifest was not found: {manifest_path}"
        )
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"Run manifest is not valid JSON: {manifest_path}"
        ) from exc
    if not isinstance(manifest, dict):
        raise ValueError(f"Run manifest must contain an object: {manifest_path}")

    run_id = manifest.get("run_id")
    if run_id != run_directory.name:
        raise ValueError(
            "Run manifest ID does not match the selected directory."
        )
    if manifest.get("provider") != VIDEO_PROVIDER:
        raise ValueError(
            "Resume provider does not match the existing run manifest."
        )
    if manifest.get("model") != _selected_video_model():
        raise ValueError(
            "Resume model does not match the existing run manifest."
        )

    snapshot_value = manifest.get("storyboard_snapshot")
    if not isinstance(snapshot_value, str) or not snapshot_value:
        raise ValueError("Run manifest has no storyboard snapshot path.")
    snapshot_path = Path(snapshot_value)
    expected_snapshot_path = run_directory / "storyboard.json"
    if snapshot_path.resolve() != expected_snapshot_path.resolve():
        raise ValueError(
            "Run manifest storyboard snapshot is outside the selected "
            "run directory."
        )
    if not snapshot_path.is_file():
        raise FileNotFoundError(
            f"Run storyboard snapshot was not found: {snapshot_path}"
        )
    if _sha256_file(snapshot_path) != manifest.get("storyboard_sha256"):
        raise ValueError("Run storyboard snapshot hash does not match manifest.")
    try:
        saved_storyboard = json.loads(
            snapshot_path.read_text(encoding="utf-8")
        )
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"Run storyboard snapshot is not valid JSON: {snapshot_path}"
        ) from exc
    if saved_storyboard != storyboard.model_dump(mode="json"):
        raise ValueError(
            "The supplied storyboard does not match the saved run snapshot."
        )

    scene_records = manifest.get("scenes")
    if not isinstance(scene_records, dict):
        raise ValueError("Run manifest has no valid scene records.")
    storyboard_scene_ids = {scene.id for scene in storyboard.scenes}
    if scene_records.keys() - storyboard_scene_ids:
        raise ValueError("Run manifest contains scenes outside the storyboard.")

    completed_clip_paths = []
    start_index = 0
    incomplete_scene_seen = False
    pending_task_scene_id: str | None = None
    for index, scene in enumerate(storyboard.scenes):
        record = scene_records.get(scene.id)
        if incomplete_scene_seen:
            if record is not None:
                raise ValueError(
                    "Run manifest has scene records after the first "
                    "incomplete scene; refusing non-sequential resume."
                )
            continue
        if not isinstance(record, dict) or record.get("status") != "completed":
            incomplete_scene_seen = True
            start_index = index
            if record is not None:
                scene_specification = compile_scene(storyboard, scene)
                if scene_specification.layers:
                    layer_records = record.get("layers", {})
                    if not isinstance(layer_records, dict):
                        raise ValueError(
                            f"Layer records for {scene.id} are invalid."
                        )
                    known_layer_ids = {
                        layer.layer_id for layer in scene_specification.layers
                    }
                    unknown_layer_ids = set(layer_records) - known_layer_ids
                    if unknown_layer_ids:
                        raise ValueError(
                            f"Run manifest contains unknown layers for "
                            f"{scene.id}: {', '.join(sorted(unknown_layer_ids))}."
                        )
                    for layer_id, layer_record in layer_records.items():
                        if not isinstance(layer_record, dict):
                            raise ValueError(
                                f"Layer record {layer_id!r} is invalid."
                            )
                        pending_output = layer_record.get(
                            "pending_output_path"
                        )
                        request_state = layer_record.get(
                            "provider_request_state"
                        )
                        if request_state in {"in_progress", "outcome_unknown"}:
                            pending_path = (
                                Path(pending_output)
                                if isinstance(pending_output, str)
                                else None
                            )
                            task_state_path = (
                                pending_path.with_name(
                                    f"{pending_path.stem}.runway-task.json"
                                )
                                if pending_path is not None
                                else None
                            )
                            resumable_runway_task = False
                            if (
                                layer_record.get("backend") == "runway"
                                and task_state_path is not None
                                and task_state_path.is_file()
                            ):
                                try:
                                    task_state = json.loads(
                                        task_state_path.read_text(
                                            encoding="utf-8"
                                        )
                                    )
                                except json.JSONDecodeError as exc:
                                    raise ValueError(
                                        "Saved hybrid Runway task state is "
                                        f"invalid: {task_state_path}"
                                    ) from exc
                                if (
                                    isinstance(task_state, dict)
                                    and task_state.get("status")
                                    == "submission_pending"
                                ):
                                    raise ValueError(
                                        "A hybrid Runway submission has an "
                                        "uncertain outcome. Check provider "
                                        "task history before retrying."
                                    )
                                resumable_runway_task = (
                                    isinstance(task_state, dict)
                                    and task_state.get("status") == "submitted"
                                )
                            completed_provider_output = (
                                request_state == "completed"
                                and pending_path is not None
                                and pending_path.is_file()
                            )
                            if not (
                                resumable_runway_task
                                or completed_provider_output
                            ):
                                raise ValueError(
                                    f"Layer {layer_id!r} may have an "
                                    "in-flight provider request without a "
                                    "recoverable task. Check provider history "
                                    "before resuming to avoid a duplicate."
                                )
                    video_prompt_path = run_directory / (
                        f"scene_{index + 1:03d}_video_prompt.txt"
                    )
                    if (
                        not video_prompt_path.is_file()
                        or video_prompt_path.read_text(encoding="utf-8")
                        != motion_prompts[index]
                    ):
                        raise ValueError(
                            f"Saved video prompt for {scene.id} is missing "
                            "or differs from the current storyboard."
                        )
                    first_frame_value = record.get("first_frame_image_path")
                    first_frame_hash = record.get(
                        "first_frame_image_sha256"
                    )
                    scene_image_value = record.get("scene_image_path")
                    diagnostics_value = record.get("diagnostics_path")
                    if not all(
                        isinstance(value, str)
                        for value in (
                            first_frame_value,
                            first_frame_hash,
                            scene_image_value,
                            diagnostics_value,
                        )
                    ):
                        raise ValueError(
                            f"Layered scene {scene.id} is missing saved "
                            "image or diagnostics evidence."
                        )
                    first_frame_path = Path(first_frame_value).resolve()
                    scene_image_path = Path(scene_image_value).resolve()
                    diagnostics_path = Path(diagnostics_value).resolve()
                    if (
                        first_frame_path.parent != run_directory.resolve()
                        or not first_frame_path.is_file()
                        or _sha256_file(first_frame_path) != first_frame_hash
                        or scene_image_path.parent != run_directory.resolve()
                        or not scene_image_path.is_file()
                        or diagnostics_path.parent != run_directory.resolve()
                        or not diagnostics_path.is_file()
                    ):
                        raise ValueError(
                            f"Layered scene {scene.id} saved evidence is "
                            "missing or changed."
                        )
                    pending_task_scene_id = scene.id
                    continue
                task_state_path = run_directory / (
                    f"scene_{index + 1:03d}.runway-task.json"
                )
                if record.get("provider") != "runway" or not task_state_path.is_file():
                    raise ValueError(
                        f"Scene {scene.id} is partially recorded without a "
                        "recoverable Runway task; refusing to repeat or "
                        "overwrite incomplete generation evidence."
                    )
                try:
                    task_state = json.loads(
                        task_state_path.read_text(encoding="utf-8")
                    )
                except json.JSONDecodeError as exc:
                    raise ValueError(
                        f"Runway task state is invalid: {task_state_path}"
                    ) from exc
                if (
                    not isinstance(task_state, dict)
                    or task_state.get("status") != "submitted"
                    or not isinstance(task_state.get("task_id"), str)
                    or not task_state["task_id"].strip()
                ):
                    raise ValueError(
                        f"Runway task state for {scene.id} is not safe to "
                        "resume. A submission-pending marker has an "
                        "uncertain outcome and must be checked manually."
                    )
                video_prompt_path = run_directory / (
                    f"scene_{index + 1:03d}_video_prompt.txt"
                )
                if (
                    not video_prompt_path.is_file()
                    or video_prompt_path.read_text(encoding="utf-8")
                    != motion_prompts[index]
                ):
                    raise ValueError(
                        f"Saved video prompt for {scene.id} is missing or "
                        "differs from the current storyboard."
                    )
                first_frame_value = record.get("first_frame_image_path")
                first_frame_hash = record.get("first_frame_image_sha256")
                if not isinstance(first_frame_value, str) or not isinstance(
                    first_frame_hash, str
                ):
                    raise ValueError(
                        f"Scene {scene.id} has no verified first-frame "
                        "evidence for task recovery."
                    )
                first_frame_path = Path(first_frame_value).resolve()
                if (
                    first_frame_path.parent != run_directory.resolve()
                    or not first_frame_path.is_file()
                    or _sha256_file(first_frame_path) != first_frame_hash
                ):
                    raise ValueError(
                        f"Scene {scene.id} first-frame evidence is missing "
                        "or changed."
                    )
                input_snapshot_value = task_state.get("input_snapshot")
                if not isinstance(input_snapshot_value, str):
                    raise ValueError(
                        f"Runway task state for {scene.id} has no input "
                        "snapshot."
                    )
                input_snapshot = Path(input_snapshot_value).resolve()
                if (
                    input_snapshot.parent != run_directory.resolve()
                    or not input_snapshot.is_file()
                    or _sha256_file(input_snapshot) != first_frame_hash
                ):
                    raise ValueError(
                        f"Runway input snapshot for {scene.id} is missing "
                        "or does not match the approved first frame."
                    )
                diagnostics_value = record.get("diagnostics_path")
                diagnostics_path = (
                    Path(diagnostics_value).resolve()
                    if isinstance(diagnostics_value, str)
                    else Path()
                )
                if (
                    not diagnostics_value
                    or diagnostics_path.parent != run_directory.resolve()
                    or not diagnostics_path.is_file()
                ):
                    raise ValueError(
                        f"Scene {scene.id} diagnostics are missing for "
                        "task recovery."
                    )
                try:
                    diagnostics = json.loads(
                        diagnostics_path.read_text(encoding="utf-8")
                    )
                except json.JSONDecodeError as exc:
                    raise ValueError(
                        f"Scene {scene.id} diagnostics are invalid."
                    ) from exc
                if (
                    not isinstance(diagnostics, dict)
                    or diagnostics.get("scene_id") != scene.id
                    or diagnostics.get("video_prompt")
                    != motion_prompts[index]
                ):
                    raise ValueError(
                        f"Scene {scene.id} diagnostics do not match the "
                        "saved task and storyboard."
                    )
                scene_image_value = record.get("scene_image_path")
                if not isinstance(scene_image_value, str):
                    raise ValueError(
                        f"Scene {scene.id} has no saved scene image."
                    )
                scene_image_path = Path(scene_image_value).resolve()
                if (
                    scene_image_path.parent != run_directory.resolve()
                    or not scene_image_path.is_file()
                    or scene_image_path.suffix.lower()
                    != first_frame_path.suffix.lower()
                ):
                    raise ValueError(
                        f"Scene {scene.id} image evidence is missing or "
                        "does not match its saved first frame."
                    )
                video_path = run_directory / f"scene_{index + 1:03d}.mp4"
                if video_path.exists():
                    raise FileExistsError(
                        f"An incomplete video output already exists for "
                        f"{scene.id}; refusing to overwrite it: {video_path}"
                    )
                pending_task_scene_id = scene.id
            continue

        recorded_clip = record.get("returned_video_clip")
        active_clip_value = record.get("active_video_path", recorded_clip)
        if not isinstance(active_clip_value, str) or not active_clip_value:
            raise ValueError(
                f"Completed scene {scene.id} has no active video output."
            )
        clip_path = Path(active_clip_value).resolve()
        if clip_path.parent != run_directory.resolve():
            raise ValueError(
                f"Active output for scene {scene.id} is outside the run "
                "directory."
            )
        if record.get("is_stale") is True:
            raise ValueError(
                f"Scene {scene.id} output is stale; regenerate it before "
                "resuming or composing this run."
            )
        if not clip_path.is_file():
            raise FileNotFoundError(
                f"Completed scene clip is missing: {clip_path}"
            )
        expected_hash = record.get(
            "active_video_sha256",
            record.get("video_clip_sha256"),
        )
        if (
            not isinstance(expected_hash, str)
            or _sha256_file(clip_path) != expected_hash
        ):
            raise ValueError(
                f"Completed scene clip hash does not match the manifest: "
                f"{scene.id}"
            )
        completed_clip_paths.append(str(clip_path))
        start_index = index + 1

    if manifest.get("final_composition") is not None:
        raise ValueError(
            "The run already has a final composition; refusing to overwrite it."
        )
    if (run_directory / "final_video.mp4").exists():
        raise FileExistsError(
            "Refusing to overwrite an existing final video in the run."
        )

    if start_index < len(storyboard.scenes):
        next_scene_number = start_index + 1
        prompt_path = run_directory / (
            f"scene_{next_scene_number:03d}_video_prompt.txt"
        )
        if prompt_path.is_file() and (
            prompt_path.read_text(encoding="utf-8")
            != motion_prompts[start_index]
        ):
            raise FileExistsError(
                f"Existing prompt differs from the current storyboard: "
                f"{prompt_path}"
            )
        if pending_task_scene_id is None:
            for path in run_directory.glob(
                f"scene_{next_scene_number:03d}*"
            ):
                if path == prompt_path and path.is_file():
                    continue
                raise FileExistsError(
                    "Refusing to overwrite partial evidence for the next "
                    f"scene: {path}"
                )
        if start_index > 0 and pending_task_scene_id is None:
            previous_scene_frames = run_directory / (
                f"scene_{start_index:03d}_end_frames"
            )
            if previous_scene_frames.exists():
                raise FileExistsError(
                    "Refusing to overwrite predecessor-frame evidence for "
                    f"the next scene: {previous_scene_frames}"
                )
    return (
        run_id,
        manifest,
        start_index,
        completed_clip_paths,
        pending_task_scene_id,
    )


def _validate_scene_image(
    image_path: Path,
    aspect_ratio: str,
) -> tuple[int, int, str]:
    if not image_path.is_file() or image_path.stat().st_size <= 0:
        raise ValueError(f"Scene image is missing or empty: {image_path}")
    try:
        with Image.open(image_path) as candidate:
            image_format = candidate.format
            candidate.verify()
        with Image.open(image_path) as candidate:
            width, height = candidate.size
            candidate.load()
    except (OSError, UnidentifiedImageError, ValueError) as exc:
        raise ValueError(
            f"Scene image is not a readable image: {image_path}"
        ) from exc
    if image_format not in {"JPEG", "PNG", "WEBP"}:
        raise ValueError(
            f"Unsupported scene image format {image_format!r}: {image_path}"
        )
    try:
        expected_width, expected_height = (
            int(value) for value in aspect_ratio.split(":")
        )
    except (AttributeError, ValueError) as exc:
        raise ValueError(
            f"Invalid storyboard aspect ratio: {aspect_ratio!r}"
        ) from exc
    actual_ratio = width / height
    expected_ratio = expected_width / expected_height
    if width <= 0 or height <= 0 or abs(actual_ratio - expected_ratio) > 0.02:
        raise ValueError(
            f"Scene image dimensions {width}x{height} do not match "
            f"{aspect_ratio}: {image_path}"
        )
    return width, height, image_format


def _validate_external_initial_jpeg(
    image_path: Path,
    aspect_ratio: str,
) -> tuple[int, int]:
    if image_path.suffix.lower() not in {".jpg", ".jpeg"}:
        raise ValueError(
            "External initial images must use a .jpg or .jpeg extension: "
            f"{image_path}"
        )
    if not image_path.is_file():
        raise FileNotFoundError(
            f"External initial image was not found: {image_path}"
        )
    width, height, image_format = _validate_scene_image(
        image_path,
        aspect_ratio,
    )
    if image_format != "JPEG":
        raise ValueError(
            "External initial image extension and content must both be "
            f"JPEG: {image_path} contains {image_format}."
        )
    return width, height


def import_external_initial_image(
    storyboard: Storyboard,
    source_image_path: str | Path,
    output_dir: str | Path = Path("outputs"),
    *,
    run_id: str | None = None,
) -> Path:
    """Preserve an approved external JPEG in a new import run."""
    preflight_storyboard(storyboard)
    from app.assets.pipeline_assets import (
        register_file_asset,
        sync_storyboard_objects,
    )
    from app.assets.registry import AssetRegistry

    asset_registry = AssetRegistry()
    asset_project_id, indexed_scene_objects = sync_storyboard_objects(
        storyboard,
        asset_registry,
    )
    scene = storyboard.scenes[0]
    run_id, output_directory = _create_run_directory(
        Path(output_dir),
        run_id,
    )
    storyboard_snapshot = output_directory / "storyboard.json"
    storyboard_snapshot.write_text(
        storyboard.model_dump_json(indent=2),
        encoding="utf-8",
    )
    manifest_path = output_directory / "generation_manifest.json"
    image_path = output_directory / "scene_001.jpg"
    metadata_path = output_directory / "scene_001_image_import.json"
    diagnostics_path = output_directory / "scene_001_generation.json"
    source_path = Path(source_image_path).resolve()
    image_record: dict[str, object] = {
        "scene_id": scene.id,
        "status": "external_image_import_pending",
        "image_provider": "google_flow_external",
        "image_model": None,
        "image_approval_status": "approved",
        "image_format": None,
        "source_image_path": str(source_path),
        "source_image_sha256": None,
        "scene_image_path": str(image_path),
        "first_frame_image_path": str(image_path),
        "first_frame_image_sha256": None,
        "image_dimensions": None,
    }
    manifest: dict[str, object] = {
        "schema_version": 1,
        "run_id": run_id,
        "operation": "external_initial_image_import",
        "status": "external_image_import_pending",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "provider": "google_flow_external",
        "model": None,
        "image_provider": "google_flow_external",
        "image_model": None,
        "storyboard_snapshot": str(storyboard_snapshot),
        "storyboard_sha256": _sha256_file(storyboard_snapshot),
        "scenes": {scene.id: image_record},
        "final_composition": None,
    }
    diagnostics: dict[str, object] = {
        "run_id": run_id,
        "operation": "external_initial_image_import",
        "scene_id": scene.id,
        "status": "external_image_import_pending",
        **image_record,
        "image_import_metadata_path": str(metadata_path),
    }
    _write_scene_diagnostics(diagnostics_path, diagnostics)
    _write_run_manifest(manifest_path, manifest)

    try:
        width, height = _validate_external_initial_jpeg(
            source_path,
            storyboard.project.aspect_ratio,
        )
        source_sha256 = _sha256_file(source_path)
        shutil.copyfile(source_path, image_path)
        copied_width, copied_height = _validate_external_initial_jpeg(
            image_path,
            storyboard.project.aspect_ratio,
        )
        copied_sha256 = _sha256_file(image_path)
        if (
            (copied_width, copied_height) != (width, height)
            or copied_sha256 != source_sha256
        ):
            raise ValueError(
                "External initial image changed while it was being "
                "imported."
            )
        image_record.update(
            {
                "status": "successful_external_image_import",
                "image_format": "JPEG",
                "source_image_sha256": source_sha256,
                "first_frame_image_sha256": copied_sha256,
                "image_sha256": copied_sha256,
                "image_dimensions": [width, height],
                "image_size_bytes": image_path.stat().st_size,
            }
        )
        manifest["status"] = "successful_external_image_import"
        metadata = {
            "operation": "external_initial_image_import",
            "status": "successful_external_image_import",
            "scene_id": scene.id,
            "image_provider": "google_flow_external",
            "image_model": None,
            "image_approval_status": "approved",
            "image_format": "JPEG",
            "source_image_path": str(source_path),
            "source_image_sha256": source_sha256,
            "image_path": str(image_path),
            "image_sha256": copied_sha256,
            "image_dimensions": [width, height],
            "image_size_bytes": image_path.stat().st_size,
        }
        indexed_asset = register_file_asset(
            asset_registry,
            project_id=asset_project_id,
            logical_key=f"reference:{scene.id}",
            asset_type="reference_image",
            name=f"{storyboard.project.title} {scene.id} imported reference",
            description=scene.visual_description,
            file_path=image_path,
            version=1,
            scene_ids=(scene.id,),
            object_ids=indexed_scene_objects[scene.id],
            generation_backend="google_flow_external",
            approval_status="approved",
            metadata={
                "import_run_id": run_id,
                "run_manifest_path": str(manifest_path.resolve()),
                "source_image_path": str(source_path),
            },
        )
        metadata["asset_id"] = indexed_asset.asset_id
        image_record["asset_id"] = indexed_asset.asset_id
        manifest["asset_registry_project_id"] = asset_project_id
        diagnostics.update(metadata)
        metadata_path.write_text(
            json.dumps(metadata, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        _write_scene_diagnostics(diagnostics_path, diagnostics)
        _write_run_manifest(manifest_path, manifest)
        return image_path
    except Exception as exc:
        error = (
            "External initial image import failed: "
            f"{type(exc).__name__}: {exc}"
        )
        image_record["status"] = "external_image_import_failed"
        image_record["error"] = error
        manifest["status"] = "external_image_import_failed"
        diagnostics.update(
            {
                "status": "external_image_import_failed",
                "error": error,
            }
        )
        _write_scene_diagnostics(diagnostics_path, diagnostics)
        _write_run_manifest(manifest_path, manifest)
        raise


def _load_external_initial_image_import(
    storyboard: Storyboard,
    run_directory: str | Path,
) -> dict[str, object]:
    import_directory = Path(run_directory)
    manifest_path = import_directory / "generation_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"External image import manifest was not found: {manifest_path}"
        )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if (
        not isinstance(manifest, dict)
        or manifest.get("operation") != "external_initial_image_import"
        or manifest.get("status") != "successful_external_image_import"
    ):
        raise ValueError(
            "The supplied run is not a successful external initial-image "
            "import."
        )

    snapshot_value = manifest.get("storyboard_snapshot")
    if not isinstance(snapshot_value, str):
        raise ValueError("External image import has no storyboard snapshot.")
    snapshot_path = Path(snapshot_value)
    expected_snapshot_path = import_directory / "storyboard.json"
    if (
        not snapshot_path.is_file()
        or snapshot_path.resolve() != expected_snapshot_path.resolve()
    ):
        raise ValueError(
            "External image import has an invalid storyboard snapshot path."
        )
    snapshot_sha256 = _sha256_file(snapshot_path)
    if snapshot_sha256 != manifest.get("storyboard_sha256"):
        raise ValueError(
            "External image import storyboard snapshot failed SHA-256 "
            "validation."
        )
    import_storyboard = Storyboard.model_validate_json(
        snapshot_path.read_text(encoding="utf-8")
    )
    if import_storyboard != storyboard:
        raise ValueError(
            "External image import was created for a different storyboard."
        )

    scenes = manifest.get("scenes")
    scene_id = storyboard.scenes[0].id
    record = scenes.get(scene_id) if isinstance(scenes, dict) else None
    if (
        not isinstance(record, dict)
        or record.get("status") != "successful_external_image_import"
        or record.get("image_provider") != "google_flow_external"
        or record.get("image_model") is not None
        or record.get("image_approval_status") != "approved"
        or record.get("image_format") != "JPEG"
    ):
        raise ValueError(
            "External image import does not contain approved JPEG "
            f"metadata for scene {scene_id}."
        )
    recorded_path = record.get("scene_image_path")
    if not isinstance(recorded_path, str):
        raise ValueError("External image import has no registered image path.")
    image_path = Path(recorded_path)
    expected_image_path = import_directory / "scene_001.jpg"
    try:
        resolved_image_path = image_path.resolve(strict=True)
    except OSError as exc:
        raise FileNotFoundError(
            f"Imported initial image was not found: {image_path}"
        ) from exc
    if (
        resolved_image_path != expected_image_path.resolve()
        or resolved_image_path.parent != import_directory.resolve()
    ):
        raise ValueError("External image import has an invalid image path.")
    width, height = _validate_external_initial_jpeg(
        resolved_image_path,
        storyboard.project.aspect_ratio,
    )
    image_sha256 = _sha256_file(resolved_image_path)
    if (
        image_sha256 != record.get("first_frame_image_sha256")
        or image_sha256 != record.get("image_sha256")
        or [width, height] != record.get("image_dimensions")
    ):
        raise ValueError(
            "Imported initial image failed its recorded integrity checks."
        )
    return {
        "run_id": manifest.get("run_id"),
        "manifest_path": str(manifest_path.resolve()),
        "image_path": str(resolved_image_path),
        "image_sha256": image_sha256,
        "image_dimensions": [width, height],
        "image_format": "JPEG",
        "image_provider": "google_flow_external",
        "image_model": None,
        "image_approval_status": "approved",
        "status": "successful_external_image_import",
    }


def _normalize_state_text(value: str) -> str:
    return " ".join(value.casefold().strip().rstrip(". ").split())


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as image_file:
        for chunk in iter(lambda: image_file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _fit_required_motion_prompt(
    components: list[str],
    maximum_characters: int,
    character_length: Callable[[str], int],
    *,
    scene_id: str,
    field_names: tuple[str, ...],
) -> str:
    normalized = [" ".join(component.split()) for component in components]
    prompt = " ".join(component for component in normalized if component)
    prompt_length = character_length(prompt)
    if prompt_length > maximum_characters:
        candidate = ""
        overflow_fields: list[str] = []
        for field, component in zip(field_names, normalized):
            candidate = f"{candidate} {component}".strip()
            if character_length(candidate) > maximum_characters:
                overflow_fields.append(field)
                break
        raise PromptLimitError(
            "Required Runway motion details exceed the provider limit; "
            "shorten the required scene details or required genre sections "
            f"to fit within {maximum_characters} UTF-16 characters. "
            "Required details were not truncated.",
            scene_id=scene_id,
            prompt_type="Runway motion prompt",
            actual_length=prompt_length,
            limit=maximum_characters,
            length_unit="UTF-16 code units",
            required_fields=tuple(overflow_fields),
        )
    return prompt


def _layout_prompt_sentences(blocking: str) -> list[str]:
    sentences = [
        sentence.strip()
        for sentence in re.split(r"(?<=[.!?])\s+", " ".join(blocking.split()))
        if sentence.strip()
    ]
    layout_terms = (
        ("visible", 6),
        ("in frame", 6),
        ("obscur", 2),
        ("cover", 1),
        ("between", 2),
        ("left", 3),
        ("right", 3),
        ("center", 2),
        ("position", 2),
        ("stationary", 2),
    )
    return [
        sentence
        for _, sentence in sorted(
            enumerate(sentences),
            key=lambda item: (
                -sum(
                    weight
                    for term, weight in layout_terms
                    if term in item[1].casefold()
                ),
                item[0],
            ),
        )
    ]


def _build_genre_motion_prompt(
    storyboard: Storyboard,
    scene: Scene,
    strategy: GenreStrategy,
    compilation_diagnostics: dict | None = None,
    provider_name: str | None = None,
    model_name: str | None = None,
    registered_context: str = "",
) -> str:
    selected_provider = VIDEO_PROVIDER if provider_name is None else provider_name
    selected_model = (
        resolve_runway_model(RUNWAY_MODEL) if model_name is None else model_name
    )
    sections = strategy.build_motion_sections(storyboard, scene)
    optional_sections = (
        (*sections.optional, ("registered_object_context", registered_context))
        if registered_context
        else sections.optional
    )
    if selected_provider != "runway":
        prompt = " ".join(
            component
            for component in (
                *sections.core,
                *(text for _, text in sections.prioritized),
                *(text for _, text in optional_sections),
            )
            if component
        )
        character_count = len(prompt)
        selected_context = [
            "subject identity",
            "required starting state",
            "action",
            "ending state",
            "camera constraints",
            *(
                label
                for label, component in (
                    *sections.prioritized,
                    *optional_sections,
                )
                if component
            ),
        ]
        logger.info(
            "Compiled genre-aware motion prompt",
            extra={
                "genre": strategy.video_type,
                "scene_id": scene.id,
                "character_count": character_count,
                "maximum_characters": None,
                "optimization_required": False,
                "selected_context": selected_context,
            },
        )
        if compilation_diagnostics is not None:
            compilation_diagnostics.update(
                {
                    "genre": strategy.video_type,
                    "scene_id": scene.id,
                    "video_prompt_character_count": character_count,
                    "video_prompt_character_limit": None,
                    "video_prompt_character_count_unit": (
                        "Unicode code points; provider-specific limit "
                        "not declared"
                    ),
                    "video_prompt_omitted_context": [],
                    "video_prompt_omitted_negative_constraints": [],
                    "video_prompt_optimization_required": False,
                    "video_prompt_selected_context": selected_context,
                }
            )
        return prompt

    from app.video.providers.runway import (
        RUNWAY_PROMPT_MAX_CHARACTERS,
        RUNWAY_MODEL_PROMPT_MAX_CHARACTERS,
        _utf16_length,
    )

    maximum_characters = RUNWAY_MODEL_PROMPT_MAX_CHARACTERS.get(
        selected_model,
        RUNWAY_PROMPT_MAX_CHARACTERS,
    )
    maximum_characters = min(
        maximum_characters,
        RUNWAY_PROMPT_MAX_CHARACTERS,
    )
    section_text = {
        label: text
        for label, text in (*sections.prioritized, *optional_sections)
    }
    required_sections = [
        (label, section_text[label])
        for label in strategy.motion_required_sections
        if label in section_text
    ]
    required_prompt = _fit_required_motion_prompt(
        [*sections.core, *(text for _, text in required_sections)],
        maximum_characters,
        _utf16_length,
        scene_id=scene.id,
        field_names=(
            "subject identity",
            "required starting state",
            "action",
            "ending state",
            "camera constraints",
            *(
                f"{label.replace('_', ' ')} details"
                for label, _ in required_sections
            ),
        ),
    )
    prompt = required_prompt
    omitted_context: list[str] = []
    selected_context: list[str] = [
        "subject identity",
        "required starting state",
        "action",
        "ending state",
        "camera constraints",
        *(label for label, _ in required_sections),
    ]
    lower_priority_context_blocked = False
    for label, component in (
        *sections.prioritized,
        *optional_sections,
    ):
        if label in strategy.motion_required_sections:
            continue
        if lower_priority_context_blocked:
            omitted_context.append(label)
            continue
        candidate = f"{prompt} {component}"
        if _utf16_length(candidate) <= maximum_characters:
            prompt = candidate
            selected_context.append(label)
        else:
            omitted_context.append(label)
            lower_priority_context_blocked = True

    character_count = _utf16_length(prompt)
    if character_count > maximum_characters:
        raise ValueError(
            f"{scene.id} assembled {strategy.video_type} motion prompt is "
            f"{character_count} UTF-16 code units; Runway supports "
            f"{maximum_characters} for {selected_model}."
        )
    logger.info(
        "Compiled genre-aware Runway motion prompt",
        extra={
            "genre": strategy.video_type,
            "scene_id": scene.id,
            "character_count": character_count,
            "maximum_characters": maximum_characters,
            "optimization_required": bool(omitted_context),
            "omitted_context": omitted_context,
            "selected_context": selected_context,
        },
    )
    if compilation_diagnostics is not None:
        compilation_diagnostics.update(
            {
                "genre": strategy.video_type,
                "scene_id": scene.id,
                "video_prompt_character_count": character_count,
                "video_prompt_character_limit": maximum_characters,
                "video_prompt_character_count_unit": "UTF-16 code units",
                "video_prompt_omitted_context": omitted_context,
                "video_prompt_omitted_negative_constraints": [],
                "video_prompt_optimization_required": bool(omitted_context),
                "video_prompt_selected_context": selected_context,
            }
        )
    return prompt


def _planned_last_frame(storyboard: Storyboard, scene: Scene) -> str | None:
    """An explicit end-frame image for keyframe-capable models, from
    ``genre_config.scene_planning.<scene_id>.last_frame_image`` (a path)."""
    planning = (storyboard.genre_config or {}).get("scene_planning") or {}
    entry = planning.get(scene.id) if isinstance(planning, dict) else None
    value = entry.get("last_frame_image") if isinstance(entry, dict) else None
    if isinstance(value, str) and value.strip():
        if not Path(value).is_file():
            raise ValueError(f"{scene.id}: the end-frame image is missing: {value}")
        return value
    return None


def _authored_video_prompt(storyboard: Storyboard, scene: Scene) -> str | None:
    """A user-written video prompt from
    ``genre_config.scene_planning.<scene_id>.video_prompt``, if any."""
    planning = (storyboard.genre_config or {}).get("scene_planning") or {}
    entry = planning.get(scene.id) if isinstance(planning, dict) else None
    value = entry.get("video_prompt") if isinstance(entry, dict) else None
    if isinstance(value, str) and value.strip():
        return value
    return None


def _validated_authored_prompt(
    prompt: str,
    scene: Scene,
    provider_name: str,
    model_name: str,
    compilation_diagnostics: dict | None,
) -> str:
    """Send an authored prompt exactly as written (whitespace normalised).

    It is checked against the selected model's own limit and is never
    shortened: an over-long prompt fails preflight before any paid request.
    """
    from app.video.providers.runway import (
        RUNWAY_MODEL_PROMPT_MAX_CHARACTERS,
        RUNWAY_PROMPT_MAX_CHARACTERS,
        _utf16_length,
    )

    normalized = " ".join(prompt.split())
    limit = (
        RUNWAY_MODEL_PROMPT_MAX_CHARACTERS.get(model_name, RUNWAY_PROMPT_MAX_CHARACTERS)
        if provider_name == "runway"
        else RUNWAY_PROMPT_MAX_CHARACTERS
    )
    length = _utf16_length(normalized)
    if compilation_diagnostics is not None:
        compilation_diagnostics.update(
            {
                "scene_id": scene.id,
                "video_prompt_source": "authored",
                "video_prompt_character_count": length,
                "video_prompt_character_limit": limit,
                "video_prompt_character_count_unit": "UTF-16 code units",
                "video_prompt_optimization_required": False,
            }
        )
    if length > limit:
        raise PromptLimitError(
            f"{scene.id}: the authored video prompt is {length} UTF-16 "
            f"characters; {model_name if provider_name == 'runway' else provider_name} "
            f"accepts at most {limit}. Shorten it; it will not be truncated.",
            scene_id=scene.id,
            prompt_type="video",
            actual_length=length,
            limit=limit,
            length_unit="UTF-16 code units",
            required_fields=("video_prompt",),
        )
    return normalized


def _build_motion_prompt(
    storyboard: Storyboard,
    scene: Scene,
    compilation_diagnostics: dict | None = None,
    *,
    provider_name: str | None = None,
    model_name: str | None = None,
    registered_context: str = "",
) -> str:
    selected_provider = VIDEO_PROVIDER if provider_name is None else provider_name
    selected_model = (
        resolve_runway_model(RUNWAY_MODEL) if model_name is None else model_name
    )
    authored = _authored_video_prompt(storyboard, scene)
    if authored is not None:
        return _validated_authored_prompt(
            authored,
            scene,
            selected_provider,
            selected_model,
            compilation_diagnostics,
        )
    strategy = strategy_for_storyboard(storyboard)
    if strategy is not None:
        return _build_genre_motion_prompt(
            storyboard,
            scene,
            strategy,
            compilation_diagnostics,
            selected_provider,
            selected_model,
            registered_context,
        )

    location = next(
        location for location in storyboard.locations
        if location.id == scene.location_id
    )
    characters = [
        character for character in storyboard.characters
        if character.id in scene.character_ids
    ]
    relevant_props = [
        prop for prop in storyboard.props if prop.id in scene.prop_ids
    ]
    character_lock = "; ".join(
        (
            f"{character.name}: age {character.appearance.age}, "
            f"{character.appearance.hair}, "
            f"{character.appearance.facial_features}, "
            f"{character.appearance.clothing}"
        )
        for character in characters
    )
    runway_character_lock = "; ".join(
        (
            f"{character.name}, age {character.appearance.age}, "
            f"{character.appearance.hair}, {character.appearance.clothing}"
        )
        for character in characters
    )
    prop_lock = ", ".join(
        ", ".join(
            detail for detail in
            (prop.description, prop.continuity_anchor) if detail
        )
        for prop in storyboard.props
        if prop.id in scene.prop_ids
    )
    negative = scene.negative_prompt or (
        "No identity changes, face morphing, duplicate people, extra limbs, "
        "warped hands, costume changes, prop teleportation, text, logos, "
        "flicker, melting objects, or sudden camera cuts."
    )
    subject_instruction = (
        f"Identity lock: {character_lock}."
        if character_lock
        else (
            "Subject lock: same "
            + (
                ", ".join(prop.name for prop in relevant_props)
                if relevant_props
                else "main subject"
            )
            + "; preserve its shape and appearance throughout the shot."
        )
    )
    runway_subject_instruction = (
        f"Identity lock: {runway_character_lock}."
        if runway_character_lock
        else subject_instruction
    )
    appearance_instruction = (
        "Preserve faces, proportions, wardrobe, lighting, composition, "
        "and prop positions; animate only this action naturally."
        if character_lock
        else (
            "Preserve the subject's shape, components, lighting, and "
            "composition; animate only this action naturally."
        )
    )
    core_components = [
        (
            runway_subject_instruction
            if selected_provider == "runway"
            else subject_instruction
        ),
        f"Starting state: {scene.continuity.required_start_state}.",
        f"Action: {scene.action}.",
        f"Ending state: {scene.continuity.ending_state}.",
        (
            f"Camera: {scene.camera.shot_type}, {scene.camera.angle}, "
            f"{scene.camera.movement}"
            + (
                f", {scene.camera.lens or 'natural lens'}."
                if selected_provider != "runway"
                else "."
            )
        ),
    ]
    required_components = [
        *core_components,
        f"Visual: {scene.visual_description}.",
        f"Avoid: {negative}.",
    ]
    required_prompt = " ".join(required_components)
    if selected_provider != "runway":
        prompt = (
            f"{required_prompt} "
            f"Visual style: {storyboard.project.visual_style}. "
            f"Location: {location.name}, {location.lighting}. "
            f"Subject state: {scene.continuity.character_state}. "
            f"Environment: {scene.continuity.environment_state}. "
            f"Relevant props: {prop_lock or 'none'}. "
            f"Blocking: {scene.blocking}. "
            f"Shot intent: {scene.shot_intent}. "
            f"Continuity: {scene.visual_continuity}. "
            f"{appearance_instruction}"
            + (
                f" Registered scene objects: {registered_context}"
                if registered_context
                else ""
            )
        )
        if compilation_diagnostics is not None:
            compilation_diagnostics.update(
                {
                    "video_prompt_character_count": len(prompt),
                    "video_prompt_character_limit": None,
                    "video_prompt_character_count_unit": (
                        "Unicode code points; provider-specific limit "
                        "not declared"
                    ),
                    "video_prompt_omitted_context": [],
                    "video_prompt_omitted_negative_constraints": [],
                }
            )
        return prompt

    from app.video.providers.runway import (
        RUNWAY_PROMPT_MAX_CHARACTERS,
        RUNWAY_MODEL_PROMPT_MAX_CHARACTERS,
        _utf16_length,
    )
    maximum_prompt_characters = RUNWAY_MODEL_PROMPT_MAX_CHARACTERS.get(
        selected_model,
        RUNWAY_PROMPT_MAX_CHARACTERS,
    )

    required_prompt = _fit_required_motion_prompt(
        core_components,
        maximum_prompt_characters,
        _utf16_length,
        scene_id=scene.id,
        field_names=(
            "subject identity",
            "required starting state",
            "action",
            "ending state",
            "camera constraints",
        ),
    )

    def negative_priority(clause: str) -> int:
        normalized = clause.casefold()
        if any(word in normalized for word in ("camera", "cut", "transition")):
            return 0
        if any(
            word in normalized
            for word in (
                "reverse",
                "upward",
                "backward",
                "reset",
                "teleport",
                "different",
                "extra",
                "duplicate",
                "missing",
                "rearranged",
                "geometry",
                "shape",
                "layer",
            )
        ):
            return 1
        return 2

    negative_clauses = [
        clause.strip()
        for clause in re.split(r"[,;]", negative)
        if clause.strip()
    ]
    negative_clauses = [
        clause
        if re.match(r"^(no|not|without|avoid)\b", clause, re.IGNORECASE)
        else f"No {clause}"
        for clause in negative_clauses
    ]
    negative_clauses = [
        clause
        for _, clause in sorted(
            enumerate(negative_clauses),
            key=lambda item: (negative_priority(item[1]), item[0]),
        )
    ]

    prop_instruction = (
        "Props: "
        + "; ".join(prop.name for prop in relevant_props)
        + ". No extra or duplicate props."
        if relevant_props
        else ""
    )
    priority_components = [f"Visual: {scene.visual_description}."]
    optional_components = [
        f"Relevant props: {prop_lock}." if prop_lock else "",
        f"Subject state: {scene.continuity.character_state}.",
        f"Environment: {scene.continuity.environment_state}.",
        f"Location and light: {location.name}, {location.lighting}.",
        f"Visual style: {storyboard.project.visual_style}.",
        f"Shot intent: {scene.shot_intent}." if scene.shot_intent else "",
        (
            f"Visual continuity: {scene.visual_continuity}."
            if scene.visual_continuity
            else ""
        ),
        appearance_instruction,
        (
            f"Registered scene objects: {registered_context}"
            if registered_context
            else ""
        ),
    ]
    prompt = required_prompt
    omitted_context: list[str] = []
    omitted_negative_constraints: list[str] = []
    blocking_sentences = _layout_prompt_sentences(scene.blocking)
    omitted_blocking = len(blocking_sentences) > 1
    if prop_instruction:
        candidate = f"{prompt} {prop_instruction}"
        if _utf16_length(candidate) <= maximum_prompt_characters:
            prompt = candidate
        else:
            omitted_context.append("Prop identities and duplicate safeguard")
    for sentence in blocking_sentences[:1]:
        candidate = f"{prompt} Blocking: {sentence}"
        if _utf16_length(candidate) <= maximum_prompt_characters:
            prompt = candidate
        else:
            omitted_blocking = True
    if omitted_blocking:
        omitted_context.append("Additional blocking details")
    if scene.camera.lens:
        candidate = f"{prompt} Lens: {scene.camera.lens}."
        if _utf16_length(candidate) <= maximum_prompt_characters:
            prompt = candidate
        else:
            omitted_context.append("Camera lens")
    fitted_negative: list[str] = []
    for clause in negative_clauses:
        candidate_clauses = [*fitted_negative, clause]
        candidate = (
            f"{prompt} Avoid: {'; '.join(candidate_clauses)}"
        )
        if _utf16_length(candidate) <= maximum_prompt_characters:
            fitted_negative.append(clause)
        else:
            omitted_negative_constraints.append(clause)
    if fitted_negative:
        prompt = f"{prompt} Avoid: {'; '.join(fitted_negative)}"
    for component in priority_components:
        if not component:
            continue
        candidate = f"{prompt} {component}"
        if _utf16_length(candidate) <= maximum_prompt_characters:
            prompt = candidate
        else:
            omitted_context.append(component.split(":", 1)[0])
    for component in optional_components:
        if not component:
            continue
        candidate = f"{prompt} {component}"
        if _utf16_length(candidate) <= maximum_prompt_characters:
            prompt = candidate
        else:
            omitted_context.append(component.split(":", 1)[0])
    final_character_count = _utf16_length(prompt)
    if final_character_count > maximum_prompt_characters:
        raise ValueError(
            f"{scene.id} assembled motion prompt is "
            f"{final_character_count} UTF-16 characters; Runway supports "
            f"{maximum_prompt_characters} for {selected_model}."
        )
    logger.info(
        "Final assembled Runway motion prompt",
        extra={
            "scene_id": scene.id,
            "character_count": final_character_count,
            "maximum_characters": maximum_prompt_characters,
        },
    )
    if omitted_context:
        logger.info(
            "Optional Runway prompt context omitted to preserve required "
            "subject, action, state, and camera details",
            extra={"scene_id": scene.id, "omitted_context": omitted_context},
        )
    if omitted_negative_constraints:
        logger.warning(
            "Runway prompt negative constraints omitted as complete clauses "
            "because the provider limit was reached",
            extra={
                "scene_id": scene.id,
                "omitted_negative_constraints": omitted_negative_constraints,
            },
        )
    if compilation_diagnostics is not None:
        compilation_diagnostics.update(
            {
                "video_prompt_character_count": final_character_count,
                "video_prompt_character_limit": maximum_prompt_characters,
                "video_prompt_character_count_unit": "UTF-16 code units",
                "video_prompt_omitted_context": omitted_context,
                "video_prompt_omitted_negative_constraints": (
                    omitted_negative_constraints
                ),
            }
        )
    return prompt


@dataclass(frozen=True)
class StoryboardPreflight:
    initial_image_prompt: str
    initial_image_prompt_tokens: int
    scene_image_prompts: tuple[str, ...]
    motion_prompts: tuple[str, ...]
    motion_prompt_diagnostics: tuple[dict, ...]
    image_prompt_diagnostics: tuple[dict, ...] = ()


class PreflightValidationError(ValueError):
    def __init__(
        self,
        *,
        storyboard_errors: tuple[str, ...] = (),
        prompt_errors: tuple[PromptLimitError, ...] = (),
        other_errors: tuple[str, ...] = (),
    ) -> None:
        self.storyboard_errors = storyboard_errors
        self.prompt_errors = prompt_errors
        self.other_errors = other_errors
        lines = ["Preflight validation failed:"]
        lines.extend(f"- Storyboard: {error}" for error in storyboard_errors)
        lines.extend(f"- {error}" for error in prompt_errors)
        lines.extend(f"- {error}" for error in other_errors)
        super().__init__("\n".join(lines))


def preflight_storyboard(
    storyboard: Storyboard,
    *,
    image_prompts_required: bool = True,
) -> StoryboardPreflight:
    """Validate storyboard references and compile every production prompt.

    ``image_prompts_required=False`` skips compiling image-generation prompts
    for callers that supply every first frame themselves (an imported
    reference, a rendered frame or a continuity frame), so a prompt that no
    image provider will ever receive cannot block production.
    """
    try:
        strategy_for_storyboard(storyboard)
    except ValueError as exc:
        raise PreflightValidationError(
            storyboard_errors=(str(exc),),
        ) from exc
    try:
        validate_storyboard_continuity(storyboard)
    except ValueError as exc:
        raise PreflightValidationError(
            storyboard_errors=(str(exc),),
        ) from exc

    prompt_errors: list[PromptLimitError] = []
    other_errors: list[str] = []
    scene_image_prompts: list[str] = []
    image_prompt_diagnostics: list[dict] = []
    if IMAGE_PROVIDER == "grok" and image_prompts_required:
        from app.assets.runway_image_provider import runway_image_ratio

        try:
            runway_image_ratio(storyboard.project.aspect_ratio)
        except ValueError as exc:
            other_errors.append(
                f"Grok image provider aspect ratio: {exc}"
            )
    for index, scene in enumerate(storyboard.scenes):
        if not image_prompts_required:
            scene_image_prompts.append("")
            image_prompt_diagnostics.append({})
            continue
        diagnostics: dict = {}
        try:
            if index == 0:
                image_prompt = build_initial_scene_image_prompt(
                    storyboard,
                    scene,
                    compilation_diagnostics=diagnostics,
                )
            else:
                image_prompt = build_continuity_image_prompt(
                    storyboard,
                    scene,
                    reference_frames=["preflight-reference"],
                    compilation_diagnostics=diagnostics,
                )
            prompt_length = _image_prompt_length(image_prompt)
            prompt_limit, prompt_unit = _image_prompt_limit()
            if prompt_length > prompt_limit:
                diagnostics["essential_overflow"] = True
                diagnostics["overflow_required_sections"] = [
                    "assembled image prompt"
                ]
                prompt_errors.append(
                    PromptLimitError(
                        f"Assembled image prompt exceeds the {IMAGE_PROVIDER} "
                        "provider limit.",
                        scene_id=scene.id,
                        prompt_type=(
                            "initial image prompt"
                            if index == 0
                            else "continuity image prompt"
                        ),
                        actual_length=prompt_length,
                        limit=prompt_limit,
                        length_unit=prompt_unit,
                        required_fields=("assembled image prompt",),
                    )
                )
            diagnostics.setdefault(
                "genre",
                storyboard.video_type or "legacy",
            )
            diagnostics.setdefault("scene_id", scene.id)
            diagnostics.setdefault("image_prompt_length", prompt_length)
            diagnostics.setdefault("image_prompt_length_limit", prompt_limit)
            diagnostics.setdefault(
                "image_prompt_counting_unit",
                "CLIP tokens" if prompt_unit == "tokens" else prompt_unit,
            )
            if IMAGE_PROVIDER != "grok":
                diagnostics.setdefault(
                    "image_prompt_token_count",
                    _token_count(image_prompt),
                )
                diagnostics.setdefault(
                    "image_prompt_token_limit",
                    IMAGE_PROMPT_MAX_TOKENS,
                )
            scene_image_prompts.append(image_prompt)
        except PromptLimitError as exc:
            prompt_errors.append(exc)
            diagnostics.update(
                {
                    "genre": storyboard.video_type or "legacy",
                    "scene_id": scene.id,
                    "image_prompt_length": exc.actual_length,
                    "image_prompt_length_limit": exc.limit,
                    "image_prompt_counting_unit": (
                        "CLIP tokens"
                        if exc.length_unit == "tokens"
                        else exc.length_unit
                    ),
                    "essential_overflow": True,
                    "overflow_required_sections": list(
                        exc.required_fields
                    ),
                }
            )
            if exc.length_unit == "tokens":
                diagnostics.update(
                    {
                        "image_prompt_token_count": exc.actual_length,
                        "image_prompt_token_limit": exc.limit,
                    }
                )
            scene_image_prompts.append("")
        except ValueError as exc:
            other_errors.append(
                f"{scene.id} image prompt: {exc}"
            )
            scene_image_prompts.append("")
        image_prompt_diagnostics.append(diagnostics)

    motion_prompts: list[str] = []
    motion_prompt_diagnostics: list[dict] = []
    for scene in storyboard.scenes:
        diagnostics: dict = {}
        try:
            motion_prompt = _build_motion_prompt(
                storyboard,
                scene,
                compilation_diagnostics=diagnostics,
            )
        except PromptLimitError as exc:
            prompt_errors.append(exc)
            diagnostics.update(
                {
                    "genre": storyboard.video_type or "legacy",
                    "scene_id": scene.id,
                    "video_prompt_character_count": exc.actual_length,
                    "video_prompt_character_limit": exc.limit,
                    "video_prompt_character_count_unit": exc.length_unit,
                    "video_prompt_essential_overflow": True,
                    "video_prompt_overflow_required_fields": list(
                        exc.required_fields
                    ),
                }
            )
            motion_prompts.append("")
            motion_prompt_diagnostics.append(diagnostics)
            continue
        except ValueError as exc:
            other_errors.append(f"{scene.id} motion prompt: {exc}")
            motion_prompts.append("")
            motion_prompt_diagnostics.append(diagnostics)
            continue

        prompt_length = diagnostics["video_prompt_character_count"]
        prompt_limit = diagnostics["video_prompt_character_limit"]
        if prompt_limit is not None and prompt_length > prompt_limit:
            prompt_errors.append(
                PromptLimitError(
                    "Assembled Runway motion prompt exceeds the provider "
                    "limit.",
                    scene_id=scene.id,
                    prompt_type="Runway motion prompt",
                    actual_length=prompt_length,
                    limit=prompt_limit,
                    length_unit="UTF-16 code units",
                    required_fields=(
                        "subject identity",
                        "required starting state",
                        "action",
                        "ending state",
                        "camera constraints",
                    ),
                )
            )
        motion_prompts.append(motion_prompt)
        motion_prompt_diagnostics.append(diagnostics)

    if prompt_errors or other_errors:
        raise PreflightValidationError(
            prompt_errors=tuple(prompt_errors),
            other_errors=tuple(other_errors),
        )
    if image_prompts_required and (
        not scene_image_prompts or not scene_image_prompts[0]
    ):
        raise RuntimeError(
            "Preflight did not produce the required initial image prompt."
        )
    initial_image_prompt = scene_image_prompts[0] if scene_image_prompts else ""
    initial_image_prompt_tokens = (
        _image_prompt_length(initial_image_prompt)
        if initial_image_prompt
        else 0
    )

    return StoryboardPreflight(
        initial_image_prompt=initial_image_prompt,
        initial_image_prompt_tokens=initial_image_prompt_tokens,
        scene_image_prompts=tuple(scene_image_prompts),
        image_prompt_diagnostics=tuple(image_prompt_diagnostics),
        motion_prompts=tuple(motion_prompts),
        motion_prompt_diagnostics=tuple(motion_prompt_diagnostics),
    )


def generate_initial_image_only(
    storyboard: Storyboard,
    output_dir: str | Path = Path("outputs"),
    *,
    image_generation_approval_callback: (
        ImageGenerationApprovalCallback | None
    ) = None,
    run_id: str | None = None,
) -> Path:
    """Generate and preserve only the storyboard's initial reference image."""
    if IMAGE_PROVIDER != "grok":
        raise ValueError(
            "--generate-initial-image-only requires IMAGE_PROVIDER=grok."
        )

    preflight = preflight_storyboard(storyboard)
    scene = storyboard.scenes[0]
    run_id, output_directory = _create_run_directory(
        Path(output_dir),
        run_id,
    )
    storyboard_snapshot = output_directory / "storyboard.json"
    storyboard_snapshot.write_text(
        storyboard.model_dump_json(indent=2),
        encoding="utf-8",
    )
    manifest_path = output_directory / "generation_manifest.json"
    image_path = output_directory / "scene_001.png"
    image_prompt_path = output_directory / "scene_001_image_prompt.txt"
    diagnostics_path = output_directory / "scene_001_generation.json"
    metadata_path = output_directory / "scene_001_image_generation.json"
    from app.assets.pipeline_assets import (
        scene_prompt_context,
        sync_storyboard_objects,
    )
    from app.assets.registry import AssetRegistry

    registry = AssetRegistry()
    project_id, indexed_objects = sync_storyboard_objects(storyboard, registry)
    prompt_context = scene_prompt_context(
        registry,
        project_id,
        scene.id,
        indexed_objects[scene.id],
    )
    prompt, context_added = append_scene_image_context(
        preflight.initial_image_prompt,
        prompt_context,
    )
    image_prompt_diagnostics = dict(
        preflight.image_prompt_diagnostics[0]
    )
    prompt_limit, prompt_unit = _image_prompt_limit()
    image_prompt_diagnostics.update(
        {
            "image_prompt_length": _image_prompt_length(prompt),
            "image_prompt_length_limit": prompt_limit,
            "image_prompt_counting_unit": (
                "CLIP tokens" if prompt_unit == "tokens" else prompt_unit
            ),
            "approved_visual_context_added": context_added,
        }
    )
    if IMAGE_PROVIDER != "grok":
        image_prompt_diagnostics.update(
            {
                "image_prompt_token_count": _token_count(prompt),
                "image_prompt_token_limit": IMAGE_PROMPT_MAX_TOKENS,
            }
        )

    from app.assets.runway_image_provider import (
        runway_image_request_parameters,
    )

    request_parameters = runway_image_request_parameters(
        prompt,
        storyboard.project.aspect_ratio,
    )
    expected_cost = (
        "Unavailable before submission: the public Runway pricing guide "
        "does not list a base price for Grok Imagine Image 2. The task "
        "creation response reports estimated credits after submission. "
        "This request asks for one 1K image at medium quality."
    )
    manifest_scene: dict[str, object] = {
        "scene_id": scene.id,
        "status": "preparing_initial_image_only",
        "image_provider": IMAGE_PROVIDER,
        "image_model": request_parameters["model"],
        "image_prompt": prompt,
        "image_prompt_path": str(image_prompt_path),
        "scene_image_path": str(image_path),
        "first_frame_image_path": None,
        "first_frame_image_sha256": None,
        "image_provider_request_parameters": request_parameters,
        "expected_cost_before_submission": expected_cost,
        "image_provider_task_id": None,
        "image_estimated_cost_credits": None,
        "image_final_cost_credits": None,
    }
    manifest: dict[str, object] = {
        "schema_version": 1,
        "run_id": run_id,
        "operation": "initial_image_only",
        "status": "preparing",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "provider": VIDEO_PROVIDER,
        "model": _selected_video_model(),
        "image_provider": IMAGE_PROVIDER,
        "image_model": request_parameters["model"],
        "storyboard_snapshot": str(storyboard_snapshot),
        "storyboard_sha256": _sha256_file(storyboard_snapshot),
        "scenes": {scene.id: manifest_scene},
        "final_composition": None,
    }
    diagnostics: dict[str, object] = {
        "run_id": run_id,
        "operation": "initial_image_only",
        "scene_id": scene.id,
        "video_type": storyboard.video_type,
        "image_provider": IMAGE_PROVIDER,
        "image_model": request_parameters["model"],
        "image_prompt": prompt,
        "image_prompt_path": str(image_prompt_path),
        "image_prompt_diagnostics": image_prompt_diagnostics,
        "image_generation_parameters": request_parameters,
        "expected_cost_before_submission": expected_cost,
        "scene_image_path": str(image_path),
        "image_generation_metadata_path": str(metadata_path),
        "image_generation_approval_status": "pending",
        "image_provider_task_id": None,
        "image_provider_request_parameters": request_parameters,
        "image_estimated_cost_credits": None,
        "image_final_cost_credits": None,
    }
    image_prompt_path.write_text(prompt, encoding="utf-8")
    _write_scene_diagnostics(diagnostics_path, diagnostics)
    _write_run_manifest(manifest_path, manifest)

    if image_generation_approval_callback is None:
        diagnostics["image_generation_approval_status"] = "approval_required"
        diagnostics["error"] = (
            "Runway image generation requires explicit paid request approval."
        )
        manifest_scene["status"] = "image_generation_approval_required"
        manifest_scene["image_generation_approval_status"] = "approval_required"
        manifest["status"] = "image_generation_approval_required"
        _write_scene_diagnostics(diagnostics_path, diagnostics)
        _write_run_manifest(manifest_path, manifest)
        raise ImageGenerationApprovalRequired(diagnostics["error"])

    try:
        approved = image_generation_approval_callback(
            scene,
            prompt,
            image_path,
            request_parameters,
        )
    except Exception as exc:
        diagnostics["image_generation_approval_status"] = "approval_failed"
        diagnostics["error"] = (
            f"Paid image request approval failed: {type(exc).__name__}: {exc}"
        )
        manifest_scene["status"] = "image_generation_approval_failed"
        manifest_scene["image_generation_approval_status"] = "failed"
        manifest["status"] = "image_generation_approval_failed"
        _write_scene_diagnostics(diagnostics_path, diagnostics)
        _write_run_manifest(manifest_path, manifest)
        raise
    if not approved:
        diagnostics["image_generation_approval_status"] = "declined"
        diagnostics["error"] = (
            "Paid image request approval was declined; no Runway image "
            "request was made."
        )
        manifest_scene["status"] = "image_generation_approval_declined"
        manifest_scene["image_generation_approval_status"] = "declined"
        manifest["status"] = "image_generation_approval_declined"
        _write_scene_diagnostics(diagnostics_path, diagnostics)
        _write_run_manifest(manifest_path, manifest)
        raise ImageGenerationApprovalDeclined(diagnostics["error"])

    diagnostics["image_generation_approval_status"] = "approved"
    manifest_scene["image_generation_approval_status"] = "approved"
    manifest_scene["status"] = "image_generation_approved"
    manifest["status"] = "image_generation_approved"
    _write_scene_diagnostics(diagnostics_path, diagnostics)
    _write_run_manifest(manifest_path, manifest)

    if image_path.exists() or metadata_path.exists():
        raise FileExistsError(
            "Refusing to overwrite preserved initial-image evidence in "
            f"{output_directory}."
        )
    try:
        generate_scene_image(
            prompt=prompt,
            output_path=str(image_path),
            aspect_ratio=storyboard.project.aspect_ratio,
            metadata_path=metadata_path,
        )
        _record_image_provider_metadata(
            metadata_path,
            diagnostics,
            manifest_scene,
        )
        width, height, image_format = _validate_scene_image(
            image_path,
            storyboard.project.aspect_ratio,
        )
        image_sha256 = _sha256_file(image_path)
        diagnostics.update(
            {
                "status": "completed",
                "image_path": str(image_path),
                "image_sha256": image_sha256,
                "image_format": image_format,
                "image_dimensions": [width, height],
            }
        )
        manifest_scene.update(
            {
                "status": "completed",
                "scene_image_path": str(image_path),
                "first_frame_image_path": str(image_path),
                "first_frame_image_sha256": image_sha256,
                "image_format": image_format,
                "image_dimensions": [width, height],
                "image_size_bytes": image_path.stat().st_size,
            }
        )
        manifest["status"] = "initial_image_only_completed"
        manifest["final_composition"] = None
        _write_scene_diagnostics(diagnostics_path, diagnostics)
        _write_run_manifest(manifest_path, manifest)
        return image_path
    except Exception as exc:
        _record_image_provider_metadata(
            metadata_path,
            diagnostics,
            manifest_scene,
        )
        diagnostics["status"] = "failed"
        diagnostics["error"] = (
            f"Initial image generation failed: {type(exc).__name__}: {exc}"
        )
        manifest_scene["status"] = "image_generation_failed"
        manifest_scene["error"] = diagnostics["error"]
        manifest["status"] = "initial_image_generation_failed"
        _write_scene_diagnostics(diagnostics_path, diagnostics)
        _write_run_manifest(manifest_path, manifest)
        raise


def recover_runway_image_task(
    run_directory: str | Path,
    task_id: str,
) -> dict[str, object]:
    """Recover the image result for a task already recorded in a run."""
    run_path = Path(run_directory)
    manifest_path = run_path / "generation_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"Run manifest was not found: {manifest_path}"
        )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict) or manifest.get("operation") != (
        "initial_image_only"
    ):
        raise ValueError(
            "Task recovery requires an initial_image_only run manifest."
        )
    scenes = manifest.get("scenes")
    if not isinstance(scenes, dict):
        raise ValueError("Run manifest does not contain scene records.")
    matched_scene = next(
        (
            scene
            for scene in scenes.values()
            if isinstance(scene, dict)
            and scene.get("image_provider_task_id") == task_id
        ),
        None,
    )
    if matched_scene is None:
        raise ValueError(
            "The supplied task ID is not recorded in this run manifest."
        )

    scene_id = matched_scene.get("scene_id")
    if (
        not isinstance(scene_id, str)
        or not scene_id
        or Path(scene_id).name != scene_id
        or any(character in scene_id for character in ("/", "\\"))
    ):
        raise ValueError("Run manifest contains an invalid scene ID.")
    metadata_path = run_path / f"{scene_id}_image_generation.json"
    diagnostics_path = run_path / f"{scene_id}_generation.json"
    if not metadata_path.is_file():
        raise FileNotFoundError(
            f"Image-generation metadata was not found: {metadata_path}"
        )
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if not isinstance(metadata, dict) or metadata.get("task_id") != task_id:
        raise ValueError(
            "The task ID in image-generation metadata does not match."
        )

    request_parameters = metadata.get("request_parameters")
    if not isinstance(request_parameters, dict):
        raise ValueError(
            "Image-generation metadata has no request parameters."
        )
    output_name = f"{scene_id}.png"
    recorded_image_path = matched_scene.get("scene_image_path")
    if (
        not isinstance(recorded_image_path, str)
        or Path(recorded_image_path).name != output_name
    ):
        raise ValueError(
            "Run manifest contains an invalid initial-image path."
        )
    output_path = run_path / output_name

    from app.assets.runway_image_provider import (
        GROK_IMAGE_MODEL,
        RunwayImageGenerationProvider,
    )

    if metadata.get("model") != GROK_IMAGE_MODEL:
        raise ValueError(
            "Recorded task is not a Grok Imagine Image 2 task."
        )
    provider = RunwayImageGenerationProvider(
        api_secret=RUNWAY_API_SECRET,
        model=GROK_IMAGE_MODEL,
        timeout_seconds=RUNWAY_IMAGE_TIMEOUT_SECONDS,
    )
    try:
        recovery = provider.recover_task(
            task_id=task_id,
            output_path=output_path,
        )
        initial_error = metadata.get("error")
        if initial_error is not None:
            metadata["initial_generation_error"] = initial_error
        previous_estimated_cost = metadata.get(
            "estimated_cost_credits"
        )
        previous_final_cost = metadata.get("final_cost_credits")
        if recovery.get("estimated_cost_credits") is None:
            recovery["estimated_cost_credits"] = previous_estimated_cost
        if recovery.get("final_cost_credits") is None:
            recovery["final_cost_credits"] = previous_final_cost
        metadata.update(recovery)
        metadata["recovered_at_utc"] = datetime.now(timezone.utc).isoformat()

        status = recovery["status"]
        if status in {"FAILED", "CANCELLED", "CANCELED"}:
            metadata["error"] = recovery.get(
                "failure",
                "Runway image-generation task failed.",
            )
        else:
            metadata.pop("error", None)
            matched_scene.pop("error", None)
            if initial_error is not None:
                matched_scene["initial_generation_error"] = initial_error
        if status == "SUCCEEDED":
            ratio = request_parameters.get("ratio")
            if not isinstance(ratio, str):
                raise ValueError(
                    "Recorded request has no image aspect ratio."
                )
            width, height, image_format = _validate_scene_image(
                output_path,
                ratio,
            )
            image_sha256 = _sha256_file(output_path)
            matched_scene.update(
                {
                    "status": "completed",
                    "scene_image_path": str(output_path),
                    "first_frame_image_path": str(output_path),
                    "first_frame_image_sha256": image_sha256,
                    "image_format": image_format,
                    "image_dimensions": [width, height],
                    "image_size_bytes": output_path.stat().st_size,
                }
            )
            manifest["status"] = "initial_image_only_completed"
            metadata.update(
                {
                    "image_sha256": image_sha256,
                    "image_format": image_format,
                    "image_dimensions": [width, height],
                    "image_size_bytes": output_path.stat().st_size,
                }
            )
        elif status in _PENDING_IMAGE_TASK_STATUSES:
            matched_scene["status"] = f"image_generation_{status.lower()}"
            manifest["status"] = matched_scene["status"]
        else:
            matched_scene["status"] = "image_generation_failed"
            matched_scene["image_provider_failure"] = recovery.get(
                "failure"
            )
            matched_scene["error"] = recovery.get(
                "failure",
                "Runway image-generation task failed.",
            )
            manifest["status"] = "initial_image_generation_failed"
        matched_scene["image_estimated_cost_credits"] = metadata.get(
            "estimated_cost_credits"
        )
        matched_scene["image_final_cost_credits"] = metadata.get(
            "final_cost_credits"
        )
        if diagnostics_path.is_file():
            diagnostics = json.loads(
                diagnostics_path.read_text(encoding="utf-8")
            )
            if isinstance(diagnostics, dict):
                diagnostics.update(
                    {
                        "status": (
                            "completed"
                            if status == "SUCCEEDED"
                            else str(status).lower()
                        ),
                        "image_provider_metadata": metadata,
                        "image_estimated_cost_credits": metadata.get(
                            "estimated_cost_credits"
                        ),
                        "image_final_cost_credits": metadata.get(
                            "final_cost_credits"
                        ),
                    }
                )
                if status == "SUCCEEDED":
                    diagnostics.update(
                        {
                            "image_path": str(output_path),
                            "image_sha256": matched_scene.get(
                                "first_frame_image_sha256"
                            ),
                            "image_format": matched_scene.get(
                                "image_format"
                            ),
                            "image_dimensions": matched_scene.get(
                                "image_dimensions"
                            ),
                        }
                    )
                elif recovery.get("failure") is not None:
                    diagnostics["image_provider_failure"] = recovery[
                        "failure"
                    ]
                _write_scene_diagnostics(diagnostics_path, diagnostics)
        metadata_path.write_text(
            json.dumps(metadata, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        _write_run_manifest(manifest_path, manifest)
        return recovery
    except Exception as exc:
        metadata["recovery_error"] = f"{type(exc).__name__}: {exc}"
        metadata["recovered_at_utc"] = datetime.now(timezone.utc).isoformat()
        matched_scene["recovery_error"] = metadata["recovery_error"]
        matched_scene["status"] = "image_recovery_failed"
        manifest["status"] = "image_recovery_failed"
        metadata_path.write_text(
            json.dumps(metadata, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        _write_run_manifest(manifest_path, manifest)
        raise


def generate_video_from_storyboard(
    storyboard: Storyboard,
    output_dir: str | Path = Path("outputs"),
    image_review_callback: ImageReviewCallback | None = None,
    *,
    initial_image_approval_callback: ImageReviewCallback | None = None,
    initial_image_run_dir: str | Path | None = None,
    image_generation_approval_callback: (
        ImageGenerationApprovalCallback | None
    ) = None,
    continuity_review_callback: ContinuityReviewCallback | None = None,
    run_id: str | None = None,
    resume_run_dir: str | Path | None = None,
    backend_overrides: dict[str, str] | None = None,
    scene_reference_run_dir: str | Path | None = None,
    pre_composition_validation_mode: Literal[
        "deterministic",
        "ai",
        "both",
    ]
    | None = None,
    before_paid_request: PaidRequestGuard | None = None,
    workflow_checkpoint: WorkflowCheckpoint | None = None,
    cancellation_check: Callable[[], bool] | None = None,
    validation_approval_callback: ValidationApprovalCallback | None = None,
    image_prompts_required: bool = True,
) -> Path:
    """Generate a video in a new or explicitly resumed run directory."""
    preflight = (
        preflight_storyboard(storyboard)
        if image_prompts_required
        else preflight_storyboard(
            storyboard,
            image_prompts_required=False,
        )
    )
    if resume_run_dir is not None and (
        run_id is not None or initial_image_run_dir is not None
    ):
        raise ValueError(
            "Run resume cannot be combined with --run-id or "
            "--initial-image-run-dir."
        )
    if initial_image_run_dir is not None and scene_reference_run_dir is not None:
        raise ValueError(
            "External initial-image imports cannot be combined with a "
            "scene-reference run."
        )
    scene_reference_records: dict[str, dict[str, object]] = {}
    if scene_reference_run_dir is not None:
        from app.video.reference_pipeline import (
            load_approved_scene_references,
        )

        scene_reference_records = load_approved_scene_references(
            storyboard,
            scene_reference_run_dir,
        )
    external_initial_image = (
        _load_external_initial_image_import(
            storyboard,
            initial_image_run_dir,
        )
        if initial_image_run_dir is not None and resume_run_dir is None
        else None
    )
    strategy = strategy_for_storyboard(storyboard)
    requires_initial_image_approval = (
        strategy is not None
        and strategy.video_type == "machine_animation"
    )
    backend_registry = create_backend_registry(
        runway_model=resolve_runway_model(RUNWAY_MODEL),
    )
    from app.assets.pipeline_assets import (
        scene_object_visual_context,
        scene_prompt_context,
        sync_storyboard_objects,
    )
    from app.assets.registry import AssetRegistry

    asset_registry = AssetRegistry()
    asset_project_id, indexed_scene_objects = sync_storyboard_objects(
        storyboard,
        asset_registry,
    )
    scene_contexts = {
        scene.id: scene_prompt_context(
            asset_registry,
            asset_project_id,
            scene.id,
            indexed_scene_objects[scene.id],
        )
        for scene in storyboard.scenes
    }
    blender_object_contexts = {
        scene.id: scene_object_visual_context(
            asset_registry,
            asset_project_id,
            scene.id,
            indexed_scene_objects[scene.id],
        )
        for scene in storyboard.scenes
    }
    execution_plans = plan_storyboard(
        storyboard,
        backend_registry,
        backend_overrides=backend_overrides,
        default_backend=VIDEO_PROVIDER,
        registered_contexts=scene_contexts,
    )
    execution_plans_by_scene = {
        plan.scene_id: plan for plan in execution_plans
    }
    supported_runtime_backends = {"runway", "veo", "ffmpeg", "blender"}
    unsupported_backends = sorted(
        {
            backend_id
            for plan in execution_plans
            for backend_id in {
                plan.backend_route.backend_id,
                *(route.backend_id for route in plan.layer_routes.values()),
            }
            if backend_id not in supported_runtime_backends
        }
    )
    if unsupported_backends:
        raise ValueError(
            "The selected backends are not yet executable by the storyboard "
            "pipeline: "
            + ", ".join(unsupported_backends)
            + "."
        )
    blender_backend = (
        BlenderBackend()
        if any(
            plan.backend_route.backend_id == "blender"
            or any(
                route.backend_id == "blender"
                for route in plan.layer_routes.values()
            )
            for plan in execution_plans
        )
        else None
    )
    blender_specifications = {}
    if blender_backend is not None:
        for scene in storyboard.scenes:
            scene_plan = execution_plans_by_scene[scene.id]
            if scene_plan.backend_route.backend_id != "blender":
                continue
            blender_specifications[scene.id] = (
                blender_specification_for_scene(
                    scene_plan.backend_configuration,
                    scene_id=scene.id,
                    description=scene.visual_description,
                    genre=scene_plan.genre,
                    visual_style=scene_plan.visual_style,
                    duration_seconds=scene.duration_seconds,
                    aspect_ratio=storyboard.project.aspect_ratio,
                    approved_object_context=blender_object_contexts[scene.id],
                    scene_specification=scene_plan.scene_specification,
                )
            )
    scenes_with_auxiliary_routes = [
        plan.scene_id
        for plan in execution_plans
        if plan.auxiliary_routes and not plan.layer_routes
    ]
    if scenes_with_auxiliary_routes:
        raise ValueError(
            "The storyboard plan requires multiple backends for scenes "
            f"{', '.join(scenes_with_auxiliary_routes)}; execution of "
            "composite backend plans is not yet available."
        )
    compiled_motion_prompts = list(preflight.motion_prompts)
    compiled_motion_diagnostics = [
        dict(item) for item in preflight.motion_prompt_diagnostics
    ]
    if resume_run_dir is not None:
        resume_manifest_path = (
            Path(resume_run_dir).resolve() / "generation_manifest.json"
        )
        if not resume_manifest_path.is_file():
            raise FileNotFoundError(
                f"Run manifest was not found: {resume_manifest_path}"
            )
        try:
            resume_manifest = json.loads(
                resume_manifest_path.read_text(encoding="utf-8")
            )
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"Run manifest is not valid JSON: {resume_manifest_path}"
            ) from exc
        context_snapshot = (
            resume_manifest.get("registered_scene_contexts", {})
            if isinstance(resume_manifest, dict)
            else {}
        )
        if not isinstance(context_snapshot, dict) or any(
            not isinstance(value, str)
            for value in context_snapshot.values()
        ):
            raise ValueError(
                "Run manifest registered_scene_contexts must be an object "
                "of strings."
            )
        scene_contexts = {
            scene.id: context_snapshot.get(scene.id, "")
            for scene in storyboard.scenes
        }
    image_prompt_context_added: dict[str, bool] = {}
    compiled_image_prompts = []
    compiled_image_prompt_diagnostics = []
    for index, scene in enumerate(storyboard.scenes):
        source_prompt = (
            preflight.initial_image_prompt
            if index == 0
            else preflight.scene_image_prompts[index]
        )
        compiled_prompt, context_added = append_scene_image_context(
            source_prompt,
            scene_contexts[scene.id],
        )
        compiled_image_prompts.append(compiled_prompt)
        image_prompt_context_added[scene.id] = context_added
        prompt_diagnostics = dict(
            preflight.image_prompt_diagnostics[index]
        )
        prompt_limit, prompt_unit = _image_prompt_limit()
        prompt_diagnostics.update(
            {
                "image_prompt_length": _image_prompt_length(compiled_prompt),
                "image_prompt_length_limit": prompt_limit,
                "image_prompt_counting_unit": (
                    "CLIP tokens" if prompt_unit == "tokens" else prompt_unit
                ),
                "approved_visual_context_added": context_added,
            }
        )
        if IMAGE_PROVIDER != "grok":
            prompt_diagnostics.update(
                {
                    "image_prompt_token_count": _token_count(compiled_prompt),
                    "image_prompt_token_limit": IMAGE_PROMPT_MAX_TOKENS,
                }
            )
        compiled_image_prompt_diagnostics.append(prompt_diagnostics)
    for index, scene in enumerate(storyboard.scenes):
        selected_backend = execution_plans_by_scene[scene.id].backend_route.backend_id
        diagnostics = {}
        compiled_motion_prompts[index] = _build_motion_prompt(
            storyboard,
            scene,
            diagnostics,
            provider_name=selected_backend,
            model_name=_selected_video_model(selected_backend),
            registered_context=scene_contexts[scene.id],
        )
        compiled_motion_diagnostics[index] = diagnostics
    clip_paths: list[str] = []
    previous_video: str | None = None
    scene_durations = [
        scene.duration_seconds for scene in storyboard.scenes
    ]
    output_frame_rate: Fraction | None = None
    scene_frame_counts: list[int] | None = None
    resume_start_index = 0
    pending_task_scene_id: str | None = None

    if resume_run_dir is None:
        run_id, output_directory = _create_run_directory(
            Path(output_dir),
            run_id,
        )
        storyboard_snapshot = output_directory / "storyboard.json"
        storyboard_snapshot.write_text(
            storyboard.model_dump_json(indent=2),
            encoding="utf-8",
        )
        manifest_path = output_directory / "generation_manifest.json"
        manifest = {
            "schema_version": 1,
            "run_id": run_id,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "provider": VIDEO_PROVIDER,
            "model": _selected_video_model(),
            "storyboard_snapshot": str(storyboard_snapshot),
            "storyboard_sha256": _sha256_file(storyboard_snapshot),
            "scene_execution_plans": [
                plan.to_dict() for plan in execution_plans
            ],
            "scene_reference_source_run": (
                str(Path(scene_reference_run_dir).resolve())
                if scene_reference_run_dir is not None
                else None
            ),
            "asset_registry_project_id": asset_project_id,
            "registered_scene_contexts": scene_contexts,
            "scenes": {},
            "final_composition": None,
        }
        _write_run_manifest(manifest_path, manifest)
    else:
        output_directory = Path(resume_run_dir).resolve()
        (
            run_id,
            manifest,
            resume_start_index,
            clip_paths,
            pending_task_scene_id,
        ) = _load_resumable_run(
            storyboard,
            output_directory,
            compiled_motion_prompts,
        )
        manifest_path = output_directory / "generation_manifest.json"
        if clip_paths:
            previous_video = clip_paths[-1]
            first_clip_info = probe_video(clip_paths[0])
            output_frame_rate = first_clip_info.frame_rate
            scene_frame_counts = calculate_scene_frame_counts(
                scene_durations,
                output_frame_rate,
            )
            for index, clip_path in enumerate(clip_paths):
                clip_info = (
                    first_clip_info
                    if index == 0
                    else probe_video(clip_path)
                )
                if (
                    clip_info.frame_rate != output_frame_rate
                    or clip_info.frame_count != scene_frame_counts[index]
                ):
                    raise ValueError(
                        "Completed scene clip does not match the run's "
                        f"expected normalized timing: {clip_path}"
                    )

    for index, scene in enumerate(storyboard.scenes):
        if index < resume_start_index:
            continue
        scene_started_at = time.monotonic()
        if cancellation_check is not None and cancellation_check():
            from app.video.providers.base import VideoGenerationCancelled

            raise VideoGenerationCancelled(provider="workflow")
        if workflow_checkpoint is not None:
            workflow_checkpoint("scene_started", scene.id)
        scene_plan = execution_plans_by_scene[scene.id]
        scene_backend = scene_plan.backend_route.backend_id
        scene_specification = scene_plan.scene_specification
        scene_layers = (
            scene_specification.layers
            if scene_specification is not None
            else []
        )
        base_layer = next(
            (
                layer
                for layer in scene_layers
                if layer.role.casefold() == "base"
            ),
            None,
        )
        local_base_layer = (
            base_layer
            if base_layer is not None and base_layer.source_uri is not None
            else None
        )
        local_base_source = (
            local_layer_source(local_base_layer)
            if local_base_layer is not None
            else None
        )
        scene_reference = scene_reference_records.get(scene.id)
        scene_number = index + 1
        resumed_record = (
            manifest["scenes"].get(scene.id)
            if pending_task_scene_id == scene.id
            else None
        )
        if isinstance(resumed_record, dict):
            image_path_value = resumed_record.get("scene_image_path")
            if not isinstance(image_path_value, str):
                raise ValueError(
                    f"Scene {scene.id} has no saved scene image path."
                )
            image_path = Path(image_path_value).resolve()
        else:
            image_suffix = (
                local_base_source.suffix
                if local_base_source is not None
                and local_base_source.suffix.casefold()
                in {".png", ".jpg", ".jpeg", ".webp"}
                else Path(str(scene_reference["path"])).suffix
                if scene_reference is not None
                else ".jpg"
                if index == 0 and external_initial_image
                else ".png"
            )
            image_path = output_directory / (
                f"scene_{scene_number:03d}{image_suffix}"
            )
        video_path = output_directory / f"scene_{scene_number:03d}.mp4"
        diagnostics_path = output_directory / (
            f"scene_{scene_number:03d}_generation.json"
        )
        continuity_references: tuple[str, ...] = ()
        image_prompt_path = output_directory / (
            f"scene_{scene_number:03d}_image_prompt.txt"
        )
        motion_prompt_path = output_directory / (
            f"scene_{scene_number:03d}_video_prompt.txt"
        )
        negative_prompt = (
            (
                build_initial_scene_negative_prompt(storyboard, scene)
                if index == 0
                else build_scene_negative_prompt(scene)
            )
            if IMAGE_PROVIDER == "stable_diffusion"
            else ""
        )
        image_generation_metadata_path = (
            image_path.with_name(
                f"{image_path.stem}_image_generation.json"
            )
            if (
                index == 0
                and external_initial_image is None
                and scene_reference is None
                and local_base_layer is None
                and scene_backend != "blender"
            )
            else None
        )
        image_generation_parameters = (
            None
            if (
                index == 0
                and external_initial_image is not None
                or scene_reference is not None
                or local_base_layer is not None
                or scene_backend == "blender"
            )
            else {
                "provider": IMAGE_PROVIDER,
                "model": (
                    "grok_imagine_image_2"
                    if IMAGE_PROVIDER == "grok"
                    else "runwayml/stable-diffusion-v1-5"
                ),
                "aspect_ratio": storyboard.project.aspect_ratio,
                **(
                    {"quality": "medium"}
                    if IMAGE_PROVIDER == "grok"
                    else {
                        "num_inference_steps": 35,
                        "guidance_scale": 6.5,
                    }
                ),
                "image_to_image_strength": (
                    IMAGE_TO_IMAGE_STRENGTH
                    if IMAGE_PROVIDER == "stable_diffusion"
                    and index > 0
                    and CONTINUITY_IMAGE_MODE == "img2img"
                    else None
                ),
            }
        )
        diagnostics = {
            "run_id": run_id,
            "scene_id": scene.id,
            "video_type": storyboard.video_type,
            "requested_duration_seconds": scene.duration_seconds,
            "aspect_ratio": storyboard.project.aspect_ratio,
            "provider": scene_backend,
            "model": _selected_video_model(scene_backend),
            "execution_plan": execution_plans_by_scene[
                scene.id
            ].to_dict(),
            "image_provider": (
                "google_flow_external"
                if index == 0 and external_initial_image is not None
                else "scene_reference"
                if scene_reference is not None
                else "local_media"
                if local_base_layer is not None
                else "blender"
                if scene_backend == "blender"
                else IMAGE_PROVIDER
            ),
            "image_model": (
                None
                if image_generation_parameters is None
                else image_generation_parameters["model"]
            ),
            "image_generation_parameters": image_generation_parameters,
            "video_generation_parameters": {
                "duration_seconds": scene.duration_seconds,
                "aspect_ratio": storyboard.project.aspect_ratio,
                "target_frame_rate": (
                    str(output_frame_rate)
                    if output_frame_rate is not None
                    else "measured from first generated clip"
                ),
                "target_frame_count": (
                    scene_frame_counts[index]
                    if scene_frame_counts is not None
                    else "calculated from measured frame rate"
                ),
            },
            "image_prompt": None,
            "image_prompt_diagnostics": (
                None
                if index == 0 and external_initial_image is not None
                else compiled_image_prompt_diagnostics[index]
            ),
            "image_prompt_applied": (
                index == 0 and external_initial_image is None
            ),
            "negative_prompt": negative_prompt,
            "dialogue": scene.dialogue,
            "audio_generation": "not supported by this video pipeline",
            "image_prompt_path": str(image_prompt_path),
            "image_generation_metadata_path": (
                str(image_generation_metadata_path)
                if image_generation_metadata_path is not None
                else None
            ),
            "scene_image_path": str(image_path),
            "reference_frame_paths": [],
            "continuity_image_generation_mode": (
                "scene_reference"
                if scene_reference is not None
                else CONTINUITY_IMAGE_MODE
                if index > 0
                else (
                    "external_initial_image"
                    if external_initial_image is not None
                    else "text_to_image"
                )
            ),
            "continuity_reference_sha256": None,
            "first_frame_image_sha256": None,
            "first_frame_image_format": None,
            "first_frame_image_dimensions": None,
            "provider_generation_id": None,
            "provider_generation_metadata": {},
            "provider_request_parameters": None,
            "image_review_status": "not_requested",
            "video_prompt": None,
            "video_prompt_path": str(motion_prompt_path),
            "video_prompt_character_count": None,
            "video_prompt_character_limit": None,
            "video_prompt_character_count_unit": None,
            "video_prompt_omitted_context": [],
            "video_prompt_omitted_negative_constraints": [],
            "video_reference_images_requested": [],
            "scene_video_path": str(video_path),
            "generated_frame_count": None,
            "generated_frame_rate": None,
            "generated_duration_seconds": None,
            "generated_audio_codec": None,
            "transition_strategy": "hard_cut",
        }
        resuming_saved_task = pending_task_scene_id == scene.id
        if resuming_saved_task:
            saved_diagnostics_path = Path(
                str(manifest["scenes"][scene.id]["diagnostics_path"])
            ).resolve()
            diagnostics = json.loads(
                saved_diagnostics_path.read_text(encoding="utf-8")
            )
        motion_prompt = compiled_motion_prompts[index]
        diagnostics.update(compiled_motion_diagnostics[index])
        diagnostics["video_prompt"] = motion_prompt
        if resume_run_dir is not None and motion_prompt_path.is_file():
            if motion_prompt_path.read_text(encoding="utf-8") != motion_prompt:
                raise FileExistsError(
                    "Existing video prompt differs from the current "
                    f"storyboard: {motion_prompt_path}"
                )
        else:
            motion_prompt_path.write_text(
                motion_prompt,
                encoding="utf-8",
            )
        if not resuming_saved_task:
            manifest["scenes"][scene.id] = {
            "scene_id": scene.id,
            "status": "preparing",
            "provider": scene_backend,
            "model": diagnostics["model"],
            "backend_route": execution_plans_by_scene[
                scene.id
            ].backend_route.to_dict(),
            "requested_duration_seconds": scene.duration_seconds,
            "aspect_ratio": storyboard.project.aspect_ratio,
            "image_prompt": None,
            "image_prompt_path": str(image_prompt_path),
            "video_prompt": motion_prompt,
            "video_prompt_path": str(motion_prompt_path),
            "first_frame_image_path": None,
            "first_frame_image_sha256": None,
            "previous_scene_id": (
                storyboard.scenes[index - 1].id if index > 0 else None
            ),
            "depends_on_scene_ids": (
                [scene.previous_scene_id]
                if scene.previous_scene_id is not None
                else []
            ),
            "video_versions": [],
            "active_video_version": None,
            "active_video_path": None,
            "active_video_sha256": None,
            "is_stale": False,
            "selected_previous_scene_frame": None,
            "provider_request_parameters": None,
            "image_provider": (
                "google_flow_external"
                if index == 0 and external_initial_image is not None
                else "scene_reference"
                if scene_reference is not None
                else "local_media"
                if local_base_layer is not None
                else "blender"
                if scene_backend == "blender"
                else IMAGE_PROVIDER
            ),
            "image_model": (
                diagnostics["image_generation_parameters"]["model"]
                if diagnostics["image_generation_parameters"] is not None
                else None
            ),
            "image_provider_task_id": None,
            "image_provider_request_parameters": None,
            "image_estimated_cost_credits": None,
            "image_final_cost_credits": None,
            "provider_task_id": None,
            "video_estimated_cost_credits": None,
            "video_final_cost_credits": None,
            "returned_video_clip": str(video_path),
                "diagnostics_path": str(diagnostics_path),
            }
        if not resuming_saved_task and local_base_layer is not None:
            if local_base_source is None or scene_specification is None:
                raise RuntimeError(
                    f"Local base layer for {scene.id} has no compiled scene "
                    "specification or source."
                )
            try:
                prepare_local_base_first_frame(
                    local_base_layer,
                    image_path,
                    resolution=(
                        local_base_layer.resolution
                        or scene_specification.resolution
                    ),
                )
                image_sha256 = _sha256_file(image_path)
                diagnostics.update(
                    {
                        "image_prompt_applied": False,
                        "image_provider": "local_media",
                        "image_model": None,
                        "image_approval_status": "approved",
                        "local_base_media": {
                            "path": str(local_base_source),
                            "sha256": _sha256_file(local_base_source),
                        },
                        "scene_image_path": str(image_path),
                        "first_frame_image_sha256": image_sha256,
                    }
                )
                manifest["scenes"][scene.id].update(
                    {
                        "status": "local_media_imported",
                        "image_provider": "local_media",
                        "image_model": None,
                        "image_approval_status": "approved",
                        "scene_image_path": str(image_path),
                        "first_frame_image_sha256": image_sha256,
                        "local_base_media": diagnostics["local_base_media"],
                    }
                )
                _write_scene_diagnostics(diagnostics_path, diagnostics)
                _write_run_manifest(manifest_path, manifest)
            except Exception as exc:
                diagnostics["error"] = (
                    "Local base media preparation failed: "
                    f"{type(exc).__name__}: {exc}"
                )
                manifest["scenes"][scene.id]["status"] = (
                    "local_media_import_failed"
                )
                manifest["scenes"][scene.id]["error"] = diagnostics["error"]
                _write_scene_diagnostics(diagnostics_path, diagnostics)
                _write_run_manifest(manifest_path, manifest)
                raise
        elif not resuming_saved_task and scene_reference is not None:
            reference_path = Path(str(scene_reference["path"]))
            try:
                shutil.copyfile(reference_path, image_path)
                copied_hash = _sha256_file(image_path)
                if copied_hash != scene_reference["sha256"]:
                    raise ValueError(
                        "Approved scene reference changed while copying."
                    )
                reference_source_run = Path(
                    str(scene_reference_run_dir)
                ).resolve()
                reference_metadata = {
                    "run_directory": str(reference_source_run),
                    "version": scene_reference["version"],
                    "path": str(reference_path),
                    "sha256": copied_hash,
                    "approval_status": "approved",
                }
                diagnostics.update(
                    {
                        "image_prompt": None,
                        "image_prompt_diagnostics": None,
                        "image_prompt_path": None,
                        "image_prompt_applied": False,
                        "image_provider": "scene_reference",
                        "image_model": None,
                        "image_approval_status": "approved",
                        "scene_reference": reference_metadata,
                        "scene_image_path": str(image_path),
                        "first_frame_image_sha256": copied_hash,
                    }
                )
                manifest["scenes"][scene.id].update(
                    {
                        "status": "scene_reference_imported",
                        "image_prompt": None,
                        "image_prompt_path": None,
                        "image_provider": "scene_reference",
                        "image_model": None,
                        "image_approval_status": "approved",
                        "scene_reference": reference_metadata,
                        "scene_image_path": str(image_path),
                        "first_frame_image_sha256": copied_hash,
                    }
                )
                _write_scene_diagnostics(diagnostics_path, diagnostics)
                _write_run_manifest(manifest_path, manifest)
            except Exception as exc:
                diagnostics["error"] = (
                    "Approved scene reference import failed: "
                    f"{type(exc).__name__}: {exc}"
                )
                manifest["scenes"][scene.id]["status"] = (
                    "scene_reference_import_failed"
                )
                manifest["scenes"][scene.id]["error"] = diagnostics["error"]
                _write_scene_diagnostics(diagnostics_path, diagnostics)
                _write_run_manifest(manifest_path, manifest)
                raise
        elif index == 0 and external_initial_image is not None:
            manifest["scenes"][scene.id].update(
                {
                    "image_provider": "google_flow_external",
                    "image_model": None,
                    "image_approval_status": "approved",
                    "image_format": "JPEG",
                    "external_image_import": external_initial_image,
                }
            )
        _write_run_manifest(manifest_path, manifest)
        _write_scene_diagnostics(diagnostics_path, diagnostics)
        if index > 0:
            previous_scene = storyboard.scenes[index - 1]
            previous_ending_state = previous_scene.continuity.ending_state
            current_start_state = scene.continuity.required_start_state
            states_match = (
                _normalize_state_text(previous_ending_state)
                == _normalize_state_text(current_start_state)
            )
            diagnostics["continuity_check"] = {
                "previous_scene_id": previous_scene.id,
                "previous_ending_state": previous_ending_state,
                "current_required_start_state": current_start_state,
                "textually_matches": states_match,
                "note": (
                    "Text comparison is diagnostic only and cannot prove "
                    "visual or semantic compatibility."
                ),
            }
            if not states_match:
                logger.warning(
                    "Adjacent scene states differ textually; inspect the "
                    "saved reference frame and prompt before generation",
                    extra={
                        "previous_scene_id": previous_scene.id,
                        "scene_id": scene.id,
                        "previous_ending_state": previous_ending_state,
                        "required_start_state": current_start_state,
                    },
                )

        if (
            not resuming_saved_task
            and index == 0
            and local_base_layer is None
            and external_initial_image is not None
        ):
            imported_image_path = Path(
                str(external_initial_image["image_path"])
            )
            try:
                shutil.copyfile(imported_image_path, image_path)
                image_sha256 = _sha256_file(image_path)
                if image_sha256 != external_initial_image["image_sha256"]:
                    raise ValueError(
                        "Imported initial image changed while it was being "
                        "copied into the video run."
                    )
                diagnostics.update(
                    {
                        "image_prompt": None,
                        "image_prompt_diagnostics": None,
                        "image_prompt_path": None,
                        "image_prompt_applied": False,
                        "image_provider": "google_flow_external",
                        "image_model": None,
                        "image_approval_status": "approved",
                        "image_generation_approval_status": (
                            "not_applicable_external_image"
                        ),
                        "external_image_import": external_initial_image,
                        "scene_image_path": str(image_path),
                        "first_frame_image_sha256": image_sha256,
                    }
                )
                manifest_scene = manifest["scenes"][scene.id]
                manifest_scene.update(
                    {
                        "status": "external_image_imported",
                        "image_prompt": None,
                        "image_prompt_path": None,
                        "image_provider": "google_flow_external",
                        "image_model": None,
                        "image_approval_status": "approved",
                        "image_generation_approval_status": (
                            "not_applicable_external_image"
                        ),
                        "scene_image_path": str(image_path),
                        "external_image_import": external_initial_image,
                        "first_frame_image_sha256": image_sha256,
                    }
                )
                _write_scene_diagnostics(diagnostics_path, diagnostics)
                _write_run_manifest(manifest_path, manifest)
            except Exception as exc:
                diagnostics["error"] = (
                    "External initial image preparation failed: "
                    f"{type(exc).__name__}: {exc}"
                )
                manifest["scenes"][scene.id]["status"] = (
                    "external_image_import_failed"
                )
                manifest["scenes"][scene.id]["error"] = diagnostics["error"]
                _write_scene_diagnostics(diagnostics_path, diagnostics)
                _write_run_manifest(manifest_path, manifest)
                raise

        if (
            not resuming_saved_task
            and
            index == 0
            and external_initial_image is None
            and scene_reference is None
            and local_base_layer is None
            and scene_backend != "blender"
        ):
            image_prompt = compiled_image_prompts[0]
            diagnostics["image_prompt"] = image_prompt
            diagnostics["approved_visual_context_added"] = (
                image_prompt_context_added[scene.id]
            )
            manifest["scenes"][scene.id]["image_prompt"] = image_prompt
            image_prompt_path.write_text(image_prompt, encoding="utf-8")
            _write_run_manifest(manifest_path, manifest)
            _write_scene_diagnostics(diagnostics_path, diagnostics)
            logger.info(
                "Generating scene image",
                extra={
                    "scene_id": scene.id,
                    "duration_seconds": scene.duration_seconds,
                    "image_prompt": image_prompt,
                    "negative_prompt": negative_prompt,
                    "image_path": str(image_path),
                    "provider": IMAGE_PROVIDER,
                    "model": diagnostics["image_generation_parameters"][
                        "model"
                    ],
                },
            )
            if IMAGE_PROVIDER == "grok":
                from app.assets.runway_image_provider import (
                    runway_image_request_parameters,
                )

                image_request_parameters = (
                    runway_image_request_parameters(
                        image_prompt,
                        storyboard.project.aspect_ratio,
                    )
                )
                diagnostics["image_provider_request_parameters"] = (
                    image_request_parameters
                )
                manifest_scene = manifest["scenes"][scene.id]
                manifest_scene["image_provider_request_parameters"] = (
                    image_request_parameters
                )
                _write_run_manifest(manifest_path, manifest)
                if image_generation_approval_callback is None:
                    diagnostics["image_generation_approval_status"] = (
                        "approval_required"
                    )
                    diagnostics["error"] = (
                        "Runway image generation requires explicit paid "
                        "request approval."
                    )
                    _write_scene_diagnostics(diagnostics_path, diagnostics)
                    manifest_scene = manifest["scenes"][scene.id]
                    manifest_scene["status"] = (
                        "image_generation_approval_required"
                    )
                    manifest_scene["image_generation_approval_status"] = (
                        "approval_required"
                    )
                    _write_run_manifest(manifest_path, manifest)
                    raise ImageGenerationApprovalRequired(
                        diagnostics["error"]
                    )
                try:
                    approved = image_generation_approval_callback(
                        scene,
                        image_prompt,
                        image_path,
                        image_request_parameters,
                    )
                except Exception as exc:
                    diagnostics["image_generation_approval_status"] = (
                        "approval_failed"
                    )
                    diagnostics["error"] = (
                        "Paid image request approval failed: "
                        f"{type(exc).__name__}: {exc}"
                    )
                    _write_scene_diagnostics(diagnostics_path, diagnostics)
                    manifest_scene = manifest["scenes"][scene.id]
                    manifest_scene["status"] = (
                        "image_generation_approval_failed"
                    )
                    manifest_scene["image_generation_approval_status"] = (
                        "failed"
                    )
                    _write_run_manifest(manifest_path, manifest)
                    raise
                if not approved:
                    diagnostics["image_generation_approval_status"] = (
                        "declined"
                    )
                    diagnostics["error"] = (
                        "Paid image request approval was declined; no "
                        "Runway image request was made."
                    )
                    _write_scene_diagnostics(diagnostics_path, diagnostics)
                    manifest_scene = manifest["scenes"][scene.id]
                    manifest_scene["status"] = (
                        "image_generation_approval_declined"
                    )
                    manifest_scene["image_generation_approval_status"] = (
                        "declined"
                    )
                    _write_run_manifest(manifest_path, manifest)
                    raise ImageGenerationApprovalDeclined(
                        diagnostics["error"]
                    )
                diagnostics["image_generation_approval_status"] = "approved"
                manifest_scene = manifest["scenes"][scene.id]
                manifest_scene["image_generation_approval_status"] = (
                    "approved"
                )
                _write_scene_diagnostics(diagnostics_path, diagnostics)
                _write_run_manifest(manifest_path, manifest)
            try:
                if (
                    IMAGE_PROVIDER == "grok"
                    and before_paid_request is not None
                ):
                    before_paid_request(
                        scene.id,
                        "grok",
                        "image",
                        True,
                    )
                if image_path.exists():
                    raise FileExistsError(
                        "Refusing to overwrite preserved initial image: "
                        f"{image_path}"
                    )
                if (
                    image_generation_metadata_path is not None
                    and image_generation_metadata_path.exists()
                ):
                    raise FileExistsError(
                        "Refusing to overwrite preserved image metadata: "
                        f"{image_generation_metadata_path}"
                    )
                generate_scene_image(
                    prompt=image_prompt,
                    output_path=str(image_path),
                    negative_prompt=negative_prompt,
                    aspect_ratio=storyboard.project.aspect_ratio,
                    metadata_path=image_generation_metadata_path,
                )
                manifest_scene = manifest["scenes"][scene.id]
                _record_image_provider_metadata(
                    image_generation_metadata_path,
                    diagnostics,
                    manifest_scene,
                )
                _write_scene_diagnostics(diagnostics_path, diagnostics)
                _write_run_manifest(manifest_path, manifest)
            except Exception as exc:
                _record_image_provider_metadata(
                    image_generation_metadata_path,
                    diagnostics,
                    manifest["scenes"][scene.id],
                )
                diagnostics["error"] = (
                    f"Image generation failed: {type(exc).__name__}: {exc}"
                )
                _write_scene_diagnostics(diagnostics_path, diagnostics)
                logger.exception(
                    "Scene image generation failed",
                    extra={"scene_id": scene.id},
                )
                raise
        elif (
            not resuming_saved_task
            and scene_backend == "blender"
            and scene_reference is None
        ):
            if blender_backend is None:
                raise RuntimeError(
                    "Blender was selected but its backend was not initialized."
                )
            specification = blender_specifications[scene.id]
            try:
                render_result = blender_backend.render(
                    specification,
                    image_path,
                    output_type="still",
                )
                image_sha256 = _sha256_file(image_path)
                diagnostics.update(
                    {
                        "image_prompt_applied": False,
                        "image_provider": "blender",
                        "image_model": None,
                        "blender_reference_render": {
                            "backend_id": render_result.backend_id,
                            "output_path": render_result.output_path,
                            "metadata": render_result.metadata,
                        },
                        "scene_image_path": str(image_path),
                        "first_frame_image_sha256": image_sha256,
                    }
                )
                manifest["scenes"][scene.id].update(
                    {
                        "status": "blender_reference_rendered",
                        "image_provider": "blender",
                        "image_model": None,
                        "scene_image_path": str(image_path),
                        "first_frame_image_sha256": image_sha256,
                        "blender_reference_render": render_result.metadata,
                    }
                )
                _write_scene_diagnostics(diagnostics_path, diagnostics)
                _write_run_manifest(manifest_path, manifest)
            except Exception as exc:
                diagnostics["error"] = (
                    "Blender reference rendering failed: "
                    f"{type(exc).__name__}: {exc}"
                )
                manifest["scenes"][scene.id]["status"] = (
                    "blender_reference_render_failed"
                )
                manifest["scenes"][scene.id]["error"] = diagnostics["error"]
                _write_scene_diagnostics(diagnostics_path, diagnostics)
                _write_run_manifest(manifest_path, manifest)
                raise
        elif (
            not resuming_saved_task
            and index > 0
            and scene_reference is None
            and local_base_layer is None
        ):
            if previous_video is None:
                raise RuntimeError(
                    "A previous scene video is required for continuity."
                )

            boundary = {
                "previous_scene_id": storyboard.scenes[index - 1].id,
                "next_scene_id": scene.id,
                "source_video_path": previous_video,
                "provider": scene_backend,
                "model": diagnostics["model"],
                "backend_route": execution_plans_by_scene[
                    scene.id
                ].backend_route.to_dict(),
                "status": "extracting_reference_frames",
                "candidate_frames": [],
                "selected_frame": None,
                "img2img_input_path": None,
                "img2img_output_path": (
                    str(image_path)
                    if CONTINUITY_IMAGE_MODE == "img2img"
                    else None
                ),
                "provider_input_image_path": str(image_path),
            }
            diagnostics["continuity_boundary"] = boundary
            _write_scene_diagnostics(diagnostics_path, diagnostics)
            reference_dir = output_directory / (
                f"scene_{index:03d}_end_frames"
            )
            try:
                source_info = probe_video(previous_video)
                reference_frames = build_continuity_reference(
                    extract_last_frames(
                        video_path=previous_video,
                        output_dir=str(reference_dir),
                    )
                )
                candidate_frames = []
                for frame in reference_frames:
                    frame_path = Path(frame)
                    frame_index = int(frame_path.stem.rsplit("_", 1)[-1])
                    timestamp = (
                        Fraction(frame_index, 1) / source_info.frame_rate
                    )
                    candidate_frames.append(
                        {
                            "path": str(frame_path),
                            "frame_index": frame_index,
                            "timestamp_seconds": float(timestamp),
                        }
                    )
                boundary.update(
                    {
                        "status": "reference_selected",
                        "source_video_duration_seconds": str(
                            source_info.duration_seconds
                        ),
                        "source_video_frame_count": source_info.frame_count,
                        "source_video_frame_rate": str(
                            source_info.frame_rate
                        ),
                        "candidate_timestamp_basis": (
                            "frame_index / normalized CFR frame rate"
                        ),
                        "candidate_frames": candidate_frames,
                    }
                )
            except Exception as exc:
                boundary["status"] = "reference_extraction_failed"
                boundary["error"] = (
                    f"{type(exc).__name__}: {exc}"
                )
                _write_scene_diagnostics(diagnostics_path, diagnostics)
                logger.exception(
                    "Previous-scene reference extraction failed",
                    extra={
                        "previous_scene_id": boundary["previous_scene_id"],
                        "scene_id": scene.id,
                        "source_video": previous_video,
                    },
                )
                raise
            continuity_references = (reference_frames[-1],)
            selected_candidate = candidate_frames[-1]
            boundary["selected_frame"] = selected_candidate
            diagnostics["reference_source_video_path"] = previous_video
            extracted_reference_path = Path(continuity_references[0])
            archived_reference_path = output_directory / (
                f"scene_{scene_number:03d}_previous_scene_end_frame"
                f"{extracted_reference_path.suffix}"
            )
            shutil.copyfile(extracted_reference_path, archived_reference_path)
            reference_path = archived_reference_path
            reference_sha256 = _sha256_file(reference_path)
            boundary["selected_frame_archive_path"] = str(reference_path)
            boundary["selected_frame_sha256"] = reference_sha256
            boundary["selected_frame_produced_by_scene"] = (
                storyboard.scenes[index - 1].id
            )
            manifest["scenes"][scene.id][
                "selected_previous_scene_frame"
            ] = {
                "path": str(reference_path),
                "sha256": reference_sha256,
                "produced_by_scene": storyboard.scenes[index - 1].id,
                "frame_index": selected_candidate["frame_index"],
                "timestamp_seconds": selected_candidate[
                    "timestamp_seconds"
                ],
            }
            boundary["continuity_image_mode"] = CONTINUITY_IMAGE_MODE
            boundary["reference_frame_sha256"] = reference_sha256
            diagnostics["continuity_reference_sha256"] = reference_sha256
            diagnostics["continuity_image_generation_mode"] = (
                CONTINUITY_IMAGE_MODE
            )
            image_prompt = compiled_image_prompts[index]
            diagnostics["image_prompt"] = image_prompt
            diagnostics["approved_visual_context_added"] = (
                image_prompt_context_added[scene.id]
            )
            manifest["scenes"][scene.id]["image_prompt"] = image_prompt
            diagnostics["reference_frame_paths"] = reference_frames
            diagnostics["video_reference_images_requested"] = list(
                continuity_references
            )
            diagnostics["video_reference_images_submitted"] = (
                [str(reference_path)]
                if scene_backend == "veo"
                else []
            )
            continuity_references = (str(reference_path),)
            _write_run_manifest(manifest_path, manifest)
            image_prompt_path.write_text(image_prompt, encoding="utf-8")
            _write_scene_diagnostics(diagnostics_path, diagnostics)
            if continuity_review_callback is not None:
                try:
                    accepted = continuity_review_callback(
                        storyboard.scenes[index - 1],
                        scene,
                        reference_path,
                    )
                except Exception as exc:
                    boundary["review_status"] = "review_failed"
                    boundary["review_error"] = (
                        f"{type(exc).__name__}: {exc}"
                    )
                    diagnostics["error"] = (
                        "Continuity frame review failed: "
                        f"{type(exc).__name__}: {exc}"
                    )
                    _write_scene_diagnostics(diagnostics_path, diagnostics)
                    manifest["scenes"][scene.id]["status"] = (
                        "continuity_review_failed"
                    )
                    _write_run_manifest(manifest_path, manifest)
                    raise
                boundary["review_status"] = (
                    "approved" if accepted else "rejected"
                )
                if not accepted:
                    boundary["status"] = "continuity_frame_rejected"
                    diagnostics["error"] = (
                        f"Ending frame from {storyboard.scenes[index - 1].id} "
                        f"was rejected before preparing {scene.id}."
                    )
                    _write_scene_diagnostics(diagnostics_path, diagnostics)
                    manifest["scenes"][scene.id]["status"] = (
                        "continuity_frame_rejected"
                    )
                    _write_run_manifest(manifest_path, manifest)
                    raise ContinuityReviewDeclined(diagnostics["error"])
            else:
                boundary["review_status"] = "not_requested"
            _write_scene_diagnostics(diagnostics_path, diagnostics)
            _write_run_manifest(manifest_path, manifest)
            try:
                if image_path.exists():
                    image_path.unlink()
                if CONTINUITY_IMAGE_MODE == "img2img":
                    boundary["img2img_input_path"] = str(reference_path)
                    boundary["img2img_strength"] = IMAGE_TO_IMAGE_STRENGTH
                    diagnostics["reference_frame_used_for_img2img"] = str(
                        reference_path
                    )
                    diagnostics["image_prompt_applied"] = True
                    logger.info(
                        "Generating continuity-adjusted scene image from "
                        "the extracted predecessor frame",
                        extra={
                            "scene_id": scene.id,
                            "reference_image_path": str(reference_path),
                            "image_path": str(image_path),
                            "strength": IMAGE_TO_IMAGE_STRENGTH,
                        },
                    )
                    generate_scene_image_from_reference(
                        prompt=image_prompt,
                        reference_image_path=str(reference_path),
                        output_path=str(image_path),
                        aspect_ratio=storyboard.project.aspect_ratio,
                        negative_prompt=negative_prompt,
                        scene_id=scene.id,
                        strength=IMAGE_TO_IMAGE_STRENGTH,
                    )
                    boundary["status"] = "img2img_completed"
                else:
                    boundary["img2img_input_path"] = None
                    boundary["img2img_strength"] = None
                    diagnostics["reference_frame_used_for_img2img"] = None
                    diagnostics["image_prompt_applied"] = False
                    shutil.copyfile(reference_path, image_path)
                    boundary["status"] = "previous_frame_copied"
                    logger.info(
                        "Using the extracted predecessor frame directly as "
                        "the next scene's first-frame image",
                        extra={
                            "scene_id": scene.id,
                            "source_video": previous_video,
                            "reference_image_path": str(reference_path),
                            "first_frame_image_path": str(image_path),
                            "image_sha256": reference_sha256,
                        },
                    )
                continuity_image_sha256 = _sha256_file(image_path)
                boundary["continuity_image_sha256"] = (
                    continuity_image_sha256
                )
                boundary["continuity_image_matches_reference"] = (
                    continuity_image_sha256 == reference_sha256
                )
                diagnostics["first_frame_image_sha256"] = (
                    continuity_image_sha256
                )
                boundary["img2img_output_path"] = (
                    str(image_path)
                    if CONTINUITY_IMAGE_MODE == "img2img"
                    else None
                )
                _write_scene_diagnostics(diagnostics_path, diagnostics)
            except Exception as exc:
                boundary["status"] = "continuity_image_failed"
                boundary["error"] = f"{type(exc).__name__}: {exc}"
                diagnostics["error"] = (
                    f"Continuity image preparation failed: "
                    f"{type(exc).__name__}: {exc}"
                )
                _write_scene_diagnostics(diagnostics_path, diagnostics)
                logger.exception(
                    "Continuity image preparation failed",
                    extra={"scene_id": scene.id},
                )
                raise
        runway_task_state_path = video_path.with_name(
                f"{video_path.stem}.runway-task.json"
        )
        try:
            width, height, image_format = _validate_scene_image(
                image_path,
                storyboard.project.aspect_ratio,
            )
            first_frame_path = output_directory / (
                f"scene_{scene_number:03d}_first_frame{image_path.suffix}"
            )
            if resuming_saved_task:
                saved_first_frame_hash = manifest["scenes"][scene.id].get(
                    "first_frame_image_sha256"
                )
                if (
                    not first_frame_path.is_file()
                    or _sha256_file(first_frame_path)
                    != saved_first_frame_hash
                ):
                    raise ValueError(
                        f"Saved first-frame evidence for {scene.id} "
                        "changed before task recovery."
                    )
            else:
                if first_frame_path.exists():
                    raise FileExistsError(
                        "Refusing to overwrite preserved first-frame "
                        f"evidence: {first_frame_path}"
                    )
                shutil.copyfile(image_path, first_frame_path)
        except Exception as exc:
            diagnostics["error"] = (
                f"First-frame validation or preservation failed: "
                f"{type(exc).__name__}: {exc}"
            )
            _write_scene_diagnostics(diagnostics_path, diagnostics)
            manifest["scenes"][scene.id]["status"] = "image_invalid"
            manifest["scenes"][scene.id]["error"] = diagnostics["error"]
            _write_run_manifest(manifest_path, manifest)
            raise

        first_frame_sha256 = _sha256_file(first_frame_path)
        diagnostics["first_frame_image_path"] = str(first_frame_path)
        diagnostics["first_frame_image_sha256"] = first_frame_sha256
        diagnostics["first_frame_image_format"] = image_format
        diagnostics["first_frame_image_dimensions"] = [width, height]
        manifest_scene = manifest["scenes"][scene.id]
        manifest_scene.update(
            {
                "status": "first_frame_ready",
                "scene_image_path": str(image_path),
                "first_frame_image_path": str(first_frame_path),
                "first_frame_image_sha256": first_frame_sha256,
                "first_frame_image_format": image_format,
                "first_frame_image_dimensions": [width, height],
            }
        )
        if index > 0:
            boundary = diagnostics["continuity_boundary"]
            boundary["provider_input_image_path"] = str(first_frame_path)
            boundary["provider_input_image_sha256"] = first_frame_sha256
            boundary["provider_input_matches_reference"] = (
                first_frame_sha256 == boundary["reference_frame_sha256"]
                if CONTINUITY_IMAGE_MODE == "previous_frame"
                else None
            )
        diagnostics["provider_request_parameters"] = {
            "provider": scene_backend,
            "model": diagnostics["model"],
            "promptText": motion_prompt,
            "duration": scene.duration_seconds,
            "aspect_ratio": storyboard.project.aspect_ratio,
            "promptImage": {
                "path": str(first_frame_path),
                "sha256": first_frame_sha256,
                "format": image_format,
                "dimensions": [width, height],
                "position": "first",
            },
        }
        diagnostics.setdefault("video_reference_images_submitted", [])
        _write_scene_diagnostics(diagnostics_path, diagnostics)

        reviewer = (
            initial_image_approval_callback or image_review_callback
            if index == 0
            else image_review_callback
        )
        review_required = (
            index == 0
            and requires_initial_image_approval
            and not (
                resuming_saved_task
                and manifest_scene.get("image_review_status") == "approved"
            )
        )
        if review_required and reviewer is None:
            diagnostics["image_review_status"] = "approval_required"
            diagnostics["error"] = (
                "Machine Animation requires explicit approval of the "
                "initial image before any video generation."
            )
            _write_scene_diagnostics(diagnostics_path, diagnostics)
            manifest_scene["status"] = "image_approval_required"
            manifest_scene["image_review_status"] = "approval_required"
            _write_run_manifest(manifest_path, manifest)
            raise ImageReviewRequired(diagnostics["error"])
        if reviewer is not None:
            if (
                resuming_saved_task
                and diagnostics.get("image_review_status") == "approved"
            ):
                diagnostics["image_review_status"] = (
                    "skipped_existing_layer_execution"
                )
                logger.info(
                    "Skipping image review while resuming a layer with "
                    "already-approved first-frame evidence",
                    extra={
                        "scene_id": scene.id,
                        "layer_ids": sorted(
                            manifest_scene.get("layers", {}).keys()
                        ),
                    },
                )
            else:
                print(
                    f"\nImage generation prompt for {scene.id}:\n"
                    f"{diagnostics['image_prompt']}\n"
                    f"Exact first-frame image: {first_frame_path}"
                )
            if diagnostics.get("image_review_status") in {
                "skipped_existing_provider_task",
                "skipped_existing_layer_execution",
            }:
                accepted = True
            else:
                accepted = reviewer(scene, first_frame_path)
            if accepted:
                diagnostics["image_review_status"] = "approved"
                manifest_scene["image_review_status"] = "approved"
                manifest_scene["status"] = "image_approved"
            else:
                diagnostics["image_review_status"] = "declined"
                diagnostics["error"] = (
                    "Image review declined before video generation."
                )
                _write_scene_diagnostics(diagnostics_path, diagnostics)
                manifest_scene["status"] = "image_rejected"
                manifest_scene["image_review_status"] = "rejected"
                manifest_scene["error"] = diagnostics["error"]
                _write_run_manifest(manifest_path, manifest)
                raise ImageReviewDeclined(
                    f"Image review declined for {scene.id}; "
                    "no video request was made."
                )
            _write_scene_diagnostics(diagnostics_path, diagnostics)
            _write_run_manifest(manifest_path, manifest)

        def record_generation_result(
            result: VideoGenerationResult,
            provider_input_image: Path,
        ) -> None:
            actual_first_frame_sha256 = _sha256_file(
                provider_input_image
            )
            diagnostics["provider_generation_id"] = result.generation_id
            diagnostics["provider_generation_metadata"] = dict(
                result.metadata
            )
            diagnostics["provider_request_parameters"] = (
                {
                    "backend": "blender",
                    "scene_specification": result.metadata.get(
                        "scene_specification"
                    ),
                }
                if result.provider == "blender"
                else result.metadata.get(
                    "request_parameters",
                    diagnostics["provider_request_parameters"],
                )
            )
            diagnostics["first_frame_image_sha256"] = (
                actual_first_frame_sha256
            )
            manifest_scene["provider_task_id"] = result.generation_id
            manifest_scene["provider"] = result.provider
            manifest_scene["video_estimated_cost_credits"] = (
                result.metadata.get("estimated_cost_credits")
            )
            manifest_scene["video_final_cost_credits"] = (
                result.metadata.get("final_cost_credits")
            )
            manifest_scene["provider_request_parameters"] = (
                diagnostics["provider_request_parameters"]
            )
            manifest_scene["status"] = "provider_completed"
            boundary = diagnostics.get("continuity_boundary")
            if isinstance(boundary, dict):
                boundary["provider_input_image_path"] = str(
                    provider_input_image
                )
                boundary["provider_input_image_sha256"] = (
                    actual_first_frame_sha256
                )
                boundary["provider_input_matches_reference"] = (
                    actual_first_frame_sha256
                    == boundary["reference_frame_sha256"]
                )
            _write_scene_diagnostics(diagnostics_path, diagnostics)
            _write_run_manifest(manifest_path, manifest)

        backend_capabilities = backend_registry.get(scene_backend)
        from app.assets.pipeline_assets import video_reference_images

        provider_reference_images = video_reference_images(
            asset_registry,
            asset_project_id,
            indexed_scene_objects[scene.id],
            backend_features=backend_capabilities.features,
            maximum_reference_images=(
                backend_capabilities.maximum_reference_images
            ),
            first_frame_path=first_frame_path,
            continuity_reference_paths=continuity_references,
        )
        diagnostics["video_registered_reference_images_requested"] = [
            path
            for path in provider_reference_images
            if path not in continuity_references
        ]
        diagnostics["video_reference_images_submitted"] = (
            list(provider_reference_images)
            if "reference.multiple_images" in backend_capabilities.features
            else []
        )
        diagnostics["provider_request_parameters"][
            "reference_images"
        ] = diagnostics["video_reference_images_submitted"]
        _write_scene_diagnostics(diagnostics_path, diagnostics)

        logger.info(
            "Generating scene video",
            extra={
                "scene_id": scene.id,
                "duration_seconds": scene.duration_seconds,
                "provider": scene_backend,
                "model": diagnostics["model"],
                "video_prompt": motion_prompt,
                "first_frame": str(first_frame_path),
                "reference_images_requested": provider_reference_images,
                "aspect_ratio": storyboard.project.aspect_ratio,
            },
        )
        try:
            if scene_layers:
                if scene_specification is None:
                    raise RuntimeError(
                        f"Scene {scene.id} has layers but no compiled "
                        "Scene IR."
                    )

                def persist_layer_state() -> None:
                    _write_run_manifest(manifest_path, manifest)

                layered_output, composite_record = execute_scene_layers(
                    scene=scene_specification,
                    layer_routes=scene_plan.layer_routes,
                    output_directory=output_directory,
                    scene_number=scene_number,
                    requested_scene_output=video_path,
                    scene_image_path=first_frame_path,
                    motion_prompt=motion_prompt,
                    aspect_ratio=storyboard.project.aspect_ratio,
                    blender_backend=blender_backend,
                    base_blender_specification=blender_specifications.get(
                        scene.id
                    ),
                    generate_video=generate_scene_video,
                    record_generation_result=record_generation_result,
                    before_paid_request=before_paid_request,
                    cancellation_check=cancellation_check,
                    scene_manifest=manifest_scene,
                    persist=persist_layer_state,
                )
                previous_video = str(layered_output)
                video_path = layered_output
                diagnostics["provider"] = "hybrid"
                diagnostics["scene_video_path"] = previous_video
                diagnostics["hybrid_composite"] = composite_record
                manifest_scene["provider"] = "hybrid"
                manifest_scene["primary_backend"] = scene_backend
                persist_layer_state()
            elif scene_backend == "blender":
                if blender_backend is None:
                    raise RuntimeError(
                        "Blender was selected but its backend was not "
                        "initialized."
                    )
                specification = blender_specifications[scene.id]
                raw_video_path = output_directory / (
                    f"scene_{scene_number:03d}_blender_raw.mp4"
                )
                if raw_video_path.exists():
                    raise FileExistsError(
                        "Refusing to overwrite preserved Blender output: "
                        f"{raw_video_path}"
                    )
                render_result = blender_backend.render(
                    specification,
                    raw_video_path,
                    output_type="animation",
                )
                if output_frame_rate is None:
                    previous_video = render_result.output_path
                    result_path = Path(render_result.output_path)
                else:
                    if scene_frame_counts is None:
                        raise RuntimeError(
                            "Scene frame counts are missing for Blender "
                            "normalization."
                        )
                    normalize_video_clip(
                        render_result.output_path,
                        video_path,
                        target_frame_rate=output_frame_rate,
                        target_frame_count=scene_frame_counts[index],
                        target_aspect_ratio=storyboard.project.aspect_ratio,
                        scene_specification=scene_plan.scene_specification,
                    )
                    previous_video = str(video_path)
                    result_path = video_path
                record_generation_result(
                    VideoGenerationResult(
                        video_path=result_path,
                        provider="blender",
                        generation_id=(
                            f"{run_id}:{scene.id}:"
                            f"{_sha256_file(Path(render_result.output_path))[:12]}"
                        ),
                        duration_seconds=scene.duration_seconds,
                        metadata={
                            **render_result.metadata,
                            "raw_video_path": render_result.output_path,
                            "output_path": str(result_path),
                        },
                    ),
                    first_frame_path,
                )
            else:
                if cancellation_check is not None and cancellation_check():
                    from app.video.providers.base import VideoGenerationCancelled

                    raise VideoGenerationCancelled(provider=scene_backend)
                if (
                    scene_backend in {"runway", "veo"}
                    and before_paid_request is not None
                ):
                    before_paid_request(
                        scene.id,
                        scene_backend,
                        "video",
                        not (
                            scene_backend == "runway"
                            and runway_task_state_path.is_file()
                        ),
                    )
                previous_video = generate_scene_video(
                    image_path=str(first_frame_path),
                    prompt=motion_prompt,
                    output_path=str(video_path),
                    duration_seconds=scene.duration_seconds,
                    aspect_ratio=storyboard.project.aspect_ratio,
                    reference_images=tuple(provider_reference_images),
                    last_frame_path=_planned_last_frame(storyboard, scene),
                    target_frame_rate=output_frame_rate,
                    target_frame_count=(
                        scene_frame_counts[index]
                        if scene_frame_counts is not None
                        else None
                    ),
                    normalize_output=index != 0,
                    on_generation_result=record_generation_result,
                    provider_name=scene_backend,
                )
        except KeyboardInterrupt:
            boundary = diagnostics.get("continuity_boundary")
            if isinstance(boundary, dict):
                boundary["status"] = (
                    "provider_task_pending_interrupted"
                    if scene_backend == "runway"
                    and runway_task_state_path.is_file()
                    else "provider_generation_interrupted"
                )
                if runway_task_state_path.is_file():
                    boundary["pending_task_state_path"] = str(
                        runway_task_state_path
                    )
            diagnostics["error"] = (
                "Video generation interrupted. A submitted remote task may "
                "still be running; check for its saved provider task state "
                "before starting another generation."
            )
            _write_scene_diagnostics(diagnostics_path, diagnostics)
            raise
        except Exception as exc:
            boundary = diagnostics.get("continuity_boundary")
            if isinstance(boundary, dict):
                pending_runway_task = (
                    scene_backend == "runway"
                    and runway_task_state_path.is_file()
                )
                boundary["status"] = (
                    "provider_task_pending"
                    if pending_runway_task
                    else "provider_generation_failed"
                )
                boundary["error"] = (
                    f"{type(exc).__name__}: {exc}"
                )
                if pending_runway_task:
                    boundary["pending_task_state_path"] = str(
                        runway_task_state_path
                    )
            diagnostics["error"] = (
                f"Video generation failed: {type(exc).__name__}: {exc}"
            )
            _write_scene_diagnostics(diagnostics_path, diagnostics)
            logger.exception(
                "Scene video generation failed",
                extra={"scene_id": scene.id},
            )
            raise
        if output_frame_rate is None:
            first_clip = probe_video(previous_video)
            output_frame_rate = first_clip.frame_rate
            scene_frame_counts = calculate_scene_frame_counts(
                scene_durations,
                output_frame_rate,
            )
            normalize_video_clip(
                previous_video,
                video_path,
                target_frame_rate=output_frame_rate,
                target_frame_count=scene_frame_counts[0],
                target_aspect_ratio=storyboard.project.aspect_ratio,
            )
            previous_video = str(video_path)
        video_info = probe_video(previous_video)
        boundary = diagnostics.get("continuity_boundary")
        if isinstance(boundary, dict):
            boundary.update(
                {
                    "status": "completed",
                    "provider_input_image_path": str(first_frame_path),
                    "normalized_video_path": previous_video,
                    "normalized_frame_rate": str(video_info.frame_rate),
                    "normalized_frame_count": video_info.frame_count,
                    "normalized_duration_seconds": str(
                        video_info.duration_seconds
                    ),
                }
            )
        diagnostics["scene_video_path"] = previous_video
        diagnostics["generated_frame_count"] = video_info.frame_count
        diagnostics["generated_frame_rate"] = str(video_info.frame_rate)
        diagnostics["generated_duration_seconds"] = str(
            video_info.duration_seconds
        )
        diagnostics["generated_audio_codec"] = video_info.audio_codec
        manifest_scene["status"] = "completed"
        output_provider = "hybrid" if scene_layers else scene_backend
        manifest_scene["provider"] = output_provider
        diagnostics["provider"] = output_provider
        manifest_scene["returned_video_clip"] = str(previous_video)
        manifest_scene["video_clip_sha256"] = _sha256_file(
            Path(previous_video)
        )
        video_digest = manifest_scene["video_clip_sha256"]
        video_version = {
            "version": 1,
            "path": str(previous_video),
            "sha256": video_digest,
            "provider": output_provider,
            "provider_task_id": manifest_scene.get("provider_task_id"),
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "status": "completed",
        }
        manifest_scene["video_versions"] = [video_version]
        manifest_scene["active_video_version"] = 1
        manifest_scene["active_video_path"] = str(previous_video)
        manifest_scene["active_video_sha256"] = video_digest
        manifest_scene["is_stale"] = False
        manifest_scene["provider_request_parameters"] = (
            diagnostics["provider_request_parameters"]
        )
        from app.assets.models import AssetRelationship
        from app.assets.pipeline_assets import register_file_asset

        reference_asset = asset_registry.get_asset_by_key(
            asset_project_id,
            f"reference:{scene.id}",
        )
        image_relationships = (
            (
                AssetRelationship(
                    relation_type="copied_from",
                    target_asset_id=reference_asset.asset_id,
                ),
            )
            if reference_asset is not None
            and scene_reference is not None
            else ()
        )
        image_asset = register_file_asset(
            asset_registry,
            project_id=asset_project_id,
            logical_key=f"image:{run_id}:{scene.id}",
            asset_type="generated_image",
            name=f"{storyboard.project.title} {scene.id} first frame",
            description=scene.visual_description,
            file_path=first_frame_path,
            version=1,
            scene_ids=(scene.id,),
            object_ids=indexed_scene_objects[scene.id],
            generation_backend=str(
                manifest_scene.get("image_provider", IMAGE_PROVIDER)
            ),
            approval_status=(
                "approved"
                if manifest_scene.get("image_review_status") == "approved"
                or scene_reference is not None
                or external_initial_image is not None
                else "pending"
            ),
            metadata={
                "run_id": run_id,
                "run_manifest_path": str(manifest_path.resolve()),
                "scene_id": scene.id,
                "first_frame_image_sha256": first_frame_sha256,
            },
            relationships=image_relationships,
        )
        video_asset = register_file_asset(
            asset_registry,
            project_id=asset_project_id,
            logical_key=f"video:{run_id}:{scene.id}",
            asset_type="video_clip",
            name=f"{storyboard.project.title} {scene.id} video",
            description=scene.action,
            file_path=Path(previous_video),
            version=int(manifest_scene["active_video_version"]),
            scene_ids=(scene.id,),
            object_ids=indexed_scene_objects[scene.id],
            generation_backend=output_provider,
            approval_status="pending",
            metadata={
                "run_id": run_id,
                "run_manifest_path": str(manifest_path.resolve()),
                "scene_id": scene.id,
                "provider_task_id": manifest_scene.get("provider_task_id"),
                "first_frame_asset_id": image_asset.asset_id,
                "estimated_cost_credits": manifest_scene.get(
                    "video_estimated_cost_credits"
                ),
                "final_cost_credits": manifest_scene.get(
                    "video_final_cost_credits"
                ),
            },
            relationships=(
                AssetRelationship(
                    relation_type="uses_first_frame",
                    target_asset_id=image_asset.asset_id,
                ),
            ),
        )
        manifest_scene["asset_ids"] = {
            "first_frame": image_asset.asset_id,
            "video": video_asset.asset_id,
        }
        if scene_backend in {"blender", "ffmpeg"} or (
            scene_layers
            and all(
                route.backend_id in {"blender", "ffmpeg"}
                for route in scene_plan.layer_routes.values()
            )
        ):
            manifest_scene["local_execution"] = {
                "backend": output_provider,
                "elapsed_seconds": round(
                    max(0.0, time.monotonic() - scene_started_at),
                    3,
                ),
                "cpu_seconds": None,
                "peak_memory_bytes": None,
            }
        _write_scene_diagnostics(diagnostics_path, diagnostics)
        _write_run_manifest(manifest_path, manifest)
        clip_paths.append(previous_video)
        if workflow_checkpoint is not None:
            workflow_checkpoint("scene_completed", scene.id)

    if pre_composition_validation_mode is not None:
        from app.video.validation import validate_run

        if workflow_checkpoint is not None:
            workflow_checkpoint("validation_started", None)
        if cancellation_check is not None and cancellation_check():
            from app.video.providers.base import VideoGenerationCancelled

            raise VideoGenerationCancelled(provider="workflow")
        validate_run(
            storyboard,
            output_directory,
            mode=pre_composition_validation_mode,
            before_paid_request=before_paid_request,
        )
        updated_manifest = json.loads(
            manifest_path.read_text(encoding="utf-8")
        )
        manifest["validation"] = updated_manifest["validation"]
        _write_run_manifest(manifest_path, manifest)
        if (
            validation_approval_callback is not None
            and not validation_approval_callback(manifest["validation"])
        ):
            raise CompositionApprovalRequired(
                "Validation findings require human review before composition."
            )

    if cancellation_check is not None and cancellation_check():
        from app.video.providers.base import VideoGenerationCancelled

        raise VideoGenerationCancelled(provider="workflow")
    if workflow_checkpoint is not None:
        workflow_checkpoint("composition_started", None)
    final_path = output_directory / "final_video.mp4"
    concatenate_clips(
        clip_paths=clip_paths,
        output_path=str(final_path),
        scene_durations_seconds=scene_durations,
        frame_rate=output_frame_rate,
    )
    manifest["final_composition"] = {
        "path": str(final_path),
        "sha256": _sha256_file(final_path),
        "size_bytes": final_path.stat().st_size,
    }
    manifest["status"] = "completed"
    _write_run_manifest(manifest_path, manifest)
    return final_path
