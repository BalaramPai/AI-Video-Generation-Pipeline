from __future__ import annotations

import hashlib
import json
import mimetypes
import re
import shutil
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path
from typing import Any, Callable, Literal, Mapping, Sequence
from uuid import uuid4

from PIL import Image, UnidentifiedImageError

from app.assets.models import RegisteredObject
from app.assets.registry import AssetRegistry
from app.assets.vision import VisionAnalyzer, create_vision_analyzer
from app.storyboard.models import Scene, Storyboard
from app.video.dependencies import downstream_scene_ids
from app.video.frame_sampling import (
    VideoFrameSamplingConfig,
    sample_video_frames,
)
from app.video.validation_models import (
    RegenerationAction,
    RunValidationResult,
    SceneValidationResult,
    ValidationEvidenceImage,
    ValidationFinding,
    ValidationMode,
    ValidationRecommendation,
    ValidationReviewEvent,
    ValidationReviewStatus,
    ValidationSeverity,
    ValidationStatus,
)


_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
_IMAGE_MIME_TYPES = {"image/jpeg", "image/png", "image/webp"}
_REVIEW_DECISIONS = {"approved", "dismissed", "intentional", "resolved"}


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_manifest(run_path: Path) -> tuple[Path, dict[str, Any]]:
    manifest_path = run_path / "generation_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Run manifest was not found: {manifest_path}")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Run manifest is invalid JSON: {manifest_path}") from exc
    if not isinstance(manifest, dict):
        raise ValueError("Run manifest must be a JSON object.")
    if not isinstance(manifest.get("run_id"), str):
        raise ValueError("Run manifest has no valid run_id.")
    if not isinstance(manifest.get("scenes"), dict):
        raise ValueError("Run manifest has no scene records.")
    return manifest_path, manifest


def _write_manifest(path: Path, manifest: dict[str, Any]) -> None:
    from app.video.pipeline import _write_run_manifest

    _write_run_manifest(path, manifest)


def _resolve_run_path(run_path: Path, value: object) -> Path | None:
    if not isinstance(value, str) or not value.strip():
        return None
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (run_path / path).resolve()


def _image_dimensions(path: Path) -> tuple[int, int]:
    mime_type, _ = mimetypes.guess_type(path.name)
    if mime_type not in _IMAGE_MIME_TYPES or path.suffix.lower() not in _IMAGE_EXTENSIONS:
        raise ValueError(f"Unsupported evidence image type: {path}")
    try:
        with Image.open(path) as image:
            image.verify()
        with Image.open(path) as image:
            image.load()
            width, height = image.size
    except (OSError, UnidentifiedImageError, ValueError) as exc:
        raise ValueError(f"Evidence image is unreadable: {path}") from exc
    if width <= 0 or height <= 0:
        raise ValueError(f"Evidence image has invalid dimensions: {path}")
    return width, height


def _copy_evidence_image(
    source_path: Path,
    destination_directory: Path,
    *,
    role: str,
) -> ValidationEvidenceImage:
    source = source_path.expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(f"Validation evidence image is missing: {source}")
    width, height = _image_dimensions(source)
    destination_directory.mkdir(parents=True, exist_ok=False)
    safe_role = re.sub(r"[^A-Za-z0-9_.-]+", "_", role).strip("_")[:80]
    output = destination_directory / f"{safe_role or 'image'}{source.suffix.lower()}"
    if output.exists():
        raise FileExistsError(f"Validation evidence already exists: {output}")
    source_hash = _sha256_file(source)
    shutil.copyfile(source, output)
    copied_hash = _sha256_file(output)
    if copied_hash != source_hash:
        raise OSError(f"Validation evidence changed during copy: {source}")
    return ValidationEvidenceImage(
        role=role,
        source_kind="image",
        source_path=str(source),
        source_sha256=source_hash,
        image_path=str(output),
        sha256=copied_hash,
        width=width,
        height=height,
    )


def _recommendation(
    action: RegenerationAction,
    reason: str,
    affected_scenes: Sequence[str],
) -> ValidationRecommendation:
    return ValidationRecommendation(
        action=action,
        reason=reason,
        affected_downstream_scene_ids=tuple(affected_scenes),
    )


def _finding(
    *,
    validation_id: str,
    run_id: str,
    scene_id: str,
    category: str,
    source: Literal["deterministic", "ai"],
    expected: str,
    observed: str,
    severity: ValidationSeverity,
    explanation: str,
    action: RegenerationAction,
    affected_scenes: Sequence[str],
    object_id: str | None = None,
    confidence: float | None = None,
    evidence_frame_ids: Sequence[str] = (),
    evidence_image_role: str | None = None,
    timestamp_seconds: float | None = None,
    frame_number: int | None = None,
) -> ValidationFinding:
    return ValidationFinding(
        validation_id=validation_id,
        run_id=run_id,
        scene_id=scene_id,
        object_id=object_id,
        category=category,
        source=source,
        expected_condition=expected,
        observed_condition=observed,
        evidence_frame_ids=tuple(evidence_frame_ids),
        evidence_image_role=evidence_image_role,
        timestamp_seconds=timestamp_seconds,
        frame_number=frame_number,
        confidence=confidence,
        severity=severity,
        explanation=explanation,
        recommended_action=action,
        affected_downstream_scene_ids=tuple(affected_scenes),
        recommendation=_recommendation(action, explanation, affected_scenes),
    )


def _deterministic_findings(
    storyboard: Storyboard,
    run_path: Path,
    manifest: Mapping[str, Any],
    scene: Scene,
    record: Mapping[str, Any],
    validation_id: str,
    registry: AssetRegistry,
) -> list[ValidationFinding]:
    run_id = str(manifest["run_id"])
    scene_id = scene.id
    affected = downstream_scene_ids(
        storyboard.scenes,
        scene_id,
        include_changed_scene=False,
    )
    findings: list[ValidationFinding] = []
    video_path = _resolve_run_path(
        run_path,
        record.get("active_video_path", record.get("returned_video_clip")),
    )
    if video_path is None or not video_path.is_file():
        findings.append(
            _finding(
                validation_id=validation_id,
                run_id=run_id,
                scene_id=scene_id,
                category="missing_video",
                source="deterministic",
                expected="A readable active scene video exists.",
                observed="The active scene video is missing.",
                severity="CRITICAL",
                explanation="The run manifest does not resolve to an active video file.",
                action="regenerate_video",
                affected_scenes=affected,
            )
        )
    else:
        expected_hash = record.get(
            "active_video_sha256",
            record.get("video_clip_sha256"),
        )
        if isinstance(expected_hash, str):
            actual_hash = _sha256_file(video_path)
            if actual_hash != expected_hash:
                findings.append(
                    _finding(
                        validation_id=validation_id,
                        run_id=run_id,
                        scene_id=scene_id,
                        category="video_hash_mismatch",
                        source="deterministic",
                        expected=f"SHA-256 {expected_hash}.",
                        observed=f"SHA-256 {actual_hash}.",
                        severity="ERROR",
                        explanation="The active video bytes differ from the run manifest.",
                        action="regenerate_video",
                        affected_scenes=affected,
                    )
                )
        try:
            from app.video.composer import probe_video

            info = probe_video(video_path)
        except (OSError, RuntimeError, ValueError) as exc:
            findings.append(
                _finding(
                    validation_id=validation_id,
                    run_id=run_id,
                    scene_id=scene_id,
                    category="invalid_video",
                    source="deterministic",
                    expected="A decodable video with valid timing and dimensions.",
                    observed=f"{type(exc).__name__}: {exc}",
                    severity="CRITICAL",
                    explanation="FFprobe could not validate the active scene video.",
                    action="regenerate_video",
                    affected_scenes=affected,
                )
            )
        else:
            actual_duration = float(info.duration_seconds)
            tolerance = max(0.1, 1.0 / float(info.frame_rate))
            if abs(actual_duration - scene.duration_seconds) > tolerance:
                findings.append(
                    _finding(
                        validation_id=validation_id,
                        run_id=run_id,
                        scene_id=scene_id,
                        category="duration_mismatch",
                        source="deterministic",
                        expected=f"{scene.duration_seconds} seconds ± {tolerance:.3f}.",
                        observed=f"{actual_duration:.3f} seconds.",
                        severity="ERROR",
                        explanation="Measured video duration is outside one-frame tolerance.",
                        action="regenerate_video",
                        affected_scenes=affected,
                    )
                )
            expected_dimensions = record.get("expected_video_dimensions")
            if (
                isinstance(expected_dimensions, list)
                and len(expected_dimensions) == 2
                and expected_dimensions != [info.width, info.height]
            ):
                findings.append(
                    _finding(
                        validation_id=validation_id,
                        run_id=run_id,
                        scene_id=scene_id,
                        category="resolution_mismatch",
                        source="deterministic",
                        expected=f"{expected_dimensions[0]}x{expected_dimensions[1]}.",
                        observed=f"{info.width}x{info.height}.",
                        severity="ERROR",
                        explanation="Video dimensions differ from the recorded expected resolution.",
                        action="regenerate_video",
                        affected_scenes=affected,
                    )
                )
            else:
                try:
                    numerator, denominator = (
                        int(part) for part in storyboard.project.aspect_ratio.split(":")
                    )
                    expected_ratio = Fraction(numerator, denominator)
                    actual_ratio = Fraction(info.width, info.height)
                except (ValueError, ZeroDivisionError):
                    expected_ratio = None
                    actual_ratio = None
                if (
                    expected_ratio is not None
                    and actual_ratio is not None
                    and abs(float(actual_ratio - expected_ratio))
                    > 2.0 / min(info.width, info.height)
                ):
                    findings.append(
                        _finding(
                            validation_id=validation_id,
                            run_id=run_id,
                            scene_id=scene_id,
                            category="aspect_ratio_mismatch",
                            source="deterministic",
                            expected=storyboard.project.aspect_ratio,
                            observed=f"{info.width}:{info.height}",
                            severity="ERROR",
                            explanation="Video aspect ratio differs from the storyboard project ratio.",
                            action="regenerate_video",
                            affected_scenes=affected,
                        )
                    )

    first_frame_path = _resolve_run_path(
        run_path,
        record.get(
            "active_first_frame_image_path",
            record.get("first_frame_image_path"),
        ),
    )
    if first_frame_path is None or not first_frame_path.is_file():
        findings.append(
            _finding(
                validation_id=validation_id,
                run_id=run_id,
                scene_id=scene_id,
                category="missing_first_frame",
                source="deterministic",
                expected="A recorded, readable first-frame image exists.",
                observed="The first-frame image is missing.",
                severity="ERROR",
                explanation="The scene cannot be compared to its generated starting image.",
                action="regenerate_video",
                affected_scenes=affected,
            )
        )
    else:
        recorded_hash = record.get(
            "active_first_frame_image_sha256",
            record.get("first_frame_image_sha256"),
        )
        try:
            _image_dimensions(first_frame_path)
            actual_hash = _sha256_file(first_frame_path)
        except (OSError, ValueError) as exc:
            findings.append(
                _finding(
                    validation_id=validation_id,
                    run_id=run_id,
                    scene_id=scene_id,
                    category="invalid_first_frame",
                    source="deterministic",
                    expected="A readable first-frame image.",
                    observed=f"{type(exc).__name__}: {exc}",
                    severity="ERROR",
                    explanation="The generated first-frame image is invalid.",
                    action="regenerate_video",
                    affected_scenes=affected,
                )
            )
        else:
            if isinstance(recorded_hash, str) and actual_hash != recorded_hash:
                findings.append(
                    _finding(
                        validation_id=validation_id,
                        run_id=run_id,
                        scene_id=scene_id,
                        category="first_frame_hash_mismatch",
                        source="deterministic",
                        expected=f"SHA-256 {recorded_hash}.",
                        observed=f"SHA-256 {actual_hash}.",
                        severity="ERROR",
                        explanation="The first-frame image differs from the run manifest.",
                        action="regenerate_video",
                        affected_scenes=affected,
                    )
                )

    previous_scene_id = scene.previous_scene_id
    if previous_scene_id is not None:
        dependencies = record.get("depends_on_scene_ids", ())
        scene_records = manifest.get("scenes", {})
        previous_record = (
            scene_records.get(previous_scene_id)
            if isinstance(scene_records, Mapping)
            else None
        )
        if (
            not isinstance(previous_record, Mapping)
            or previous_scene_id not in dependencies
        ):
            findings.append(
                _finding(
                    validation_id=validation_id,
                    run_id=run_id,
                    scene_id=scene_id,
                    category="invalid_dependency",
                    source="deterministic",
                    expected=f"A valid dependency on {previous_scene_id!r}.",
                    observed="The predecessor record is missing or not listed as a dependency.",
                    severity="ERROR",
                    explanation="Scene dependency metadata is inconsistent with the storyboard.",
                    action="review",
                    affected_scenes=affected,
                )
            )

    project_id = manifest.get("asset_registry_project_id")
    for asset_id in scene.validation.required_asset_ids:
        asset = registry.get_asset(asset_id)
        if (
            asset is None
            or asset.project_id != project_id
            or asset.approval_status != "approved"
            or asset.file_location is None
            or not Path(asset.file_location).is_file()
        ):
            findings.append(
                _finding(
                    validation_id=validation_id,
                    run_id=run_id,
                    scene_id=scene_id,
                    category="missing_required_asset",
                    source="deterministic",
                    expected=f"Approved, available asset {asset_id!r}.",
                    observed="The required asset is absent, unapproved, or unavailable.",
                    severity="ERROR",
                    explanation="An explicitly required scene asset is not ready for validation.",
                    action="regenerate_reference",
                    affected_scenes=affected,
                    object_id=asset_id,
                )
            )

    observed_object_ids = record.get("observed_object_ids")
    if isinstance(observed_object_ids, list) and all(
        isinstance(item, str) for item in observed_object_ids
    ):
        observed = set(observed_object_ids)
        for requirement in scene.validation.object_requirements:
            is_present = requirement.object_id in observed
            violated = (
                requirement.presence == "required" and not is_present
            ) or (
                requirement.presence == "absent" and is_present
            )
            if violated:
                expected = (
                    "present"
                    if requirement.presence == "required"
                    else "absent"
                )
                findings.append(
                    _finding(
                        validation_id=validation_id,
                        run_id=run_id,
                        scene_id=scene_id,
                        category="object_presence",
                        source="deterministic",
                        expected=f"Object {requirement.object_id!r} is {expected}.",
                        observed=(
                            f"Object {requirement.object_id!r} is "
                            f"{'present' if is_present else 'absent'} in backend metadata."
                        ),
                        severity="ERROR",
                        explanation="Explicit object presence metadata contradicts the scene requirement.",
                        action="regenerate_video",
                        affected_scenes=affected,
                        object_id=requirement.object_id,
                    )
                )
    return findings


def _scene_sampling_config(
    scene: Scene,
    fallback: VideoFrameSamplingConfig,
) -> VideoFrameSamplingConfig:
    specification = scene.validation
    if (
        specification.sampling_strategy == "first_last"
        and not specification.sample_timestamps_seconds
        and specification.sample_interval_seconds is None
    ):
        return fallback
    return VideoFrameSamplingConfig(
        strategy=specification.sampling_strategy,
        timestamps_seconds=tuple(specification.sample_timestamps_seconds),
        interval_seconds=specification.sample_interval_seconds,
        max_frames=fallback.max_frames,
    )


def _approved_scene_reference(
    run_path: Path,
    record: Mapping[str, Any],
    registry: AssetRegistry,
    project_id: object,
    scene_id: str,
) -> Path | None:
    reference = record.get("active_scene_reference", record.get("scene_reference"))
    if isinstance(reference, Mapping):
        approval = reference.get("approval_status")
        reference_path = _resolve_run_path(
            run_path,
            reference.get("path"),
        )
        if approval == "approved" and reference_path and reference_path.is_file():
            return reference_path
    if not isinstance(project_id, str):
        return None
    asset = registry.get_asset_by_key(
        project_id,
        f"reference:{scene_id}",
    )
    if (
        asset is not None
        and asset.approval_status == "approved"
        and asset.file_location
        and Path(asset.file_location).is_file()
    ):
        return Path(asset.file_location).resolve()
    if (
        record.get("image_approval_status") == "approved"
        and record.get("image_provider") == "google_flow_external"
    ):
        first_frame = _resolve_run_path(
            run_path,
            record.get("first_frame_image_path"),
        )
        if first_frame and first_frame.is_file():
            return first_frame
    return None


def _add_image(
    evidence_images: list[ValidationEvidenceImage],
    analyzer_images: list[tuple[str, str]],
    source_path: Path,
    *,
    role: str,
    attempt_directory: Path,
    source_kind: Literal["image", "video_frame"] = "image",
    source_hash: str | None = None,
    source_video_path: str | None = None,
    sample_id: str | None = None,
    timestamp_seconds: float | None = None,
    frame_number: int | None = None,
    sampling_configuration: Mapping[str, Any] | None = None,
) -> None:
    if any(item.role == role for item in evidence_images):
        return
    if len(evidence_images) >= 12:
        raise ValueError("A scene validation may contain at most 12 images.")
    if source_kind == "video_frame":
        width, height = _image_dimensions(source_path)
        digest = _sha256_file(source_path)
        evidence = ValidationEvidenceImage(
            sample_id=sample_id or f"evidence_{uuid4().hex}",
            role=role,
            source_kind="video_frame",
            source_path=source_video_path or str(source_path),
            source_sha256=source_hash or digest,
            timestamp_seconds=timestamp_seconds,
            frame_number=frame_number,
            sampling_configuration=dict(sampling_configuration or {}),
            image_path=str(source_path.resolve()),
            sha256=digest,
            width=width,
            height=height,
        )
    else:
        evidence = _copy_evidence_image(
            source_path,
            attempt_directory / "inputs" / f"{len(evidence_images):02d}",
            role=role,
        )
    evidence_images.append(evidence)
    analyzer_images.append((role, evidence.image_path))


def _collect_ai_inputs(
    storyboard: Storyboard,
    run_path: Path,
    manifest: Mapping[str, Any],
    scene: Scene,
    record: Mapping[str, Any],
    attempt_directory: Path,
    registry: AssetRegistry,
    sampling: VideoFrameSamplingConfig,
) -> tuple[
    list[ValidationEvidenceImage],
    list[tuple[str, str]],
    list[RegisteredObject],
    dict[str, Any],
]:
    evidence_images: list[ValidationEvidenceImage] = []
    analyzer_images: list[tuple[str, str]] = []
    scene_id = scene.id
    video_path = _resolve_run_path(
        run_path,
        record.get("active_video_path", record.get("returned_video_clip")),
    )
    if video_path is None or not video_path.is_file():
        raise FileNotFoundError(
            f"Scene {scene_id!r} has no active video to analyze."
        )
    project_id = manifest.get("asset_registry_project_id")
    if not isinstance(project_id, str):
        raise ValueError("Run manifest has no asset registry project ID.")
    objects = [
        RegisteredObject.model_validate(item)
        for item in registry.search_objects(
            project_id=project_id,
            scene_id=scene_id,
        )
    ]
    first_frame = _resolve_run_path(
        run_path,
        record.get(
            "active_first_frame_image_path",
            record.get("first_frame_image_path"),
        ),
    )
    if first_frame is not None and first_frame.is_file():
        _add_image(
            evidence_images,
            analyzer_images,
            first_frame,
            role="generated_first_frame",
            attempt_directory=attempt_directory,
        )

    approved_reference = _approved_scene_reference(
        run_path,
        record,
        registry,
        project_id,
        scene_id,
    )
    if approved_reference is not None:
        _add_image(
            evidence_images,
            analyzer_images,
            approved_reference,
            role="approved_scene_reference",
            attempt_directory=attempt_directory,
        )

    frames_directory = attempt_directory / "sampled_current_video"
    sampled_frames = sample_video_frames(
        video_path,
        frames_directory,
        sampling,
    )
    for frame in sampled_frames:
        role = (
            "generated_ending_frame"
            if frame.is_last_frame
            else f"generated_timestamp_{frame.timestamp_seconds:.3f}s"
        )
        _add_image(
            evidence_images,
            analyzer_images,
            Path(frame.image_path),
            role=role,
            attempt_directory=attempt_directory,
            source_kind="video_frame",
            source_hash=frame.source_video_sha256,
            source_video_path=frame.source_video,
            sample_id=frame.sample_id,
            timestamp_seconds=frame.timestamp_seconds,
            frame_number=frame.frame_number,
            sampling_configuration=frame.sampling_configuration,
        )

    previous_scene_id = scene.previous_scene_id
    scene_records = manifest.get("scenes", {})
    previous_record = (
        scene_records.get(previous_scene_id)
        if isinstance(scene_records, Mapping) and previous_scene_id
        else None
    )
    if isinstance(previous_record, Mapping):
        previous_asset_ids = previous_record.get("asset_ids", {})
        previous_video_asset_id = (
            previous_asset_ids.get("video")
            if isinstance(previous_asset_ids, Mapping)
            else None
        )
        previous_video_asset = (
            registry.get_asset(previous_video_asset_id)
            if isinstance(previous_video_asset_id, str)
            else None
        )
        if (
            previous_video_asset is not None
            and previous_video_asset.approval_status == "approved"
            and previous_video_asset.file_location
            and Path(previous_video_asset.file_location).is_file()
        ):
            previous_frames = sample_video_frames(
                previous_video_asset.file_location,
                attempt_directory / "sampled_approved_predecessor",
                VideoFrameSamplingConfig(
                    strategy="first_last",
                    max_frames=1,
                ),
            )
            predecessor = previous_frames[-1]
            _add_image(
                evidence_images,
                analyzer_images,
                Path(predecessor.image_path),
                role=f"approved_previous_scene_{previous_scene_id}_ending",
                attempt_directory=attempt_directory,
                source_kind="video_frame",
                source_hash=predecessor.source_video_sha256,
                source_video_path=predecessor.source_video,
                sample_id=predecessor.sample_id,
                timestamp_seconds=predecessor.timestamp_seconds,
                frame_number=predecessor.frame_number,
                sampling_configuration=predecessor.sampling_configuration,
            )

    for requirement in scene.validation.object_requirements:
        object_assets = registry.search_assets(
            project_id=project_id,
            scene_id=scene_id,
            asset_type="reference_image",
            object_id=requirement.object_id,
            approval_status="approved",
        )
        for asset in object_assets[:1]:
            asset_path = Path(str(asset.get("file_location", "")))
            if asset_path.is_file():
                _add_image(
                    evidence_images,
                    analyzer_images,
                    asset_path,
                    role=f"approved_object_reference_{requirement.object_id}",
                    attempt_directory=attempt_directory,
                )

    context = {
        "scene_id": scene_id,
        "previous_scene_id": previous_scene_id,
        "action": scene.action,
        "visual_description": scene.visual_description,
        "continuity": {
            "required_start_state": scene.continuity.required_start_state,
            "ending_state": scene.continuity.ending_state,
            "character_state": scene.continuity.character_state,
            "environment_state": scene.continuity.environment_state,
            "expected_start": (
                scene.continuity.expected_start.model_dump(mode="json")
                if scene.continuity.expected_start
                else None
            ),
            "expected_end": (
                scene.continuity.expected_end.model_dump(mode="json")
                if scene.continuity.expected_end
                else None
            ),
        },
        "state_transition": scene.validation.state_transition,
        "object_requirements": [
            item.model_dump(mode="json")
            for item in scene.validation.object_requirements
        ],
        "expected_duration_seconds": scene.duration_seconds,
        "sampling_strategy": sampling.model_dump(mode="json"),
        "visual_style": storyboard.project.visual_style,
    }
    return evidence_images, analyzer_images, objects, context


def _status_for_findings(
    findings: Sequence[ValidationFinding],
    *,
    mode: ValidationMode,
) -> ValidationStatus:
    if mode == "manual":
        return "not_validated"
    if any(
        item.source == "deterministic"
        and item.severity in {"ERROR", "CRITICAL"}
        for item in findings
    ):
        return "failed_validation"
    if any(
        item.source == "ai"
        and item.review_status == "pending"
        for item in findings
    ):
        return "requires_review"
    if findings:
        return "validated_with_warnings"
    return "validated"


def _write_report(
    run_path: Path,
    result: RunValidationResult,
) -> Path:
    report_number = 1
    while True:
        report_path = run_path / f"visual_validation_report_v{report_number:03d}.md"
        try:
            with report_path.open("x", encoding="utf-8", newline="\n") as report:
                report.write(f"# Visual validation: {result.run_id}\n\n")
                report.write(
                    f"- Validation ID: `{result.validation_id}`\n"
                    f"- Mode: `{result.mode}`\n"
                    f"- Status: **{result.status}**\n"
                    f"- Created: `{result.created_at.isoformat()}`\n\n"
                )
                for scene_id, scene_result in result.scenes.items():
                    report.write(
                        f"## {scene_id} — {scene_result.status}\n\n"
                    )
                    if scene_result.skipped_checks:
                        report.write(
                            "Skipped checks: "
                            + "; ".join(scene_result.skipped_checks)
                            + "\n\n"
                        )
                    scene_findings = [
                        item
                        for item in result.findings
                        if item.scene_id == scene_id
                    ]
                    if not scene_findings:
                        report.write("No findings.\n\n")
                    for finding in scene_findings:
                        report.write(
                            f"- **{finding.severity} / {finding.category}** "
                            f"({finding.source}, confidence="
                            f"{finding.confidence if finding.confidence is not None else 'n/a'}): "
                            f"{finding.explanation}\n"
                            f"  - Expected: {finding.expected_condition or 'not specified'}\n"
                            f"  - Observed: {finding.observed_condition}\n"
                            f"  - Evidence: {', '.join(finding.evidence_frame_ids) or 'none'}\n"
                            f"  - Recommendation: {finding.recommended_action}; "
                            f"downstream scenes: "
                            f"{', '.join(finding.affected_downstream_scene_ids) or 'none'}\n\n"
                        )
                report.write("## Run summary\n\n")
                report.write(
                    "| Status | Scenes |\n|---|---:|\n"
                    f"| {result.status} | {len(result.scenes)} |\n"
                )
            return report_path
        except FileExistsError:
            report_number += 1


def validate_run(
    storyboard: Storyboard,
    run_directory: str | Path,
    *,
    mode: ValidationMode = "deterministic",
    scene_ids: Sequence[str] | None = None,
    sampling_config: VideoFrameSamplingConfig | None = None,
    analyzer: VisionAnalyzer | None = None,
    registry: AssetRegistry | None = None,
    before_paid_request: Callable[[str, str, str, bool], None] | None = None,
) -> RunValidationResult:
    """Validate selected scenes, preserving each attempt and evidence."""
    run_path = Path(run_directory).expanduser().resolve()
    manifest_path, manifest = _load_manifest(run_path)
    run_id = str(manifest["run_id"])
    selected_ids = (
        tuple(scene_ids)
        if scene_ids is not None
        else tuple(scene.id for scene in storyboard.scenes)
    )
    if not selected_ids:
        raise ValueError("At least one scene must be selected for validation.")
    if len(set(selected_ids)) != len(selected_ids):
        raise ValueError("Scene IDs must be unique.")
    storyboard_scenes = {scene.id: scene for scene in storyboard.scenes}
    unknown_scenes = set(selected_ids) - storyboard_scenes.keys()
    if unknown_scenes:
        raise ValueError(
            "Unknown storyboard scene IDs: "
            + ", ".join(sorted(unknown_scenes))
        )
    manifest_scenes = manifest["scenes"]
    missing_records = set(selected_ids) - manifest_scenes.keys()
    if missing_records:
        raise ValueError(
            "Scenes are missing from the run manifest: "
            + ", ".join(sorted(missing_records))
        )
    if mode in {"ai", "both"}:
        analyzer = analyzer or create_vision_analyzer()
        if analyzer is None:
            raise ValueError(
                "AI validation requires a configured vision provider. "
                "Run deterministic validation or set VISION_PROVIDER."
            )
    selected_registry = registry or AssetRegistry()
    if sampling_config is None:
        from app.config import (
            VISUAL_VALIDATION_MAX_FRAMES,
            VISUAL_VALIDATION_SAMPLING_INTERVAL_SECONDS,
            VISUAL_VALIDATION_SAMPLING_STRATEGY,
        )

        sampling_config = VideoFrameSamplingConfig(
            strategy=VISUAL_VALIDATION_SAMPLING_STRATEGY,
            interval_seconds=(
                VISUAL_VALIDATION_SAMPLING_INTERVAL_SECONDS
                if VISUAL_VALIDATION_SAMPLING_STRATEGY == "periodic"
                else None
            ),
            max_frames=VISUAL_VALIDATION_MAX_FRAMES,
        )
    validation_id = f"validation_{uuid4().hex}"
    created = datetime.now(timezone.utc)
    validation_state = manifest.setdefault(
        "validation",
        {
            "schema_version": 1,
            "attempts": [],
            "findings": [],
            "sampled_frames": [],
            "regeneration_requests": [],
        },
    )
    if not isinstance(validation_state, dict):
        raise ValueError("Run manifest validation state is invalid.")
    for collection in (
        "attempts",
        "findings",
        "sampled_frames",
        "regeneration_requests",
        "comparisons",
    ):
        existing = validation_state.setdefault(collection, [])
        if not isinstance(existing, list):
            raise ValueError(
                f"Run manifest validation {collection} must be a list."
            )
    attempt: dict[str, Any] = {
        "validation_id": validation_id,
        "run_id": run_id,
        "mode": mode,
        "status": "not_validated",
        "created_at": created.isoformat(),
        "configuration": {
            "sampling": sampling_config.model_dump(mode="json"),
            "analyzer_provider": getattr(analyzer, "provider", None),
            "analyzer_model": getattr(analyzer, "model", None),
        },
        "scene_results": {},
        "finding_ids": [],
        "sampled_frame_ids": [],
    }
    validation_state["attempts"].append(attempt)
    _write_manifest(manifest_path, manifest)

    all_findings: list[ValidationFinding] = []
    all_evidence: list[ValidationEvidenceImage] = []
    scene_results: dict[str, SceneValidationResult] = {}
    try:
        for scene_id in selected_ids:
            scene = storyboard_scenes[scene_id]
            record = manifest_scenes[scene_id]
            if not isinstance(record, Mapping):
                raise ValueError(
                    f"Run manifest entry for {scene_id!r} is invalid."
                )
            scene_findings: list[ValidationFinding] = []
            skipped: list[str] = []
            if mode in {"deterministic", "both"}:
                scene_findings.extend(
                    _deterministic_findings(
                        storyboard,
                        run_path,
                        manifest,
                        scene,
                        record,
                        validation_id,
                        selected_registry,
                    )
                )
                all_findings.extend(scene_findings)
            sampled_frame_ids: list[str] = []
            if mode in {"ai", "both"}:
                attempt_directory = (
                    run_path / "visual_validation" / validation_id / scene_id
                )
                scene_sampling = _scene_sampling_config(
                    scene,
                    sampling_config,
                )
                evidence, analyzer_images, objects, context = _collect_ai_inputs(
                    storyboard,
                    run_path,
                    manifest,
                    scene,
                    record,
                    attempt_directory,
                    selected_registry,
                    scene_sampling,
                )
                if not analyzer_images:
                    raise ValueError(
                        f"No images were available for AI validation of "
                        f"{scene_id!r}."
                    )
                all_evidence.extend(evidence)
                sampled_frame_ids.extend(item.sample_id for item in evidence)
                assert analyzer is not None
                if before_paid_request is not None:
                    before_paid_request(
                        scene_id,
                        str(getattr(analyzer, "provider", "vision")),
                        "visual_validation",
                        True,
                    )
                analysis = analyzer.validate_scene(
                    analyzer_images,
                    context,
                    objects,
                )
                from app.assets.models import VisualValidationAnalysisResult

                if not isinstance(analysis, VisualValidationAnalysisResult):
                    analysis = VisualValidationAnalysisResult.model_validate(
                        analysis
                    )
                role_map = {item.role: item for item in evidence}
                known_ids = {item.object_id for item in objects}
                known_ids.update(
                    item.object_id
                    for item in scene.validation.object_requirements
                )
                downstream = downstream_scene_ids(
                    storyboard.scenes,
                    scene_id,
                    include_changed_scene=False,
                )
                for observation in analysis.findings:
                    evidence_item = role_map.get(
                        observation.evidence_image_role
                    )
                    if evidence_item is None:
                        raise ValueError(
                            "Vision result referenced unknown evidence role "
                            f"{observation.evidence_image_role!r}."
                        )
                    if (
                        observation.object_id is not None
                        and observation.object_id not in known_ids
                    ):
                        raise ValueError(
                            "Vision result referenced unknown object ID "
                            f"{observation.object_id!r}."
                        )
                    finding = _finding(
                        validation_id=validation_id,
                        run_id=run_id,
                        scene_id=scene_id,
                        category=observation.category,
                        source="ai",
                        expected=observation.expected_condition,
                        observed=observation.observed_condition,
                        severity=observation.severity,
                        explanation=observation.explanation,
                        action=observation.recommended_action,
                        affected_scenes=downstream,
                        object_id=observation.object_id,
                        confidence=observation.confidence,
                        evidence_frame_ids=(evidence_item.sample_id,),
                        evidence_image_role=evidence_item.role,
                        timestamp_seconds=(
                            observation.timestamp_seconds
                            if observation.timestamp_seconds is not None
                            else evidence_item.timestamp_seconds
                        ),
                        frame_number=evidence_item.frame_number,
                    )
                    scene_findings.append(finding)
                    all_findings.append(finding)

            scene_status = _status_for_findings(scene_findings, mode=mode)
            scene_results[scene_id] = SceneValidationResult(
                scene_id=scene_id,
                status=scene_status,
                finding_ids=tuple(item.finding_id for item in scene_findings),
                sampled_frame_ids=tuple(sampled_frame_ids),
                skipped_checks=tuple(skipped),
            )
        overall_status = _status_for_findings(all_findings, mode=mode)
        result = RunValidationResult(
            validation_id=validation_id,
            run_id=run_id,
            mode=mode,
            status=overall_status,
            created_at=created,
            configuration={
                "sampling": sampling_config.model_dump(mode="json"),
                "selected_scene_ids": selected_ids,
            },
            analyzer_provider=getattr(analyzer, "provider", None),
            analyzer_model=getattr(analyzer, "model", None),
            scenes=scene_results,
            findings=tuple(all_findings),
            sampled_frames=tuple(all_evidence),
        )
        report_path = _write_report(run_path, result)
        validation_state["findings"].extend(
            item.model_dump(mode="json") for item in all_findings
        )
        validation_state["sampled_frames"].extend(
            item.model_dump(mode="json") for item in all_evidence
        )
        attempt.update(
            {
                "status": result.status,
                "completed_at": datetime.now(timezone.utc).isoformat(),
                "scene_results": {
                    key: value.model_dump(mode="json")
                    for key, value in scene_results.items()
                },
                "finding_ids": [item.finding_id for item in all_findings],
                "sampled_frame_ids": [
                    item.sample_id for item in all_evidence
                ],
                "report_path": str(report_path),
            }
        )
        validation_state["latest_validation_id"] = validation_id
        validation_state["status"] = result.status
        validation_state["summary"] = {
            "scene_count": len(scene_results),
            "finding_count": len(all_findings),
            "status_counts": {
                status: sum(
                    item.status == status for item in scene_results.values()
                )
                for status in (
                    "validated",
                    "validated_with_warnings",
                    "requires_review",
                    "failed_validation",
                    "not_validated",
                )
            },
        }
        validation_state["report_path"] = str(report_path)
        _write_manifest(manifest_path, manifest)
        return result
    except Exception as exc:
        recorded_finding_ids = {
            item.get("finding_id")
            for item in validation_state["findings"]
            if isinstance(item, Mapping)
        }
        validation_state["findings"].extend(
            item.model_dump(mode="json")
            for item in all_findings
            if item.finding_id not in recorded_finding_ids
        )
        recorded_sample_ids = {
            item.get("sample_id")
            for item in validation_state["sampled_frames"]
            if isinstance(item, Mapping)
        }
        validation_state["sampled_frames"].extend(
            item.model_dump(mode="json")
            for item in all_evidence
            if item.sample_id not in recorded_sample_ids
        )
        attempt.update(
            {
                "status": "not_validated",
                "error": f"{type(exc).__name__}: {exc}",
                "completed_at": datetime.now(timezone.utc).isoformat(),
                "finding_ids": [
                    item.finding_id for item in all_findings
                ],
                "sampled_frame_ids": [
                    item.sample_id for item in all_evidence
                ],
                "scene_results": {
                    key: value.model_dump(mode="json")
                    for key, value in scene_results.items()
                },
            }
        )
        validation_state["status"] = "not_validated"
        validation_state["latest_validation_id"] = validation_id
        _write_manifest(manifest_path, manifest)
        raise


def validation_state_for_run(
    run_directory: str | Path,
) -> dict[str, Any]:
    _, manifest = _load_manifest(Path(run_directory).expanduser().resolve())
    state = manifest.get("validation")
    if not isinstance(state, dict):
        return {
            "status": "not_validated",
            "attempts": [],
            "findings": [],
            "sampled_frames": [],
            "regeneration_requests": [],
        }
    return state


def evidence_image_for_sample(
    run_directory: str | Path,
    sample_id: str,
) -> Path:
    run_path = Path(run_directory).expanduser().resolve()
    state = validation_state_for_run(run_path)
    samples = state.get("sampled_frames", [])
    for sample in samples:
        if isinstance(sample, Mapping) and sample.get("sample_id") == sample_id:
            image_path = _resolve_run_path(run_path, sample.get("image_path"))
            if image_path is None:
                break
            try:
                image_path.relative_to(run_path)
            except ValueError as exc:
                raise ValueError(
                    "Validation evidence must be stored inside the run directory."
                ) from exc
            if not image_path.is_file():
                raise FileNotFoundError(image_path)
            expected_hash = sample.get("sha256")
            if (
                not isinstance(expected_hash, str)
                or _sha256_file(image_path) != expected_hash
            ):
                raise ValueError(
                    "Validation evidence does not match its recorded hash."
                )
            return image_path
    raise ValueError(f"Unknown validation evidence ID {sample_id!r}.")


def compare_validation_evidence(
    run_directory: str | Path,
    first_sample_id: str,
    second_sample_id: str,
    *,
    registry: AssetRegistry | None = None,
    analyzer: VisionAnalyzer | None = None,
) -> dict[str, Any]:
    run_path = Path(run_directory).expanduser().resolve()
    manifest_path, manifest = _load_manifest(run_path)
    state = manifest.get("validation")
    if not isinstance(state, dict):
        raise ValueError("The run has no sampled validation evidence.")
    samples = state.get("sampled_frames", [])
    by_id = {
        item.get("sample_id"): item
        for item in samples
        if isinstance(item, Mapping)
    }
    if first_sample_id not in by_id or second_sample_id not in by_id:
        raise ValueError("Both validation evidence IDs must exist in this run.")
    first_path = evidence_image_for_sample(run_path, first_sample_id)
    second_path = evidence_image_for_sample(run_path, second_sample_id)
    selected_analyzer = analyzer or create_vision_analyzer()
    if selected_analyzer is None:
        raise ValueError(
            "AI evidence comparison requires a configured vision provider."
        )
    selected_registry = registry or AssetRegistry()
    project_id = manifest.get("asset_registry_project_id")
    objects = (
        [
            RegisteredObject.model_validate(item)
            for item in selected_registry.search_objects(
                project_id=project_id,
            )
        ]
        if isinstance(project_id, str)
        else []
    )
    result = selected_analyzer.compare_images(
        first_path,
        second_path,
        objects,
    )
    comparison = {
        "comparison_id": f"comparison_{uuid4().hex}",
        "first_sample_id": first_sample_id,
        "second_sample_id": second_sample_id,
        "first_sha256": by_id[first_sample_id].get("sha256"),
        "second_sha256": by_id[second_sample_id].get("sha256"),
        "provider": result.provider,
        "model": result.model,
        "result": result.model_dump(mode="json"),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "suggestion_only": True,
    }
    state.setdefault("comparisons", []).append(comparison)
    _write_manifest(manifest_path, manifest)
    return comparison


def _update_attempt_status(
    state: dict[str, Any],
    validation_id: str,
) -> None:
    attempt = next(
        (
            item
            for item in state.get("attempts", [])
            if isinstance(item, dict)
            and item.get("validation_id") == validation_id
        ),
        None,
    )
    if not isinstance(attempt, dict):
        return
    findings = [
        ValidationFinding.model_validate(item)
        for item in state.get("findings", [])
        if isinstance(item, dict) and item.get("validation_id") == validation_id
    ]
    mode = attempt.get("mode", "deterministic")
    status = _status_for_findings(findings, mode=mode)
    attempt["status"] = status
    state["status"] = status
    scenes = attempt.get("scene_results", {})
    if isinstance(scenes, dict):
        for scene_id, scene_result in scenes.items():
            if not isinstance(scene_result, dict):
                continue
            scene_findings = [
                item for item in findings if item.scene_id == scene_id
            ]
            scene_result["status"] = _status_for_findings(
                scene_findings,
                mode=mode,
            )
    state["summary"] = {
        "scene_count": len(scenes) if isinstance(scenes, dict) else 0,
        "finding_count": len(findings),
        "status_counts": {
            scene_status: sum(
                isinstance(value, dict)
                and value.get("status") == scene_status
                for value in (scenes.values() if isinstance(scenes, dict) else ())
            )
            for scene_status in (
                "validated",
                "validated_with_warnings",
                "requires_review",
                "failed_validation",
                "not_validated",
            )
        },
    }


def review_validation_finding(
    run_directory: str | Path,
    finding_id: str,
    *,
    decision: ValidationReviewStatus,
    reviewer: str,
    reason: str,
) -> dict[str, Any]:
    if decision not in _REVIEW_DECISIONS:
        raise ValueError(
            "Validation decisions must be approved, dismissed, intentional, "
            "or resolved."
        )
    if not reviewer.strip() or not reason.strip():
        raise ValueError("Reviewer and decision reason are required.")
    run_path = Path(run_directory).expanduser().resolve()
    manifest_path, manifest = _load_manifest(run_path)
    state = manifest.setdefault("validation", {})
    finding = next(
        (
            item
            for item in state.get("findings", [])
            if isinstance(item, dict)
            and item.get("finding_id") == finding_id
        ),
        None,
    )
    if not isinstance(finding, dict):
        raise ValueError(f"Unknown validation finding {finding_id!r}.")
    finding["review_status"] = decision
    finding["reviewed_by"] = reviewer.strip()
    finding.setdefault("review_history", []).append(
        ValidationReviewEvent(
            decision=decision,
            reviewer=reviewer.strip(),
            reason=reason.strip(),
        ).model_dump(mode="json")
    )
    recommendation = finding.get("recommendation")
    if decision in {"dismissed", "intentional", "resolved"} and isinstance(
        recommendation,
        dict,
    ):
        recommendation["action"] = "none"
        recommendation["request_status"] = "not_requested"
        for request in state.get("regeneration_requests", []):
            if (
                isinstance(request, dict)
                and request.get("finding_id") == finding_id
                and request.get("status") == "requested"
            ):
                request["status"] = "cancelled"
                request["cancelled_at"] = datetime.now(timezone.utc).isoformat()
    _update_attempt_status(state, str(finding["validation_id"]))
    _write_manifest(manifest_path, manifest)
    return finding


def request_validation_regeneration(
    run_directory: str | Path,
    finding_id: str,
    *,
    reviewer: str,
    reason: str,
) -> dict[str, Any]:
    if not reviewer.strip() or not reason.strip():
        raise ValueError("Reviewer and regeneration reason are required.")
    run_path = Path(run_directory).expanduser().resolve()
    manifest_path, manifest = _load_manifest(run_path)
    state = manifest.get("validation")
    if not isinstance(state, dict):
        raise ValueError("The run has no validation findings.")
    finding = next(
        (
            item
            for item in state.get("findings", [])
            if isinstance(item, dict)
            and item.get("finding_id") == finding_id
        ),
        None,
    )
    if not isinstance(finding, dict):
        raise ValueError(f"Unknown validation finding {finding_id!r}.")
    if finding.get("review_status") in {"dismissed", "intentional", "resolved"}:
        raise ValueError(
            "Dismissed, intentional, or resolved findings cannot trigger regeneration."
        )
    if finding.get("recommended_action") in {"none", "review"}:
        raise ValueError("This finding has no regeneration recommendation.")
    recommendation = finding.setdefault("recommendation", {})
    if recommendation.get("request_status") == "requested":
        raise ValueError(
            "A regeneration request already exists for this finding."
        )
    requested_at = datetime.now(timezone.utc).isoformat()
    recommendation.update(
        {
            "request_status": "requested",
            "requested_by": reviewer.strip(),
            "requested_at": requested_at,
            "reason": reason.strip(),
        }
    )
    command = None
    if finding.get("recommended_action") == "regenerate_video":
        storyboard_path = run_path / "storyboard.json"
        command = (
            f'python -m app.main "{storyboard_path}" '
            f'--resume-run-dir "{run_path}" '
            f'--regenerate-scene "{finding["scene_id"]}"'
        )
    request = {
        "finding_id": finding_id,
        "scene_id": finding["scene_id"],
        "object_id": finding.get("object_id"),
        "action": finding["recommended_action"],
        "requested_by": reviewer.strip(),
        "reason": reason.strip(),
        "requested_at": requested_at,
        "affected_downstream_scene_ids": finding.get(
            "affected_downstream_scene_ids",
            [],
        ),
        "command": command,
        "status": "requested",
        "generation_executed": False,
    }
    state.setdefault("regeneration_requests", []).append(request)
    _write_manifest(manifest_path, manifest)
    return request


__all__ = [
    "compare_validation_evidence",
    "evidence_image_for_sample",
    "request_validation_regeneration",
    "review_validation_finding",
    "validate_run",
    "validation_state_for_run",
]
