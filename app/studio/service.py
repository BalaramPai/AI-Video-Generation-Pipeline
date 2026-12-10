"""Application service: the single entry point used by the HTTP API.

All generation and compilation run as background jobs on a single worker so
that provider calls, Blender renders and FFmpeg encodes never overlap and the
shared asset registry is never written concurrently.
"""
from __future__ import annotations

import json
import logging
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from PIL import Image, UnidentifiedImageError

import app.config as app_config
from app.studio import breakdown as bd
from app.video.providers.runway_models import get_model
from app.studio.legacy import legacy_blender_enabled
from app.studio.clip_planning import HYBRID, ClipPlanner, effective_model, provider_label
from app.studio.compilation import CompileInput, compile_clips, sha256_file
from app.studio.engine import (
    EngineRequest,
    WorkflowEngine,
)
from app.studio.errors import Conflict, NotFound, StudioError
from app.studio.events import EventBus
from app.studio.lifecycle import (
    active_generation,
    approve_generation,
    clip_fingerprint,
    find_generation,
    recompute_status,
    reject_generation,
    reopen_clip,
)
from app.studio.models import (
    ACTIVE_GENERATION_STATUSES,
    ApprovalStatus,
    BackendSelection,
    Clip,
    ClipStatus,
    CompilationRecord,
    Generation,
    GenerationStatus,
    Project,
    ReferenceImage,
    StoryboardInfo,
)
from app.studio.storyboard_service import (
    MAX_STORYBOARD_BYTES,
    build_report,
    require_valid,
    validate_upload,
)
from app.studio.store import ProjectStore, atomic_write_bytes, new_id, utc_now
from app.studio.views import (
    compile_blockers,
    generation_gate,
    project_summary,
    project_view,
    resume_possible,
)
from app.video.composer import extract_first_frame, probe_video
from app.video.frame_extractor import extract_last_frames
from app.video.genres.registry import strategy_for_storyboard


logger = logging.getLogger("app.studio")

MAX_REFERENCE_BYTES = 15 * 1024 * 1024
_IMAGE_FORMATS = {"PNG": ".png", "JPEG": ".jpg", "WEBP": ".webp"}
# Veo is not offered in the studio (legacy CLI only).
_VALID_BACKENDS = {"blender", "runway", "ffmpeg", HYBRID}
_PAID_BACKENDS = {"runway", "veo"}


@dataclass
class StudioConfig:
    home: Path
    mock_providers: bool = False
    validation_mode: str | None = "deterministic"


@dataclass
class _GenerationParams:
    confirm_paid: bool
    acknowledge_first_frame: bool
    resume: bool = False
    extra: dict[str, Any] = field(default_factory=dict)


class StudioService:
    def __init__(
        self,
        config: StudioConfig,
        *,
        engine: WorkflowEngine | None = None,
    ) -> None:
        self.config = config
        self.store = ProjectStore(config.home)
        self.engine = engine or WorkflowEngine(
            validation_mode=config.validation_mode
        )
        self.planner = ClipPlanner(self.engine, mock=config.mock_providers)
        self.events = EventBus()
        self._executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="studio-job"
        )
        self._live: set[str] = set()
        self._live_lock = threading.Lock()
        from app.studio.references import ReferenceManager

        self.references = ReferenceManager(self)
        self.recover_interrupted()

    # ------------------------------------------------------------------
    # helpers
    # ------------------------------------------------------------------

    def shutdown(self, wait: bool = False) -> None:
        self._executor.shutdown(wait=wait, cancel_futures=not wait)

    def _log_event(self, project: Project, event: str, detail: str = "") -> None:
        project.history.append(
            {"at": utc_now(), "event": event, "detail": detail}
        )

    def _publish(self, event: str, project_id: str, **data: Any) -> None:
        self.events.publish(event, project_id, data)

    def _is_live(self, key: str) -> bool:
        with self._live_lock:
            return key in self._live

    def _set_live(self, key: str, live: bool) -> None:
        with self._live_lock:
            (self._live.add if live else self._live.discard)(key)

    def _storyboard_original_path(self, project_id: str) -> Path:
        return self.store.project_dir(project_id) / "storyboard" / "original.json"

    def _persist_working_copy(self, project: Project) -> None:
        if not project.clips:
            return
        try:
            working = bd.assemble_storyboard(project)
        except StudioError:
            return
        atomic_write_bytes(
            self.store.project_dir(project.project_id)
            / "storyboard"
            / "working.json",
            working.model_dump_json(indent=2).encode("utf-8"),
        )

    # ------------------------------------------------------------------
    # recovery
    # ------------------------------------------------------------------

    def recover_interrupted(self) -> list[str]:
        """Mark jobs left running by a previous process as interrupted."""
        recovered: list[str] = []
        for summary in self.store.list_projects():
            pid = summary.project_id
            dirty = any(
                g.status in ACTIVE_GENERATION_STATUSES
                for c in summary.clips
                for g in c.generations
            ) or any(
                r.status in {"queued", "running"} for r in summary.compilations
            ) or any(
                v.status in {"queued", "running"}
                for s in summary.reference_slots
                for v in s.versions
            )
            if not dirty:
                continue
            with self.store.locked(pid) as project:
                for clip in project.clips + project.archived_clips:
                    for generation in clip.generations:
                        if generation.status in ACTIVE_GENERATION_STATUSES:
                            generation.status = GenerationStatus.INTERRUPTED
                            generation.finished_at = utc_now()
                            generation.error = (
                                "The studio stopped while this generation was "
                                "running. Generate a new version (earlier "
                                "versions are kept); a generation with a "
                                "submitted provider task can be resumed "
                                "without a new provider request."
                            )
                            generation.error_code = "interrupted"
                            recovered.append(generation.generation_id)
                    recompute_status(clip)
                for record in project.compilations:
                    if record.status in {"queued", "running"}:
                        record.status = "interrupted"
                        record.finished_at = utc_now()
                        record.error = (
                            "The studio stopped during compilation; "
                            "compile again."
                        )
                self.references.recover(project)
                self._log_event(
                    project,
                    "recovered",
                    "Interrupted jobs were marked after a restart.",
                )
        return recovered

    # ------------------------------------------------------------------
    # projects
    # ------------------------------------------------------------------

    def create_project(self, name: str) -> dict[str, Any]:
        name = (name or "").strip()
        if not name or len(name) > 120:
            raise StudioError(
                "invalid_name", "Project name must be 1-120 characters."
            )
        project = self.store.create(name)
        self._publish("project_created", project.project_id)
        return self.get_project(project.project_id)

    def list_projects(self) -> list[dict[str, Any]]:
        return [
            project_summary(self.store, project)
            for project in self.store.list_projects()
        ]

    def get_project(self, project_id: str) -> dict[str, Any]:
        project = self.store.load(project_id)
        view = project_view(
            self.store, project, mock_mode=self.config.mock_providers
        )
        view["active_job"] = self._active_job(project)
        from app.studio.references import stage_status

        view["references"] = stage_status(project)
        return view

    def _active_job(self, project: Project) -> dict[str, Any] | None:
        for clip in project.clips:
            active = active_generation(clip)
            if active is not None:
                return {
                    "type": "generation",
                    "clip_id": clip.clip_id,
                    "generation_id": active.generation_id,
                    "stage": active.progress.get("label"),
                }
        for record in project.compilations:
            if record.status in {"queued", "running"}:
                return {
                    "type": "compilation",
                    "compilation_id": record.compilation_id,
                }
        for slot in project.reference_slots:
            for version in slot.versions:
                if version.status in {"queued", "running"}:
                    return {
                        "type": "reference",
                        "slot_id": slot.slot_id,
                        "version_id": version.version_id,
                    }
        return None

    def rename_project(self, project_id: str, name: str) -> dict[str, Any]:
        name = (name or "").strip()
        if not name or len(name) > 120:
            raise StudioError(
                "invalid_name", "Project name must be 1-120 characters."
            )
        with self.store.locked(project_id) as project:
            project.name = name
            self._log_event(project, "renamed", name)
        self._publish("project_updated", project_id)
        return self.get_project(project_id)

    # ------------------------------------------------------------------
    # storyboard
    # ------------------------------------------------------------------

    def validate_storyboard(self, data: bytes) -> dict[str, Any]:
        return validate_upload(data)[1]

    def upload_storyboard(
        self,
        project_id: str,
        data: bytes,
        filename: str,
    ) -> dict[str, Any]:
        if len(data) > MAX_STORYBOARD_BYTES:
            raise StudioError(
                "too_large", "The storyboard exceeds the upload limit.",
                status=413,
            )
        storyboard, report = require_valid(data)
        filename = Path(filename or "storyboard.json").name[:200]
        shell, clips = bd.split_storyboard(storyboard)
        with self.store.locked(project_id) as project:
            if any(
                c.generations for c in project.clips + project.archived_clips
            ):
                raise Conflict(
                    "storyboard_locked",
                    "This project already has generated clips. Create a new "
                    "project to use a different storyboard.",
                )
            directory = self.store.project_dir(project_id) / "storyboard"
            original = directory / "original.json"
            if original.exists():
                original.replace(
                    directory
                    / f"original.superseded-{utc_now().replace(':', '')}.json"
                )
            atomic_write_bytes(original, data)
            project.storyboard = StoryboardInfo(
                source_filename=filename,
                sha256=_sha256_bytes(data),
                size_bytes=len(data),
                uploaded_at=utc_now(),
                title=storyboard.project.title,
                description=storyboard.project.description,
                video_type=storyboard.video_type,
                aspect_ratio=storyboard.project.aspect_ratio,
                visual_style=storyboard.project.visual_style,
                declared_duration_seconds=storyboard.project.duration_seconds,
                scene_count=len(storyboard.scenes),
                warnings=report["warnings"],
            )
            project.storyboard_shell = shell
            project.clips = clips
            project.archived_clips = []
            if project.name in {"", "Untitled project"}:
                project.name = storyboard.project.title[:120]
            self._log_event(
                project,
                "storyboard_uploaded",
                f"{filename}: {len(clips)} scenes",
            )
            self._persist_working_copy(project)
        self._publish("project_updated", project_id)
        return {"report": report, "project": self.get_project(project_id)}

    def append_scenes(
        self,
        project_id: str,
        data: bytes,
        filename: str,
    ) -> dict[str, Any]:
        """Add the scenes of an extended storyboard that the project lacks.

        For a project whose clips are already generated (where a new upload is
        refused): the extended storyboard must repeat the project's scenes and
        add new ones; only the scenes whose ids the project does not have yet
        are appended as new clips at the end. Existing clips, their
        generations and approvals are untouched. Characters, locations and
        props the new scenes introduce are added; existing ones are kept as
        they are. The previous original storyboard is kept beside the new one.
        """
        if len(data) > MAX_STORYBOARD_BYTES:
            raise StudioError(
                "too_large", "The storyboard exceeds the upload limit.",
                status=413,
            )
        storyboard, report = require_valid(data)
        filename = Path(filename or "storyboard.json").name[:200]
        shell, clips = bd.split_storyboard(storyboard)
        with self.store.locked(project_id) as project:
            if project.storyboard is None:
                raise StudioError(
                    "no_storyboard", "Upload a storyboard first.", status=409
                )
            known = {
                scene_id
                for clip in project.clips + project.archived_clips
                for scene_id in [clip.scene_id, *clip.source_scene_ids]
            }
            new = [clip for clip in clips if clip.scene_id not in known]
            if not new:
                raise StudioError(
                    "nothing_to_append",
                    "Every scene in this storyboard is already in the project.",
                    status=422,
                )
            for key in ("characters", "locations", "props"):
                have = {
                    item.get("id") for item in project.storyboard_shell.get(key) or []
                }
                for item in shell.get(key) or []:
                    if item.get("id") not in have:
                        project.storyboard_shell.setdefault(key, []).append(item)
            project.clips.extend(new)
            bd.assemble_storyboard(project)  # raises (nothing saved) if inconsistent
            directory = self.store.project_dir(project_id) / "storyboard"
            original = directory / "original.json"
            if original.exists():
                original.replace(
                    directory
                    / f"original.superseded-{utc_now().replace(':', '')}.json"
                )
            atomic_write_bytes(original, data)
            info = project.storyboard
            info.source_filename = filename
            info.sha256 = _sha256_bytes(data)
            info.size_bytes = len(data)
            info.uploaded_at = utc_now()
            info.scene_count = len(storyboard.scenes)
            info.declared_duration_seconds = storyboard.project.duration_seconds
            info.warnings = report["warnings"]
            self._log_event(
                project,
                "scenes_appended",
                f"{filename}: {', '.join(c.scene_id for c in new)}",
            )
            self._persist_working_copy(project)
        self._publish("project_updated", project_id)
        return {
            "appended": [clip.clip_id for clip in new],
            "project": self.get_project(project_id),
        }

    def storyboard_detail(self, project_id: str) -> dict[str, Any]:
        project = self.store.load(project_id)
        original = self._storyboard_original_path(project_id)
        if project.storyboard is None or not original.is_file():
            return {"info": None, "report": None}
        data = original.read_bytes()
        return {
            "info": project.storyboard.model_dump(mode="json"),
            "report": build_report(*self._reparse(data)),
            "original_json": data.decode("utf-8-sig"),
        }

    def _reparse(self, data: bytes):
        from app.studio.storyboard_service import parse_storyboard_bytes

        return parse_storyboard_bytes(data)

    def working_storyboard_json(self, project_id: str) -> str:
        project = self.store.load(project_id)
        return bd.assemble_storyboard(project).model_dump_json(indent=2)

    def original_storyboard_bytes(self, project_id: str) -> bytes:
        path = self._storyboard_original_path(project_id)
        if not path.is_file():
            raise NotFound("Storyboard", project_id)
        return path.read_bytes()

    # ------------------------------------------------------------------
    # breakdown editing
    # ------------------------------------------------------------------

    def _mutate(
        self,
        project_id: str,
        event: str,
        action,
    ) -> dict[str, Any]:
        with self.store.locked(project_id) as project:
            if project.storyboard is None:
                raise StudioError(
                    "no_storyboard", "Upload a storyboard first.", status=409
                )
            outcome = action(project)
            self._log_event(project, event, json.dumps(outcome, default=str)[:300])
            self._persist_working_copy(project)
        self._publish("project_updated", project_id)
        return {"result": outcome, "project": self.get_project(project_id)}

    def update_clip(
        self, project_id: str, clip_id: str, patch: dict[str, Any]
    ) -> dict[str, Any]:
        def action(project: Project) -> dict[str, Any]:
            clip = bd.find_clip(project, clip_id)
            return bd.apply_clip_patch(project, clip, patch)

        return self._mutate(project_id, "clip_edited", action)

    def split_clip(
        self, project_id: str, clip_id: str, at_seconds: Any
    ) -> dict[str, Any]:
        def action(project: Project) -> dict[str, Any]:
            pieces = bd.split_clip(project, clip_id, at_seconds)
            return {"created": [p.clip_id for p in pieces]}

        return self._mutate(project_id, "clip_split", action)

    def merge_clips(
        self, project_id: str, first_id: str, second_id: str
    ) -> dict[str, Any]:
        def action(project: Project) -> dict[str, Any]:
            merged = bd.merge_clips(project, first_id, second_id)
            return {"created": merged.clip_id}

        return self._mutate(project_id, "clips_merged", action)

    def reorder_clips(
        self, project_id: str, ordered_ids: list[str]
    ) -> dict[str, Any]:
        def action(project: Project) -> dict[str, Any]:
            return {"flagged": bd.reorder_clips(project, ordered_ids)}

        return self._mutate(project_id, "clips_reordered", action)

    def revert_clip(self, project_id: str, clip_id: str) -> dict[str, Any]:
        return self._mutate(
            project_id,
            "clip_reverted",
            lambda project: bd.revert_clip(project, clip_id),
        )

    def revert_breakdown(self, project_id: str) -> dict[str, Any]:
        def action(project: Project) -> dict[str, Any]:
            storyboard, _ = self._reparse(
                self.original_storyboard_bytes(project_id)
            )
            if storyboard is None:
                raise StudioError(
                    "storyboard_invalid",
                    "The original storyboard can no longer be parsed.",
                    status=500,
                )
            bd.revert_breakdown(project, storyboard)
            return {"clips": len(project.clips)}

        return self._mutate(project_id, "breakdown_reverted", action)

    def set_backend(
        self,
        project_id: str,
        clip_id: str,
        mode: str,
        backend_id: str | None,
        model_id: str | None = None,
    ) -> dict[str, Any]:
        if model_id is not None:
            from app.video.providers.runway_models import enabled_models

            allowed = {m.model_id for m in enabled_models(app_config.RUNWAY_MODEL)}
            if model_id not in allowed:
                raise StudioError(
                    "invalid_model",
                    f"Runway model {model_id!r} is not enabled. Choose one of: "
                    + ", ".join(sorted(allowed)),
                    status=422,
                )
            if mode != "manual" or backend_id != "runway":
                raise StudioError(
                    "invalid_model",
                    "A model can only be chosen for the Runway backend.",
                    status=422,
                )
        if mode not in {"auto", "manual"}:
            raise StudioError(
                "invalid_backend", "mode must be 'auto' or 'manual'.", status=422
            )
        valid = (
            _VALID_BACKENDS
            if legacy_blender_enabled()
            else _VALID_BACKENDS - {"blender", HYBRID}
        )
        if mode == "manual" and backend_id not in valid:
            raise StudioError(
                "invalid_backend",
                "Unknown or unavailable backend. Choose one of: "
                + ", ".join(sorted(valid)),
                status=422,
            )

        def action(project: Project) -> dict[str, Any]:
            clip = bd.find_clip(project, clip_id)
            if backend_id == HYBRID and not bd.has_layers(clip):
                raise StudioError(
                    "invalid_backend",
                    "This clip has no layer plan, so hybrid execution is not "
                    "available.",
                    status=422,
                )
            selection = BackendSelection(
                mode=mode,
                backend_id=backend_id if mode == "manual" else None,
                model_id=model_id,
            )
            return bd.set_backend_selection(project, clip, selection)

        return self._mutate(project_id, "backend_selected", action)

    def clip_options(self, project_id: str, clip_id: str) -> dict[str, Any]:
        project = self.store.load(project_id)
        clip = bd.find_clip(project, clip_id)
        supplied = self._first_frame_supplied(project, clip)
        result = self.planner.options(
            project, clip, first_frame_supplied=supplied
        )
        compiled = self._clip_prompt(project, clip)
        result["compiled_prompt"] = compiled
        result["selection"] = clip.backend_selection.model_dump(mode="json")
        effective = self._effective_backend(
            clip, result["recommendation"].get("backend_id")
        )
        result["effective_backend"] = effective
        result["first_frame"] = self._first_frame_plan(project, clip, effective)
        model_id = effective_model(project, clip)
        result["end_frame"] = self.end_frame_plan(clip, effective, model_id)
        from app.studio.director import shot_plan

        try:
            spec = get_model(model_id) if model_id else None
        except ValueError:
            spec = None
        result["shot_plan"] = shot_plan(project, clip, spec)
        result["prompt_style"] = clip.settings.get("prompt_style", "director")
        result["mock_mode"] = self.config.mock_providers
        return result

    @staticmethod
    def end_frame_plan(clip: Clip, backend: str | None, model_id: str | None) -> dict[str, Any]:
        """Whether the approved end-state key frame goes to the model."""
        if clip.end_frame_image is None:
            return {"used": False, "available": False,
                    "reason": "No end-frame reference is approved for this clip."}
        if clip.settings.get("use_end_frame") is False:
            return {"used": False, "available": True,
                    "reason": "Turned off for this clip."}
        spec = None
        if backend == "runway" and model_id:
            try:
                spec = get_model(model_id)
            except ValueError:
                spec = None
        if spec is None or not spec.accepts_last_frame:
            name = spec.label if spec else (model_id or backend or "this route")
            return {"used": False, "available": True,
                    "reason": f"{name} does not accept a last frame; the end "
                    "frame is a review aid only."}
        return {"used": True, "available": True,
                "reason": f"Sent to {spec.label} as the last frame "
                "(keyframe interpolation; spec-verified, not yet proven in "
                "this project)."}

    def _clip_prompt(self, project: Project, clip: Clip) -> dict[str, Any]:
        """The exact prompt a generation would send, plus the storyboard
        default it can be restored to. Compiled for the clip's Runway model,
        whose own limit applies; nothing is truncated."""
        import copy

        from app.studio.clip_planning import effective_model
        from app.video.model_context import use_runway_model
        from app.video.pipeline import _build_motion_prompt

        try:
            model = effective_model(project, clip)
            backend = (
                clip.backend_selection.backend_id
                if clip.backend_selection.mode == "manual"
                and clip.backend_selection.backend_id in _PAID_BACKENDS
                else "runway"
            )

            def compile_for(target: Clip) -> tuple[str, dict[str, Any]]:
                storyboard = bd.assemble_clip_storyboard(project, target)
                diagnostics: dict[str, Any] = {}
                with use_runway_model(model):
                    text = _build_motion_prompt(
                        storyboard,
                        storyboard.scenes[0],
                        diagnostics,
                        provider_name=backend,
                    )
                return text, diagnostics

            authored = clip.settings.get("video_prompt")
            default_clip = copy.deepcopy(clip)
            default_clip.settings.pop("video_prompt", None)
            default_text, default_diag = compile_for(default_clip)
            text, diagnostics = (
                compile_for(clip) if authored else (default_text, default_diag)
            )
            from app.video.providers.runway_models import get_model

            limit = get_model(model).prompt_max if model else None
            return {
                "text": text,
                "default_text": default_text,
                "authored": bool(authored),
                "model_id": model,
                "provider_context": backend,
                "character_count": diagnostics.get("video_prompt_character_count"),
                "character_limit": diagnostics.get("video_prompt_character_limit"),
                "model_limit": limit,
                "editable": True,
                "composer": (
                    "authored"
                    if authored
                    else clip.settings.get("prompt_style", "director")
                ),
                "note": (
                    "Your edited prompt; it is sent exactly as written."
                    if authored
                    else "Composed by the scene director: motion and camera "
                    "only, because the approved first frame already shows what "
                    "the scene looks like. Edit it to send your own wording; you "
                    "can restore this version at any time."
                    if clip.settings.get("prompt_style", "director") == "director"
                    else "Compiled from every scene field (detailed style). Edit "
                    "it to send your own wording; you can restore this version "
                    "at any time."
                ),
            }
        except Exception as exc:  # noqa: BLE001 - surfaced to the user
            return {"text": None, "error": f"{type(exc).__name__}: {exc}"}

    def refine_direction(
        self, project_id: str, clip_id: str, text: str | None, *, reset: bool = False
    ) -> dict[str, Any]:
        """Apply a natural-language direction note to the clip's shot plan.

        The note is translated deterministically into structured changes
        (pacing, camera move, or an extra positive action beat); it is never
        executed or spliced unchecked into a prompt. An authored prompt is
        left untouched: the user's own wording always wins."""
        from app.studio.director import apply_refinement, interpret_refinement

        interpreted = None
        if not reset:
            try:
                interpreted = interpret_refinement(text or "")
            except ValueError as exc:
                raise StudioError("invalid_direction", str(exc), status=422) from exc

        def action(project: Project) -> dict[str, Any]:
            clip = bd.find_clip(project, clip_id)
            if clip.status == ClipStatus.GENERATING:
                raise Conflict("clip_busy", "The clip is generating; try again later.")
            before = clip_fingerprint(clip)
            if reset:
                clip.settings.pop("director", None)
            else:
                clip.settings["director"] = apply_refinement(
                    clip.settings.get("director") or {}, interpreted["changes"]
                )
            result: dict[str, Any] = {
                "clip_id": clip_id,
                "interpreted": interpreted,
                "authored_prompt_kept": bool(clip.settings.get("video_prompt")),
            }
            if clip_fingerprint(clip) != before:
                result.update(
                    bd.mark_clip_changed(
                        project, clip, reason="The shot direction was refined."
                    )
                )
            return result

        return self._mutate(project_id, "direction_refined", action)

    def set_video_prompt(
        self, project_id: str, clip_id: str, text: str | None
    ) -> dict[str, Any]:
        """Save (or clear, with None/blank) the clip's authored video prompt.

        Validated against the clip's model limit; never truncated. A change
        makes earlier versions stale like any other clip edit."""
        from app.studio.clip_planning import effective_model
        from app.video.providers.runway_models import get_model

        value = (text or "").strip() or None
        if value is not None:
            if len(value) > 30000:
                raise StudioError("prompt_too_long", "The prompt is too long.", status=422)
            project = self.store.load(project_id)
            clip = bd.find_clip(project, clip_id)
            model = effective_model(project, clip)
            if model:
                spec = get_model(model)
                length = len(" ".join(value.split()).encode("utf-16-le")) // 2
                if length > spec.prompt_max:
                    raise StudioError(
                        "prompt_too_long",
                        f"The prompt is {length} characters; {spec.label} accepts "
                        f"at most {spec.prompt_max}. Shorten it (nothing is cut "
                        "automatically) or choose a model with a larger limit.",
                        status=422,
                        details={"length": length, "limit": spec.prompt_max},
                    )

        def action(project: Project) -> dict[str, Any]:
            clip = bd.find_clip(project, clip_id)
            if clip.status == ClipStatus.GENERATING:
                raise Conflict("clip_busy", "The clip is generating; try again later.")
            before = clip_fingerprint(clip)
            if value is None:
                clip.settings.pop("video_prompt", None)
            else:
                clip.settings["video_prompt"] = value
            result: dict[str, Any] = {"clip_id": clip_id, "authored": value is not None}
            if clip_fingerprint(clip) != before:
                result.update(
                    bd.mark_clip_changed(
                        project, clip, reason="The video prompt was edited."
                    )
                )
            return result

        return self._mutate(project_id, "video_prompt_edited", action)

    # ------------------------------------------------------------------
    # final-video audio
    # ------------------------------------------------------------------

    def upload_audio(
        self, project_id: str, role: str, data: bytes, filename: str, content_type: str
    ) -> dict[str, Any]:
        """Store a music or voiceover file. Each upload is a new file; earlier
        uploads stay on disk (used by earlier compilations)."""
        from app.studio import audio as audio_mod
        from app.studio.models import AudioAsset

        if role not in audio_mod.ROLES:
            raise StudioError("invalid_role", "Audio role must be music or voiceover.", status=422)
        suffix = audio_mod.AUDIO_TYPES.get(content_type)
        if suffix is None:
            raise StudioError("unsupported_media_type",
                              "Upload MP3, WAV, AAC/M4A, OGG or FLAC audio.", status=415)
        if not data or len(data) > audio_mod.MAX_AUDIO_BYTES:
            raise StudioError("too_large", "Audio files must be under 200 MB.", status=413)
        digest = _sha256_bytes(data)
        directory = self.store.project_dir(project_id) / "audio"
        directory.mkdir(parents=True, exist_ok=True)
        target = directory / f"{role}_{digest[:12]}_{new_id('aud')}{suffix}"
        atomic_write_bytes(target, data)
        try:
            info = audio_mod.probe_audio(target)
        except StudioError:
            target.unlink(missing_ok=True)  # our own just-written, rejected upload
            raise
        asset = AudioAsset(
            path=self.store.relative(project_id, target),
            filename=Path(filename or role).name[:200],
            sha256=digest,
            duration_seconds=info["duration_seconds"],
            codec=info["codec"],
            uploaded_at=utc_now(),
        )

        def action(project: Project) -> dict[str, Any]:
            setattr(project.audio, role, asset)
            return {"role": role, "asset": asset.model_dump(mode="json")}

        return self._mutate(project_id, "audio_uploaded", action)

    def remove_audio(self, project_id: str, role: str) -> dict[str, Any]:
        from app.studio import audio as audio_mod

        if role not in audio_mod.ROLES:
            raise StudioError("invalid_role", "Audio role must be music or voiceover.", status=422)

        def action(project: Project) -> dict[str, Any]:
            setattr(project.audio, role, None)  # the file itself is kept
            return {"role": role, "removed": True}

        return self._mutate(project_id, "audio_removed", action)

    def set_audio_settings(self, project_id: str, patch: dict[str, Any]) -> dict[str, Any]:
        from app.studio import audio as audio_mod

        clean = audio_mod.validate_settings(patch or {})

        def action(project: Project) -> dict[str, Any]:
            project.audio.settings = {**project.audio.settings, **clean}
            return {"settings": {**audio_mod.DEFAULTS, **project.audio.settings}}

        return self._mutate(project_id, "audio_settings_changed", action)

    # ------------------------------------------------------------------
    # reference images
    # ------------------------------------------------------------------

    def set_reference(
        self,
        project_id: str,
        clip_id: str,
        data: bytes,
        filename: str,
    ) -> dict[str, Any]:
        if not data or len(data) > MAX_REFERENCE_BYTES:
            raise StudioError(
                "invalid_image",
                "Reference images must be between 1 byte and 15 MB.",
                status=413 if data else 422,
            )
        import io

        try:
            with Image.open(io.BytesIO(data)) as image:
                image.verify()
            with Image.open(io.BytesIO(data)) as image:
                fmt, (width, height) = image.format, image.size
        except (OSError, UnidentifiedImageError, ValueError) as exc:
            raise StudioError(
                "invalid_image", "The file is not a readable image."
            ) from exc
        if fmt not in _IMAGE_FORMATS:
            raise StudioError(
                "invalid_image", "Use a PNG, JPEG or WEBP reference image."
            )
        digest = _sha256_bytes(data)

        def action(project: Project) -> dict[str, Any]:
            clip = bd.find_clip(project, clip_id)
            aspect = project.storyboard_shell["project"]["aspect_ratio"]
            expected_w, expected_h = (int(v) for v in aspect.split(":"))
            if abs(width / height - expected_w / expected_h) > 0.02:
                raise StudioError(
                    "image_aspect_mismatch",
                    f"The image is {width}x{height}; it must match the "
                    f"project aspect ratio {aspect}.",
                    status=422,
                )
            if clip.status == ClipStatus.GENERATING:
                raise Conflict(
                    "clip_busy", "The clip is generating; try again later."
                )
            relative = (
                f"clips/{clip.clip_id}/reference/{digest[:12]}"
                f"{_IMAGE_FORMATS[fmt]}"
            )
            target = self.store.resolve(project_id, relative)
            atomic_write_bytes(target, data)
            before = clip_fingerprint(clip)
            clip.reference_image = ReferenceImage(
                path=relative,
                sha256=digest,
                filename=Path(filename or "reference").name[:120],
                width=width,
                height=height,
                uploaded_at=utc_now(),
            )
            result = {"changed": clip_fingerprint(clip) != before}
            if result["changed"]:
                result.update(
                    bd.mark_clip_changed(
                        project,
                        clip,
                        reason="Reference image changed after approval.",
                    )
                )
            return result

        return self._mutate(project_id, "reference_set", action)

    def clear_reference(self, project_id: str, clip_id: str) -> dict[str, Any]:
        def action(project: Project) -> dict[str, Any]:
            clip = bd.find_clip(project, clip_id)
            if clip.reference_image is None:
                return {"changed": False}
            if clip.status == ClipStatus.GENERATING:
                raise Conflict(
                    "clip_busy", "The clip is generating; try again later."
                )
            clip.reference_image = None
            result = {"changed": True}
            result.update(
                bd.mark_clip_changed(
                    project, clip, reason="Reference image removed."
                )
            )
            return result

        return self._mutate(project_id, "reference_cleared", action)

    # ------------------------------------------------------------------
    # first-frame planning
    # ------------------------------------------------------------------

    def _previous_approved(
        self, project: Project, clip: Clip
    ) -> tuple[Clip, Generation] | None:
        index = bd.clip_index(project, clip.clip_id)
        if index == 0:
            return None
        previous = project.clips[index - 1]
        if previous.status != ClipStatus.APPROVED:
            return None
        generation = next(
            (
                g
                for g in previous.generations
                if g.generation_id == previous.approved_generation_id
            ),
            None,
        )
        if generation is None or not generation.output_path:
            return None
        return previous, generation

    def _effective_backend(self, clip: Clip, recommended: str | None) -> str | None:
        selection = clip.backend_selection
        if selection.mode == "manual" and selection.backend_id:
            return selection.backend_id
        return recommended

    def _first_frame_supplied(
        self, project: Project, clip: Clip, effective: str | None = None
    ) -> bool:
        if effective is None:
            effective = (
                clip.backend_selection.backend_id
                if clip.backend_selection.mode == "manual"
                else None
            )
        if effective == "blender" and legacy_blender_enabled():
            return True
        return bool(
            clip.reference_image or self._previous_approved(project, clip)
        )

    def _first_frame_plan(
        self, project: Project, clip: Clip, effective: str | None = None
    ) -> dict[str, Any]:
        if effective is None:
            effective = (
                clip.backend_selection.backend_id
                if clip.backend_selection.mode == "manual"
                else None
            )
        if effective == "blender" and legacy_blender_enabled():
            return {
                "source": "blender_render",
                "description": "Blender renders its own reference frame from "
                "the structured scene specification.",
            }
        if clip.reference_image:
            return {
                "source": "reference_upload",
                "description": f"The approved reference image "
                f"{clip.reference_image.filename} is used as the first frame.",
            }
        previous = self._previous_approved(project, clip)
        if previous is not None:
            return {
                "source": "continuity_previous_clip",
                "description": f"The last frame of the approved "
                f"{previous[0].name} (version {previous[1].number}) is used "
                "as the first frame for continuity.",
            }
        provider = app_config.IMAGE_PROVIDER
        return {
            "source": "image_provider",
            "description": f"The first frame is generated by the configured "
            f"image provider ({provider}).",
            "provider": provider,
            "billable": provider == "grok" and not self.config.mock_providers,
        }

    # ------------------------------------------------------------------
    # generation
    # ------------------------------------------------------------------

    def generate(
        self,
        project_id: str,
        clip_id: str,
        *,
        request_id: str | None = None,
        confirm_paid: bool = False,
        confirm_reopen: bool = False,
        acknowledge_first_frame: bool = False,
        confirm_repeat: bool = False,
    ) -> dict[str, Any]:
        project = self.store.load(project_id)
        clip = bd.find_clip(project, clip_id)
        if request_id:
            for existing in clip.generations:
                if existing.request_id == request_id:
                    return self._generation_response(project_id, clip_id, existing)
        allowed, reason = generation_gate(project, clip)
        if not allowed:
            raise Conflict("generation_not_allowed", reason)
        if clip.status == ClipStatus.APPROVED and not confirm_reopen:
            raise Conflict(
                "reopen_required",
                "This clip is approved. Generating a new version withdraws "
                "its approval; confirm to continue (the approved video is "
                "kept in the version history).",
            )
        supplied = self._first_frame_supplied(project, clip)
        resolution = self.planner.resolve(
            project, clip, first_frame_supplied=supplied
        )
        plan = resolution["plan"]
        if not plan["can_execute"]:
            errors = [i for i in plan["issues"] if i["severity"] == "error"]
            raise StudioError(
                "generation_blocked",
                "This clip cannot be generated with the selected backend: "
                + "; ".join(e["message"] for e in errors[:3]),
                status=422,
                details={"issues": errors, "plan": plan},
            )
        selected = resolution["selection"]
        backends = {plan.get("backend_id")} | {
            layer["backend_id"] for layer in plan.get("layers", [])
        }
        if resolution["mode"] == "manual" and selected not in {
            HYBRID,
            plan.get("backend_id"),
        }:
            raise StudioError(
                "backend_substituted",
                f"The planner routed this clip to {plan.get('backend_id')!r} "
                f"instead of your selection {selected!r}; refusing to "
                "substitute a different provider.",
                status=422,
            )
        first_frame = self._first_frame_plan(
            project, clip, resolution["engine_backend"]
        )
        # Identical inputs to a rejected version usually reproduce the same
        # problem (and a deterministic backend reproduces it exactly).
        current_fingerprint = clip_fingerprint(clip)
        repeats = [
            g.number
            for g in clip.generations
            if g.status == GenerationStatus.COMPLETED
            and g.approval_status == ApprovalStatus.REJECTED
            and g.clip_fingerprint == current_fingerprint
            and g.backend == selected
        ]
        if repeats and not confirm_repeat:
            raise StudioError(
                "repeat_of_rejected",
                "Nothing has changed since you rejected "
                + ", ".join(f"v{n}" for n in repeats)
                + ": same backend, clip text, settings and first frame. A new "
                "version will likely repeat the same problem. Edit the clip or "
                "its first-frame reference first, or confirm to try again anyway.",
                status=409,
                details={"rejected_versions": repeats},
            )
        paid = (not self.config.mock_providers) and (
            bool(backends & _PAID_BACKENDS)
            or first_frame.get("billable", False)
        )
        if paid and not confirm_paid:
            raise StudioError(
                "paid_confirmation_required",
                "This generation submits a billable provider request. "
                "Confirm explicitly to continue.",
                status=409,
                details={
                    "providers": sorted(
                        provider_label(b)["label"]
                        for b in backends & _PAID_BACKENDS
                    ),
                    "first_frame": first_frame,
                    "cost_estimate": plan.get("cost_estimate"),
                },
            )
        storyboard = bd.assemble_clip_storyboard(project, clip)
        strategy = strategy_for_storyboard(storyboard)
        needs_ack = (
            strategy is not None
            and strategy.video_type == "machine_animation"
            and first_frame["source"] == "image_provider"
        )
        if needs_ack and not acknowledge_first_frame:
            raise StudioError(
                "first_frame_acknowledgement_required",
                "Machine Animation requires the generated initial image to "
                "be approved before video is requested. Upload an approved "
                "reference image for this clip, or acknowledge that the "
                "generated first frame will be used and reviewed through the "
                "resulting clip.",
                status=409,
            )
        runway_model = (
            resolution.get("model_id")
            if resolution.get("engine_backend") == "runway"
            else None
        )
        label = provider_label(
            selected if selected != HYBRID else HYBRID,
            mock=self.config.mock_providers,
            model_id=runway_model,
        )
        mock = self.config.mock_providers and (
            bool(backends & _PAID_BACKENDS)
            or first_frame["source"] == "image_provider"
        )
        with self.store.locked(project_id) as locked:
            clip = bd.find_clip(locked, clip_id)
            if clip_fingerprint(clip) != _fingerprint_of(project, clip_id):
                raise Conflict(
                    "clip_changed",
                    "The clip changed while the request was prepared; "
                    "review it and try again.",
                )
            allowed, reason = generation_gate(locked, clip)
            if not allowed:
                raise Conflict("generation_not_allowed", reason)
            number = max((g.number for g in clip.generations), default=0) + 1
            generation = Generation(
                generation_id=new_id("gen"),
                number=number,
                request_id=request_id,
                backend=selected,
                backend_mode=resolution["mode"],
                provider_label=label["label"],
                model=(
                    "mock"
                    if self.config.mock_providers and selected in _PAID_BACKENDS
                    else runway_model or _model_for(selected, plan, False)
                ),
                mock=mock,
                status=GenerationStatus.QUEUED,
                prompt=(self._clip_prompt(locked, clip) or {}).get("text"),
                prompt_override=clip.settings.get("video_prompt"),
                settings={**clip.settings, "runway_model": runway_model},
                clip_fingerprint=clip_fingerprint(clip),
                created_at=utc_now(),
                paid_provider_confirmed=bool(confirm_paid),
                first_frame_source=first_frame["source"],
                end_frame_used=self.end_frame_plan(
                    clip, selected, runway_model
                )["used"],
                progress={"stage": "queued", "label": "Queued"},
            )
            if clip.status == ClipStatus.APPROVED:
                from app.studio.lifecycle import invalidate_approval

                invalidate_approval(
                    clip,
                    f"A new version (v{number}) was requested; approval "
                    "withdrawn. The approved video is kept in the history.",
                )
            clip.generations.append(generation)
            recompute_status(clip)
            self._log_event(
                locked,
                "generation_queued",
                f"{clip.name} v{number} via {generation.provider_label}",
            )
        self._set_live(generation.generation_id, True)
        self._executor.submit(
            self._run_generation,
            project_id,
            clip_id,
            generation.generation_id,
            _GenerationParams(
                confirm_paid=bool(confirm_paid) or self.config.mock_providers,
                acknowledge_first_frame=bool(acknowledge_first_frame),
            ),
        )
        self._publish(
            "generation_queued",
            project_id,
            clip_id=clip_id,
            generation_id=generation.generation_id,
        )
        return self._generation_response(project_id, clip_id, generation)

    def _generation_response(
        self, project_id: str, clip_id: str, generation: Generation
    ) -> dict[str, Any]:
        return {
            "generation_id": generation.generation_id,
            "project": self.get_project(project_id),
        }

    def resume_generation(
        self,
        project_id: str,
        clip_id: str,
        generation_id: str,
        *,
        confirm_paid: bool = False,
    ) -> dict[str, Any]:
        project = self.store.load(project_id)
        clip = bd.find_clip(project, clip_id)
        generation = find_generation(clip, generation_id)
        if not resume_possible(self.store, project_id, clip, generation):
            raise Conflict(
                "not_resumable",
                "This attempt cannot be resumed: the pipeline only resumes a "
                "scene that has a submitted provider task, and refuses to "
                "repeat or overwrite partial work otherwise. Generate a new "
                "version instead (previous versions are kept).",
            )
        if generation.clip_fingerprint != clip_fingerprint(clip):
            raise Conflict(
                "clip_changed",
                "The clip was edited since this generation; start a new "
                "version instead.",
            )
        if active_generation(clip) is not None:
            raise Conflict("clip_busy", "The clip is already generating.")
        paid = (not self.config.mock_providers) and (
            generation.backend in _PAID_BACKENDS
            or generation.first_frame_source == "image_provider"
        )
        if paid and not confirm_paid:
            raise StudioError(
                "paid_confirmation_required",
                "Resuming may contact a billable provider. Confirm to "
                "continue; an already-submitted provider task is reused "
                "rather than resubmitted.",
                status=409,
            )
        with self.store.locked(project_id) as locked:
            clip = bd.find_clip(locked, clip_id)
            generation = find_generation(clip, generation_id)
            generation.status = GenerationStatus.QUEUED
            generation.error = None
            generation.error_code = None
            generation.finished_at = None
            generation.progress = {"stage": "queued", "label": "Queued to resume"}
            recompute_status(clip)
            self._log_event(
                locked, "generation_resumed", f"{clip.name} v{generation.number}"
            )
        self._set_live(generation_id, True)
        self._executor.submit(
            self._run_generation,
            project_id,
            clip_id,
            generation_id,
            _GenerationParams(
                confirm_paid=bool(confirm_paid) or self.config.mock_providers,
                acknowledge_first_frame=True,
                resume=True,
            ),
        )
        self._publish("generation_queued", project_id, clip_id=clip_id)
        return self._generation_response(project_id, clip_id, generation)

    def cancel_generation(
        self, project_id: str, clip_id: str, generation_id: str
    ) -> dict[str, Any]:
        project = self.store.load(project_id)
        clip = bd.find_clip(project, clip_id)
        generation = find_generation(clip, generation_id)
        if generation.status not in ACTIVE_GENERATION_STATUSES:
            raise Conflict("not_active", "This generation is not running.")
        directory = self._generation_dir(project_id, clip_id, generation_id)
        if generation.status == GenerationStatus.RUNNING and generation.workflow_id:
            try:
                self.engine.cancel(directory, generation.workflow_id)
            except Exception as exc:  # noqa: BLE001
                raise StudioError(
                    "cancel_failed", f"Cancellation failed: {exc}", status=500
                ) from exc
        with self.store.locked(project_id) as locked:
            clip = bd.find_clip(locked, clip_id)
            generation = find_generation(clip, generation_id)
            generation.progress = {
                "stage": "cancelling",
                "label": "Cancellation requested",
            }
            generation.events.append(
                {"at": utc_now(), "event": "cancel_requested"}
            )
            if generation.status == GenerationStatus.QUEUED:
                generation.status = GenerationStatus.CANCELLED
                generation.finished_at = utc_now()
                generation.error = "Cancelled before it started."
                self._set_live(generation_id, False)
            recompute_status(clip)
        self._publish("generation_updated", project_id, clip_id=clip_id)
        return {"project": self.get_project(project_id)}

    def _generation_dir(
        self, project_id: str, clip_id: str, generation_id: str
    ) -> Path:
        return self.store.resolve(
            project_id, f"clips/{clip_id}/generations/{generation_id}"
        )

    def _update_generation(
        self, project_id: str, clip_id: str, generation_id: str, mutate
    ) -> None:
        with self.store.locked(project_id) as project:
            clip = bd.find_clip_any(project, clip_id)
            generation = find_generation(clip, generation_id)
            mutate(project, clip, generation)
            recompute_status(clip)
        self._publish("generation_updated", project_id, clip_id=clip_id,
                      generation_id=generation_id)

    def _run_generation(
        self,
        project_id: str,
        clip_id: str,
        generation_id: str,
        params: _GenerationParams,
    ) -> None:
        try:
            project = self.store.load(project_id)
            clip = bd.find_clip(project, clip_id)
            generation = find_generation(clip, generation_id)
            if generation.status == GenerationStatus.CANCELLED:
                return

            def start(_p, _c, g):
                g.status = GenerationStatus.RUNNING
                g.started_at = g.started_at or utc_now()
                g.progress = {"stage": "starting", "label": "Starting"}

            self._update_generation(project_id, clip_id, generation_id, start)

            directory = self._generation_dir(project_id, clip_id, generation_id)
            storyboard = bd.assemble_clip_storyboard(project, clip)
            if generation.end_frame_used and clip.end_frame_image is not None:
                planning = storyboard.genre_config.setdefault("scene_planning", {})
                planning.setdefault(clip.scene_id, {})["last_frame_image"] = str(
                    self.store.resolve(project_id, clip.end_frame_image.path)
                )
            reference, continuity_id = self._prepare_first_frame(
                project, clip, generation, directory
            )
            backend_id = (
                None if generation.backend == HYBRID else generation.backend
            )

            def sink(event: str, data: dict[str, Any]) -> None:
                labels = {
                    "planned": "Plan approved",
                    "resuming": "Resuming",
                    "scene_started": "Generating clip",
                    "scene_completed": "Clip generated",
                    "validation_started": "Validating output",
                    "composition_started": "Finalising",
                }
                workflow_id = data.get("workflow_id")

                def mutate(_p, _c, g):
                    if workflow_id:
                        g.workflow_id = workflow_id
                    g.progress = {
                        "stage": event,
                        "label": labels.get(event, event),
                        "updated_at": utc_now(),
                    }
                    g.events.append({"at": utc_now(), "event": event})
                    g.events[:] = g.events[-60:]

                self._update_generation(project_id, clip_id, generation_id, mutate)

            if continuity_id:
                self._update_generation(
                    project_id,
                    clip_id,
                    generation_id,
                    lambda _p, _c, g: setattr(
                        g, "continuity_source_generation_id", continuity_id
                    ),
                )
            if self.config.mock_providers:
                from app.studio.mock_providers import install_mock_providers

                install_mock_providers()
            request = EngineRequest(
                storyboard=storyboard,
                scene_id=clip.scene_id,
                backend_id=backend_id,
                generation_dir=directory,
                reference_image=reference,
                allow_provider_calls=params.confirm_paid,
                approve_initial_frame=(
                    params.acknowledge_first_frame
                    or generation.first_frame_source != "image_provider"
                ),
                on_event=sink,
                image_prompts_required=(
                    generation.first_frame_source == "image_provider"
                ),
                resume_workflow_id=(
                    generation.workflow_id if params.resume else None
                ),
            )
            from app.video.model_context import use_runway_model

            # The model is fixed per generation; concurrent jobs are isolated.
            with use_runway_model(generation.settings.get("runway_model")):
                result = self.engine.run(request)
            self._finish_success(
                project_id, clip_id, generation_id, directory, result
            )
        except Exception as exc:  # noqa: BLE001 - recorded on the generation
            self._finish_failure(project_id, clip_id, generation_id, exc)
        finally:
            self._set_live(generation_id, False)

    def _prepare_first_frame(
        self,
        project: Project,
        clip: Clip,
        generation: Generation,
        directory: Path,
    ) -> tuple[Path | None, str | None]:
        source = generation.first_frame_source
        if source == "reference_upload" and clip.reference_image:
            return (
                self.store.resolve(project.project_id, clip.reference_image.path),
                None,
            )
        if source == "continuity_previous_clip":
            previous = self._previous_approved(project, clip)
            if previous is None:
                raise StudioError(
                    "continuity_unavailable",
                    "The previous clip is no longer approved.",
                    status=409,
                )
            video = self.store.resolve(
                project.project_id, previous[1].output_path
            )
            frames = extract_last_frames(
                str(video), str(directory / "inputs" / "continuity"), 1
            )
            return Path(frames[-1]), previous[1].generation_id
        return None, None

    def _finish_success(
        self,
        project_id: str,
        clip_id: str,
        generation_id: str,
        directory: Path,
        result,
    ) -> None:
        pid = project_id
        video = result.video_path
        info = probe_video(video)
        thumbnail = directory / "thumbnail.jpg"
        thumbnail_ok = True
        try:
            if thumbnail.exists():
                thumbnail.unlink()
            extract_first_frame(video, thumbnail)
        except Exception:  # noqa: BLE001 - a missing thumbnail is non-fatal
            thumbnail_ok = False
        record = result.scene_record
        layers = [
            {
                "layer_id": layer_id,
                "status": item.get("status"),
                "backend": item.get("backend_id") or item.get("provider"),
                "artifact": self._relative_or_none(
                    pid, item.get("artifact_path")
                ),
                "error": item.get("error"),
            }
            for layer_id, item in (record.get("layers") or {}).items()
            if isinstance(item, dict)
        ]
        composite = record.get("composite")
        cost = {
            "estimated_credits": record.get("video_estimated_cost_credits"),
            "final_credits": record.get("video_final_cost_credits"),
            "plan_estimate": result.plan.get("cost_estimate"),
        }
        media = {
            "duration_seconds": float(info.duration_seconds),
            "frame_count": info.frame_count,
            "frame_rate": float(info.frame_rate),
            "width": info.width,
            "height": info.height,
            "video_codec": info.video_codec,
            "audio_codec": info.audio_codec,
            "size_bytes": video.stat().st_size,
        }
        digest = sha256_file(video)
        quality = self._analyse(project_id, clip_id, generation_id, video)

        def mutate(_p, _c, g):
            g.quality = quality
            g.status = GenerationStatus.COMPLETED
            g.finished_at = utc_now()
            g.workflow_id = result.workflow_id
            g.run_directory = self.store.relative(pid, result.run_directory)
            g.output_path = self.store.relative(pid, video)
            g.output_sha256 = digest
            g.thumbnail_path = (
                self.store.relative(pid, thumbnail) if thumbnail_ok else None
            )
            g.media = media
            g.layers = layers
            g.validation = _validation_summary(
                result.validation, result.validation_requires_review
            )
            g.cost = cost
            g.error = None
            g.error_code = None
            g.provider_label = g.provider_label
            g.progress = {"stage": "completed", "label": "Ready for review"}
            g.events.append({"at": utc_now(), "event": "completed"})
            if composite:
                g.progress["composite"] = composite.get("status")
            if result.warnings:
                g.events.append(
                    {"at": utc_now(), "event": "warning",
                     "detail": "; ".join(result.warnings)[:300]}
                )

        self._update_generation(project_id, clip_id, generation_id, mutate)
        with self.store.locked(project_id) as project:
            self._log_event(project, "generation_completed", generation_id)
        self._publish(
            "generation_completed",
            project_id,
            clip_id=clip_id,
            generation_id=generation_id,
        )

    def _analyse(
        self, project_id: str, clip_id: str, generation_id: str, video: Path
    ) -> dict[str, Any]:
        """Frame checks for a finished clip; local and free, never fatal."""
        from app.studio.director import shot_plan
        from app.studio.quality import analyse_clip

        try:
            project = self.store.load(project_id)
            clip = bd.find_clip_any(project, clip_id)
            generation = find_generation(clip, generation_id)
            first = (
                self.store.resolve(project_id, clip.reference_image.path)
                if clip.reference_image
                and generation.first_frame_source == "reference_upload"
                else None
            )
            end = (
                self.store.resolve(project_id, clip.end_frame_image.path)
                if clip.end_frame_image
                else None
            )
            return analyse_clip(
                Path(video),
                first_frame=first,
                end_frame=end,
                expected_duration=float(clip.scene.get("duration_seconds") or 0) or None,
                camera_still=shot_plan(project, clip)["camera"]["still"],
                mock=generation.mock,
            )
        except Exception as exc:  # noqa: BLE001 - analysis must not fail a clip
            logger.warning("Frame analysis failed", exc_info=True)
            return {"kind": "deterministic_frame_checks", "error": str(exc),
                    "findings": [], "verdict": "unavailable",
                    "summary": "Frame analysis could not run on this clip."}

    def reanalyse(self, project_id: str, clip_id: str, generation_id: str) -> dict[str, Any]:
        project = self.store.load(project_id)
        clip = bd.find_clip_any(project, clip_id)
        generation = find_generation(clip, generation_id)
        if generation.status != GenerationStatus.COMPLETED or not generation.output_path:
            raise Conflict("not_completed", "Only a finished version can be analysed.")
        video = self.store.resolve(project_id, generation.output_path)
        quality = self._analyse(project_id, clip_id, generation_id, video)
        self._update_generation(
            project_id, clip_id, generation_id,
            lambda _p, _c, g: setattr(g, "quality", quality),
        )
        return quality

    def continuity_report(self, project_id: str) -> dict[str, Any]:
        """Junction checks between consecutive clips' shown versions."""
        from app.studio.quality import junction

        project = self.store.load(project_id)
        junctions = []
        for previous, current in zip(project.clips, project.clips[1:]):
            entry: dict[str, Any] = {
                "from_clip_id": previous.clip_id,
                "to_clip_id": current.clip_id,
                "label": f"{previous.name} → {current.name}",
            }
            pv = self._shown_output(project_id, previous)
            nv = self._shown_output(project_id, current)
            if pv is None or nv is None:
                entry.update(status="pending", message="Both clips need a finished version.")
            else:
                from app.studio.quality import _decode

                try:
                    result = junction(pv, _decode(["-i", str(nv)], frames=1)[0])
                except Exception as exc:  # noqa: BLE001
                    entry.update(status="unavailable", message=str(exc))
                else:
                    entry.update(status="checked", **result)
                    entry["message"] = {
                        "continuous": "The cut lines up visually.",
                        "noticeable_change": "Visible change at the cut; fine for "
                        "an intended cut, otherwise use the previous clip's last "
                        "frame as this clip's first frame.",
                        "hard_jump": "Strong jump at the cut. If the scenes should "
                        "flow, approve a first frame for the next clip that matches "
                        "where this one ends.",
                    }[result["verdict"]]
            junctions.append(entry)
        return {"junctions": junctions,
                "limits": "Compares pixels at each cut; an intentional scene "
                "change will also show as a jump."}

    def _shown_output(self, project_id: str, clip: Clip) -> Path | None:
        chosen = None
        for g in clip.generations:
            if g.status == GenerationStatus.COMPLETED and g.output_path:
                if g.generation_id == clip.approved_generation_id:
                    chosen = g
                    break
                chosen = g
        if chosen is None:
            return None
        try:
            path = self.store.resolve(project_id, chosen.output_path)
        except StudioError:
            return None
        return path if path.is_file() else None

    def _relative_or_none(self, project_id: str, value: Any) -> str | None:
        if not value:
            return None
        try:
            return self.store.relative(project_id, value)
        except StudioError:
            return None

    def _finish_failure(
        self,
        project_id: str,
        clip_id: str,
        generation_id: str,
        exc: Exception,
    ) -> None:
        from app.video.providers.base import VideoGenerationCancelled

        logger.exception("Generation %s failed", generation_id)
        cancelled = isinstance(exc, VideoGenerationCancelled)
        code = (
            "cancelled"
            if cancelled
            else exc.code
            if isinstance(exc, StudioError)
            else type(exc).__name__
        )
        message = (
            "Cancelled by the user."
            if cancelled
            else exc.message
            if isinstance(exc, StudioError)
            else f"{type(exc).__name__}: {exc}"
        )

        def mutate(_p, _c, g):
            g.status = (
                GenerationStatus.CANCELLED
                if cancelled
                else GenerationStatus.FAILED
            )
            g.finished_at = utc_now()
            g.error = message
            g.error_code = code
            g.progress = {"stage": "failed", "label": "Failed"}
            g.events.append({"at": utc_now(), "event": "failed", "detail": message[:300]})

        try:
            self._update_generation(project_id, clip_id, generation_id, mutate)
            with self.store.locked(project_id) as project:
                self._log_event(
                    project, "generation_failed", f"{generation_id}: {message[:200]}"
                )
        except Exception:  # noqa: BLE001
            logger.exception("Could not record the failure of %s", generation_id)
        self._publish(
            "generation_failed", project_id, clip_id=clip_id,
            generation_id=generation_id,
        )

    # ------------------------------------------------------------------
    # review decisions
    # ------------------------------------------------------------------

    def _decide(
        self, project_id: str, clip_id: str, event: str, action
    ) -> dict[str, Any]:
        with self.store.locked(project_id) as project:
            clip = bd.find_clip(project, clip_id)
            action(project, clip)
            self._log_event(project, event, clip.name)
        self._publish("project_updated", project_id, clip_id=clip_id)
        return {"project": self.get_project(project_id)}

    def approve(
        self, project_id: str, clip_id: str, generation_id: str, note: str = ""
    ) -> dict[str, Any]:
        def action(project: Project, clip: Clip) -> None:
            generation = find_generation(clip, generation_id)
            if not generation.output_path or not self.store.resolve(
                project_id, generation.output_path
            ).is_file():
                raise Conflict(
                    "artifact_missing",
                    "The generated video file is missing; it cannot be "
                    "approved.",
                )
            approve_generation(clip, generation_id, note)

        return self._decide(project_id, clip_id, "clip_approved", action)

    def reject(
        self, project_id: str, clip_id: str, generation_id: str, note: str = ""
    ) -> dict[str, Any]:
        return self._decide(
            project_id,
            clip_id,
            "clip_rejected",
            lambda _p, clip: reject_generation(clip, generation_id, note),
        )

    def reopen(self, project_id: str, clip_id: str) -> dict[str, Any]:
        return self._decide(
            project_id,
            clip_id,
            "clip_reopened",
            lambda _p, clip: reopen_clip(clip),
        )

    def dismiss_flags(self, project_id: str, clip_id: str) -> dict[str, Any]:
        def action(_project: Project, clip: Clip) -> None:
            clip.flags = []

        return self._decide(project_id, clip_id, "flags_dismissed", action)

    # ------------------------------------------------------------------
    # compilation
    # ------------------------------------------------------------------

    def compile(
        self, project_id: str, *, request_id: str | None = None
    ) -> dict[str, Any]:
        with self.store.locked(project_id) as project:
            for existing in project.compilations:
                if request_id and existing.compilation_id == request_id:
                    return {"project": self.get_project(project_id)}
                if existing.status in {"queued", "running"}:
                    raise Conflict(
                        "compilation_active",
                        "A compilation is already running.",
                    )
            blockers = compile_blockers(self.store, project)
            if blockers:
                raise StudioError(
                    "compile_blocked",
                    blockers[0]["message"],
                    status=409,
                    details={"blockers": blockers},
                )
            for clip in project.clips:
                if active_generation(clip) is not None:
                    raise Conflict(
                        "clip_busy", f"{clip.name} is generating."
                    )
            inputs = []
            for clip in project.clips:
                generation = find_generation(clip, clip.approved_generation_id)
                inputs.append(
                    {
                        "clip_id": clip.clip_id,
                        "name": clip.name,
                        "generation_id": generation.generation_id,
                        "number": generation.number,
                        "path": generation.output_path,
                        "sha256": generation.output_sha256,
                        "duration_seconds": int(clip.scene["duration_seconds"]),
                        "backend": generation.backend,
                        "mock": generation.mock,
                    }
                )
            number = max((r.number for r in project.compilations), default=0) + 1
            record = CompilationRecord(
                compilation_id=request_id if _valid_id(request_id) else new_id("comp"),
                number=number,
                created_at=utc_now(),
                clip_inputs=inputs,
                audio_inputs=project.audio.model_dump(mode="json"),
            )
            project.compilations.append(record)
            self._log_event(project, "compile_queued", f"v{number}")
        self._set_live(record.compilation_id, True)
        self._executor.submit(self._run_compile, project_id, record.compilation_id)
        self._publish("compilation_queued", project_id)
        return {"project": self.get_project(project_id)}

    def _run_compile(self, project_id: str, compilation_id: str) -> None:
        def update(mutate) -> None:
            with self.store.locked(project_id) as project:
                record = next(
                    r for r in project.compilations
                    if r.compilation_id == compilation_id
                )
                mutate(project, record)
            self._publish("compilation_updated", project_id)

        try:
            def start(_p, r):
                r.status = "running"
                r.started_at = utc_now()

            update(start)
            project = self.store.load(project_id)
            record = next(
                r for r in project.compilations
                if r.compilation_id == compilation_id
            )
            directory = self.store.resolve(
                project_id, f"compilations/{compilation_id}"
            )
            inputs = [
                CompileInput(
                    clip_id=item["clip_id"],
                    name=item["name"],
                    path=self.store.resolve(project_id, item["path"]),
                    duration_seconds=item["duration_seconds"],
                    expected_sha256=item["sha256"],
                )
                for item in record.clip_inputs
            ]
            aspect = project.storyboard_shell["project"]["aspect_ratio"]

            def progress(stage: str, data: dict[str, Any]) -> None:
                self._publish(
                    "compilation_progress", project_id, stage=stage, **data
                )

            audio_inputs = record.audio_inputs or {}

            def asset(role: str) -> Path | None:
                item = audio_inputs.get(role)
                if not item:
                    return None
                path = self.store.resolve(project_id, item["path"])
                if not path.is_file() or sha256_file(path) != item["sha256"]:
                    raise StudioError(
                        "audio_missing",
                        f"The {role} file is missing or changed on disk; upload it again.",
                        status=409,
                    )
                return path

            outcome = compile_clips(
                inputs,
                directory,
                aspect_ratio=aspect,
                on_progress=progress,
                audio={
                    "music": asset("music"),
                    "voiceover": asset("voiceover"),
                    "settings": audio_inputs.get("settings") or {},
                },
            )
            report = {
                **outcome,
                "inputs": record.clip_inputs,
                "mock_inputs": [
                    i["name"] for i in record.clip_inputs if i.get("mock")
                ],
            }
            report["output_path"] = self.store.relative(
                project_id, outcome["output_path"]
            )
            report_path = directory / "compilation_report.json"
            atomic_write_bytes(
                report_path, json.dumps(report, indent=2).encode("utf-8")
            )

            def done(_p, r):
                r.status = "completed"
                r.finished_at = utc_now()
                r.directory = self.store.relative(project_id, directory)
                r.output_path = report["output_path"]
                r.output_sha256 = outcome["output_sha256"]
                r.report_path = self.store.relative(project_id, report_path)
                r.report = {
                    k: report[k]
                    for k in ("validation", "media", "timeline", "mock_inputs", "audio")
                }
                r.error = None

            update(done)
            self._publish("compilation_completed", project_id)
        except Exception as exc:  # noqa: BLE001
            logger.exception("Compilation failed")
            message = (
                exc.message if isinstance(exc, StudioError)
                else f"{type(exc).__name__}: {exc}"
            )

            def failed(_p, r):
                r.status = "failed"
                r.finished_at = utc_now()
                r.error = message

            try:
                update(failed)
            except Exception:  # noqa: BLE001
                logger.exception("Could not record compilation failure")
        finally:
            self._set_live(compilation_id, False)

    # ------------------------------------------------------------------
    # artifacts
    # ------------------------------------------------------------------

    def generation_artifact(
        self, project_id: str, clip_id: str, generation_id: str, kind: str
    ) -> Path:
        project = self.store.load(project_id)
        clip = bd.find_clip_any(project, clip_id)
        generation = find_generation(clip, generation_id)
        relative = (
            generation.output_path if kind == "video" else generation.thumbnail_path
        )
        return self._existing_artifact(project_id, relative)

    def reference_artifact(self, project_id: str, clip_id: str) -> Path:
        project = self.store.load(project_id)
        clip = bd.find_clip(project, clip_id)
        if clip.reference_image is None:
            raise NotFound("Reference image", clip_id)
        return self._existing_artifact(project_id, clip.reference_image.path)

    def compilation_artifact(self, project_id: str, compilation_id: str) -> Path:
        project = self.store.load(project_id)
        record = next(
            (r for r in project.compilations if r.compilation_id == compilation_id),
            None,
        )
        if record is None:
            raise NotFound("Compilation", compilation_id)
        return self._existing_artifact(project_id, record.output_path)

    def _existing_artifact(self, project_id: str, relative: str | None) -> Path:
        if not relative:
            raise NotFound("Artifact", "(none)")
        path = self.store.resolve(project_id, relative)
        if not path.is_file():
            raise NotFound("Artifact", relative)
        return path


def _sha256_bytes(data: bytes) -> str:
    import hashlib

    return hashlib.sha256(data).hexdigest()


def _valid_id(value: str | None) -> bool:
    import re

    return bool(value and re.fullmatch(r"comp_[0-9a-f]{10}", value))


def _fingerprint_of(project: Project, clip_id: str) -> str:
    return clip_fingerprint(bd.find_clip(project, clip_id))


def _model_for(selected: str, plan: dict[str, Any], mock: bool) -> str | None:
    if mock and selected in {"runway", "veo"}:
        return "mock"
    if selected == "runway":
        return app_config.RUNWAY_MODEL
    if selected == "veo":
        return app_config.VEO_MODEL
    return None


def _validation_summary(
    validation: dict[str, Any] | None, requires_review: bool
) -> dict[str, Any] | None:
    if validation is None:
        return None
    findings = validation.get("findings") or []
    latest = validation.get("latest_validation_id")
    current = [
        f for f in findings
        if isinstance(f, dict) and f.get("validation_id") == latest
    ]
    return {
        "status": validation.get("status"),
        "mode": validation.get("mode"),
        "finding_count": len(current),
        "findings": [
            {
                "severity": f.get("severity"),
                "message": f.get("message") or f.get("description"),
                "review_status": f.get("review_status"),
            }
            for f in current[:20]
        ],
        "requires_review": requires_review,
    }
