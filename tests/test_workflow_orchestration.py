import json
from pathlib import Path

import pytest

from app.assets.registry import AssetRegistry
from app.storyboard.io import load_storyboard_file
from app.storyboard.models import Camera, Continuity
from app.video.backends.base import BackendCapabilities
from app.video.backends.registry import BackendRegistry
from app.video.pipeline import CompositionApprovalRequired
from app.video.scene_spec import SceneLayer, SceneSpecification, compile_scene
from app.workflow.budget import (
    BudgetLimitExceeded,
    BudgetManager,
    BudgetPolicy,
)
from app.workflow.models import WorkflowStatus
from app.workflow.orchestrator import WorkflowCoordinator
from app.workflow.state import (
    save_workflow_state,
    transition_scene,
    transition_workflow,
)
import app.workflow.orchestrator as workflow_orchestrator
from tests.genre_fixtures import genre_storyboard


def _workflow_storyboard():
    storyboard = genre_storyboard("motion_graphics")
    storyboard.scenes[0].camera.movement = "Static camera"
    second = storyboard.scenes[0].model_copy(deep=True)
    second.id = "SECOND"
    second.previous_scene_id = "OPENING"
    second.continuity = Continuity(
        previous_scene_id="OPENING",
        character_state="The chart remains visible.",
        environment_state="The studio lighting is unchanged.",
        required_start_state="The bars remain raised.",
        ending_state="The chart settles.",
    )
    second.camera = Camera(
        shot_type="Wide shot",
        angle="Eye-level",
        movement="Static",
    )
    storyboard.scenes.append(second)
    storyboard.project.duration_seconds = 10
    storyboard.genre_config["scene_planning"] = {
        "OPENING": {"backend": "ffmpeg"},
        "SECOND": {"backend": "ffmpeg"},
    }
    return storyboard


def _offline_registry():
    return BackendRegistry(
        [
            BackendCapabilities(
                backend_id="ffmpeg",
                backend_type="video",
                features=frozenset(
                    {"video.render", "video.local_fallback"}
                ),
                supported_output_formats=(".mp4",),
            )
        ]
    )


def _ready_workflow(monkeypatch, tmp_path):
    registry = _offline_registry()
    monkeypatch.setattr(workflow_orchestrator, "VIDEO_PROVIDER", "ffmpeg")
    monkeypatch.setattr(workflow_orchestrator, "get_ffmpeg", lambda: "ffmpeg")
    monkeypatch.setattr(workflow_orchestrator, "get_ffprobe", lambda: "ffprobe")
    coordinator = WorkflowCoordinator(
        tmp_path / "outputs",
        registry=AssetRegistry(tmp_path / "registry.json"),
        backend_registry_factory=lambda **_: registry,
    )
    state = coordinator.plan(
        _workflow_storyboard(),
        auto_approve_plan=True,
    )
    return coordinator, state


def test_workflow_plan_is_offline_and_rejection_is_terminal(
    monkeypatch,
    tmp_path,
):
    registry = _offline_registry()
    monkeypatch.setattr(workflow_orchestrator, "VIDEO_PROVIDER", "ffmpeg")
    monkeypatch.setattr(workflow_orchestrator, "get_ffmpeg", lambda: "ffmpeg")
    monkeypatch.setattr(workflow_orchestrator, "get_ffprobe", lambda: "ffprobe")
    coordinator = WorkflowCoordinator(
        tmp_path / "outputs",
        registry=AssetRegistry(tmp_path / "registry.json"),
        backend_registry_factory=lambda **_: registry,
    )
    state = coordinator.plan(_workflow_storyboard())

    assert state.status == WorkflowStatus.AWAITING_APPROVAL
    assert [event.status for event in state.history] == [
        WorkflowStatus.CREATED,
        WorkflowStatus.PLANNING,
        WorkflowStatus.AWAITING_APPROVAL,
    ]
    assert state.plan.connectivity_checks["provider_connectivity"] == (
        "not_performed"
    )
    assert state.plan.connectivity_checks["paid_provider_requests"] == (
        "not_performed"
    )

    rejected = coordinator.approve_plan(
        state.workflow_id,
        reviewer="reviewer",
        reason="The selected route is not approved.",
        approve=False,
    )
    assert rejected.status == WorkflowStatus.FAILED
    with pytest.raises(ValueError, match="rejected"):
        coordinator.execute(state.workflow_id)


def test_workflow_plan_reports_layer_routes_without_provider_calls(
    monkeypatch,
    tmp_path,
):
    storyboard = _workflow_storyboard()
    scene = storyboard.scenes[0]
    original = compile_scene(storyboard, scene)
    base_path = tmp_path / "synthetic-base.mp4"
    overlay_path = tmp_path / "overlay.png"
    base_path.write_bytes(b"local input")
    overlay_path.write_bytes(b"local overlay")
    specification = SceneSpecification.model_validate(
        original.model_dump(mode="python")
        | {
            "layers": [
                SceneLayer(
                    layer_id="base",
                    layer_type="video",
                    role="base",
                    source_uri=str(base_path),
                ),
                SceneLayer(
                    layer_id="transparent-overlay",
                    layer_type="image",
                    role="overlay",
                    source_uri=str(overlay_path),
                    dependencies=["base"],
                ),
            ]
        }
    )
    storyboard.genre_config["scene_planning"][scene.id].update(
        {"scene_specification": specification.model_dump(mode="json")}
    )
    registry = BackendRegistry(
        [
            BackendCapabilities(
                backend_id="ffmpeg",
                backend_type="video",
                features=frozenset(
                    {
                        "video.render",
                        "media.local_input",
                        "video.alpha_composite",
                    }
                ),
                supported_output_formats=(".mp4",),
            ),
            BackendCapabilities(
                backend_id="blender",
                backend_type="video",
                features=frozenset(
                    {
                        "video.render",
                        "animation.keyframes",
                        "render.alpha_video",
                    }
                ),
                supported_output_formats=(".mov",),
                available=True,
            ),
        ]
    )
    monkeypatch.setattr(workflow_orchestrator, "VIDEO_PROVIDER", "ffmpeg")
    monkeypatch.setattr(workflow_orchestrator, "get_ffmpeg", lambda: "ffmpeg")
    monkeypatch.setattr(workflow_orchestrator, "get_ffprobe", lambda: "ffprobe")
    coordinator = WorkflowCoordinator(
        tmp_path / "outputs",
        registry=AssetRegistry(tmp_path / "registry.json"),
        backend_registry_factory=lambda **_: registry,
    )

    state = coordinator.plan(
        storyboard,
        auto_approve_plan=True,
    )

    scene_plan = next(
        item for item in state.plan.scenes if item.scene_id == scene.id
    )
    assert state.status == WorkflowStatus.READY, [
        issue.model_dump() for issue in state.plan.preflight_issues
    ]
    assert [(item.layer_id, item.backend_id) for item in scene_plan.layers] == [
        ("base", "ffmpeg"),
        ("transparent-overlay", "ffmpeg"),
    ]
    assert scene_plan.backend_reason
    image_generation = scene_plan.production_requirements["image_generation"]
    assert image_generation["required"] is False
    assert image_generation["provider"] is None
    assert image_generation["input_mode"] == "local_media"
    assert image_generation["cost_estimate"]["status"] == "not_applicable"
    assert scene_plan.production_requirements["hybrid_composition"]["required"]
    assert scene_plan.cost_estimate["status"] == (
        "provider_credits_not_applicable"
    )
    assert any(
        issue.code == "action_timing_unspecified"
        for issue in scene_plan.issues
    )
    assert any(
        issue.code == "action_timing_unspecified"
        and issue.action_id is not None
        for issue in state.plan.preflight_issues
    )
    assert state.plan.connectivity_checks["paid_provider_requests"] == (
        "not_performed"
    )


def test_workflow_blocks_capability_group_composition_before_execution(
    monkeypatch,
    tmp_path,
):
    storyboard = _workflow_storyboard()
    storyboard.genre_config["scene_planning"]["OPENING"][
        "capability_groups"
    ] = {
        "precision_render": {
            "required_capabilities": [
                "geometry.3d",
                "geometry.deterministic",
            ],
            "backend_type": "video",
        }
    }
    registry = BackendRegistry(
        [
            BackendCapabilities(
                backend_id="ffmpeg",
                backend_type="video",
                features=frozenset({"video.render", "video.local_fallback"}),
                supported_output_formats=(".mp4",),
            ),
            BackendCapabilities(
                backend_id="blender",
                backend_type="video",
                features=frozenset(
                    {
                        "video.render",
                        "geometry.3d",
                        "geometry.deterministic",
                    }
                ),
                supported_output_formats=(".mp4",),
            ),
        ]
    )
    monkeypatch.setattr(workflow_orchestrator, "VIDEO_PROVIDER", "ffmpeg")
    monkeypatch.setattr(workflow_orchestrator, "get_ffmpeg", lambda: "ffmpeg")
    monkeypatch.setattr(workflow_orchestrator, "get_ffprobe", lambda: "ffprobe")
    coordinator = WorkflowCoordinator(
        tmp_path / "outputs",
        registry=AssetRegistry(tmp_path / "registry.json"),
        backend_registry_factory=lambda **_: registry,
    )

    state = coordinator.plan(storyboard, auto_approve_plan=True)

    scene_plan = next(
        item for item in state.plan.scenes if item.scene_id == "OPENING"
    )
    issue = next(
        item
        for item in state.plan.preflight_issues
        if item.code == "unsupported_composite_backend_plan"
    )
    assert state.status == WorkflowStatus.FAILED
    assert not state.plan.can_execute
    assert scene_plan.auxiliary_routes["precision_render"]["backend_id"] == (
        "blender"
    )
    assert issue.severity == "error"
    assert "explicit Scene IR layers" in issue.message
    assert issue.unsupported_requirements == [
        "executable_layer_specifications"
    ]
    assert state.plan.connectivity_checks["paid_provider_requests"] == (
        "not_performed"
    )


def test_solar_system_workflow_preflight_accepts_custom_genre_and_camera_path(
    monkeypatch,
    tmp_path,
):
    storyboard = load_storyboard_file(
        Path(__file__).resolve().parents[1]
        / "storyboards"
        / "generic_solar_system_test.json"
    )
    registry = BackendRegistry(
        [
            BackendCapabilities(
                backend_id="runway",
                backend_type="video",
                features=frozenset(
                    {
                        "video.render",
                        "video.image_to_video",
                        "reference.first_frame",
                        "camera.prompted_motion",
                    }
                ),
                supported_output_formats=(".mp4",),
            ),
            BackendCapabilities(
                backend_id="blender",
                backend_type="video",
                features=frozenset(
                    {
                        "video.render",
                        "geometry.3d",
                        "geometry.deterministic",
                        "animation.keyframes",
                        "camera.animation",
                        "render.alpha_video",
                    }
                ),
                supported_output_formats=(".mp4", ".mov"),
            ),
        ]
    )
    monkeypatch.setattr(workflow_orchestrator, "VIDEO_PROVIDER", "runway")
    monkeypatch.setattr(workflow_orchestrator, "get_ffmpeg", lambda: "ffmpeg")
    monkeypatch.setattr(workflow_orchestrator, "get_ffprobe", lambda: "ffprobe")
    coordinator = WorkflowCoordinator(
        tmp_path / "outputs",
        registry=AssetRegistry(tmp_path / "registry.json"),
        backend_registry_factory=lambda **_: registry,
    )

    state = coordinator.plan(
        storyboard,
        auto_approve_plan=True,
    )

    assert state.status == WorkflowStatus.READY, [
        issue.model_dump() for issue in state.plan.preflight_issues
    ]
    assert state.plan.can_execute
    scene_plan = next(
        item
        for item in state.plan.scenes
        if item.scene_id == "scene_002"
    )
    assert scene_plan.backend_id == "blender"
    assert "camera.animation" in scene_plan.required_capabilities
    assert state.plan.connectivity_checks["paid_provider_requests"] == (
        "not_performed"
    )


def test_missing_backend_blocks_workflow_before_execution(
    monkeypatch,
    tmp_path,
):
    monkeypatch.setattr(workflow_orchestrator, "VIDEO_PROVIDER", "missing")
    monkeypatch.setattr(workflow_orchestrator, "get_ffmpeg", lambda: "ffmpeg")
    monkeypatch.setattr(workflow_orchestrator, "get_ffprobe", lambda: "ffprobe")
    coordinator = WorkflowCoordinator(
        tmp_path / "outputs",
        registry=AssetRegistry(tmp_path / "registry.json"),
        backend_registry_factory=lambda **_: BackendRegistry([]),
    )

    state = coordinator.plan(_workflow_storyboard())

    assert state.status == WorkflowStatus.FAILED
    assert any(
        issue.code == "planning_failed"
        for issue in state.plan.preflight_issues
    )
    with pytest.raises(ValueError, match="blocking preflight"):
        coordinator.execute(state.workflow_id)


def test_blender_dry_run_blocks_scene_ir_without_explicit_geometry(
    monkeypatch,
    tmp_path,
):
    registry = BackendRegistry(
        [
            BackendCapabilities(
                backend_id="blender",
                backend_type="video",
                features=frozenset({"video.render"}),
                supported_output_formats=(".mp4",),
            )
        ]
    )
    storyboard = _workflow_storyboard()
    storyboard.genre_config["scene_planning"] = {
        scene.id: {"backend": "blender"}
        for scene in storyboard.scenes
    }
    monkeypatch.setattr(workflow_orchestrator, "VIDEO_PROVIDER", "ffmpeg")
    monkeypatch.setattr(workflow_orchestrator, "get_ffmpeg", lambda: "ffmpeg")
    monkeypatch.setattr(workflow_orchestrator, "get_ffprobe", lambda: "ffprobe")
    coordinator = WorkflowCoordinator(
        tmp_path / "outputs",
        registry=AssetRegistry(tmp_path / "registry.json"),
        backend_registry_factory=lambda **_: registry,
    )

    state = coordinator.plan(storyboard)

    assert state.status == WorkflowStatus.FAILED
    assert any(
        issue.code == "blender_scene_spec_incomplete"
        for issue in state.plan.preflight_issues
    )


def test_invalid_validation_mode_is_rejected_without_creating_workflow(
    tmp_path,
):
    output_root = tmp_path / "outputs"
    coordinator = WorkflowCoordinator(
        output_root,
        registry=AssetRegistry(tmp_path / "registry.json"),
    )

    with pytest.raises(ValueError, match="validation mode"):
        coordinator.plan(
            _workflow_storyboard(),
            policy={"validation_mode": "unknown"},
        )

    assert not output_root.exists()


def test_failed_scene_is_never_recorded_as_completed(
    monkeypatch,
    tmp_path,
):
    coordinator, state = _ready_workflow(monkeypatch, tmp_path)

    def fail_before_generation(*_args, **kwargs):
        kwargs["workflow_checkpoint"]("scene_started", "OPENING")
        raise RuntimeError("mock backend failure")

    monkeypatch.setattr(
        workflow_orchestrator,
        "generate_video_from_storyboard",
        fail_before_generation,
    )
    with pytest.raises(RuntimeError, match="mock backend failure"):
        coordinator.execute(state.workflow_id)

    failed = coordinator.load(state.workflow_id)
    assert failed.status == WorkflowStatus.FAILED
    assert failed.scene_states["OPENING"].value == "FAILED"
    assert all(
        status.value != "COMPLETED"
        for status in failed.scene_states.values()
    )


def test_resume_before_first_attempt_keeps_planned_run_identity(
    monkeypatch,
    tmp_path,
):
    coordinator, state = _ready_workflow(monkeypatch, tmp_path)
    observed = {}

    def finish_first_attempt(storyboard, **kwargs):
        observed["run_id"] = kwargs["run_id"]
        observed["resume_run_dir"] = kwargs["resume_run_dir"]
        run_directory = Path(kwargs["output_dir"]) / kwargs["run_id"]
        run_directory.mkdir(parents=True)
        scene_records = {}
        for scene in storyboard.scenes:
            kwargs["workflow_checkpoint"]("scene_started", scene.id)
            kwargs["workflow_checkpoint"]("scene_completed", scene.id)
            scene_records[scene.id] = {
                "status": "completed",
                "provider": "ffmpeg",
            }
        kwargs["workflow_checkpoint"]("validation_started", None)
        kwargs["workflow_checkpoint"]("composition_started", None)
        final_video = run_directory / "final_video.mp4"
        final_video.write_bytes(b"mock final output")
        (run_directory / "generation_manifest.json").write_text(
            json.dumps(
                {
                    "run_id": kwargs["run_id"],
                    "scenes": scene_records,
                    "final_composition": {"path": str(final_video)},
                }
            ),
            encoding="utf-8",
        )
        return final_video

    monkeypatch.setattr(
        workflow_orchestrator,
        "generate_video_from_storyboard",
        finish_first_attempt,
    )
    output = coordinator.execute(state.workflow_id, resume=True)

    assert observed == {
        "run_id": state.run_id,
        "resume_run_dir": None,
    }
    assert output.name == "final_video.mp4"
    assert coordinator.load(state.workflow_id).status == WorkflowStatus.COMPLETED


def test_pending_validation_cannot_be_auto_approved_before_composition(
    monkeypatch,
    tmp_path,
):
    coordinator, state = _ready_workflow(monkeypatch, tmp_path)

    def pause_for_validation(_storyboard, **kwargs):
        run_directory = Path(kwargs["output_dir"]) / kwargs["run_id"]
        run_directory.mkdir(parents=True)
        manifest_path = run_directory / "generation_manifest.json"
        manifest_path.write_text(
            json.dumps(
                {
                    "run_id": kwargs["run_id"],
                    "scenes": {
                        "OPENING": {
                            "status": "completed",
                            "provider": "ffmpeg",
                        }
                    },
                    "final_composition": None,
                }
            ),
            encoding="utf-8",
        )
        kwargs["workflow_checkpoint"]("scene_started", "OPENING")
        kwargs["workflow_checkpoint"]("scene_completed", "OPENING")
        kwargs["workflow_checkpoint"]("validation_started", None)
        approved = kwargs["validation_approval_callback"](
            {
                "status": "requires_review",
                "latest_validation_id": "validation-1",
                "findings": [
                    {
                        "validation_id": "validation-1",
                        "review_status": "pending",
                    }
                ],
            }
        )
        assert not approved
        raise CompositionApprovalRequired("pending review")

    monkeypatch.setattr(
        workflow_orchestrator,
        "generate_video_from_storyboard",
        pause_for_validation,
    )
    with pytest.raises(CompositionApprovalRequired):
        coordinator.execute(
            state.workflow_id,
            auto_approve_validation=True,
        )

    review_state = coordinator.load(state.workflow_id)
    assert review_state.status == WorkflowStatus.REQUIRES_REVIEW
    assert review_state.scene_states["OPENING"].value == "REQUIRES_REVIEW"
    manifest = json.loads(
        (Path(review_state.run_directory) / "generation_manifest.json").read_text(
            encoding="utf-8"
        )
    )
    assert manifest["final_composition"] is None


def _workflow_waiting_for_validation(state):
    run_directory = Path(state.plan.run_directory)
    run_directory.mkdir(parents=True)
    state.run_directory = str(run_directory)
    transition_workflow(state, WorkflowStatus.EXECUTING)
    transition_workflow(state, WorkflowStatus.REQUIRES_REVIEW)
    transition_scene(state, "OPENING", workflow_orchestrator.SceneWorkflowStatus.EXECUTING)
    transition_scene(state, "OPENING", workflow_orchestrator.SceneWorkflowStatus.COMPLETED)
    transition_scene(
        state,
        "OPENING",
        workflow_orchestrator.SceneWorkflowStatus.REQUIRES_REVIEW,
    )
    (run_directory / "generation_manifest.json").write_text(
        json.dumps(
            {
                "run_id": state.run_id,
                "scenes": {
                    "OPENING": {
                        "status": "completed",
                        "provider": "ffmpeg",
                    }
                },
                "final_composition": {
                    "path": str(run_directory / "final.mp4"),
                },
            }
        ),
        encoding="utf-8",
    )
    save_workflow_state(state)
    return run_directory


def test_final_approval_completes_reviewed_workflow(monkeypatch, tmp_path):
    coordinator, state = _ready_workflow(monkeypatch, tmp_path)
    _workflow_waiting_for_validation(state)
    state.policy["require_final_approval"] = True
    save_workflow_state(state)

    approved = coordinator.approve_final(
        state.workflow_id,
        reviewer="reviewer",
        reason="Final video checked.",
    )

    assert approved.status == WorkflowStatus.COMPLETED
    assert approved.final_approval.status == "approved"


def test_validation_regeneration_request_updates_scene_state(
    monkeypatch,
    tmp_path,
):
    coordinator, state = _ready_workflow(monkeypatch, tmp_path)
    _workflow_waiting_for_validation(state)
    monkeypatch.setattr(
        workflow_orchestrator,
        "request_validation_regeneration",
        lambda *args, **kwargs: {"scene_id": "OPENING"},
    )

    coordinator.request_regeneration(
        state.workflow_id,
        "finding-1",
        reviewer="reviewer",
        reason="Correct the scene motion.",
    )

    updated = coordinator.load(state.workflow_id)
    assert updated.status == WorkflowStatus.REGENERATION_REQUESTED
    assert (
        updated.scene_states["OPENING"]
        == workflow_orchestrator.SceneWorkflowStatus.REGENERATION_REQUESTED
    )


def test_failed_selective_regeneration_is_persisted(
    monkeypatch,
    tmp_path,
):
    coordinator, state = _ready_workflow(monkeypatch, tmp_path)
    run_directory = _workflow_waiting_for_validation(
        state,
    )
    monkeypatch.setattr(
        workflow_orchestrator,
        "request_validation_regeneration",
        lambda *args, **kwargs: {"scene_id": "OPENING"},
    )
    coordinator.request_regeneration(
        state.workflow_id,
        "finding-1",
        reviewer="reviewer",
        reason="Correct the scene motion.",
    )

    def fail_regeneration(*args, **kwargs):
        raise RuntimeError("mock regeneration failure")

    import app.video.regeneration as regeneration

    monkeypatch.setattr(
        regeneration,
        "regenerate_scene_video",
        fail_regeneration,
    )
    with pytest.raises(RuntimeError, match="mock regeneration failure"):
        coordinator.regenerate_scene(state.workflow_id, "OPENING")

    failed = coordinator.load(state.workflow_id)
    assert failed.status == WorkflowStatus.FAILED
    assert (
        failed.scene_states["OPENING"]
        == workflow_orchestrator.SceneWorkflowStatus.FAILED
    )
    assert failed.error == "RuntimeError: mock regeneration failure"
    manifest = json.loads(
        (run_directory / "generation_manifest.json").read_text(
            encoding="utf-8"
        )
    )
    assert manifest["workflow"]["status"] == WorkflowStatus.FAILED.value


def test_budget_uses_provider_reported_scene_totals_and_unknowns():
    manifest = {
        "scenes": {
            "SCENE": {
                "provider": "runway",
                "video_versions": [
                    {
                        "version": 1,
                        "provider": "runway",
                        "provider_task_id": "task-1",
                        "estimated_cost_credits": 4,
                    }
                ],
                "active_video_version": 1,
            }
        }
    }
    policy = BudgetPolicy(
        run_limits={"runway:credits": 8},
        scene_limits={"SCENE": {"runway:credits": 5}},
    )
    budget = BudgetManager(manifest, policy)

    with pytest.raises(BudgetLimitExceeded, match="Scene SCENE"):
        budget.authorize_request(
            scene_id="SCENE",
            provider="runway",
            estimated_cost=2,
        )
    with pytest.raises(BudgetLimitExceeded, match="no pre-request cost estimate"):
        BudgetManager({}, BudgetPolicy(run_limits={"runway:credits": 10})).authorize_request(
            scene_id="NEXT",
            provider="runway",
        )


def test_budget_rejects_non_finite_limits():
    with pytest.raises(ValueError):
        BudgetPolicy(run_limits={"runway:credits": float("inf")})
