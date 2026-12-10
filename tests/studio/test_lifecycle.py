import threading
from pathlib import Path

import pytest

from app.studio.errors import StudioError
from app.studio.models import GenerationStatus
from app.studio.service import StudioConfig, StudioService
from app.studio.mock_providers import MockVideoProvider
from tests.studio.conftest import new_studio, wait_idle


def _video(svc, studio, clip_index, gen_index=-1) -> Path:
    gen = studio.clip(clip_index)["generations"][gen_index]
    return svc.store.resolve(studio.pid, svc.store.load(studio.pid).clips[clip_index]
                             .generations[gen_index].output_path)


def test_generation_produces_real_artifact_and_waits_for_review(service):
    studio = new_studio(service, "ancient_rome")
    assert studio.clip(0)["status"] == "pending"
    studio.upload_reference(0)
    clip = studio.generate(0)
    gen = clip["generations"][-1]
    assert clip["status"] == "generated" and gen["status"] == "completed"
    assert gen["mock"] is True and "MOCK" in gen["provider_label"]
    assert gen["artifact_available"] and _video(service, studio, 0).stat().st_size > 0
    assert gen["media"]["frame_count"] == 96 and gen["media"]["width"] == 1280
    assert gen["approval_status"] == "pending" and gen["approvable"] is True
    assert gen["first_frame_source"] == "reference_upload"
    assert gen["workflow_id"].startswith("workflow_")
    # unapproved clips do not count as completed production units
    assert studio.view["compile"]["ready"] is False


def test_image_prompt_limits_only_apply_when_an_image_provider_makes_the_first_frame(service):
    studio = new_studio(service, "ancient_rome")
    long_state = (
        "The north stall displays woven cloth beside amphorae of oil while "
        + ", ".join(f"basket number {n} holds {n + 2} ripe figs and olives" for n in range(12))
        + " all arranged along the paved forum edge"
    )
    for index in (0, 1):
        service.update_clip(studio.pid, studio.clip(index)["clip_id"],
                            {"continuity": {"required_start_state": long_state}})
        studio.clip(index)
    # first clip would need an image provider: the existing prompt limit still protects it
    with pytest.raises(StudioError) as caught:
        service.generate(studio.pid, studio.clip(0)["clip_id"])
    assert caught.value.code == "generation_blocked" and "prompt" in caught.value.message.lower()
    # with a supplied first frame the image prompt is never used, so it cannot block
    studio.upload_reference(0)
    studio.generate(0)
    assert studio.clip(0)["generations"][-1]["status"] == "completed"
    studio.approve_latest(0)
    studio.generate(1)  # continuity frame from clip 1
    assert studio.clip(1)["generations"][-1]["status"] == "completed"


def test_sequential_flow_gates_next_clip_until_approval(service):
    studio = new_studio(service, "ancient_rome")
    clip2 = studio.clip(1)
    assert clip2["can_generate"]["allowed"] is False
    with pytest.raises(StudioError) as caught:
        service.generate(studio.pid, clip2["clip_id"])
    assert caught.value.code == "generation_not_allowed"
    studio.upload_reference(0)
    studio.generate(0)
    assert studio.clip(1)["can_generate"]["allowed"] is False  # generated, not approved
    studio.approve_latest(0)
    assert studio.clip(0)["status"] == "approved"
    assert studio.clip(1)["can_generate"]["allowed"] is True
    second = studio.generate(1)
    gen = second["generations"][-1]
    assert gen["first_frame_source"] == "continuity_previous_clip"
    assert gen["continuity_source_generation_id"] == studio.clip(0)["approved_generation_id"]


def test_reject_does_not_advance_and_regeneration_keeps_versions(service):
    studio = new_studio(service, "ancient_rome")
    studio.upload_reference(0)
    studio.generate(0)
    first = studio.clip(0)["generations"][0]
    first_file = _video(service, studio, 0, 0)
    first_bytes = first_file.read_bytes()
    service.reject(studio.pid, studio.clip(0)["clip_id"], first["generation_id"], "too dark")
    clip = studio.clip(0)
    assert clip["status"] == "needs_changes" and "too dark" in clip["status_reason"]
    assert studio.clip(1)["can_generate"]["allowed"] is False  # rejected clip blocks the next

    # The motion prompt follows the action (visuals come from the reference image).
    service.update_clip(studio.pid, clip["clip_id"], {"action": "Merchants close their stalls"})
    studio.generate(0)
    clip = studio.clip(0)
    assert [g["number"] for g in clip["generations"]] == [1, 2]
    assert clip["generations"][0]["approval_status"] == "rejected"
    assert clip["generations"][0]["stale"] is True
    assert first_file.read_bytes() == first_bytes  # previous artifact untouched
    assert _video(service, studio, 0, 1) != first_file
    assert clip["generations"][1]["prompt"] != first["prompt"]
    assert clip["generations"][0]["prompt"] == first["prompt"]  # history keeps its own prompt


def test_approved_clip_regeneration_needs_confirmation_and_withdraws_approval(service):
    studio = new_studio(service, "ancient_rome")
    studio.upload_reference(0)
    studio.generate(0)
    studio.approve_latest(0)
    cid = studio.clip(0)["clip_id"]
    with pytest.raises(StudioError) as caught:
        service.generate(studio.pid, cid)
    assert caught.value.code == "reopen_required"
    service.generate(studio.pid, cid, confirm_reopen=True)
    wait_idle(service, studio.pid)
    clip = studio.clip(0)
    assert clip["status"] == "generated" and clip["approved_generation_id"] is None
    old, new = clip["generations"]
    assert old["approval_status"] == "invalidated" and old["artifact_available"]
    assert new["approval_status"] == "pending"


def test_edit_after_approval_invalidates_and_flags_downstream(service):
    studio = new_studio(service, "bakery")
    studio.upload_reference(0)
    studio.generate(0)
    studio.approve_latest(0)
    studio.generate(1)
    studio.approve_latest(1)
    cid = studio.clip(0)["clip_id"]
    gen_id = studio.clip(0)["generations"][0]["generation_id"]
    result = service.update_clip(studio.pid, cid, {"duration_seconds": 5})["result"]
    assert result["approval_invalidated"] is True
    clip = studio.clip(0)
    assert clip["status"] == "needs_changes" and clip["approved_generation_id"] is None
    assert clip["generations"][0]["approval_status"] == "invalidated"
    flagged = studio.view["clips"][1]
    assert flagged["needs_review"] and flagged["flags"][0]["code"] == "timeline_shifted"
    assert studio.clip(1)["status"] == "approved"  # downstream stays approved but flagged
    with pytest.raises(StudioError) as caught:  # stale result can't be approved
        service.approve(studio.pid, cid, gen_id)
    assert caught.value.code == "stale_generation"
    assert studio.view["compile"]["ready"] is False


def test_backend_change_after_approval_invalidates(service):
    studio = new_studio(service, "ancient_rome")
    studio.upload_reference(0)
    studio.generate(0)
    studio.approve_latest(0)
    result = service.set_backend(
        studio.pid, studio.clip(0)["clip_id"], "manual", "runway", model_id="seedance2_fast"
    )["result"]
    assert result["approval_invalidated"] is True and studio.clip(0)["status"] == "needs_changes"


def test_cannot_approve_without_a_generated_version(service):
    studio = new_studio(service, "ancient_rome")
    with pytest.raises(StudioError) as caught:
        service.approve(studio.pid, studio.clip(0)["clip_id"], "gen_nonexistent")
    assert caught.value.status == 404


def test_failure_is_recorded_preserves_prior_versions_and_retry_works(service, monkeypatch):
    studio = new_studio(service, "ancient_rome")
    studio.upload_reference(0)
    studio.generate(0)
    ok_file = _video(service, studio, 0, 0)

    real_generate = MockVideoProvider.generate_video

    def boom(self, **kwargs):
        raise RuntimeError("provider exploded")

    monkeypatch.setattr(MockVideoProvider, "generate_video", boom)
    cid = studio.clip(0)["clip_id"]
    service.reject(studio.pid, cid, studio.clip(0)["generations"][0]["generation_id"], "redo")
    studio.generate(0, confirm_repeat=True)  # unchanged inputs: explicit retry
    clip = studio.clip(0)
    failed = clip["generations"][-1]
    assert clip["status"] == "failed"
    assert failed["status"] == "failed" and "provider exploded" in failed["error"]
    assert clip["generations"][0]["artifact_available"] and ok_file.is_file()
    assert failed["approvable"] is False and failed["resumable"] is False

    monkeypatch.setattr(MockVideoProvider, "generate_video", real_generate)
    studio.generate(0, confirm_repeat=True)  # retry as a new version
    clip = studio.clip(0)
    assert clip["status"] == "generated" and clip["generations"][-1]["number"] == 3
    with pytest.raises(StudioError):  # failed attempts can't be approved
        service.approve(studio.pid, cid, failed["generation_id"])


def test_resume_is_offered_only_when_the_pipeline_can_safely_resume(service, monkeypatch):
    studio = new_studio(service, "ancient_rome")
    studio.upload_reference(0)
    monkeypatch.setattr(
        MockVideoProvider, "generate_video",
        lambda self, **kw: (_ for _ in ()).throw(RuntimeError("transient outage")),
    )
    studio.generate(0)
    failed = studio.clip(0)["generations"][0]
    cid = studio.clip(0)["clip_id"]
    assert failed["status"] == "failed" and failed["resumable"] is False
    with pytest.raises(StudioError) as caught:  # the pipeline would refuse to repeat partial work
        service.resume_generation(studio.pid, cid, failed["generation_id"])
    assert caught.value.code == "not_resumable"
    assert studio.clip(0)["generations"][0]["status"] == "failed"  # unchanged

    # a submitted provider task makes the attempt resumable (no new request needed)
    gen_dir = service.store.resolve(studio.pid, f"clips/{cid}/generations/{failed['generation_id']}")
    run_dir = next(gen_dir.glob("run_*"))
    (run_dir / "scene_001.runway-task.json").write_text('{"status": "submitted", "task_id": "t1"}')
    assert studio.clip(0)["generations"][0]["resumable"] is True


def test_duplicate_requests_and_concurrent_jobs_are_prevented(service, monkeypatch):
    studio = new_studio(service, "ancient_rome")
    studio.upload_reference(0)
    gate = threading.Event()
    real_run = service.engine.run

    def slow_run(request):
        gate.wait(30)
        return real_run(request)

    monkeypatch.setattr(service.engine, "run", slow_run)
    cid = studio.clip(0)["clip_id"]
    first = service.generate(studio.pid, cid, request_id="abc123")
    again = service.generate(studio.pid, cid, request_id="abc123")  # browser retry
    assert first["generation_id"] == again["generation_id"]
    with pytest.raises(StudioError) as caught:  # a different click while running
        service.generate(studio.pid, cid, request_id="other")
    assert caught.value.code == "generation_not_allowed"
    assert studio.clip(0)["status"] == "generating"
    assert len(studio.clip(0)["generations"]) == 1
    with pytest.raises(StudioError):
        service.update_clip(studio.pid, cid, {"action": "edit while running"})
    gate.set()
    wait_idle(service, studio.pid)
    assert studio.clip(0)["status"] == "generated"


def test_restart_marks_running_jobs_interrupted_and_keeps_state(tmp_path, mocked):
    home = tmp_path / "studio"
    svc = StudioService(StudioConfig(home=home, mock_providers=True))
    studio = new_studio(svc, "ancient_rome")
    studio.upload_reference(0)
    studio.generate(0)
    studio.approve_latest(0)
    pid = studio.pid
    # simulate a crash while the second clip was running
    with svc.store.locked(pid) as project:
        from app.studio.lifecycle import clip_fingerprint
        from app.studio.models import Generation

        clip = project.clips[1]
        clip.generations.append(
            Generation(generation_id="gen_crashed01", number=1, backend="runway",
                       status=GenerationStatus.RUNNING, created_at="2026-01-01T00:00:00+00:00",
                       clip_fingerprint=clip_fingerprint(clip))
        )
    svc.shutdown(wait=True)
    revived = StudioService(StudioConfig(home=home, mock_providers=True))
    view = revived.get_project(pid)
    assert view["clips"][0]["status"] == "approved"  # earlier progress survived
    crashed = view["clips"][1]["generations"][0]
    assert crashed["status"] == "interrupted" and "stopped" in crashed["error"]
    assert view["clips"][1]["status"] == "failed" and view["active_job"] is None
    revived.shutdown(wait=True)


def test_clip_with_its_own_first_frame_can_generate_before_earlier_clips(service):
    """A keyframe-anchored clip does not use an earlier clip's output."""
    studio = new_studio(service, "ancient_rome")
    assert studio.clip(1)["can_generate"]["allowed"] is False
    studio.upload_reference(1)
    assert studio.clip(1)["can_generate"] == {"allowed": True, "reason": ""}
    result = studio.generate(1)
    generation = result["generations"][-1]
    assert generation["status"] == "completed"
    assert generation["first_frame_source"] == "reference_upload"
    assert studio.clip(0)["status"] != "approved"
    assert studio.view["compile"]["ready"] is False  # compiling still needs every clip
