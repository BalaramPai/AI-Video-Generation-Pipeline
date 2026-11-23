"""Generic spending and continuity safeguards (mock providers only)."""
from __future__ import annotations

import json
import threading

import pytest

from app.studio.errors import StudioError
from app.studio.lint import inherited_start_state_findings
from app.studio.storyboard_service import validate_upload
from tests.studio.conftest import make_storyboard, new_studio, to_bytes, wait_idle


def two_stage_storyboard(copy_ending: bool) -> dict:
    """Two scenes with different subjects (any domain would do)."""
    document = make_storyboard("rocket_ad", durations=[4, 4])
    document["props"].append({"id": "stand", "name": "Display stand", "description": "A plinth"})
    document["scenes"][1]["prop_ids"] = ["stand"]
    if not copy_ending:
        document["scenes"][1]["continuity"]["required_start_state"] = "The empty plinth waits under soft light."
    return document


def test_lint_flags_copied_ending_only_when_subjects_change():
    copied = two_stage_storyboard(copy_ending=True)
    findings = inherited_start_state_findings(copied["scenes"])
    assert [f["scene_id"] for f in findings] == ["s2"]
    # same subjects continuing: copying the ending is correct and not flagged
    assert inherited_start_state_findings(make_storyboard("bakery")["scenes"]) == []
    # a scene-specific start state is not flagged
    assert inherited_start_state_findings(two_stage_storyboard(False)["scenes"]) == []


def test_report_shows_lint_and_treats_expected_differences_as_info():
    _, report = validate_upload(to_bytes(two_stage_storyboard(copy_ending=True)))
    assert report["valid"] and any(
        w["code"] == "start_state_describes_previous_scene" for w in report["warnings"]
    )
    _, report = validate_upload(to_bytes(two_stage_storyboard(copy_ending=False)))
    differs = [w for w in report["warnings"] if w["code"] == "continuity_text_differs"]
    assert differs and differs[0]["severity"] == "info"


def test_reference_card_carries_the_warning(service):
    project = service.create_project("p")
    service.upload_storyboard(project["project_id"], to_bytes(two_stage_storyboard(True)), "p.json")
    slots = service.references.prepare(project["project_id"])["references"]["slots"]
    warned = [s["label"] for s in slots if s["warnings"]]
    assert warned == ["Clip 2 — first frame"]


def test_bulk_generation_defaults_to_required_references(service):
    studio = new_studio(service, "bakery")
    view = service.references.prepare(studio.pid)["references"]
    required = [s for s in view["slots"] if s["required"]]
    optional = [s for s in view["slots"] if not s["required"]]
    assert required and optional
    queued = service.references.generate(studio.pid, None)["queued"]
    assert {q["slot_id"] for q in queued} == {s["slot_id"] for s in required}
    wait_idle(service, studio.pid)
    more = service.references.generate(studio.pid, None, include_optional=True)["queued"]
    assert {q["slot_id"] for q in more} == {s["slot_id"] for s in optional}
    wait_idle(service, studio.pid)


def test_queued_reference_can_be_cancelled_before_sending(service, monkeypatch):
    import app.studio.mock_providers as mock_providers

    calls = []
    real = mock_providers.write_mock_image
    monkeypatch.setattr(mock_providers, "write_mock_image", lambda *a, **k: calls.append(1) or real(*a, **k))
    studio = new_studio(service, "bakery")
    service.references.prepare(studio.pid)
    gate = threading.Event()
    service._executor.submit(gate.wait, 30)  # occupy the single worker
    target = [s for s in service.references.view(studio.pid)["slots"] if s["required"]][0]["slot_id"]
    version = service.references.generate(studio.pid, [target])["queued"][0]["version_id"]
    service.references.cancel(studio.pid, target, version)
    gate.set()
    wait_idle(service, studio.pid)
    final = next(s for s in service.references.view(studio.pid)["slots"] if s["slot_id"] == target)
    assert final["versions"][0]["status"] == "cancelled" and final["versions"][0]["image_url"] is None
    assert calls == []
    with pytest.raises(StudioError) as error:
        service.references.cancel(studio.pid, target, version)
    assert error.value.code == "not_queued"


def test_regenerating_unchanged_rejected_clip_needs_confirmation(service):
    studio = new_studio(service, "bakery")
    first = studio.generate(0)
    service.reject(studio.pid, first["clip_id"], first["generations"][0]["generation_id"], "wrong motion")
    with pytest.raises(StudioError) as error:
        service.generate(studio.pid, first["clip_id"])
    assert error.value.code == "repeat_of_rejected" and error.value.details["rejected_versions"] == [1]
    assert len(studio.clip(0)["generations"]) == 1  # nothing was queued
    service.generate(studio.pid, first["clip_id"], confirm_repeat=True)
    wait_idle(service, studio.pid)
    assert len(studio.clip(0)["generations"]) == 2


def test_changed_inputs_do_not_trigger_the_repeat_guard(service):
    studio = new_studio(service, "bakery")
    first = studio.generate(0)
    service.reject(studio.pid, first["clip_id"], first["generations"][0]["generation_id"], "")
    service.update_clip(studio.pid, first["clip_id"], {"action": "Flour is sifted slowly"})
    service.generate(studio.pid, first["clip_id"])
    wait_idle(service, studio.pid)
    assert len(studio.clip(0)["generations"]) == 2
