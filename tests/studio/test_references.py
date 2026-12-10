"""Image-first reference stage (mocked image providers only; no paid calls)."""
from __future__ import annotations

import json
import time

import pytest

import app.config as app_config
from app.studio.errors import StudioError
from app.studio.service import StudioConfig, StudioService
from app.studio.store import new_id
from tests.studio.conftest import (
    make_storyboard,
    new_studio,
    png_bytes,
    to_bytes,
    wait_idle,
)


def refs(studio):
    return studio.svc.references.view(studio.pid)


def slot(studio, role, index=0):
    return [s for s in refs(studio)["slots"] if s["role"] == role and not s["archived"]][index]


def character_storyboard() -> dict:
    """A character-driven story: one character in two scenes, one long scene."""
    document = make_storyboard("bakery", durations=[4, 8])
    document["project"]["title"] = "The lighthouse keeper"
    document["characters"] = [
        {
            "id": "keeper",
            "name": "Mara",
            "role": "lighthouse keeper",
            "appearance": {
                "age": 60,
                "hair": "short grey hair",
                "clothing": "yellow oilskin coat",
                "facial_features": "weathered face",
                "physical_description": "tall, lean woman",
                "eye_color": "green",
            },
        }
    ]
    for scene in document["scenes"]:
        scene["character_ids"] = ["keeper"]
        scene["continuity"]["character_state"] = "Mara in her yellow coat."
    document["scenes"][1]["continuity"]["ending_state"] = "The lamp is lit and Mara looks out to sea."
    return document


def test_prepare_plans_slots_without_generating(service):
    studio = new_studio(service, "bakery", durations=[7, 4, 4])
    result = service.references.prepare(studio.pid)
    view = result["references"]
    roles = [s["role"] for s in view["slots"]]
    assert roles.count("first_frame") == 3
    # every clip whose ending state differs from its start gets an end keyframe
    assert roles.count("end_state") == 3
    assert all(not s["required"] for s in view["slots"] if s["role"] == "end_state")
    subjects = {s["subject_type"]: s for s in view["slots"] if s["role"] == "subject"}
    assert set(subjects) == {"location", "prop"}  # both used by all three clips
    assert all(len(s["related_clip_ids"]) == 3 for s in subjects.values())
    assert all(not s["versions"] for s in view["slots"])
    assert view["status"]["state"] == "in_progress"
    assert view["status"]["required"] == 3
    assert not (service.store.project_dir(studio.pid) / "references").exists()


@pytest.mark.parametrize(
    "subject, expected_first_frames", [("ancient_rome", 2), ("rocket_ad", 3)]
)
def test_unrelated_subjects_plan_without_code_changes(service, subject, expected_first_frames):
    studio = new_studio(service, subject)
    view = service.references.prepare(studio.pid)["references"]
    assert sum(s["role"] == "first_frame" for s in view["slots"]) == expected_first_frames
    for item in view["slots"]:
        assert item["compiled_prompt"]["text"], item["compiled_prompt"]


def test_character_subject_prompt_uses_storyboard_appearance(service):
    project = service.create_project("lighthouse")
    service.upload_storyboard(project["project_id"], to_bytes(character_storyboard()), "l.json")
    view = service.references.prepare(project["project_id"])["references"]
    character = next(s for s in view["slots"] if s["subject_type"] == "character")
    assert character["label"] == "Character: Mara"
    assert "yellow oilskin coat" in character["compiled_prompt"]["text"]
    assert any(s["role"] == "end_state" for s in view["slots"])  # 8 s scene, state change


def test_generate_all_then_regenerate_keeps_history(service):
    studio = new_studio(service, "bakery")
    service.references.prepare(studio.pid)
    queued = service.references.generate(studio.pid, None, request_id="batch1", include_optional=True)
    assert len(queued["queued"]) == len(refs(studio)["slots"])
    wait_idle(service, studio.pid)
    first = slot(studio, "first_frame")
    v1 = first["versions"][0]
    assert v1["status"] == "completed" and v1["mock"] is True
    assert v1["provider_label"].startswith("MOCK") and v1["image_url"]
    assert v1["width"] / v1["height"] == pytest.approx(16 / 9, abs=0.02)

    service.references.generate(studio.pid, [first["slot_id"]], prompt="A different take")
    wait_idle(service, studio.pid)
    first = slot(studio, "first_frame")
    assert [v["number"] for v in first["versions"]] == [1, 2]
    assert first["versions"][1]["prompt"] == "A different take"
    for version in first["versions"]:
        path = service.references.artifact(studio.pid, first["slot_id"], version["version_id"])
        assert path.is_file()
    assert first["versions"][0]["sha256"] != first["versions"][1]["sha256"]


def test_duplicate_request_and_busy_slot_do_not_queue_twice(service):
    studio = new_studio(service, "bakery")
    service.references.prepare(studio.pid)
    target = slot(studio, "first_frame")["slot_id"]
    service.references.generate(studio.pid, [target], request_id="same")
    again = service.references.generate(studio.pid, [target], request_id="same")
    assert again["duplicate_request"] is True
    wait_idle(service, studio.pid)
    assert len(slot(studio, "first_frame")["versions"]) == 1


def test_generate_all_skips_slots_that_already_have_images(service):
    studio = new_studio(service, "ancient_rome")
    service.references.prepare(studio.pid)
    service.references.generate(studio.pid, None)
    wait_idle(service, studio.pid)
    with pytest.raises(StudioError) as error:
        service.references.generate(studio.pid, None)
    assert error.value.code == "nothing_to_generate"


def test_approved_first_frame_feeds_clip_generation(service):
    studio = new_studio(service, "bakery")
    service.references.prepare(studio.pid)
    first = slot(studio, "first_frame")
    service.references.generate(studio.pid, [first["slot_id"]])
    wait_idle(service, studio.pid)
    version = slot(studio, "first_frame")["versions"][0]
    result = service.references.approve(studio.pid, first["slot_id"], version["version_id"])
    clip_id = result["result"]["first_frame_for_clip"]
    clip = studio.clip(0)
    assert clip["clip_id"] == clip_id and clip["reference_image"]["sha256"] == version["sha256"]
    assert slot(studio, "first_frame")["is_clip_first_frame"] is True

    options = service.clip_options(studio.pid, clip_id)
    assert options["first_frame"]["source"] == "reference_upload"
    generated = studio.generate(0)
    assert generated["generations"][-1]["first_frame_source"] == "reference_upload"
    assert generated["generations"][-1]["status"] == "completed"


def test_changing_approved_reference_withdraws_clip_approval(service):
    studio = new_studio(service, "bakery")
    service.references.prepare(studio.pid)
    first = slot(studio, "first_frame")
    service.references.generate(studio.pid, [first["slot_id"]])
    wait_idle(service, studio.pid)
    v1 = slot(studio, "first_frame")["versions"][0]["version_id"]
    service.references.approve(studio.pid, first["slot_id"], v1)
    studio.generate(0)
    studio.approve_latest(0)
    assert studio.clip(0)["status"] == "approved"

    service.references.generate(studio.pid, [first["slot_id"]])
    wait_idle(service, studio.pid)
    v2 = slot(studio, "first_frame")["versions"][1]["version_id"]
    result = service.references.approve(studio.pid, first["slot_id"], v2)
    assert result["result"]["approval_invalidated"] is True
    assert studio.clip(0)["status"] != "approved"
    # the approved video is still in the history
    assert studio.clip(0)["generations"][0]["artifact_available"] is True


def test_unapprove_clears_first_frame(service):
    studio = new_studio(service, "bakery")
    service.references.prepare(studio.pid)
    first = slot(studio, "first_frame")
    service.references.generate(studio.pid, [first["slot_id"]])
    wait_idle(service, studio.pid)
    service.references.approve(
        studio.pid, first["slot_id"], slot(studio, "first_frame")["versions"][0]["version_id"]
    )
    service.references.unapprove(studio.pid, first["slot_id"])
    assert studio.clip(0)["reference_image"] is None
    assert slot(studio, "first_frame")["approved_version_id"] is None


def test_stage_completes_when_required_slots_approved_or_skipped(service):
    studio = new_studio(service, "ancient_rome")
    service.references.prepare(studio.pid)
    first, second = (s for s in refs(studio)["slots"] if s["role"] == "first_frame")
    service.references.generate(studio.pid, [first["slot_id"]])
    wait_idle(service, studio.pid)
    version = slot(studio, "first_frame")["versions"][0]["version_id"]
    service.references.approve(studio.pid, first["slot_id"], version)
    assert studio.view["references"]["state"] == "in_progress"
    service.references.set_skipped(studio.pid, second["slot_id"], True, "Will use continuity")
    assert studio.view["references"]["state"] == "complete"


def test_upload_creates_version_and_first_frame_requires_matching_aspect(service):
    studio = new_studio(service, "rocket_ad")
    service.references.prepare(studio.pid)
    first = slot(studio, "first_frame")
    service.references.upload(studio.pid, first["slot_id"], png_bytes((800, 800)), "square.png")
    version = slot(studio, "first_frame")["versions"][0]
    assert version["source"] == "uploaded" and version["filename"] == "square.png"
    with pytest.raises(StudioError) as error:
        service.references.approve(studio.pid, first["slot_id"], version["version_id"])
    assert error.value.code == "image_aspect_mismatch"
    # a subject reference has no aspect requirement
    subject = slot(studio, "subject")
    service.references.upload(studio.pid, subject["slot_id"], png_bytes((800, 800)), "s.png")
    sv = slot(studio, "subject")["versions"][0]["version_id"]
    service.references.approve(studio.pid, subject["slot_id"], sv)
    assert slot(studio, "subject")["approved_version_id"] == sv


def test_modified_artifact_cannot_be_approved(service):
    studio = new_studio(service, "bakery")
    service.references.prepare(studio.pid)
    first = slot(studio, "first_frame")
    service.references.generate(studio.pid, [first["slot_id"]])
    wait_idle(service, studio.pid)
    version = slot(studio, "first_frame")["versions"][0]
    path = service.references.artifact(studio.pid, first["slot_id"], version["version_id"])
    path.write_bytes(png_bytes(color=(1, 2, 3)))
    with pytest.raises(StudioError) as error:
        service.references.approve(studio.pid, first["slot_id"], version["version_id"])
    assert error.value.code == "artifact_missing"


def test_breakdown_change_archives_slots_but_keeps_versions(service):
    studio = new_studio(service, "rocket_ad")
    service.references.prepare(studio.pid)
    last = slot(studio, "first_frame", 2)
    service.references.generate(studio.pid, [last["slot_id"]])
    wait_idle(service, studio.pid)
    clips = studio.view["clips"]
    service.merge_clips(studio.pid, clips[1]["clip_id"], clips[2]["clip_id"])
    assert studio.view["references"]["out_of_date"] is True
    service.references.prepare(studio.pid)
    archived = next(s for s in refs(studio)["slots"] if s["slot_id"] == last["slot_id"])
    assert archived["archived"] is True and len(archived["versions"]) == 1
    assert studio.view["references"]["out_of_date"] is False


def test_scene_edit_marks_reference_as_outdated(service):
    studio = new_studio(service, "bakery")
    service.references.prepare(studio.pid)
    first = slot(studio, "first_frame")
    service.references.generate(studio.pid, [first["slot_id"]])
    wait_idle(service, studio.pid)
    service.update_clip(studio.pid, studio.clip(0)["clip_id"], {"action": "Flour is sifted"})
    assert slot(studio, "first_frame")["versions"][0]["scene_changed_since"] is True


def test_restart_marks_running_reference_interrupted(tmp_path, mocked):
    home = tmp_path / "studio"
    svc = StudioService(StudioConfig(home=home, mock_providers=True))
    studio = new_studio(svc, "bakery")
    svc.references.prepare(studio.pid)
    with svc.store.locked(studio.pid) as project:
        from app.studio.models import ReferenceVersion

        project.reference_slots[0].versions.append(
            ReferenceVersion(version_id=new_id("rv"), number=1, provider="mock",
                             status="running", created_at="2026-01-01T00:00:00+00:00")
        )
    svc.shutdown(wait=True)
    restarted = StudioService(StudioConfig(home=home, mock_providers=True))
    try:
        version = restarted.references.view(studio.pid)["slots"][0]["versions"][0]
        assert version["status"] == "interrupted" and "stopped" in version["error"]
    finally:
        restarted.shutdown(wait=True)


# --------------------------------------------------------------------------- real-provider guards


@pytest.fixture
def real_service(tmp_path, monkeypatch):
    """Non-mock service with Grok configured but the provider call faked."""
    calls: list[dict] = []

    def fake_generate_scene_image(prompt, output_path, negative_prompt=None,
                                  aspect_ratio="16:9", metadata_path=None, provider_name=None):
        calls.append({"prompt": prompt, "provider": provider_name})
        from app.studio.mock_providers import write_mock_image
        from pathlib import Path

        write_mock_image(Path(output_path), "fake provider", aspect_ratio)
        Path(metadata_path).write_text(json.dumps({"estimated_cost_credits": 4,
                                                   "final_cost_credits": 4}))
        return output_path

    import app.assets.image_generator as image_generator

    monkeypatch.setattr(image_generator, "generate_scene_image", fake_generate_scene_image)
    monkeypatch.setattr(app_config, "RUNWAY_API_SECRET", "test-secret")
    svc = StudioService(StudioConfig(home=tmp_path / "studio", mock_providers=False))
    svc.fake_calls = calls
    yield svc
    svc.shutdown(wait=True)


def test_paid_grok_images_require_explicit_confirmation(real_service):
    studio = new_studio(real_service, "bakery", backend=None)
    real_service.references.prepare(studio.pid)
    target = slot(studio, "first_frame")["slot_id"]
    with pytest.raises(StudioError) as error:
        real_service.references.generate(studio.pid, [target], provider_id="grok")
    assert error.value.code == "paid_confirmation_required"
    assert real_service.fake_calls == [] and not slot(studio, "first_frame")["versions"]

    real_service.references.generate(studio.pid, [target], provider_id="grok", confirm_paid=True)
    wait_idle(real_service, studio.pid)
    version = slot(studio, "first_frame")["versions"][0]
    assert version["status"] == "completed" and version["mock"] is False
    assert version["provider_label"] == "Grok Imagine Image 2 (via Runway API)"
    assert version["paid_provider_confirmed"] is True
    assert version["cost"] == {"estimated_cost_credits": 4, "final_cost_credits": 4}
    assert real_service.fake_calls[0]["provider"] == "grok"


def test_grok_prompt_limit_is_enforced_before_submission(real_service):
    studio = new_studio(real_service, "bakery", backend=None)
    real_service.references.prepare(studio.pid)
    target = slot(studio, "first_frame")["slot_id"]
    with pytest.raises(StudioError) as error:
        real_service.references.generate(
            studio.pid, [target], provider_id="grok", confirm_paid=True, prompt="x" * 2600
        )
    assert error.value.code == "prompt_too_long"
    assert real_service.fake_calls == []


def test_grok_unavailable_without_secret(real_service, monkeypatch):
    monkeypatch.setattr(app_config, "RUNWAY_API_SECRET", "")
    studio = new_studio(real_service, "bakery", backend=None)
    real_service.references.prepare(studio.pid)
    with pytest.raises(StudioError) as error:
        real_service.references.generate(
            studio.pid, [slot(studio, "first_frame")["slot_id"]], provider_id="grok", confirm_paid=True
        )
    assert error.value.code == "provider_unavailable"


def test_provider_failure_is_recorded_not_approvable(real_service, monkeypatch):
    import app.assets.image_generator as image_generator

    def boom(*args, **kwargs):
        raise RuntimeError("provider exploded")

    monkeypatch.setattr(image_generator, "generate_scene_image", boom)
    studio = new_studio(real_service, "bakery", backend=None)
    real_service.references.prepare(studio.pid)
    target = slot(studio, "first_frame")["slot_id"]
    real_service.references.generate(studio.pid, [target], provider_id="grok", confirm_paid=True)
    wait_idle(real_service, studio.pid)
    version = slot(studio, "first_frame")["versions"][0]
    assert version["status"] == "failed" and "provider exploded" in version["error"]
    with pytest.raises(StudioError):
        real_service.references.approve(studio.pid, target, version["version_id"])


# --------------------------------------------------------------------------- HTTP


def test_reference_endpoints_over_http(service):
    import threading
    import urllib.error
    import urllib.request

    from app.studio.server import build_server

    server = build_server(service, "127.0.0.1", 0)
    port = server.server_address[1]
    threading.Thread(target=server.serve_forever, daemon=True).start()

    def call(method, path, body=None, raw=None, ctype="application/json"):
        data = raw if raw is not None else (json.dumps(body).encode() if body is not None else None)
        request = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=data, method=method)
        if data is not None:
            request.add_header("Content-Type", ctype)
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                return response.status, response.read(), response.headers
        except urllib.error.HTTPError as error:
            return error.code, error.read(), error.headers

    try:
        studio = new_studio(service, "ancient_rome")
        base = f"/api/projects/{studio.pid}/references"
        status, body, _ = call("POST", f"{base}/prepare", {})
        assert status == 200
        slots = json.loads(body)["references"]["slots"]
        first = slots[0]["slot_id"]
        status, _, _ = call("PATCH", f"{base}/{first}", {"prompt_override": "Custom framing"})
        assert status == 200
        status, body, _ = call("POST", f"{base}/{first}/generate", {"request_id": "r1"})
        assert status == 202
        wait_idle(service, studio.pid)
        status, body, _ = call("GET", base)
        view = json.loads(body)
        version = view["slots"][0]["versions"][0]
        assert version["prompt"] == "Custom framing" and "path" not in version
        status, image, headers = call("GET", version["image_url"])
        assert status == 200 and image[:4] == b"\x89PNG"
        status, _, _ = call("POST", f"{base}/{first}/versions/{version['version_id']}/approve", {})
        assert status == 200
        status, _, _ = call("PUT", f"{base}/{slots[1]['slot_id']}/upload?filename=a.png",
                            raw=png_bytes(), ctype="image/png")
        assert status == 200
        status, body, _ = call("PUT", f"{base}/{first}/upload", raw=b"nope", ctype="text/plain")
        assert status == 415
        status, body, _ = call("GET", f"{base}/{first}/versions/../../../x/image")
        assert status == 404
    finally:
        server.shutdown()
        server.server_close()


# --------------------------------------------------------------------------- provider-specific prompts


def test_first_frame_prompt_is_fitted_to_the_selected_provider(real_service):
    from app.assets import image_generator
    from app.studio.references import compiled_prompt

    studio = new_studio(real_service, "rocket_ad", backend=None)
    real_service.references.prepare(studio.pid)
    project = real_service.store.load(studio.pid)
    slot = next(s for s in project.reference_slots if s.role == "first_frame")
    grok = compiled_prompt(project, slot, "grok")["text"]
    sd = compiled_prompt(project, slot, "stable_diffusion")["text"]
    assert len(grok) > len(sd)
    assert "Glossy commercial look" in grok  # visual style fits the larger budget
    assert image_generator._prompt_provider() == image_generator.IMAGE_PROVIDER  # no leak
    view = real_service.references.view(studio.pid, provider="grok")
    first = next(s for s in view["slots"] if s["slot_id"] == slot.slot_id)
    assert first["prompt_check"]["provider"] == "grok"
    assert first["compiled_prompt"]["text"] == grok


def test_negatives_are_folded_into_prompt_for_providers_without_the_field(real_service):
    studio = new_studio(real_service, "bakery", backend=None)
    real_service.references.prepare(studio.pid)
    target = slot(studio, "first_frame")["slot_id"]
    real_service.references.update_slot(
        studio.pid, target, {"prompt_override": "A loaf on a bench", "negative_prompt_override": "people; text, logos"}
    )
    real_service.references.generate(studio.pid, [target], provider_id="grok", confirm_paid=True)
    wait_idle(real_service, studio.pid)
    sent = real_service.fake_calls[-1]["prompt"]
    assert sent == "A loaf on a bench Avoid: people, text, logos."
    version = slot(studio, "first_frame")["versions"][-1]
    assert version["settings"]["negative_prompt_handling"] == "folded_into_prompt"
    assert version["prompt"] == sent  # the record shows what the provider received


def test_folding_never_exceeds_the_provider_limit():
    from app.studio.references import apply_negative_prompt, available_providers

    grok = {"id": "grok", "negative_prompt": False}
    base = "x" * 2490
    prompt, handling = apply_negative_prompt(grok, base, "people, a very long exclusion phrase")
    assert handling == "dropped_no_space" and prompt == base
    prompt, handling = apply_negative_prompt(grok, "x" * 2470, "text, a very long exclusion phrase here")
    assert handling == "partially_folded" and len(prompt) <= 2500
    native = {"id": "stable_diffusion", "negative_prompt": True}
    assert apply_negative_prompt(native, "p", "n") == ("p", "native")
    assert {p["id"]: p["negative_prompt"] for p in available_providers(False)}["grok"] is False



def test_end_frame_is_sent_only_to_models_that_accept_it(service):
    studio = new_studio(service, "bakery", durations=[4, 8])
    service.references.prepare(studio.pid)
    end = slot(studio, "end_state")
    cid = end["clip_id"]
    service.references.generate(studio.pid, [end["slot_id"]])
    wait_idle(service, studio.pid)
    version = slot(studio, "end_state")["versions"][0]
    result = service.references.approve(studio.pid, end["slot_id"], version["version_id"])
    assert result["result"]["end_frame_for_clip"] == cid
    clip = next(c for c in service.get_project(studio.pid)["clips"] if c["clip_id"] == cid)
    assert clip["end_frame_image"] is not None

    service.set_backend(studio.pid, cid, "manual", "runway", model_id="gen4.5")
    plan = service.clip_options(studio.pid, cid)["end_frame"]
    assert plan["available"] and not plan["used"] and "does not accept" in plan["reason"]
    service.set_backend(studio.pid, cid, "manual", "runway", model_id="kling3.0_standard")
    plan = service.clip_options(studio.pid, cid)["end_frame"]
    assert plan["used"] and "last frame" in plan["reason"]

    from app.studio import mock_providers
    seen = []
    original = mock_providers.MockVideoProvider.generate_video

    def spy(self, **kwargs):
        seen.append(kwargs.get("last_frame"))
        return original(self, **kwargs)

    mock_providers.MockVideoProvider.generate_video = spy
    try:
        index = [c["clip_id"] for c in service.get_project(studio.pid)["clips"]].index(cid)
        for earlier in range(index):  # clips are approved in order
            studio.upload_reference(earlier)
            studio.generate(earlier)
            studio.approve_latest(earlier)
        studio.upload_reference(index)
        generated = studio.generate(index)
    finally:
        mock_providers.MockVideoProvider.generate_video = original
    assert generated["generations"][-1]["end_frame_used"] is True
    assert seen and seen[-1] is not None and seen[-1].is_file()

    service.update_clip(studio.pid, cid, {"settings": {"use_end_frame": False}})
    assert service.clip_options(studio.pid, cid)["end_frame"]["used"] is False



def _approve_latest(service, studio, role, clip_index=0):
    view = service.references.view(studio.pid)
    cid = service.get_project(studio.pid)["clips"][clip_index]["clip_id"]
    target = next(s for s in view["slots"] if s["role"] == role and s["clip_id"] == cid)
    version = [v for v in target["versions"] if v["status"] == "completed"][-1]
    service.references.approve(studio.pid, target["slot_id"], version["version_id"])
    return target


def test_end_keyframe_is_an_edit_of_the_approved_first_frame(service):
    studio = new_studio(service, "bakery")
    service.references.prepare(studio.pid)
    end = slot(studio, "end_state")
    assert end["edits_first_frame"] is False  # nothing to edit yet
    first = slot(studio, "first_frame")
    service.references.generate(studio.pid, [first["slot_id"]])
    wait_idle(service, studio.pid)
    _approve_latest(service, studio, "first_frame")

    end = slot(studio, "end_state")
    assert end["edits_first_frame"] is True
    assert end["compiled_prompt"]["text"].startswith("Edit this exact image so that it shows:")
    assert "Avoid" not in end["compiled_prompt"]["text"]
    service.references.generate(studio.pid, [end["slot_id"]])
    wait_idle(service, studio.pid)
    version = slot(studio, "end_state")["versions"][-1]
    assert version["status"] == "completed"
    assert version["settings"]["edit_from"]["sha256"]
    # the mock edit keeps the base layout: same size as the first frame
    project = service.store.load(studio.pid)
    from PIL import Image
    first_img = project.clips[0].reference_image
    end_path = service.store.resolve(studio.pid, next(
        v.path for s in project.reference_slots for v in s.versions
        if v.version_id == version["version_id"]))
    with Image.open(end_path) as image:
        assert image.size == (first_img.width, first_img.height)


def test_next_clip_can_start_from_the_previous_end_keyframe(service):
    studio = new_studio(service, "bakery")
    service.references.prepare(studio.pid)
    first = slot(studio, "first_frame")
    service.references.generate(studio.pid, [first["slot_id"]])
    wait_idle(service, studio.pid)
    _approve_latest(service, studio, "first_frame")
    end = slot(studio, "end_state")
    service.references.generate(studio.pid, [end["slot_id"]])
    wait_idle(service, studio.pid)
    _approve_latest(service, studio, "end_state")

    clips = service.get_project(studio.pid)["clips"]
    view = service.references.view(studio.pid)
    second_first = next(
        s for s in view["slots"]
        if s["role"] == "first_frame" and s["clip_id"] == clips[1]["clip_id"]
    )
    assert second_first["can_chain"] is True
    service.references.use_previous_end_frame(studio.pid, second_first["slot_id"])
    chained = next(s for s in service.references.view(studio.pid)["slots"]
                   if s["slot_id"] == second_first["slot_id"])["versions"][-1]
    assert chained["source"] == "chained" and chained["status"] == "completed"
    project = service.store.load(studio.pid)
    assert chained["sha256"] == project.clips[0].end_frame_image.sha256
    with pytest.raises(StudioError):  # the first clip has nothing before it
        service.references.use_previous_end_frame(studio.pid, first["slot_id"])


def test_automatic_picks_a_keyframe_model_once_both_keyframes_are_approved(service):
    studio = new_studio(service, "bakery")
    cid = service.get_project(studio.pid)["clips"][0]["clip_id"]
    before = service.clip_options(studio.pid, cid)["recommendation"]
    service.references.prepare(studio.pid)
    for role in ("first_frame", "end_state"):
        target = slot(studio, role)
        service.references.generate(studio.pid, [target["slot_id"]])
        wait_idle(service, studio.pid)
        _approve_latest(service, studio, role)
    options = service.clip_options(studio.pid, cid)
    rec = options["options"][0] if False else options["recommendation"]
    runway = next(o for o in options["options"] if o["id"] == "runway")
    chosen = runway["model_recommendation"]
    from app.video.providers.runway_models import get_model
    assert get_model(chosen["model_id"]).accepts_last_frame
    assert "keyframes" in chosen["reason"]
    assert options["end_frame"]["used"] is True
    assert before is not None
