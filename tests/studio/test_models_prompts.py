"""Studio: per-clip Runway model selection and the editable video prompt (mock providers)."""
from __future__ import annotations

import pytest

from app.studio.errors import StudioError
from tests.studio.conftest import new_studio, wait_idle


def _runway(options):
    return next(o for o in options["options"] if o["id"] == "runway")


def test_studio_offers_no_veo_and_lists_runway_models(service):
    studio = new_studio(service, "ancient_rome", backend=None)
    options = service.clip_options(studio.pid, studio.clip(0)["clip_id"])
    assert "veo" not in [o["id"] for o in options["options"]]
    runway = _runway(options)
    assert runway["models"] and runway["model_recommendation"]["reason"]
    assert sum(m["recommended"] for m in runway["models"]) == 1


def test_selected_model_is_used_and_recorded(service):
    studio = new_studio(service, "bakery", backend=None)
    cid = studio.clip(0)["clip_id"]
    service.set_backend(studio.pid, cid, "manual", "runway", model_id="seedance2_fast")
    generated = studio.generate(0)
    generation = generated["generations"][-1]
    assert generation["settings"]["runway_model"] == "seedance2_fast"
    assert "Seedance 2.0 Fast" in generation["provider_label"] and generation["mock"]


def test_model_requires_runway_and_must_be_enabled(service, monkeypatch):
    studio = new_studio(service, "bakery", backend=None)
    cid = studio.clip(0)["clip_id"]
    with pytest.raises(StudioError):
        service.set_backend(studio.pid, cid, "manual", "blender", model_id="gen4.5")
    monkeypatch.setenv("RUNWAY_ENABLED_MODELS", "gen4.5")
    with pytest.raises(StudioError) as error:
        service.set_backend(studio.pid, cid, "manual", "runway", model_id="seedance2_fast")
    assert error.value.code == "invalid_model"


def test_incompatible_model_is_explained(service):
    from tests.studio.conftest import make_storyboard, to_bytes

    document = make_storyboard("bakery")
    document["project"]["aspect_ratio"] = "4:3"
    project = service.create_project("p")
    service.upload_storyboard(project["project_id"], to_bytes(document), "p.json")
    cid = service.get_project(project["project_id"])["clips"][0]["clip_id"]
    runway = _runway(service.clip_options(project["project_id"], cid))
    kling = next(m for m in runway["models"] if m["model_id"] == "kling3.0_pro")
    assert not kling["compatible"] and "4:3" in kling["incompatible_reasons"][0]
    assert next(m for m in runway["models"] if m["model_id"] == "gen4.5")["compatible"]


def test_video_prompt_edit_is_sent_verbatim_and_versioned(service):
    studio = new_studio(service, "bakery", backend=None)
    cid = studio.clip(0)["clip_id"]
    service.set_backend(studio.pid, cid, "manual", "runway", model_id="gen4.5")
    first = studio.generate(0)["generations"][-1]
    service.set_video_prompt(studio.pid, cid, "  Dough   rises slowly on a wooden bench.  ")
    options = service.clip_options(studio.pid, cid)
    assert options["compiled_prompt"]["authored"] is True
    assert options["compiled_prompt"]["text"] == "Dough rises slowly on a wooden bench."
    assert options["compiled_prompt"]["default_text"] == first["prompt"]
    second = studio.generate(0)["generations"][-1]
    assert second["prompt"] == "Dough rises slowly on a wooden bench."
    assert second["prompt_override"].strip() == "Dough   rises slowly on a wooden bench."
    assert studio.clip(0)["generations"][0]["prompt"] == first["prompt"]  # history kept
    service.set_video_prompt(studio.pid, cid, None)
    assert service.clip_options(studio.pid, cid)["compiled_prompt"]["authored"] is False


def test_prompt_over_model_limit_is_refused_not_truncated(service):
    studio = new_studio(service, "bakery", backend=None)
    cid = studio.clip(0)["clip_id"]
    service.set_backend(studio.pid, cid, "manual", "runway", model_id="gen4.5")
    with pytest.raises(StudioError) as error:
        service.set_video_prompt(studio.pid, cid, "x" * 1200)
    assert error.value.code == "prompt_too_long" and error.value.details["limit"] == 1000
    assert "video_prompt" not in studio.clip(0)["settings"]
