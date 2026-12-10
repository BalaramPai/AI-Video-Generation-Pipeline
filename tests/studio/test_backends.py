import copy
import json
from pathlib import Path

import pytest

import app.config as app_config
from app.studio.errors import StudioError
from app.video.scene_spec import compile_scene
from tests.studio.conftest import new_studio, to_bytes

SOLAR = Path(__file__).resolve().parents[2] / "storyboards" / "generic_solar_system_test.json"


@pytest.fixture
def legacy(monkeypatch):
    monkeypatch.setenv("STUDIO_LEGACY_BLENDER", "1")


@pytest.fixture
def fake_blender(tmp_path, monkeypatch):
    exe = tmp_path / "blender.exe"
    exe.write_bytes(b"not a real blender; planning only checks existence")
    monkeypatch.setenv("BLENDER_EXECUTABLE", str(exe))
    return exe


def _options(svc, studio, index=0):
    return svc.clip_options(studio.pid, studio.clip(index)["clip_id"])


def _by_id(options):
    return {o["id"]: o for o in options["options"]}


def test_auto_recommendation_for_unstructured_scene_is_explained(service):
    studio = new_studio(service, "bakery", backend=None)
    options = _options(service, studio)
    rec = options["recommendation"]
    assert rec["backend_id"] in {"runway", "ffmpeg"}
    assert "veo" not in _by_id(options)  # Veo is not offered in the studio
    assert "AI video model" in rec["reason"] and "default" in rec["reason"].lower()
    assert options["blender_guidance"] is None  # Blender is not part of the studio
    assert set(_by_id(options)) == {"runway", "ffmpeg"}
    assert _by_id(options)[rec["backend_id"]]["recommended"] is True


def test_studio_is_ai_native_without_blender(service):
    """A structured (Blender-ready) storyboard still routes to an AI model,
    needs an approved first frame, and Blender cannot be selected."""
    pid = service.create_project("solar")["project_id"]
    service.upload_storyboard(pid, SOLAR.read_bytes(), "solar.json")
    clip_id = service.get_project(pid)["clips"][0]["clip_id"]
    options = service.clip_options(pid, clip_id)
    assert options["recommendation"]["backend_id"] == "runway"
    assert "blender" not in _by_id(options)
    for backend in ("blender", "hybrid"):
        with pytest.raises(StudioError) as caught:
            service.set_backend(pid, clip_id, "manual", backend)
        assert caught.value.code == "invalid_backend"
    service.references.prepare(pid)
    refs = service.references.view(pid)
    first = [s for s in refs["slots"] if s["role"] == "first_frame"]
    assert first and all(s["required"] for s in first)


def test_provider_labels_name_the_real_provider(service, monkeypatch):
    studio = new_studio(service, "bakery", backend=None)
    monkeypatch.setattr(app_config, "RUNWAY_MODEL", "grok_imagine_1_5")
    entry = _by_id(_options(service, studio))["runway"]
    assert entry["label"].startswith("Grok Imagine Video 1.5 (xAI, via Runway API)")
    monkeypatch.setattr(app_config, "RUNWAY_MODEL", "gen4.5")
    entry = _by_id(_options(service, studio))["runway"]
    assert "Grok" not in entry["label"] and entry["label"].startswith("Gen-4.5 (Runway")
    assert entry["mock"] is True and "MOCK" in entry["label"]


def test_legacy_blender_unavailable_or_unstructured_cannot_be_used(service, legacy):
    studio = new_studio(service, "bakery", backend=None)
    blender = _by_id(_options(service, studio))["blender"]
    assert blender["compatible"] is False and blender["incompatible_reasons"]
    studio.use_backend(0, "blender")
    with pytest.raises(StudioError) as caught:
        service.generate(studio.pid, studio.clip(0)["clip_id"])
    assert caught.value.code == "generation_blocked"
    assert studio.clip(0)["generations"] == []  # nothing queued


def test_legacy_structured_scene_recommends_blender_and_explains_incompatibility(
    service, fake_blender, legacy
):
    pid = service.create_project("solar")["project_id"]
    service.upload_storyboard(pid, SOLAR.read_bytes(), "solar.json")
    clip_id = service.get_project(pid)["clips"][0]["clip_id"]
    options = service.clip_options(pid, clip_id)
    assert options["recommendation"]["backend_id"] == "blender"
    assert "geometry" in options["recommendation"]["reason"]
    assert options["blender_guidance"]["structured"] is True
    entries = _by_id(options)
    assert entries["blender"]["compatible"] and entries["blender"]["ready"]
    assert entries["blender"]["billable"] is False
    for other in ("runway", "ffmpeg"):
        assert entries[other]["compatible"] is False
        assert any("geometry" in r for r in entries[other]["incompatible_reasons"])
    # manual override to an incompatible backend is explained, never substituted
    service.set_backend(pid, clip_id, "manual", "runway")
    with pytest.raises(StudioError) as caught:
        service.generate(pid, clip_id)
    assert caught.value.code == "generation_blocked"
    assert "lacks required capabilities" in caught.value.message
    assert service.get_project(pid)["clips"][0]["generations"] == []


def test_manual_selection_is_never_silently_changed(service):
    studio = new_studio(service, "bakery", backend=None)
    cid = studio.clip(0)["clip_id"]
    service.set_backend(studio.pid, cid, "manual", "runway", model_id="kling3.0_standard")
    resolved = service.planner.resolve(
        service.store.load(studio.pid),
        service.store.load(studio.pid).clips[0],
        first_frame_supplied=True,
    )
    assert (resolved["engine_backend"], resolved["model_id"]) == ("runway", "kling3.0_standard")
    studio.upload_reference(0)
    clip = studio.generate(0)
    gen = clip["generations"][-1]
    assert (gen["backend"], gen["backend_mode"], gen["status"]) == ("runway", "manual", "completed")
    assert "Kling 3.0 Standard" in gen["provider_label"] and gen["mock"] is True
    with pytest.raises(StudioError):
        service.set_backend(studio.pid, cid, "manual", "grok")  # not a backend id
    with pytest.raises(StudioError):
        service.set_backend(studio.pid, cid, "manual", "veo")  # not offered in the studio


def test_auto_mode_follows_recommendation(service):
    studio = new_studio(service, "bakery", backend=None)
    studio.upload_reference(0)
    rec = _options(service, studio)["recommendation"]["backend_id"]
    gen = studio.generate(0)["generations"][-1]
    assert gen["backend_mode"] == "auto" and gen["backend"] == rec


def _make_layered(service, studio, tmp_path):
    base = tmp_path / "base.mp4"
    overlay = tmp_path / "overlay.png"
    base.write_bytes(b"x")
    overlay.write_bytes(b"x")
    with service.store.locked(studio.pid) as project:
        from app.studio import breakdown as bd

        clip = project.clips[0]
        storyboard = bd.assemble_clip_storyboard(project, clip)
        spec = compile_scene(storyboard, storyboard.scenes[0]).model_dump(mode="json")
        spec["layers"] = [
            {"layer_id": "base", "layer_type": "video", "role": "base", "source_uri": str(base)},
            {"layer_id": "ov", "layer_type": "image", "role": "overlay",
             "source_uri": str(overlay), "dependencies": ["base"]},
        ]
        clip.scene_planning = {"scene_specification": spec}
    return studio.clip(0)["clip_id"]


def test_legacy_hybrid_plan_is_exposed_only_when_layers_exist(service, tmp_path, legacy):
    studio = new_studio(service, "bakery", backend=None)
    plain_id = studio.clip(1)["clip_id"]
    with pytest.raises(StudioError) as caught:
        service.set_backend(studio.pid, plain_id, "manual", "hybrid")
    assert caught.value.code == "invalid_backend"
    assert "hybrid" not in _by_id(_options(service, studio, 1))

    clip_id = _make_layered(service, studio, tmp_path)
    options = service.clip_options(studio.pid, clip_id)
    assert options["recommendation"]["selection"] == "hybrid"
    assert _by_id(options)["hybrid"]["compatible"]
    layers = {l["layer_id"]: l for l in options["layers"]}
    assert set(layers) == {"base", "ov"}
    assert all(l["backend_id"] == "ffmpeg" and l["backend_reason"] for l in layers.values())
    assert layers["ov"]["dependencies"] == ["base"]
    service.set_backend(studio.pid, clip_id, "manual", "hybrid")
    assert studio.clip(0)["backend_selection"]["backend_id"] == "hybrid"
    with pytest.raises(StudioError) as caught:  # layered scenes are not auto-split
        service.split_clip(studio.pid, clip_id, 2)
    assert caught.value.code == "split_unsupported"
