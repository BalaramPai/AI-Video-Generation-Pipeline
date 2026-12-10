"""Cast references: approved character/location images keep keyframes on-model."""
from __future__ import annotations

import json

import pytest

import app.config as app_config
from app.assets.runway_image_provider import runway_image_request_parameters
from app.studio.cast import cast_instruction, tag_for
from tests.studio.conftest import png_bytes, to_bytes, wait_idle
from tests.studio.test_references import character_storyboard


def _two_person_storyboard() -> dict:
    document = character_storyboard()
    base = document["characters"][0]
    document["characters"].append(
        {
            "id": "keeper_storm",
            "name": "Mara",
            "role": "keeper in storm gear",
            "reference_character_id": "keeper",
            "appearance": {**base["appearance"], "clothing": "orange storm jacket and helmet"},
        }
    )
    document["characters"].append(
        {
            "id": "boy",
            "name": "Tom",
            "role": "visitor",
            "appearance": {
                "age": 10, "hair": "red curls", "clothing": "blue raincoat",
                "facial_features": "freckles", "physical_description": "small boy",
            },
        }
    )
    document["scenes"][0]["character_ids"] = ["keeper", "boy"]
    document["scenes"][1]["character_ids"] = ["keeper_storm", "boy"]
    return document


@pytest.fixture
def cast_project(service, monkeypatch):
    monkeypatch.setattr(app_config, "IMAGE_PROVIDER", "gen4_image")
    project = service.create_project("cast")
    pid = project["project_id"]
    service.upload_storyboard(pid, to_bytes(_two_person_storyboard()), "cast.json")
    service.references.prepare(pid)
    return pid


def _slots(service, pid):
    return service.references.view(pid)["slots"]


def _subject(service, pid, subject_id):
    return next(s for s in _slots(service, pid) if s.get("subject_id") == subject_id)


def _version_dir(service, pid, slot_id, version):
    return service.store.project_dir(pid) / "references" / slot_id / version["version_id"]


def _generate_and_approve(service, pid, slot_id):
    service.references.generate(pid, [slot_id], confirm_paid=True)
    wait_idle(service, pid)
    slot = next(s for s in _slots(service, pid) if s["slot_id"] == slot_id)
    version = [v for v in slot["versions"] if v["status"] == "completed"][-1]
    service.references.approve(pid, slot_id, version["version_id"])
    return version


def test_tags_follow_runway_rules():
    assert tag_for("RAHUL_SITE") == "rahul_site"
    assert tag_for("2nd guard") == "s_2nd_guard"
    assert len(tag_for("a_very_long_character_identifier")) <= 16
    sentence = cast_instruction(
        [{"tag": "mara", "name": "Mara", "subject_type": "character"}], tagged=True
    )
    assert "@mara is Mara" in sentence and "face" in sentence


def test_every_character_and_variant_base_gets_a_slot(service, cast_project):
    labels = {s["subject_id"]: s["label"] for s in _slots(service, cast_project) if s["kind"] == "subject"}
    # Tom appears in both clips, the storm variant in one; both get slots.
    assert {"keeper", "keeper_storm", "boy"} <= set(labels)
    # Two variants of one person are told apart by role.
    assert labels["keeper"] != labels["keeper_storm"]


def test_keyframes_attach_approved_cast_and_name_it(service, cast_project):
    pid = cast_project
    first = next(s for s in _slots(service, pid) if s["role"] == "first_frame")
    assert first["cast"] == []
    assert not any("Not approved yet" in w for w in first["warnings"])  # cast unused
    _generate_and_approve(service, pid, _subject(service, pid, "keeper")["slot_id"])
    first = next(s for s in _slots(service, pid) if s["slot_id"] == first["slot_id"])
    assert any("Not approved yet" in w and "Tom" in w for w in first["warnings"])
    _generate_and_approve(service, pid, _subject(service, pid, "boy")["slot_id"])
    first = next(s for s in _slots(service, pid) if s["slot_id"] == first["slot_id"])
    assert [c["tag"] for c in first["cast"]] == ["keeper", "boy"]
    assert first["sent_prompt"].startswith("@keeper is Mara; @boy is Tom")
    version = _generate_and_approve(service, pid, first["slot_id"])
    meta = json.loads(
        (_version_dir(service, pid, first["slot_id"], version) / "metadata.json").read_text()
    )
    assert [r["tag"] for r in meta["references"]] == ["keeper", "boy"]


def test_variant_sheet_is_drawn_from_its_approved_base(service, cast_project):
    pid = cast_project
    variant = _subject(service, pid, "keeper_storm")
    assert variant["cast"] == []
    _generate_and_approve(service, pid, _subject(service, pid, "keeper")["slot_id"])
    variant = _subject(service, pid, "keeper_storm")
    assert [c["tag"] for c in variant["cast"]] == ["keeper"]
    assert variant["sent_prompt"].startswith("The same person as @keeper")
    assert "orange storm jacket" in variant["sent_prompt"]


def test_changed_reference_image_is_refused_not_silently_used(service, cast_project):
    pid = cast_project
    keeper = _subject(service, pid, "keeper")
    version = _generate_and_approve(service, pid, keeper["slot_id"])
    first = next(s for s in _slots(service, pid) if s["role"] == "first_frame")
    (_version_dir(service, pid, keeper["slot_id"], version) / "image.png").write_bytes(
        png_bytes((64, 36))
    )
    service.references.generate(pid, [first["slot_id"]], confirm_paid=True)
    wait_idle(service, pid)
    latest = next(s for s in _slots(service, pid) if s["slot_id"] == first["slot_id"])["versions"][-1]
    assert latest["status"] == "failed"
    assert "missing or has changed" in latest["error"]


def test_gen4_request_tags_references_and_edits_via_start(tmp_path):
    image = tmp_path / "a.png"
    image.write_bytes(png_bytes((64, 36)))
    payload = runway_image_request_parameters(
        "Edit the image @start so that it shows: lamp lit", "16:9",
        edit_from=image, model="gen4_image", references=[(image, "mara")],
    )
    assert payload["model"] == "gen4_image"
    assert payload["ratio"] == "1920:1080"
    assert [r["tag"] for r in payload["referenceImages"]] == ["start", "mara"]
    assert "edit" not in payload
    with pytest.raises(ValueError):
        runway_image_request_parameters(
            "x", "16:9", model="gen4_image",
            references=[(image, "a"), (image, "b"), (image, "c"), (image, "d")],
        )


def test_grok_takes_untagged_references(tmp_path):
    image = tmp_path / "a.png"
    image.write_bytes(png_bytes((64, 36)))
    payload = runway_image_request_parameters("x", "16:9", references=[(image, "mara")])
    assert payload["model"] == "grok_imagine_image_2"
    assert payload["referenceImages"] == [{"uri": payload["referenceImages"][0]["uri"]}]
    assert "edit" not in payload
