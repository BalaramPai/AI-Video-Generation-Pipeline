import json

import pytest
from PIL import Image

from app.video.references import (
    SceneReferenceStore,
    build_scene_reference_contact_sheet,
    select_scene_reference,
)


def _image(path, color):
    Image.new("RGB", (32, 24), color).save(path)
    return path


def test_reference_store_versions_approval_and_selective_dependents(
    tmp_path,
):
    source = _image(tmp_path / "source.png", (10, 20, 30))
    dependent = _image(tmp_path / "dependent.png", (30, 20, 10))
    store = SceneReferenceStore(tmp_path / "run")

    first = store.record(
        "SCENE_001",
        source,
        source="user_import",
        approval_status="pending",
    )
    store.record(
        "SCENE_002",
        dependent,
        source="previous_scene_frame",
        approval_status="approved",
        depends_on_scene_ids=("SCENE_001",),
    )

    assert first["version"] == 1
    assert store.latest_approved("SCENE_001") is None
    approved = store.set_approval("SCENE_001", 1, "approved")
    assert approved["approval_status"] == "approved"
    assert store.latest_approved("SCENE_001")["sha256"] == first["sha256"]
    assert store.affected_scenes("SCENE_001") == (
        "SCENE_001",
        "SCENE_002",
    )

    second = store.record(
        "SCENE_001",
        _image(tmp_path / "replacement.png", (50, 60, 70)),
        source="regenerated",
    )
    assert second["version"] == 2
    assert second["approval_status"] == "pending"
    assert store.latest_approved("SCENE_001") is None
    assert json.loads((tmp_path / "run" / "scene_references.json").read_text(
        encoding="utf-8"
    ))["scenes"]["SCENE_001"]["active_version"] == 2


def test_reference_approval_refuses_changed_image_hash(tmp_path):
    original = _image(tmp_path / "reference.png", (0, 0, 0))
    store = SceneReferenceStore(tmp_path / "run")
    store.record("SCENE_001", original, source="generated")
    _image(original, (255, 0, 0))

    with pytest.raises(ValueError, match="hash changed"):
        store.set_approval("SCENE_001", 1, "approved")


def test_contact_sheet_is_review_only_and_does_not_overwrite(tmp_path):
    first = _image(tmp_path / "first.png", (255, 0, 0))
    second = _image(tmp_path / "second.png", (0, 255, 0))
    output = tmp_path / "contact-sheet.png"

    result = build_scene_reference_contact_sheet(
        {"SCENE_001": first, "SCENE_002": second},
        output,
        columns=2,
    )

    assert result == output
    with Image.open(output) as sheet:
        assert sheet.size == (720, 280)
    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        build_scene_reference_contact_sheet(
            {"SCENE_001": first},
            output,
        )


def test_scene_reference_is_preferred_over_predecessor_unless_policy_says_else(
    tmp_path,
):
    own = _image(tmp_path / "own.png", (1, 2, 3))
    predecessor = _image(tmp_path / "predecessor.png", (3, 2, 1))

    selected, reason = select_scene_reference(
        own_approved_reference=own,
        predecessor_ending_frame=predecessor,
    )
    assert selected == own
    assert "scene reference" in reason

    selected, reason = select_scene_reference(
        own_approved_reference=own,
        predecessor_ending_frame=predecessor,
        preferred_source="predecessor",
    )
    assert selected == predecessor
    assert "predecessor reference" in reason
