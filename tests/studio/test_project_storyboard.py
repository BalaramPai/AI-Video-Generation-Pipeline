import json
from pathlib import Path

import pytest

from app.studio.errors import StudioError
from app.studio.service import StudioConfig, StudioService
from app.studio.storyboard_service import validate_upload
from tests.studio.conftest import SUBJECTS, make_storyboard, new_studio, to_bytes


def test_valid_storyboard_report_and_unknown_genre_is_accepted():
    storyboard, report = validate_upload(to_bytes(make_storyboard("ancient_rome")))
    assert storyboard is not None and report["valid"]
    assert report["summary"]["video_type"] == "historical_recreation"
    assert report["summary"]["genre_recognized"] is False
    assert report["summary"]["scene_count"] == 2
    assert report["summary"]["computed_duration_seconds"] == 8
    assert any(w["code"] == "generic_genre" for w in report["warnings"])
    assert [s["id"] for s in report["scenes"]] == ["s1", "s2"]


def test_registered_genre_is_recognised():
    document = make_storyboard("bakery")
    document["video_type"] = "Motion Graphics"
    _, report = validate_upload(to_bytes(document))
    assert report["valid"] and report["summary"]["genre_recognized"] is True


@pytest.mark.parametrize(
    "payload, code",
    [
        (b"", "empty"),
        (b"{not json", "invalid_json"),
        (b"[1, 2]", "not_an_object"),
        (b"\xff\xfe\x00", "not_utf8"),
    ],
)
def test_malformed_uploads_are_rejected(payload, code):
    storyboard, report = validate_upload(payload)
    assert storyboard is None and not report["valid"]
    assert report["errors"][0]["code"] == code


def test_schema_and_continuity_failures_are_blocking():
    document = make_storyboard("bakery")
    del document["project"]["title"]
    _, report = validate_upload(to_bytes(document))
    assert not report["valid"] and report["errors"][0]["code"] == "schema_invalid"

    document = make_storyboard("bakery")
    document["project"]["duration_seconds"] = 99
    _, report = validate_upload(to_bytes(document))
    assert report["errors"][0]["code"] == "continuity_invalid"
    assert "add up" in report["errors"][0]["message"]


def test_oversized_upload_rejected():
    _, report = validate_upload(b" " * (6 * 1024 * 1024))
    assert report["errors"][0]["code"] == "too_large"


def test_create_upload_persist_and_reload(tmp_path, mocked):
    home = tmp_path / "studio"
    svc = StudioService(StudioConfig(home=home, mock_providers=True))
    project = svc.create_project("  My project ")
    pid = project["project_id"]
    assert project["name"] == "My project" and project["status"] == "new"
    raw = to_bytes(make_storyboard("bakery"))
    result = svc.upload_storyboard(pid, raw, "../../evil/bakery.json")
    view = result["project"]
    assert view["status"] == "storyboard_ready"
    assert len(view["clips"]) == 3
    assert view["storyboard"]["source_filename"] == "bakery.json"  # path stripped
    original = home / "projects" / pid / "storyboard" / "original.json"
    assert original.read_bytes() == raw  # source preserved byte for byte
    assert (home / "projects" / pid / "storyboard" / "working.json").is_file()
    ids = [c["clip_id"] for c in view["clips"]]
    svc.shutdown(wait=True)

    reloaded = StudioService(StudioConfig(home=home, mock_providers=True))
    again = reloaded.get_project(pid)
    assert [c["clip_id"] for c in again["clips"]] == ids  # stable identifiers
    assert [p["project_id"] for p in reloaded.list_projects()] == [pid]
    reloaded.shutdown(wait=True)


def test_invalid_upload_does_not_touch_project(service):
    pid = service.create_project("p")["project_id"]
    with pytest.raises(StudioError) as caught:
        service.upload_storyboard(pid, b"{oops", "bad.json")
    assert caught.value.code == "storyboard_invalid" and caught.value.status == 422
    assert service.get_project(pid)["storyboard"] is None


def test_project_workspaces_are_separate_and_ids_validated(service):
    a = service.create_project("a")["project_id"]
    b = service.create_project("b")["project_id"]
    assert service.store.project_dir(a) != service.store.project_dir(b)
    for bad in ["../x", "proj_zzzzzzzzzz", "proj_0123456789/../..", ""]:
        with pytest.raises(StudioError) as caught:
            service.get_project(bad)
        assert caught.value.status == 404


def test_artifact_paths_cannot_escape_project(service):
    pid = service.create_project("a")["project_id"]
    with pytest.raises(StudioError) as caught:
        service.store.resolve(pid, "../../secrets.txt")
    assert caught.value.code == "path_outside_project"


@pytest.mark.parametrize("subject", sorted(SUBJECTS))
def test_different_subjects_share_one_workflow(service, subject):
    studio = new_studio(service, subject, backend=None)
    view = studio.view
    assert len(view["clips"]) == len(SUBJECTS[subject]["beats"])
    assert view["clips"][0]["scene"]["action"] == SUBJECTS[subject]["beats"][0]


def test_studio_package_has_no_subject_specific_code():
    root = Path(__file__).resolve().parents[2] / "app" / "studio"
    banned = ("wastewater", "separator", "treatment", "solar", "planet")
    for path in root.rglob("*"):
        if path.suffix in {".py", ".js", ".html", ".css"} and "tests" not in path.parts:
            text = path.read_text(encoding="utf-8").lower()
            assert not [word for word in banned if word in text], path


def test_append_scenes_keeps_generated_clips_and_adds_new_ones(service):
    studio = new_studio(service, "ancient_rome")
    first = studio.generate(0)
    studio.approve_latest(0)
    before = studio.view["clips"]
    document = make_storyboard("ancient_rome")
    extra = dict(document["scenes"][-1], id="s3", previous_scene_id="s2",
                 action="A third step")
    document["scenes"].append(extra)
    document["project"]["duration_seconds"] += extra["duration_seconds"]
    raw = to_bytes(document)

    with pytest.raises(StudioError) as caught:  # a full re-upload stays refused
        service.upload_storyboard(studio.pid, raw, "more.json")
    assert caught.value.code == "storyboard_locked"

    result = service.append_scenes(studio.pid, raw, "more.json")
    clips = result["project"]["clips"]
    assert len(clips) == len(before) + 1
    assert [c["clip_id"] for c in clips[:-1]] == [c["clip_id"] for c in before]
    assert result["appended"] == [clips[-1]["clip_id"]]
    assert clips[-1]["scene"]["action"] == "A third step"
    kept = clips[0]
    assert kept["status"] == before[0]["status"] == "approved"
    assert kept["generations"][-1]["generation_id"] == first["generations"][-1]["generation_id"]
    assert result["project"]["storyboard"]["scene_count"] == 3

    with pytest.raises(StudioError) as caught:
        service.append_scenes(studio.pid, raw, "more.json")
    assert caught.value.code == "nothing_to_append"
