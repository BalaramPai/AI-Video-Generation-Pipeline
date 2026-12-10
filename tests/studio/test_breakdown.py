import pytest

from app.studio.errors import StudioError
from tests.studio.conftest import make_storyboard, new_studio, to_bytes


def test_scenes_become_clips_with_timing_and_stable_ids(service):
    studio = new_studio(service, "rocket_ad", backend=None, durations=[3, 4, 5])
    clips = studio.view["clips"]
    assert [c["duration_seconds"] for c in clips] == [3, 4, 5]
    assert [(c["start_seconds"], c["end_seconds"]) for c in clips] == [(0, 3), (3, 7), (7, 12)]
    assert [c["scene_id"] for c in clips] == ["s1", "s2", "s3"]
    assert all(c["kind"] == "original" and not c["modified"] for c in clips)
    assert studio.view["timeline_seconds"] == 12


def test_edit_persists_and_working_copy_differs_from_original(service):
    studio = new_studio(service, backend=None)
    cid = studio.clip(0)["clip_id"]
    service.update_clip(studio.pid, cid, {"visual_description": "A new look", "duration_seconds": 6})
    clip = studio.clip(0)
    assert clip["modified"] and clip["scene"]["visual_description"] == "A new look"
    assert clip["original_scene"]["duration_seconds"] == 4  # original retained
    working = service.working_storyboard_json(studio.pid)
    assert "A new look" in working
    assert studio.view["timeline_seconds"] == 14
    original = service.original_storyboard_bytes(studio.pid)
    assert b"A new look" not in original
    # persisted: a fresh service sees the same edit
    from app.studio.service import StudioConfig, StudioService

    other = StudioService(StudioConfig(home=service.config.home, mock_providers=True))
    assert other.get_project(studio.pid)["clips"][0]["scene"]["visual_description"] == "A new look"
    other.shutdown(wait=True)


@pytest.mark.parametrize(
    "patch",
    [{"duration_seconds": 11}, {"duration_seconds": 0}, {"duration_seconds": True},
     {"location_id": "nowhere"}, {"bogus": 1}, {"camera": {"zoom": "x"}}],
)
def test_invalid_edits_are_rejected_without_changes(service, patch):
    studio = new_studio(service, backend=None)
    before = studio.clip(0)["fingerprint"]
    with pytest.raises(StudioError) as caught:
        service.update_clip(studio.pid, studio.clip(0)["clip_id"], patch)
    assert caught.value.status == 422
    assert studio.clip(0)["fingerprint"] == before


def test_split_preserves_context_timing_and_history(service):
    studio = new_studio(service, backend=None, durations=[6, 3, 3])
    original = studio.clip(0)
    service.split_clip(studio.pid, original["clip_id"], 2)
    view = studio.view
    first, second = view["clips"][0], view["clips"][1]
    assert (first["duration_seconds"], second["duration_seconds"]) == (2, 4)
    assert first["kind"] == second["kind"] == "split"
    assert first["source_scene_ids"] == second["source_scene_ids"] == ["s1"]
    assert first["scene"]["location_id"] == original["scene"]["location_id"]
    assert first["scene"]["prop_ids"] == original["scene"]["prop_ids"]
    # second part starts where the first ends; chain to the next clip is intact
    assert second["scene"]["continuity"]["required_start_state"] == first["scene"]["continuity"]["ending_state"]
    assert view["timeline_seconds"] == 12  # total unchanged
    assert [c["clip_id"] for c in view["archived_clips"]] == [original["clip_id"]]
    assert first["needs_review"] and second["needs_review"]
    assert len({c["clip_id"] for c in view["clips"]}) == 4
    for bad in (0, 4, "x", True):
        with pytest.raises(StudioError):
            service.split_clip(studio.pid, second["clip_id"], bad)


def test_merge_adjacent_and_limits(service):
    studio = new_studio(service, backend=None, durations=[4, 4, 4])
    ids = [c["clip_id"] for c in studio.view["clips"]]
    with pytest.raises(StudioError):  # not adjacent
        service.merge_clips(studio.pid, ids[0], ids[2])
    service.merge_clips(studio.pid, ids[0], ids[1])
    merged = studio.clip(0)
    assert merged["kind"] == "merged" and merged["duration_seconds"] == 8
    assert merged["source_scene_ids"] == ["s1", "s2"]
    assert "Then:" in merged["scene"]["action"]
    with pytest.raises(StudioError) as caught:  # 8 + 4 > 10
        service.merge_clips(studio.pid, merged["clip_id"], ids[2])
    assert "10s" in caught.value.message or "limit" in caught.value.message


def test_reorder_flags_and_revert(service):
    studio = new_studio(service, backend="runway")
    studio.upload_reference(0)
    studio.generate(0)
    ids = [c["clip_id"] for c in studio.view["clips"]]
    with pytest.raises(StudioError):
        service.reorder_clips(studio.pid, ids[:2])
    service.reorder_clips(studio.pid, [ids[1], ids[0], ids[2]])
    view = studio.view
    assert [c["clip_id"] for c in view["clips"]] == [ids[1], ids[0], ids[2]]
    assert any(f["code"] == "reordered" for f in view["clips"][2]["flags"])
    service.revert_breakdown(studio.pid)
    reverted = studio.view
    assert [c["scene_id"] for c in reverted["clips"]] == ["s1", "s2", "s3"]
    assert [c["clip_id"] for c in reverted["clips"]] == [ids[0], ids[1], ids[2]]  # same stable ids


def test_revert_clip_and_restore_after_split(service):
    studio = new_studio(service, backend=None, durations=[6, 3, 3])
    original_id = studio.clip(0)["clip_id"]
    service.split_clip(studio.pid, original_id, 3)
    service.revert_breakdown(studio.pid)
    view = studio.view
    assert [c["clip_id"] for c in view["clips"]][0] == original_id
    assert view["clips"][0]["duration_seconds"] == 6 and view["archived_clips"] != []
    service.update_clip(studio.pid, original_id, {"action": "Changed"})
    service.revert_clip(studio.pid, original_id)
    assert studio.clip(0)["scene"]["action"] == make_storyboard()["scenes"][0]["action"]
