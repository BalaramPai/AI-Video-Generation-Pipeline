from __future__ import annotations

import pytest

from app.studio.director import compose_prompt, interpret_refinement, negative_phrases
from app.studio.errors import StudioError
from tests.studio.conftest import new_studio


def _plan(**over):
    plan = {
        "action_beats": ["The subject lifts the cup", "steam curls upward", "she smiles"],
        "camera": {"sentence": "The camera slowly pushes in", "still": False},
        "end_state": "The cup is raised to her lips",
        "pacing": "default",
        "subjects": [{"anchor": "white ceramic cup"}],
        "style": "Warm film look; shallow depth of field",
    }
    plan.update(over)
    return plan


def test_prompt_is_motion_first_and_ordered():
    text = compose_prompt(_plan())["text"]
    assert text.startswith("The camera slowly pushes in as the subject lifts the cup.")
    assert "Then steam curls upward. Finally, she smiles." in text
    assert "By the end of the shot, the cup is raised to her lips." in text
    assert "Continuous, seamless shot." in text
    # appearance (a state) is never re-described in the prompt
    assert "white ceramic cup" not in text and "Keep consistent" not in text


def test_low_priority_parts_are_omitted_whole_never_cut():
    result = compose_prompt(_plan(), prompt_max=150)
    assert len(result["text"]) <= 150
    assert result["omitted"] and "camera_and_action" in result["parts"]
    assert result["text"].endswith(".")


def test_refinements_become_structured_changes():
    assert interpret_refinement("make it slower and keep the camera still")["changes"] == {
        "pacing": "slower", "camera_movement": "locked"}
    free = interpret_refinement("the steam drifts to the left")
    assert free["understood"] is False and free["changes"]["extra_beats"]
    with pytest.raises(ValueError):
        interpret_refinement("no steam at all")
    assert negative_phrases("water flows; no foam appears") == ["no foam appears"]


def test_studio_default_prompt_comes_from_director(service):
    studio = new_studio(service, "bakery", backend=None)
    cid = studio.clip(0)["clip_id"]
    options = service.clip_options(studio.pid, cid)
    prompt = options["compiled_prompt"]
    assert prompt["composer"] == "director"
    assert prompt["text"].startswith("The ")
    assert "Avoid" not in prompt["text"] and "Continuous, seamless shot." in prompt["text"]
    assert options["shot_plan"]["camera"]["sentence"]

    service.refine_direction(studio.pid, cid, "slower please, locked camera")
    after = service.clip_options(studio.pid, cid)
    assert after["compiled_prompt"]["text"].startswith("The locked-off camera remains perfectly still")
    assert "slow, smooth and gradual" in after["compiled_prompt"]["text"]
    with pytest.raises(StudioError):
        service.refine_direction(studio.pid, cid, "no people")
    service.refine_direction(studio.pid, cid, None, reset=True)
    assert "director" not in studio.clip(0)["settings"]

    service.update_clip(studio.pid, cid, {"settings": {"prompt_style": "detailed"}})
    assert service.clip_options(studio.pid, cid)["compiled_prompt"]["composer"] == "detailed"


def test_authored_prompt_is_never_rewritten_by_director(service):
    studio = new_studio(service, "bakery", backend=None)
    cid = studio.clip(0)["clip_id"]
    service.set_video_prompt(studio.pid, cid, "My own words, exactly.")
    service.refine_direction(studio.pid, cid, "faster")
    assert service.clip_options(studio.pid, cid)["compiled_prompt"]["text"] == "My own words, exactly."
