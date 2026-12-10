import json
from fractions import Fraction
from pathlib import Path

import pytest
from PIL import Image

from app.assets.image_generator import (
    IMAGE_PROMPT_MAX_TOKENS,
    _token_count,
    build_scene_image_prompt,
    build_initial_scene_negative_prompt,
    build_continuity_image_prompt,
    build_initial_scene_image_prompt,
)
from app.assets import image_generator
from app.prompt_validation import PromptLimitError
from app.storyboard.io import load_storyboard_file
from app.storyboard.models import (
    Character,
    CharacterAppearance,
    Location,
    Prop,
    Storyboard,
)
from app.video import pipeline
from app.video.genres import (
    GENRE_STRATEGIES,
    normalize_video_type,
    strategy_for_storyboard,
)
from app.video.composer import VideoInfo
from tests.genre_fixtures import (
    genre_storyboard,
    machine_animation_storyboard,
)


GENRES = tuple(GENRE_STRATEGIES)


@pytest.mark.parametrize(
    ("value", "canonical"),
    [
        ("Motion Graphics", "motion_graphics"),
        ("Avatar Based", "avatar_explainer"),
        ("Avatar Explainer", "avatar_explainer"),
        ("Interaction Based", "multi_character_interaction"),
        (
            "Multi-Character Interaction",
            "multi_character_interaction",
        ),
        (
            "Machine Based Virtual Animation",
            "machine_animation",
        ),
        ("Machine Animation", "machine_animation"),
        ("Cartoons", "cartoon"),
    ],
)
def test_genre_aliases_resolve_to_canonical_values(value, canonical):
    assert normalize_video_type(value) == canonical


@pytest.mark.parametrize("genre", GENRES)
def test_strategy_registry_selects_each_genre(genre):
    storyboard = genre_storyboard(genre)

    assert type(strategy_for_storyboard(storyboard)).__name__ == (
        GENRE_STRATEGIES[genre].__name__
    )


def test_missing_genre_uses_legacy_compatibility_path():
    storyboard = genre_storyboard(None)

    assert strategy_for_storyboard(storyboard) is None


def test_user_defined_genre_uses_generic_compatibility_path():
    storyboard = genre_storyboard("documentary")

    assert normalize_video_type("Documentary") == "documentary"
    assert strategy_for_storyboard(storyboard) is None
    assert pipeline.preflight_storyboard(storyboard).motion_prompts

    storyboard.video_type = "solar system explainer"
    assert normalize_video_type(storyboard.video_type) == (
        "solar_system_explainer"
    )
    assert strategy_for_storyboard(storyboard) is None
    assert pipeline.preflight_storyboard(storyboard).motion_prompts


def test_blank_explicit_genre_is_still_rejected():
    storyboard = genre_storyboard("motion_graphics")
    storyboard.video_type = "   "

    with pytest.raises(ValueError, match="video_type must not be blank"):
        strategy_for_storyboard(storyboard)


def test_all_genres_build_distinct_deterministic_prompts(monkeypatch):
    monkeypatch.setattr(pipeline, "VIDEO_PROVIDER", "runway")
    monkeypatch.setattr(pipeline, "RUNWAY_MODEL", "gen4.5")
    image_prompts = {}
    motion_prompts = {}
    for genre in GENRES:
        storyboard = genre_storyboard(genre)
        scene = storyboard.scenes[0]
        image_prompts[genre] = build_initial_scene_image_prompt(
            storyboard,
            scene,
        )
        motion_prompts[genre] = pipeline._build_motion_prompt(
            storyboard,
            scene,
        )
        assert image_prompts[genre] == build_initial_scene_image_prompt(
            storyboard,
            scene,
        )
        assert motion_prompts[genre] == pipeline._build_motion_prompt(
            storyboard,
            scene,
        )
        assert ".." not in motion_prompts[genre]
        assert _token_count(image_prompts[genre]) <= IMAGE_PROMPT_MAX_TOKENS
        assert len(motion_prompts[genre].encode("utf-16-le")) // 2 <= 1000

    assert len(set(image_prompts.values())) == len(GENRES)
    assert len(set(motion_prompts.values())) == len(GENRES)
    assert "four rising blue bars" in image_prompts[
        "motion_graphics"
    ].casefold()
    assert "Maya" in image_prompts["avatar_explainer"]
    assert "2 participant(s)" in image_prompts["multi_character_interaction"]
    assert "gear" in image_prompts["machine_animation"].casefold()
    assert "Clean, consistent educational animation" in image_prompts["cartoon"]
    assert "Graphic animation" in motion_prompts["motion_graphics"]
    assert "Presenter action" in motion_prompts["avatar_explainer"]
    assert "Interaction:" in motion_prompts["multi_character_interaction"]
    assert "Mechanical sequence" in motion_prompts["machine_animation"]
    assert "Character action" in motion_prompts["cartoon"]


@pytest.mark.parametrize("genre", GENRES)
def test_preflight_compiles_each_genre_within_existing_budgets(
    monkeypatch,
    genre,
):
    monkeypatch.setattr(pipeline, "VIDEO_PROVIDER", "runway")
    monkeypatch.setattr(pipeline, "RUNWAY_MODEL", "gen4.5")
    storyboard = genre_storyboard(genre)

    report = pipeline.preflight_storyboard(storyboard)

    assert _token_count(report.scene_image_prompts[0]) <= (
        IMAGE_PROMPT_MAX_TOKENS
    )
    motion = report.motion_prompt_diagnostics[0]
    assert motion["video_prompt_character_count"] <= (
        motion["video_prompt_character_limit"]
    )
    assert motion["video_prompt_character_count_unit"] == (
        "UTF-16 code units"
    )
    assert report.image_prompt_diagnostics[0]["genre"] == genre
    assert report.image_prompt_diagnostics[0]["selected_prompt_sections"]


def test_compiled_genre_prompts_preserve_genre_specific_semantics(
    monkeypatch,
):
    monkeypatch.setattr(pipeline, "VIDEO_PROVIDER", "runway")
    monkeypatch.setattr(pipeline, "RUNWAY_MODEL", "gen4.5")
    prompts = {}
    for genre in GENRES:
        storyboard = genre_storyboard(genre)
        prompts[genre] = (
            build_initial_scene_image_prompt(
                storyboard,
                storyboard.scenes[0],
            ),
            pipeline._build_motion_prompt(
                storyboard,
                storyboard.scenes[0],
            ),
        )

    assert "four rising blue bars" in prompts["motion_graphics"][0].casefold()
    assert "Maya" in prompts["avatar_explainer"][0]
    assert "blue jacket" in prompts["avatar_explainer"][0]
    assert "Maya hands the report to Leo" in prompts[
        "multi_character_interaction"
    ][1]
    assert "Keep Maya left and Leo right" in prompts[
        "multi_character_interaction"
    ][1]
    assert "Dialogue context: The results are improving." in prompts[
        "avatar_explainer"
    ][1]
    assert "controlled gesture" in prompts["avatar_explainer"][1]
    assert "warm smile" in prompts["avatar_explainer"][1]
    assert "mouth movement for dialogue" in prompts["avatar_explainer"][1]
    assert "Gear" in prompts["machine_animation"][0]
    assert "gear" in prompts["machine_animation"][1].casefold()
    assert "Clean, consistent educational animation" in prompts["cartoon"][0]
    assert "warm-colored studio wall" in prompts["cartoon"][0]
    assert "smile" in prompts["cartoon"][1].casefold()
    assert "Graphic animation: The growth bars rise" in prompts[
        "motion_graphics"
    ][1]
    for genre in (
        "motion_graphics",
        "avatar_explainer",
        "multi_character_interaction",
        "cartoon",
    ):
        assert "Show named parts;" not in prompts[genre][1]


def test_machine_prompt_keeps_motion_roles_contact_and_direction(
    monkeypatch,
):
    monkeypatch.setattr(pipeline, "VIDEO_PROVIDER", "runway")
    monkeypatch.setattr(pipeline, "RUNWAY_MODEL", "gen4.5")
    storyboard = machine_animation_storyboard("conveyor")
    storyboard.project.visual_style = "Optional style detail " * 120
    scene = storyboard.scenes[0]

    prompt = pipeline._build_motion_prompt(storyboard, scene)

    assert scene.continuity.required_start_state in prompt
    assert scene.action in prompt
    assert scene.continuity.ending_state in prompt
    assert "contacting the box" in prompt
    assert "rightward" in prompt
    assert "Moves right around fixed rollers" in prompt
    assert "Guide cargo and remain fixed" in prompt
    assert len(prompt.encode("utf-16-le")) // 2 <= 1000


def test_machine_opening_image_prompt_includes_storyboard_geometry(
    monkeypatch,
):
    monkeypatch.setattr(
        "app.assets.image_generator.IMAGE_PROVIDER",
        "grok",
    )
    storyboard = load_storyboard_file(
        Path(__file__).parents[1]
        / "storyboards"
        / "wastewater_treatment_machine_animation_final.json"
    )
    prompt = build_initial_scene_image_prompt(
        storyboard,
        storyboard.scenes[0],
    )

    for prop in storyboard.props:
        assert prop.name.casefold() in prompt.casefold()
    for required_detail in (
        "complete rectangular front engineering cutaway",
        "horizontal cutaway tank",
        "three chambers",
        "two fixed partitions",
        "completely empty and dry",
        "clean bare tank floors clearly visible",
        "Exclude water, wastewater, oil, FOG, grease, sludge, sediment",
        "suspended solids, grit, foam, splashes, wetness, liquid residue",
        "any liquid anywhere inside the tank",
        "palette applies only to later scenes",
        "layout:",
        "below: sludge drain assembly",
        "neutral background",
        "even lighting",
    ):
        assert required_detail.casefold() in prompt.casefold()
    assert len(prompt.encode("utf-16-le")) // 2 <= 2500

    negative_prompt = build_initial_scene_negative_prompt(
        storyboard,
        storyboard.scenes[0],
    )
    for exclusion in (
        "cropped machinery",
        "irregular walls or openings",
        "duplicated equipment",
        "decorative structures",
        "overhead perspective",
        "text",
        "labels",
        "annotations",
        "watermarks",
    ):
        assert exclusion in negative_prompt
    for exclusion in (
        "no water",
        "wastewater",
        "oil",
        "FOG",
        "sludge",
        "sediment",
        "foam",
        "liquid residue",
    ):
        assert exclusion.casefold() in negative_prompt.casefold()
    assert _token_count(negative_prompt) <= IMAGE_PROMPT_MAX_TOKENS


def test_initial_image_only_prompt_fields_do_not_change_motion_prompt():
    storyboard = load_storyboard_file(
        Path(__file__).parents[1]
        / "storyboards"
        / "wastewater_treatment_machine_animation_final.json"
    )
    scene = storyboard.scenes[0]
    original_motion_prompt = pipeline._build_motion_prompt(storyboard, scene)

    scene.initial_image_prompt_instructions = (
        "The opening image must be completely empty and dry."
    )
    scene.initial_image_negative_prompt = (
        "No water, wastewater, oil, FOG, sludge, sediment, or residue."
    )

    assert pipeline._build_motion_prompt(storyboard, scene) == (
        original_motion_prompt
    )


def test_machine_opening_prompt_uses_complete_inventory_generically():
    storyboard = machine_animation_storyboard("conveyor")
    unassigned_prop = Prop(
        id="GUARD",
        name="Safety guard",
        description="A fixed mesh guard around the drive assembly.",
        continuity_anchor="Mounted beside the drive motor.",
    )
    storyboard.props.append(unassigned_prop)
    storyboard.scenes[0].visual_description += (
        " Keep the mesh safety guard visible beside the drive."
    )

    prompt = build_initial_scene_image_prompt(
        storyboard,
        storyboard.scenes[0],
    )

    for prop in storyboard.props:
        assert prop.name.casefold() in prompt.casefold()
    assert "Separator tank" not in prompt
    assert _token_count(prompt) <= IMAGE_PROMPT_MAX_TOKENS


@pytest.mark.parametrize(
    ("genre", "required_sections"),
    [
        ("motion_graphics", ("Blocking:",)),
        (
            "avatar_explainer",
            ("Participant appearance:", "Dialogue context:"),
        ),
        (
            "multi_character_interaction",
            (
                "Blocking:",
                "Participant appearance:",
                "Objects/components:",
            ),
        ),
        ("machine_animation", ("Component roles:",)),
        (
            "cartoon",
            ("Visual style:", "Participant appearance:"),
        ),
    ],
)
def test_required_genre_context_survives_optional_prompt_overflow(
    monkeypatch,
    genre,
    required_sections,
):
    monkeypatch.setattr(pipeline, "VIDEO_PROVIDER", "runway")
    monkeypatch.setattr(pipeline, "RUNWAY_MODEL", "gen4.5")
    storyboard = genre_storyboard(genre)
    scene = storyboard.scenes[0]
    if genre == "machine_animation":
        storyboard.project.visual_style = "Optional visual detail " * 120
    else:
        scene.visual_description = "Optional visual detail " * 120
    diagnostics = {}

    prompt = pipeline._build_motion_prompt(
        storyboard,
        scene,
        diagnostics,
    )
    strategy = strategy_for_storyboard(storyboard)

    assert scene.action in prompt
    assert all(section in prompt for section in required_sections)
    assert "Optional visual detail Optional visual detail" not in prompt
    assert all(
        section not in diagnostics["video_prompt_omitted_context"]
        for section in strategy.motion_required_sections
    )
    assert diagnostics["video_prompt_character_count"] <= 1000
    assert ".." not in prompt


@pytest.mark.parametrize(
    ("scenario", "required_details"),
    [
        (
            "conveyor",
            (
                "Conveyor belt",
                "Moves right around fixed rollers",
                "Drive motor",
                "remains bolted to the frame",
                "Side rails",
                "Guide cargo and remain fixed",
                "Box",
                "travels with the belt",
                "carries the box rightward",
                "box reaches the chute",
            ),
        ),
        (
            "hydraulic_press",
            (
                "Press ram",
                "Moves downward",
                "Press frame",
                "remains stationary",
                "Press dies",
                "Remain fixed",
                "Metal blank",
                "deforms between the dies",
                "compresses the metal blank",
                "blank is compressed",
            ),
        ),
        (
            "industrial_pump",
            (
                "Impeller",
                "Rotates inside",
                "Pump housing",
                "remains stationary",
                "Pipes",
                "Remain fixed",
                "Liquid",
                "moves from the inlet",
                "moves liquid from the inlet",
                "Liquid exits through the discharge",
            ),
        ),
    ],
)
def test_generic_machine_prompts_distinguish_components_and_materials(
    monkeypatch,
    scenario,
    required_details,
):
    monkeypatch.setattr(pipeline, "VIDEO_PROVIDER", "runway")
    monkeypatch.setattr(pipeline, "RUNWAY_MODEL", "gen4.5")
    storyboard = machine_animation_storyboard(scenario)
    diagnostics = {}
    prompt = pipeline._build_motion_prompt(
        storyboard,
        storyboard.scenes[0],
        diagnostics,
    )

    assert all(
        detail.casefold() in prompt.casefold()
        for detail in required_details
    )
    assert "Component roles:" in prompt
    assert "Avoid: No unintended part motion" in prompt
    assert "Move only named parts/materials; all others stay fixed" in prompt
    assert "duplicate components" in prompt
    assert "face morphing" not in prompt
    assert not any(
        term in prompt.casefold()
        for term in (
            "wastewater",
            "sludge",
            "fog",
            "transfer tee",
            "separator tank",
        )
    )
    assert len(prompt.encode("utf-16-le")) // 2 <= 1000
    assert "safeguards" not in diagnostics["video_prompt_omitted_context"]


def test_genre_specific_prompt_priorities_are_distinct():
    expected_image_sections = {
        "motion_graphics": ("composition", "object_details"),
        "avatar_explainer": ("subject", "opening", "composition"),
        "multi_character_interaction": (
            "participants",
            "composition",
            "objects",
        ),
        "machine_animation": (
            "object_details",
            "composition",
        ),
        "cartoon": ("subject", "style", "visual", "composition"),
    }
    expected_motion_sections = {
        "motion_graphics": "blocking",
        "avatar_explainer": "participant_appearance",
        "multi_character_interaction": "blocking",
        "machine_animation": "safeguards",
        "cartoon": "visual_style",
    }

    for genre in GENRES:
        strategy = strategy_for_storyboard(genre_storyboard(genre))
        assert strategy.image_required_sections == (
            expected_image_sections[genre]
        )
        assert strategy.motion_priority[0] == expected_motion_sections[genre]
        if genre == "machine_animation":
            assert "safeguards" in strategy.motion_required_sections
            assert "blocking" in strategy.motion_required_sections


def _three_scene_genre_storyboard(genre):
    storyboard = genre_storyboard(genre)
    first = storyboard.scenes[0]
    first.duration_seconds = 5
    second = first.model_copy(deep=True)
    second.id = "MIDDLE"
    second.previous_scene_id = first.id
    second.continuity.previous_scene_id = first.id
    second.duration_seconds = 5
    second.continuity.required_start_state = first.continuity.ending_state
    second.continuity.ending_state = "The middle scene state is established."
    third = second.model_copy(deep=True)
    third.id = "FINAL"
    third.previous_scene_id = second.id
    third.continuity.previous_scene_id = second.id
    third.duration_seconds = 5
    third.continuity.required_start_state = second.continuity.ending_state
    third.continuity.ending_state = "The final scene state is established."
    storyboard.scenes = [first, second, third]
    storyboard.project.duration_seconds = 15
    return storyboard, first, second, third


@pytest.mark.parametrize(
    ("genre", "middle_text"),
    [
        (
            "avatar_explainer",
            "Maya remains visible at frame left while the chart is discussed.",
        ),
        (
            "multi_character_interaction",
            "Maya listens while Leo waits at frame right.",
        ),
        (
            "cartoon",
            "Maya reacts while Leo remains beside her with a surprised expression.",
        ),
    ],
)
def test_recurring_characters_remain_relevant_without_scene_assignment(
    monkeypatch,
    genre,
    middle_text,
):
    storyboard, first, middle, third = _three_scene_genre_storyboard(genre)
    first.character_ids = (
        ["PRESENTER_A"]
        if genre == "avatar_explainer"
        else ["PRESENTER_A", "PRESENTER_B"]
    )
    first.continuity.ending_state = "Maya and Leo remain together."
    middle.character_ids = []
    middle.action = middle_text
    middle.visual_description = middle_text
    middle.blocking = (
        "Maya reacts; Leo remains beside her."
        if genre == "cartoon"
        else middle_text
    )
    middle.continuity.character_state = middle_text
    middle.continuity.required_start_state = middle_text
    middle.continuity.ending_state = middle_text
    third.character_ids = (
        ["PRESENTER_A"]
        if genre == "avatar_explainer"
        else ["PRESENTER_A", "PRESENTER_B"]
    )
    third.action = (
        "Maya points to the chart."
        if genre == "avatar_explainer"
        else "Maya and Leo point to the chart together."
    )
    third.visual_description = (
        "Maya stands beside a simple chart."
        if genre == "avatar_explainer"
        else "Maya and Leo stand beside a simple chart."
    )
    third.continuity.character_state = third.visual_description
    third.continuity.required_start_state = third.visual_description
    third.continuity.ending_state = "The chart remains visible."

    middle_context = strategy_for_storyboard(storyboard)._context(
        storyboard,
        middle,
    )
    assert middle_context.active_characters == ()
    expected_names = (
        ["Maya"]
        if genre == "avatar_explainer"
        else ["Maya", "Leo"]
    )
    assert [character.name for character in middle_context.characters] == (
        expected_names
    )
    assert [character.name for character in middle_context.persistent_characters] == (
        expected_names
    )

    third_context = strategy_for_storyboard(storyboard)._context(
        storyboard,
        third,
    )
    assert [character.name for character in third_context.characters] == (
        ["Maya"]
        if genre == "avatar_explainer"
        else ["Maya", "Leo"]
    )

    monkeypatch.setattr(pipeline, "VIDEO_PROVIDER", "runway")
    monkeypatch.setattr(pipeline, "RUNWAY_MODEL", "gen4.5")
    middle_image = build_continuity_image_prompt(
        storyboard,
        middle,
        reference_frames=["previous.png"],
    )
    middle_motion = pipeline._build_motion_prompt(storyboard, middle)
    third_motion = pipeline._build_motion_prompt(storyboard, third)
    assert "Maya" in middle_image and "Maya" in middle_motion
    assert "blue jacket" in middle_image and "blue jacket" in middle_motion
    if genre == "avatar_explainer":
        assert "Leo" not in middle_motion
    else:
        assert "Leo" in middle_image and "Leo" in middle_motion
        assert "curly brown hair" in middle_image
        assert "curly brown hair" in middle_motion
    if genre == "cartoon":
        assert "surprised expression" in middle_motion
    assert "Maya" in third_motion

    unrelated = third.model_copy(deep=True)
    unrelated.id = "UNRELATED"
    unrelated.character_ids = (
        ["PRESENTER_A"]
        if genre == "avatar_explainer"
        else ["PRESENTER_A"]
    )
    unrelated.action = "A graphic title appears."
    unrelated.visual_description = "A chart fills the frame."
    unrelated.continuity.character_state = "The chart is visible."
    unrelated.continuity.required_start_state = "A blank chart."
    unrelated.continuity.ending_state = "The chart is complete."
    unrelated.blocking = "Keep the chart centered."
    unrelated.dialogue = "Maya mentions Leo's report."
    # Neither recurring participant is pulled in solely because the asset
    # appears elsewhere in the storyboard.
    unrelated.character_ids = []
    unrelated.prop_ids = []
    unrelated_context = strategy_for_storyboard(storyboard)._context(
        storyboard,
        unrelated,
    )
    assert unrelated_context.characters == ()
    unrelated_motion = pipeline._build_motion_prompt(
        storyboard,
        unrelated,
    )
    assert "Presenter identity: Maya" not in unrelated_motion
    assert "Participant appearance: Maya" not in unrelated_motion
    assert "Character design: Maya" not in unrelated_motion
    assert "Participant appearance: Leo" not in unrelated_motion


def test_prop_context_separates_current_recurring_referenced_and_unused():
    storyboard, first, middle, third = _three_scene_genre_storyboard(
        "machine_animation"
    )
    first.prop_ids = ["GEAR"]
    middle.prop_ids = ["ROD"]
    third.prop_ids = ["GEAR"]
    middle.action = "The connecting rod moves; the gear remains visible."
    middle.visual_description = "The gear remains stationary as rod moves."
    middle.continuity.character_state = "Gear remains visible."
    middle.continuity.required_start_state = (
        "The gear and connecting rod remain connected; Document stays visible."
    )
    middle.continuity.ending_state = "The rod has moved; gear remains fixed."
    third.prop_ids = ["GEAR"]
    storyboard.props.append(
        type(storyboard.props[0])(
            id="UNUSED",
            name="Unlisted pump",
            description="An unrelated catalog pump.",
        )
    )
    storyboard.props.append(
        type(storyboard.props[0])(
            id="FUTURE_VALVE",
            name="Future valve",
            description="A one-off valve assigned to a later scene.",
        )
    )
    third.prop_ids = ["GEAR", "FUTURE_VALVE"]

    context = strategy_for_storyboard(storyboard)._context(storyboard, middle)
    assert [prop.id for prop in context.props] == ["ROD"]
    assert [prop.id for prop in context.persistent_props] == ["GEAR"]
    assert {prop.id for prop in context.referenced_props} == {
        "GEAR",
        "ROD",
        "FUTURE_VALVE",
    }
    assert {prop.id for prop in context.unused_props} == (
        {prop.id for prop in storyboard.props}
        - {"GEAR", "ROD", "FUTURE_VALVE"}
    )
    assert "UNUSED" in {prop.id for prop in context.unused_props}
    assert [prop.id for prop in context.relevant_props] == [
        "ROD",
        "DOCUMENT",
        "GEAR",
    ]
    assert "FUTURE_VALVE" not in {
        prop.id for prop in context.relevant_props
    }

    unrelated = third.model_copy(deep=True)
    unrelated.id = "UNRELATED"
    unrelated.prop_ids = []
    unrelated.action = "The inlet water moves through the tank."
    unrelated.visual_description = "Water flows at the inlet."
    unrelated.continuity.character_state = "The inlet is active."
    unrelated.continuity.required_start_state = "Water is at the inlet."
    unrelated.continuity.ending_state = "Water enters the tank."
    unrelated.dialogue = "The future valve is mentioned."
    storyboard.scenes.append(unrelated)
    unrelated_context = strategy_for_storyboard(storyboard)._context(
        storyboard,
        unrelated,
    )
    assert [prop.id for prop in unrelated_context.relevant_props] == []
    assert "Unlisted pump" not in unrelated_context.relevant_prop_identity
    unrelated_prompt = pipeline._build_motion_prompt(
        storyboard,
        unrelated,
    )
    assert "Objects/components: Future valve" not in unrelated_prompt
    assert "Objects/components: Unlisted pump" not in unrelated_prompt


def test_machine_motion_prompt_retains_referenced_system_and_active_parts(
    monkeypatch,
):
    storyboard = genre_storyboard("machine_animation")
    storyboard.project.duration_seconds = 15
    storyboard.locations[0].description = (
        "Transparent three-chamber separator tank with fixed geometry."
    )
    storyboard.locations[0].continuity_anchor = (
        "Inlet left, connected transfer tees between chambers, outlet right."
    )
    first = storyboard.scenes[0]
    first.duration_seconds = 5
    first.prop_ids = ["GEAR"]
    first.continuity.ending_state = "The gear is stationary."
    second = first.model_copy(deep=True)
    second.id = "MIDDLE"
    second.previous_scene_id = first.id
    second.continuity.previous_scene_id = first.id
    second.duration_seconds = 5
    second.prop_ids = ["GEAR"]
    second.action = "The gear turns while the tank remains fixed."
    second.continuity.required_start_state = first.continuity.ending_state
    second.continuity.ending_state = "The gear has turned."
    third = second.model_copy(deep=True)
    third.id = "FINAL"
    third.previous_scene_id = second.id
    third.continuity.previous_scene_id = second.id
    third.duration_seconds = 5
    third.prop_ids = ["ROD"]
    third.action = "The rod moves as driven by the connected gear."
    third.continuity.required_start_state = second.continuity.ending_state
    third.continuity.ending_state = "The rod has moved."
    storyboard.scenes = [first, second, third]

    context = strategy_for_storyboard(storyboard)._context(storyboard, third)
    assert [prop.id for prop in context.persistent_props] == ["GEAR"]
    assert context.prop_names == "Connecting rod"

    monkeypatch.setattr(pipeline, "VIDEO_PROVIDER", "runway")
    monkeypatch.setattr(pipeline, "RUNWAY_MODEL", "gen4.5")
    prompt = pipeline._build_motion_prompt(storyboard, third)

    assert "Transparent three-chamber separator tank" in prompt
    assert "Inlet left" in prompt
    assert "gear" in prompt.casefold()
    assert "Connecting rod" in prompt
    assert "Component roles: Connecting rod:" in prompt
    assert "Active: Connecting rod" not in prompt
    assert "Growth bars" not in prompt
    assert "Document" not in prompt
    assert len(prompt.encode("utf-16-le")) // 2 <= 1000


def test_motion_graphics_resolves_dashboard_layout_and_logo_motion(
    monkeypatch,
):
    storyboard, first, middle, third = _three_scene_genre_storyboard(
        "motion_graphics"
    )
    storyboard.props = [
        Prop(
            id="CIRCLE",
            name="Blue circle",
            description="A blue geometric circle.",
            continuity_anchor="Moves horizontally.",
        ),
        Prop(
            id="TRIANGLE",
            name="Gold triangle",
            description="A gold geometric triangle.",
            continuity_anchor="Remains fixed.",
        ),
        Prop(
            id="DASHBOARD_GRID",
            name="Dashboard grid",
            description="A fixed data grid.",
            continuity_anchor="Stays behind the metrics.",
        ),
        Prop(
            id="UNRELATED_ENGINE",
            name="Car engine",
            description="An unrelated catalog asset.",
        ),
    ]
    first.prop_ids = ["CIRCLE", "TRIANGLE"]
    first.action = "The blue circle enters from the left."
    first.visual_description = (
        "The blue circle and gold triangle form a geometric logo."
    )
    first.blocking = "Keep the gold triangle fixed."
    middle.prop_ids = ["CIRCLE"]
    middle.action = (
        "The blue circle moves right beside the stationary gold triangle."
    )
    middle.visual_description = (
        "The blue circle enters a fixed dashboard grid."
    )
    middle.blocking = (
        "Keep the dashboard grid and gold triangle stationary."
    )
    middle.continuity.required_start_state = (
        "The blue circle is left of the gold triangle."
    )
    middle.continuity.ending_state = (
        "The blue circle rests beside the stationary gold triangle."
    )
    third.prop_ids = ["TRIANGLE", "DASHBOARD_GRID"]
    third.action = "The blue circle exits right; the gold triangle stays fixed."
    third.visual_description = (
        "The gold triangle remains beside the fixed dashboard grid."
    )
    third.blocking = "Keep the gold triangle and dashboard grid stationary."
    third.continuity.required_start_state = (
        "The blue circle is beside the gold triangle."
    )
    third.continuity.ending_state = (
        "The blue circle has left; the gold triangle remains."
    )
    storyboard.scenes = [first, middle, third]

    context = strategy_for_storyboard(storyboard)._context(storyboard, middle)
    assert [prop.name for prop in context.props] == ["Blue circle"]
    assert [prop.name for prop in context.relevant_props] == [
        "Blue circle",
        "Gold triangle",
        "Dashboard grid",
    ]
    assert [prop.name for prop in context.action_props] == [
        "Blue circle",
        "Gold triangle",
    ]

    monkeypatch.setattr(pipeline, "VIDEO_PROVIDER", "runway")
    monkeypatch.setattr(pipeline, "RUNWAY_MODEL", "gen4.5")
    image_prompt = build_continuity_image_prompt(
        storyboard,
        middle,
        reference_frames=["previous.png"],
    )
    motion_prompt = pipeline._build_motion_prompt(storyboard, middle)

    assert "blue circle" in image_prompt.casefold()
    assert "gold triangle" in image_prompt.casefold()
    assert "dashboard grid" in image_prompt.casefold()
    assert "car engine" not in image_prompt.casefold()
    assert "moves right" in motion_prompt
    assert "stationary gold triangle" in motion_prompt
    assert "enters" in motion_prompt
    assert len(motion_prompt.encode("utf-16-le")) // 2 <= 1000
    exit_prompt = pipeline._build_motion_prompt(storyboard, third)
    assert "blue circle exits right" in exit_prompt.casefold()
    assert "gold triangle stays fixed" in exit_prompt.casefold()


def test_avatar_prompt_keeps_presenter_identity_through_changed_gesture(
    monkeypatch,
):
    storyboard, first, middle, third = _three_scene_genre_storyboard(
        "avatar_explainer"
    )
    first.character_ids = ["PRESENTER_A"]
    middle.character_ids = []
    middle.action = (
        "Maya raises her right hand, smiles, and shifts her gaze to the chart."
    )
    middle.visual_description = (
        "Maya gestures toward a chart against the unchanged studio background."
    )
    middle.blocking = "Keep Maya centered; the background remains fixed."
    middle.continuity.character_state = (
        "Maya has a calm expression and faces the camera."
    )
    middle.continuity.required_start_state = (
        "Maya faces the camera with her hand lowered."
    )
    middle.continuity.ending_state = (
        "Maya smiles with her hand raised and looks toward the chart."
    )
    third.character_ids = ["PRESENTER_A"]

    context = strategy_for_storyboard(storyboard)._context(storyboard, middle)
    assert context.active_characters == ()
    assert [character.name for character in context.characters] == ["Maya"]
    assert [character.name for character in context.action_characters] == [
        "Maya"
    ]

    monkeypatch.setattr(pipeline, "VIDEO_PROVIDER", "runway")
    monkeypatch.setattr(pipeline, "RUNWAY_MODEL", "gen4.5")
    image_prompt = build_continuity_image_prompt(
        storyboard,
        middle,
        reference_frames=["previous.png"],
    )
    motion_prompt = pipeline._build_motion_prompt(storyboard, middle)

    assert "Maya" in image_prompt and "blue jacket" in image_prompt
    assert "Maya raises her right hand" in motion_prompt
    assert "smiles" in motion_prompt and "gaze to the chart" in motion_prompt
    assert len(motion_prompt.encode("utf-16-le")) // 2 <= 1000


def test_interaction_context_resolves_handover_and_stationary_participant(
    monkeypatch,
):
    storyboard, first, middle, third = _three_scene_genre_storyboard(
        "multi_character_interaction"
    )
    storyboard.characters.append(
        Character(
            id="PRESENTER_C",
            name="Nia",
            appearance=CharacterAppearance(
                age=29,
                hair="long black hair",
                clothing="green shirt",
                facial_features="oval face",
                physical_description="slim build",
            ),
        )
    )
    storyboard.props = [
        Prop(
            id="REPORT",
            name="Report",
            description="A printed report.",
            continuity_anchor="Passed from Maya to Leo.",
        )
    ]
    middle.character_ids = []
    middle.prop_ids = []
    middle.action = (
        "Maya hands the report to Leo as Nia enters from the right and then "
        "stays seated."
    )
    middle.visual_description = (
        "Maya stands left, Leo receives the report at right, and Nia remains "
        "seated in the background."
    )
    middle.blocking = (
        "Keep Maya left and Leo right; Nia stays seated in the background."
    )
    middle.continuity.required_start_state = (
        "Maya holds the report; Leo waits; Nia is seated."
    )
    middle.continuity.ending_state = (
        "Leo holds the report; Nia remains seated."
    )
    first.character_ids = ["PRESENTER_A", "PRESENTER_B"]
    first.prop_ids = ["REPORT"]
    third.character_ids = ["PRESENTER_A", "PRESENTER_B"]
    third.prop_ids = ["REPORT"]

    context = strategy_for_storyboard(storyboard)._context(storyboard, middle)
    assert [character.name for character in context.characters] == [
        "Maya",
        "Leo",
        "Nia",
    ]
    assert [character.name for character in context.action_characters] == [
        "Maya",
        "Leo",
        "Nia",
    ]
    assert [prop.name for prop in context.action_props] == ["Report"]

    monkeypatch.setattr(pipeline, "VIDEO_PROVIDER", "runway")
    monkeypatch.setattr(pipeline, "RUNWAY_MODEL", "gen4.5")
    image_prompt = build_continuity_image_prompt(
        storyboard,
        middle,
        reference_frames=["previous.png"],
    )
    motion_prompt = pipeline._build_motion_prompt(storyboard, middle)

    assert "Maya" in image_prompt and "Leo" in image_prompt and "Nia" in image_prompt
    assert "Maya hands the report to Leo" in motion_prompt
    assert "Nia enters from the right" in motion_prompt
    assert "stays seated" in motion_prompt
    assert len(motion_prompt.encode("utf-16-le")) // 2 <= 1000
    third.action = "Nia exits left while Maya and Leo remain in place."
    third.visual_description = "Maya and Leo remain; Nia exits frame left."
    third.blocking = "Keep Maya and Leo stationary."
    third.continuity.required_start_state = (
        "Maya and Leo stand together; Nia is at frame right."
    )
    third.continuity.ending_state = (
        "Nia has exited; Maya and Leo remain in place."
    )
    exit_prompt = pipeline._build_motion_prompt(storyboard, third)
    assert "Nia exits left" in exit_prompt
    assert "Maya and Leo remain in place" in exit_prompt


def test_machine_prompt_keeps_referenced_engine_context_and_material_flow(
    monkeypatch,
):
    storyboard, first, middle, third = _three_scene_genre_storyboard(
        "machine_animation"
    )
    storyboard.props = [
        Prop(
            id="PISTON",
            name="Piston",
            description="",
        ),
        Prop(
            id="ENGINE_BLOCK",
            name="Engine block",
            description="",
        ),
        Prop(
            id="CRANKSHAFT",
            name="Crankshaft",
            description="",
        ),
        Prop(
            id="COOLANT",
            name="Coolant",
            description="",
        ),
        Prop(
            id="ROBOT_ARM",
            name="Robotic arm",
            description="Unrelated future machine.",
        ),
    ]
    storyboard.locations[0].description = (
        "Automobile engine cutaway with a fixed engine block."
    )
    storyboard.locations[0].continuity_anchor = (
        "Piston, crankshaft and coolant remain inside the engine assembly."
    )
    first.prop_ids = ["ENGINE_BLOCK"]
    middle.prop_ids = ["PISTON"]
    middle.action = (
        "The piston moves down while coolant flows toward the crankshaft; "
        "the engine block remains stationary."
    )
    middle.visual_description = "Engine, piston, crankshaft, coolant."
    middle.blocking = (
        "Piston down; coolant to crankshaft; engine block fixed."
    )
    middle.continuity.required_start_state = (
        "Piston raised; coolant is in the engine passage."
    )
    middle.continuity.ending_state = (
        "Piston lowered; coolant reaches the crankshaft; engine block fixed."
    )
    third.prop_ids = ["ROBOT_ARM"]
    storyboard.scenes = [first, middle, third]

    context = strategy_for_storyboard(storyboard)._context(storyboard, middle)
    assert [prop.name for prop in context.relevant_props] == [
        "Piston",
        "Engine block",
        "Crankshaft",
        "Coolant",
    ]
    assert [prop.name for prop in context.action_props] == [
        "Piston",
        "Engine block",
        "Crankshaft",
        "Coolant",
    ]

    monkeypatch.setattr(pipeline, "VIDEO_PROVIDER", "runway")
    monkeypatch.setattr(pipeline, "RUNWAY_MODEL", "gen4.5")
    image_prompt = build_continuity_image_prompt(
        storyboard,
        middle,
        reference_frames=["previous.png"],
    )
    motion_prompt = pipeline._build_motion_prompt(storyboard, middle)

    assert "Engine block" in image_prompt
    assert "Crankshaft" in image_prompt
    assert "Coolant" in image_prompt
    assert "Robotic arm" not in image_prompt
    assert "piston moves down" in motion_prompt.casefold()
    assert "engine block remains stationary" in motion_prompt.casefold()
    assert "piston moves down" in motion_prompt.casefold()
    assert "Active: Piston" not in motion_prompt
    assert len(motion_prompt.encode("utf-16-le")) // 2 <= 1000


def test_robotic_arm_prompt_distinguishes_joint_motion_and_fixed_base(
    monkeypatch,
):
    storyboard = genre_storyboard("machine_animation")
    storyboard.locations[0].name = "Robotic arm cell"
    storyboard.locations[0].description = (
        "Industrial arm with fixed base and articulated joints."
    )
    storyboard.props = [
        Prop(
            id="BASE",
            name="Arm base",
            description="Fixed mounting base.",
        ),
        Prop(
            id="SHOULDER",
            name="Shoulder joint",
            description="Rotating arm joint.",
        ),
        Prop(
            id="GRIPPER",
            name="Gripper",
            description="End-effector jaws.",
        ),
        Prop(
            id="SAMPLE",
            name="Test sample",
            description="Small metal sample.",
        ),
        Prop(
            id="ENGINE",
            name="Car engine",
            description="Unrelated asset.",
        ),
    ]
    scene = storyboard.scenes[0]
    scene.prop_ids = ["SHOULDER"]
    scene.action = (
        "The shoulder joint pivots and lowers the gripper to grasp the test "
        "sample while the arm base remains fixed."
    )
    scene.visual_description = (
        "Show the base, shoulder joint, gripper and test sample."
    )
    scene.blocking = (
        "The gripper moves down; the sample is picked up; the base stays fixed."
    )
    scene.continuity.required_start_state = (
        "The gripper is raised above the sample."
    )
    scene.continuity.ending_state = (
        "The gripper holds the sample; the base remains fixed."
    )

    context = strategy_for_storyboard(storyboard)._context(storyboard, scene)
    assert [prop.name for prop in context.relevant_props] == [
        "Shoulder joint",
        "Arm base",
        "Gripper",
        "Test sample",
    ]

    monkeypatch.setattr(pipeline, "VIDEO_PROVIDER", "runway")
    monkeypatch.setattr(pipeline, "RUNWAY_MODEL", "gen4.5")
    image_prompt = build_initial_scene_image_prompt(storyboard, scene)
    motion_prompt = pipeline._build_motion_prompt(storyboard, scene)

    assert "Arm base" in image_prompt and "Gripper" in image_prompt
    assert "Test sample" in image_prompt
    assert "Car engine" not in image_prompt
    assert "pivots" in motion_prompt
    assert "base remains fixed" in motion_prompt
    assert len(motion_prompt.encode("utf-16-le")) // 2 <= 1000


@pytest.mark.parametrize(
    ("scene_id", "required_details"),
    [
        (
            "scene_001",
            (
                "All chambers empty and dry",
                "No water, wastewater, oil, FOG, grease",
                "sediment, solids, grit, foam, wetness, splashes or residue",
            ),
        ),
        (
            "scene_006",
            (
                "dark particles sink into bottom sludge",
                "amber FOG droplets rise above middle water",
                "no floating solids, sinking oil, disappearing material",
            ),
        ),
        (
            "scene_007",
            (
                "Belt contacts amber FOG",
                "lifts surface FOG around fixed rollers into the receiver",
                "water and sludge stay in chamber two",
                "No water or sludge on belt",
            ),
        ),
        (
            "scene_008",
            (
                "Separated middle water flows through tee two",
                "fills chamber three to outlet level",
                "FOG is collected",
                "sludge remains in chamber two",
            ),
        ),
        (
            "scene_009",
            (
                "Clarified non-potable water fills chamber three to outlet level",
                "Clarified, non-potable water exits through the fixed right outlet",
                "FOG is collected",
                "sludge remains in chamber two",
            ),
        ),
    ],
)
def test_wastewater_machine_motion_preserves_scene_roles_and_physics(
    monkeypatch,
    scene_id,
    required_details,
):
    storyboard_path = (
        Path(__file__).resolve().parents[1]
        / "storyboards"
        / "wastewater_treatment_machine_animation_final.json"
    )
    storyboard = load_storyboard_file(storyboard_path)
    monkeypatch.setattr(pipeline, "VIDEO_PROVIDER", "runway")
    monkeypatch.setattr(pipeline, "RUNWAY_MODEL", "gen4.5")
    monkeypatch.setattr(pipeline, "IMAGE_PROVIDER", "grok")
    monkeypatch.setattr(
        "app.assets.image_generator.IMAGE_PROVIDER",
        "grok",
    )

    report = pipeline.preflight_storyboard(storyboard)
    scene_index = next(
        index
        for index, scene in enumerate(storyboard.scenes)
        if scene.id == scene_id
    )
    prompt = report.motion_prompts[scene_index]
    diagnostics = report.motion_prompt_diagnostics[scene_index]

    assert all(detail.casefold() in prompt.casefold() for detail in required_details)
    assert "Component roles: ." not in prompt
    assert "System:" in prompt
    assert prompt.count("Left-to-right: inlet") == 1
    assert "Recurring asset identities:" not in prompt
    assert "Environment: Three-compartment separator" not in prompt
    assert diagnostics["video_prompt_character_count"] <= 1000
    assert diagnostics["video_prompt_character_count"] == (
        len(prompt.encode("utf-16-le")) // 2
    )
    if scene_id == "scene_007":
        assert "visual" in diagnostics["video_prompt_selected_context"]
        assert "blocking" in diagnostics["video_prompt_selected_context"]
        assert "blocking" not in diagnostics["video_prompt_omitted_context"]


def test_wastewater_scene_three_constraints_survive_runway_prompt_fit(
    monkeypatch,
):
    storyboard = load_storyboard_file(
        Path(__file__).resolve().parents[1]
        / "storyboards"
        / "wastewater_treatment_machine_animation_final.json"
    )
    monkeypatch.setattr(pipeline, "VIDEO_PROVIDER", "runway")
    monkeypatch.setattr(pipeline, "RUNWAY_MODEL", "grok_imagine_1_5")
    scene = next(scene for scene in storyboard.scenes if scene.id == "scene_003")
    diagnostics = {}

    prompt = pipeline._build_motion_prompt(
        storyboard,
        scene,
        diagnostics,
    )

    assert diagnostics["video_prompt_character_count"] <= 1000
    assert "blocking" in diagnostics["video_prompt_selected_context"]
    assert "blocking" not in diagnostics["video_prompt_omitted_context"]
    for constraint in (
        "No liquid in chambers two or three, belt, skimmer, receiver, "
        "upper channels or outlet",
        "no flow through tee two",
        "no FOG separation or sludge settling",
        "no text, labels, arrows, captions or annotations",
        "Only chamber one fills to tee one",
        "chambers two, three and outlet stay dry",
    ):
        assert constraint.casefold() in prompt.casefold()


def test_wastewater_scene_states_are_sequential_and_contained(
    monkeypatch,
):
    storyboard = load_storyboard_file(
        Path(__file__).resolve().parents[1]
        / "storyboards"
        / "wastewater_treatment_machine_animation_final.json"
    )
    monkeypatch.setattr(pipeline, "VIDEO_PROVIDER", "runway")
    monkeypatch.setattr(pipeline, "RUNWAY_MODEL", "grok_imagine_1_5")
    scenes = {scene.id: scene for scene in storyboard.scenes}
    scene_003 = scenes["scene_003"]
    scene_004 = scenes["scene_004"]
    scene_005 = scenes["scene_005"]
    assert scene_004.continuity.required_start_state == (
        scene_003.continuity.ending_state
    )
    assert scene_005.continuity.required_start_state == (
        scene_004.continuity.ending_state
    )
    assert "fills toward tee one" in scene_003.action.casefold()
    assert "transfers through submerged tee one" in scene_004.action.casefold()
    assert "fills progressively" in scene_005.action.casefold()
    assert "chambers two and three" in scene_003.continuity.ending_state.casefold()
    assert "dry" in scene_003.continuity.ending_state.casefold()
    assert "chamber three" in scene_004.continuity.ending_state.casefold()
    assert "dry" in scene_004.continuity.ending_state.casefold()
    assert "chamber three" in scene_005.continuity.ending_state.casefold()
    assert "dry" in scene_005.continuity.ending_state.casefold()

    for scene in storyboard.scenes[:8]:
        ending_state = scene.continuity.ending_state.casefold()
        assert "outlet" in ending_state and "dry" in ending_state
    assert "outlet" in scenes["scene_008"].continuity.required_start_state.casefold()
    assert "dry" in scenes["scene_008"].continuity.required_start_state.casefold()
    assert "outlet is dry" in scenes["scene_009"].continuity.required_start_state.casefold()
    for scene in storyboard.scenes[:7]:
        ending_state = scene.continuity.ending_state.casefold()
        assert "dry" in ending_state
        assert (
            "chamber three" in ending_state
            or "chambers two and three" in ending_state
            or "all chambers" in ending_state
        )


def test_machine_animation_prompt_fails_when_required_blocking_overflows(
    monkeypatch,
):
    storyboard = machine_animation_storyboard("conveyor")
    storyboard.scenes[0].blocking = "Critical blocking detail. " * 120
    monkeypatch.setattr(pipeline, "VIDEO_PROVIDER", "runway")
    monkeypatch.setattr(pipeline, "RUNWAY_MODEL", "gen4.5")

    with pytest.raises(PromptLimitError) as exc_info:
        pipeline._build_motion_prompt(storyboard, storyboard.scenes[0])

    assert "blocking" in " ".join(exc_info.value.required_fields).casefold()


def test_wastewater_storyboard_duration_continuity_and_fixed_geometry(
    monkeypatch,
):
    storyboard_path = (
        Path(__file__).resolve().parents[1]
        / "storyboards"
        / "wastewater_treatment_machine_animation_final.json"
    )
    storyboard = load_storyboard_file(storyboard_path)
    monkeypatch.setattr(pipeline, "VIDEO_PROVIDER", "runway")
    monkeypatch.setattr(pipeline, "RUNWAY_MODEL", "grok_imagine_1_5")
    monkeypatch.setattr(pipeline, "IMAGE_PROVIDER", "grok")
    monkeypatch.setattr(
        "app.assets.image_generator.IMAGE_PROVIDER",
        "grok",
    )

    report = pipeline.preflight_storyboard(storyboard)
    scenes = storyboard.scenes

    assert [scene.id for scene in scenes] == [
        f"scene_{index:03d}" for index in range(1, 10)
    ]
    assert [scene.duration_seconds for scene in scenes] == [
        4, 3, 4, 4, 4, 5, 4, 4, 3
    ]
    assert sum(scene.duration_seconds for scene in scenes) == 35
    assert storyboard.project.duration_seconds == 35
    assert all(
        scene.camera.movement == "Locked"
        and scene.visual_continuity == "Same tank geometry and fixed camera."
        for scene in scenes
    )
    for previous, current in zip(scenes, scenes[1:]):
        assert current.previous_scene_id == previous.id
        assert current.continuity.previous_scene_id == previous.id
        assert current.continuity.required_start_state == (
            previous.continuity.ending_state
        )
    assert all(
        len(prompt.encode("utf-16-le")) // 2 <= 1000
        for prompt in report.motion_prompts
    )
    assert all(
        diagnostics["image_prompt_length"]
        <= diagnostics["image_prompt_length_limit"]
        for diagnostics in report.image_prompt_diagnostics
    )
    scene_008 = next(scene for scene in scenes if scene.id == "scene_008")
    monkeypatch.setattr(image_generator, "IMAGE_PROVIDER", "stable_diffusion")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    image_diagnostics = {}
    image_prompt = build_scene_image_prompt(
        storyboard,
        scene_008,
        image_diagnostics,
    )
    assert image_diagnostics["image_prompt_token_count"] <= (
        IMAGE_PROMPT_MAX_TOKENS
    )
    assert "Composition:" in image_prompt
    assert "tee two" in image_prompt.casefold()


def test_cartoon_identity_survives_environment_and_expression_changes(
    monkeypatch,
):
    storyboard, first, middle, third = _three_scene_genre_storyboard("cartoon")
    middle.character_ids = []
    middle.location_id = "FOREST"
    middle.action = (
        "Maya smiles and raises her hand while the forest stays still."
    )
    middle.visual_description = "Maya smiles in the forest."
    middle.blocking = "Keep Maya centered; trees stay fixed."
    middle.continuity.required_start_state = (
        "Maya has a neutral expression in the forest."
    )
    middle.continuity.character_state = (
        "Maya has a neutral expression in the forest."
    )
    middle.continuity.ending_state = (
        "Maya smiles with her hand raised; the forest remains unchanged."
    )
    storyboard.locations.append(
        Location(
            id="FOREST",
            name="Forest clearing",
            description="A quiet forest clearing.",
            lighting="Soft daylight through trees.",
            visual_style="Clean cartoon linework.",
            continuity_anchor="The forest remains fixed.",
        )
    )

    context = strategy_for_storyboard(storyboard)._context(storyboard, middle)
    assert [character.name for character in context.characters] == ["Maya"]
    assert context.location.name == "Forest clearing"

    monkeypatch.setattr(pipeline, "VIDEO_PROVIDER", "runway")
    monkeypatch.setattr(pipeline, "RUNWAY_MODEL", "gen4.5")
    image_prompt = build_continuity_image_prompt(
        storyboard,
        middle,
        reference_frames=["previous.png"],
    )
    motion_prompt = pipeline._build_motion_prompt(storyboard, middle)

    assert "Maya" in image_prompt and "blue jacket" in image_prompt
    assert "Forest clearing" in image_prompt
    assert "Maya smiles and raises her hand" in motion_prompt
    assert "forest stays still" in motion_prompt
    assert len(motion_prompt.encode("utf-16-le")) // 2 <= 1000


def test_recurring_asset_context_survives_scene_specific_prop_selection(
    monkeypatch,
):
    storyboard = genre_storyboard("multi_character_interaction")
    first = storyboard.scenes[0]
    first.prop_ids = ["DOCUMENT"]
    second = first.model_copy(deep=True)
    second.id = "MIDDLE"
    second.previous_scene_id = first.id
    second.continuity.previous_scene_id = first.id
    second.prop_ids = []
    second.continuity.required_start_state = (
        "Maya and Leo wait beside the Document."
    )
    third = second.model_copy(deep=True)
    third.id = "FINAL"
    third.previous_scene_id = second.id
    third.continuity.previous_scene_id = second.id
    third.prop_ids = ["DOCUMENT"]
    storyboard.scenes = [first, second, third]

    context = strategy_for_storyboard(storyboard)._context(storyboard, second)
    assert context.prop_identity == ""
    assert context.persistent_prop_identity.startswith("Document")

    monkeypatch.setattr(pipeline, "VIDEO_PROVIDER", "runway")
    monkeypatch.setattr(pipeline, "RUNWAY_MODEL", "gen4.5")
    prompt = pipeline._build_motion_prompt(storyboard, second)

    assert "Recurring asset identities: Document" in prompt


def test_genre_prompt_diagnostics_report_selected_and_omitted_sections():
    storyboard = genre_storyboard("motion_graphics")
    storyboard.project.visual_style = "A highly detailed visual style " * 20
    diagnostics = {}

    prompt = build_initial_scene_image_prompt(
        storyboard,
        storyboard.scenes[0],
        compilation_diagnostics=diagnostics,
    )

    assert _token_count(prompt) <= IMAGE_PROMPT_MAX_TOKENS
    assert diagnostics["genre"] == "motion_graphics"
    assert diagnostics["scene_id"] == storyboard.scenes[0].id
    assert diagnostics["image_prompt_counting_unit"] == "CLIP tokens"
    assert diagnostics["image_prompt_token_count"] == _token_count(prompt)
    assert diagnostics["selected_prompt_sections"]
    assert "Visual style" in diagnostics["omitted_optional_sections"]


def test_genre_continuity_image_prompt_keeps_reference_instruction():
    storyboard = genre_storyboard("machine_animation")
    prompt = build_continuity_image_prompt(
        storyboard,
        storyboard.scenes[0],
        reference_frames=["previous.png"],
    )

    assert "Preserve reference composition and object positions" in prompt
    assert _token_count(prompt) <= IMAGE_PROMPT_MAX_TOKENS


def test_genre_image_prompt_fails_when_essential_composition_overflows():
    storyboard = genre_storyboard("motion_graphics")
    scene = storyboard.scenes[0]
    scene.blocking = "Keep the layout visible " * 100

    with pytest.raises(PromptLimitError) as exc_info:
        build_initial_scene_image_prompt(storyboard, scene)

    error = exc_info.value
    assert error.scene_id == scene.id
    assert error.actual_length > error.limit == IMAGE_PROMPT_MAX_TOKENS
    assert "Composition" in error.required_fields


def test_preflight_compiles_an_image_prompt_for_each_scene():
    storyboard = genre_storyboard("motion_graphics")
    first_scene = storyboard.scenes[0]
    first_scene.duration_seconds = 3
    second_scene = first_scene.model_copy(deep=True)
    second_scene.id = "CONTINUATION"
    second_scene.previous_scene_id = first_scene.id
    second_scene.continuity.previous_scene_id = first_scene.id
    second_scene.duration_seconds = 3
    second_scene.continuity.required_start_state = (
        first_scene.continuity.ending_state
    )
    second_scene.continuity.ending_state = "The chart remains complete."
    storyboard.scenes = [first_scene, second_scene]
    storyboard.project.duration_seconds = 6

    report = pipeline.preflight_storyboard(storyboard)

    assert len(report.scene_image_prompts) == 2
    assert "Reference: Preserve reference composition" in (
        report.scene_image_prompts[1]
    )
    assert all(
        _token_count(prompt) <= IMAGE_PROMPT_MAX_TOKENS
        for prompt in report.scene_image_prompts
    )


def test_genre_runway_prompt_is_capped_at_1000_for_grok(monkeypatch):
    storyboard = genre_storyboard("cartoon")
    storyboard.scenes[0].visual_description = "Detailed scenery. " * 100
    monkeypatch.setattr(pipeline, "VIDEO_PROVIDER", "runway")
    monkeypatch.setattr(pipeline, "RUNWAY_MODEL", "grok_imagine_1_5")

    diagnostics = {}
    prompt = pipeline._build_motion_prompt(
        storyboard,
        storyboard.scenes[0],
        compilation_diagnostics=diagnostics,
    )

    assert len(prompt.encode("utf-16-le")) // 2 <= 1000
    assert diagnostics["video_prompt_character_limit"] == 1000
    assert diagnostics["video_prompt_omitted_context"]
    assert diagnostics["video_prompt_optimization_required"] is True


def test_exact_genre_motion_prompt_reaches_shared_generation_call(
    monkeypatch,
    tmp_path,
):
    storyboard = genre_storyboard("multi_character_interaction")
    calls = {}

    def fake_generate_image(**kwargs):
        Image.new("RGB", (768, 432), (1, 2, 3)).save(kwargs["output_path"])

    def fake_generate_video(**kwargs):
        calls["prompt"] = kwargs["prompt"]
        Path(kwargs["output_path"]).write_bytes(b"video")
        return kwargs["output_path"]

    def fake_normalize(source, output, **kwargs):
        Path(output).write_bytes(b"normalized")

    def fake_concatenate(**kwargs):
        Path(kwargs["output_path"]).write_bytes(b"final")

    monkeypatch.setattr(pipeline, "VIDEO_PROVIDER", "runway")
    monkeypatch.setattr(pipeline, "RUNWAY_MODEL", "gen4.5")
    monkeypatch.setattr(pipeline, "generate_scene_image", fake_generate_image)
    monkeypatch.setattr(pipeline, "generate_scene_video", fake_generate_video)
    monkeypatch.setattr(pipeline, "normalize_video_clip", fake_normalize)
    monkeypatch.setattr(pipeline, "concatenate_clips", fake_concatenate)
    monkeypatch.setattr(
        pipeline,
        "probe_video",
        lambda _: VideoInfo(
            frame_rate=Fraction(24, 1),
            frame_count=120,
            duration_seconds=Fraction(5, 1),
            video_codec="h264",
            width=1280,
            height=720,
            pixel_format="yuv420p",
            audio_codec=None,
            audio_sample_rate=None,
            audio_channels=None,
        ),
    )

    run_directory = tmp_path / "genre-prompt"
    pipeline.generate_video_from_storyboard(
        storyboard,
        output_dir=tmp_path,
        run_id=run_directory.name,
    )

    expected_prompt = pipeline._build_motion_prompt(
        storyboard,
        storyboard.scenes[0],
    )
    assert calls["prompt"] == expected_prompt
    assert len(calls["prompt"].encode("utf-16-le")) // 2 <= 1000
    diagnostics = json.loads(
        (run_directory / "scene_001_generation.json").read_text(
            encoding="utf-8"
        )
    )
    assert diagnostics["video_type"] == "multi_character_interaction"
    assert diagnostics["video_prompt"] == calls["prompt"]
    assert diagnostics["video_prompt_optimization_required"] is True
    assert diagnostics["image_prompt_diagnostics"]["genre"] == (
        "multi_character_interaction"
    )
    assert diagnostics["image_prompt_diagnostics"]["selected_prompt_sections"]
    assert diagnostics["video_prompt_selected_context"]


def test_storyboard_without_video_type_remains_parseable():
    storyboard = genre_storyboard(None)
    encoded = storyboard.model_dump_json()
    parsed = Storyboard.model_validate_json(encoded)

    assert parsed.video_type is None
    assert parsed.genre_config == {
        "color_palette": ["navy", "teal", "gold"]
    }
