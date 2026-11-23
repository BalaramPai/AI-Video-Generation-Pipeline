from app.storyboard.models import (
    Camera,
    Character,
    CharacterAppearance,
    Continuity,
    Location,
    Project,
    Prop,
    Scene,
    Storyboard,
)


def genre_storyboard(video_type: str | None) -> Storyboard:
    scene_by_genre = {
        "motion_graphics": {
            "character_ids": [],
            "prop_ids": ["BARS", "ARROW"],
            "action": "The growth bars rise and the arrow moves upward.",
            "start": "The bars are aligned on the baseline.",
            "end": "The bars are raised and the arrow points upward.",
            "visual": "Blue bars and a gold arrow form a clean chart.",
            "blocking": "Keep the bars aligned from left to right.",
        },
        "avatar_explainer": {
            "character_ids": ["PRESENTER_A"],
            "prop_ids": [],
            "action": (
                "Maya explains the results with a controlled gesture and "
                "warm smile."
            ),
            "start": "Maya faces the camera.",
            "end": "Maya holds a calm explanatory pose.",
            "visual": "Maya maintains direct eye contact with the camera.",
            "blocking": "Keep Maya centered and clearly visible.",
        },
        "multi_character_interaction": {
            "character_ids": ["PRESENTER_A", "PRESENTER_B"],
            "prop_ids": ["DOCUMENT"],
            "action": "Maya hands the report to Leo.",
            "start": "Maya holds the report; Leo waits beside her.",
            "end": "Leo holds the report.",
            "visual": (
                "Maya maintains a focused expression while Leo watches "
                "the report."
            ),
            "blocking": "Keep Maya left and Leo right.",
        },
        "machine_animation": {
            "character_ids": [],
            "prop_ids": ["GEAR", "ROD"],
            "action": "The gear turns the connected rod.",
            "start": "The gear and rod are stationary.",
            "end": "The gear has turned and moved the rod.",
            "visual": "The gear and rod remain connected.",
            "blocking": "Keep both parts visible.",
        },
        "cartoon": {
            "character_ids": ["PRESENTER_A", "PRESENTER_B"],
            "prop_ids": [],
            "action": "Maya and Leo greet one another.",
            "start": "Maya and Leo face one another.",
            "end": "Maya and Leo smile at one another.",
            "visual": (
                "A warm-colored studio wall and simple rounded set pieces "
                "create a playful background."
            ),
            "blocking": "Keep both characters together in frame.",
        },
    }
    scene_data = scene_by_genre.get(video_type)
    if scene_data is None:
        scene_data = scene_by_genre["multi_character_interaction"]

    return Storyboard(
        video_type=video_type,
        genre_config={"color_palette": ["navy", "teal", "gold"]},
        project=Project(
            title="Product explainer",
            description="Explain a product concept.",
            duration_seconds=5,
            aspect_ratio="16:9",
            visual_style="Clean, consistent educational animation",
        ),
        characters=[
            Character(
                id="PRESENTER_A",
                name="Maya",
                appearance=CharacterAppearance(
                    age=30,
                    hair="short dark hair",
                    clothing="blue jacket",
                    facial_features="round face",
                    physical_description="average build",
                ),
            ),
            Character(
                id="PRESENTER_B",
                name="Leo",
                appearance=CharacterAppearance(
                    age=32,
                    hair="curly brown hair",
                    clothing="gray shirt",
                    facial_features="square face",
                    physical_description="tall build",
                ),
            ),
        ],
        locations=[
            Location(
                id="STUDIO",
                name="Studio",
                description="Plain light background.",
                lighting="Soft light.",
                visual_style="Clean studio",
                continuity_anchor="Subjects remain centered.",
            )
        ],
        props=[
            Prop(
                id="BARS",
                name="Growth bars",
                description="Four rising blue bars.",
                continuity_anchor="Aligned on a baseline.",
            ),
            Prop(
                id="ARROW",
                name="Arrow",
                description="A gold upward arrow.",
                continuity_anchor="Points to the tallest bar.",
            ),
            Prop(
                id="DOCUMENT",
                name="Document",
                description="A single printed report.",
                continuity_anchor="Passed from Maya to Leo.",
            ),
            Prop(
                id="GEAR",
                name="Gear",
                description="Metal gear.",
                continuity_anchor="Connected to rod.",
            ),
            Prop(
                id="ROD",
                name="Connecting rod",
                description="Steel rod.",
                continuity_anchor="Connected to gear.",
            ),
        ],
        scenes=[
            Scene(
                id="OPENING",
                previous_scene_id=None,
                duration_seconds=5,
                location_id="STUDIO",
                character_ids=scene_data["character_ids"],
                prop_ids=scene_data["prop_ids"],
                action=scene_data["action"],
                dialogue=(
                    "The results are improving."
                    if video_type == "avatar_explainer"
                    else None
                ),
                visual_description=scene_data["visual"],
                camera=Camera(
                    shot_type="Medium-wide shot",
                    angle="Eye-level",
                    movement="Slow push in",
                ),
                continuity=Continuity(
                    previous_scene_id=None,
                    character_state=scene_data["start"],
                    environment_state="The studio remains evenly lit.",
                    required_start_state=scene_data["start"],
                    ending_state=scene_data["end"],
                ),
                blocking=scene_data["blocking"],
                shot_intent="Explain the relationship between the results.",
            )
        ],
    )


def machine_animation_storyboard(scenario: str) -> Storyboard:
    scenarios = {
        "conveyor": {
            "system": "A guarded conveyor with fixed side rails and discharge chute.",
            "props": [
                (
                    "BELT",
                    "Conveyor belt",
                    "Continuous rubber belt",
                    "Moves right around fixed rollers.",
                ),
                (
                    "MOTOR",
                    "Drive motor",
                    "Electric drive motor",
                    "Turns the drive roller; remains bolted to the frame.",
                ),
                (
                    "RAILS",
                    "Side rails",
                    "Parallel metal guide rails",
                    "Guide cargo and remain fixed.",
                ),
                (
                    "BOX",
                    "Box",
                    "One cardboard package",
                    "Rests on and travels with the belt.",
                ),
            ],
            "action": "The belt carries the box rightward to the discharge chute.",
            "start": "The box rests on the stationary belt before startup.",
            "end": "The box reaches the chute while the rails remain fixed.",
            "visual": "Show the belt contacting the box beneath both fixed rails.",
        },
        "hydraulic_press": {
            "system": "A guarded hydraulic press with a fixed frame and aligned dies.",
            "props": [
                (
                    "RAM",
                    "Press ram",
                    "Vertical hydraulic ram",
                    "Moves downward during the pressing stroke.",
                ),
                (
                    "FRAME",
                    "Press frame",
                    "Rigid steel support frame",
                    "Supports the press and remains stationary.",
                ),
                (
                    "DIES",
                    "Press dies",
                    "Aligned upper and lower forming dies",
                    "Remain fixed in alignment around the workpiece.",
                ),
                (
                    "BLANK",
                    "Metal blank",
                    "Flat metal workpiece",
                    "Deforms between the dies under compression.",
                ),
            ],
            "action": "The ram descends and compresses the metal blank between the dies.",
            "start": "The ram is raised and the flat blank rests on the lower die.",
            "end": "The blank is compressed while the frame and dies remain fixed.",
            "visual": "Show the ram contacting and visibly deforming the blank.",
        },
        "industrial_pump": {
            "system": "A cutaway centrifugal pump with an inlet and discharge pipe.",
            "props": [
                (
                    "IMPELLER",
                    "Impeller",
                    "Rotating curved-blade impeller",
                    "Rotates inside the stationary pump housing.",
                ),
                (
                    "HOUSING",
                    "Pump housing",
                    "Fixed volute housing",
                    "Encloses the impeller and remains stationary.",
                ),
                (
                    "PIPES",
                    "Pipes",
                    "Connected inlet and discharge pipes",
                    "Remain fixed while liquid moves through them.",
                ),
                (
                    "LIQUID",
                    "Liquid",
                    "Visible stream of clear liquid",
                    "Moves from the inlet through the impeller to discharge.",
                ),
            ],
            "action": "The impeller rotates and moves liquid from the inlet to the discharge.",
            "start": "Liquid is still in the inlet and the impeller is stopped.",
            "end": "Liquid exits through the discharge while the housing stays fixed.",
            "visual": "Show liquid responding to the rotating impeller inside the cutaway housing.",
        },
    }
    data = scenarios[scenario]
    return Storyboard(
        video_type="machine_animation",
        project=Project(
            title=f"Generic {scenario.replace('_', ' ')}",
            description="Show a mechanical system and its physical operation.",
            duration_seconds=5,
            aspect_ratio="16:9",
            visual_style="Clear instructional engineering animation",
        ),
        characters=[],
        locations=[
            Location(
                id="MACHINE",
                name="Machine cutaway",
                description=data["system"],
                lighting="Even technical lighting",
                visual_style="Realistic industrial 3D",
                continuity_anchor="Keep the camera and machine layout fixed.",
            )
        ],
        props=[
            Prop(
                id=prop_id,
                name=name,
                description=description,
                continuity_anchor=anchor,
            )
            for prop_id, name, description, anchor in data["props"]
        ],
        scenes=[
            Scene(
                id=f"{scenario.upper()}_SCENE",
                previous_scene_id=None,
                duration_seconds=5,
                location_id="MACHINE",
                character_ids=[],
                prop_ids=[prop[0] for prop in data["props"]],
                action=data["action"],
                dialogue=None,
                visual_description=data["visual"],
                camera=Camera(
                    shot_type="Wide machine view",
                    angle="Fixed side view",
                    movement="Locked camera",
                ),
                continuity=Continuity(
                    previous_scene_id=None,
                    character_state="No characters are present.",
                    environment_state="The machine remains in a fixed position.",
                    required_start_state=data["start"],
                    ending_state=data["end"],
                ),
                blocking="Keep all named components visible during the action.",
            )
        ],
    )
