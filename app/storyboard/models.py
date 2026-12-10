# from typing import List, Optional

# from pydantic import BaseModel, Field


# class Project(BaseModel):
#     title: str
#     description: str
#     duration_seconds: int = Field(gt=0)
#     aspect_ratio: str = "16:9"
#     visual_style: str


# class CharacterAppearance(BaseModel):
#     age: Optional[int] = None
#     hair: str
#     clothing: str
#     facial_features: str
#     physical_description: str


# class Character(BaseModel):
#     id: str
#     name: str
#     appearance: CharacterAppearance


# class Location(BaseModel):
#     id: str
#     name: str
#     description: str
#     lighting: str
#     visual_style: str


# class Prop(BaseModel):
#     id: str
#     name: str
#     description: str


# class Camera(BaseModel):
#     shot_type: str
#     angle: str
#     movement: str
#     lens: Optional[str] = None


# class Continuity(BaseModel):
#     previous_scene_id: Optional[str] = None
#     character_state: str
#     environment_state: str
#     required_start_state: str
#     ending_state: str


# class Scene(BaseModel):
#     id: str
#     duration_seconds: int = Field(gt=0)

#     location_id: str
#     character_ids: List[str]
#     prop_ids: List[str]

#     action: str
#     dialogue: Optional[str] = None
#     visual_description: str

#     camera: Camera
#     continuity: Continuity


# class Storyboard(BaseModel):
#     project: Project
#     characters: List[Character]
#     locations: List[Location]
#     props: List[Prop]
#     scenes: List[Scene]

from typing import Any, List, Literal, Optional

from pydantic import BaseModel, Field, model_validator


class Project(BaseModel):
    title: str
    description: str
    duration_seconds: int = Field(gt=0)
    aspect_ratio: str = "16:9"
    visual_style: str


class CharacterAppearance(BaseModel):
    age: int = Field(gt=0)
    hair: str
    clothing: str
    facial_features: str
    physical_description: str
    eye_color: str = ""
    distinctive_features: str = ""
    wardrobe_anchor: str = ""


class Character(BaseModel):
    id: str
    name: str
    appearance: CharacterAppearance
    role: str = ""
    # Another character this one is drawn from (the same person in a second
    # outfit): its approved image is the reference for this character's sheet.
    reference_character_id: str = ""


class Location(BaseModel):
    id: str
    name: str
    description: str
    lighting: str
    visual_style: str
    continuity_anchor: str = ""


class Prop(BaseModel):
    id: str
    name: str
    description: str
    continuity_anchor: str = ""


class Camera(BaseModel):
    shot_type: str
    angle: str
    movement: str
    lens: Optional[str] = None


class SceneStateDetails(BaseModel):
    summary: str = ""
    object_states: dict[str, str] = Field(default_factory=dict)
    expected_visible_object_ids: list[str] = Field(default_factory=list)
    expected_absent_object_ids: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def object_state_is_unambiguous(self) -> SceneStateDetails:
        if set(self.expected_visible_object_ids) & set(
            self.expected_absent_object_ids
        ):
            raise ValueError(
                "An object cannot be both expected visible and absent."
            )
        return self


class ObjectValidationRequirement(BaseModel):
    object_id: str
    presence: Literal["required", "optional", "absent"] = "optional"
    identity_required: bool = True
    appearance_requirements: list[str] = Field(default_factory=list)
    position_constraint: str = ""
    orientation_constraint: str = ""
    state_requirement: str = ""


class SceneValidationSpec(BaseModel):
    state_transition: str = ""
    object_requirements: list[ObjectValidationRequirement] = Field(
        default_factory=list
    )
    required_asset_ids: list[str] = Field(default_factory=list)
    sampling_strategy: Literal[
        "first_last",
        "timestamps",
        "periodic",
    ] = "first_last"
    sample_timestamps_seconds: list[float] = Field(default_factory=list)
    sample_interval_seconds: float | None = Field(default=None, gt=0)

    @model_validator(mode="after")
    def sampling_settings_match_strategy(self) -> SceneValidationSpec:
        if (
            self.sampling_strategy == "timestamps"
            and not self.sample_timestamps_seconds
        ):
            raise ValueError(
                "Timestamp sampling requires sample_timestamps_seconds."
            )
        if (
            self.sampling_strategy != "timestamps"
            and self.sample_timestamps_seconds
        ):
            raise ValueError(
                "sample_timestamps_seconds requires timestamps strategy."
            )
        if (
            self.sampling_strategy == "periodic"
            and self.sample_interval_seconds is None
        ):
            raise ValueError(
                "Periodic sampling requires sample_interval_seconds."
            )
        if (
            self.sampling_strategy != "periodic"
            and self.sample_interval_seconds is not None
        ):
            raise ValueError(
                "sample_interval_seconds requires periodic strategy."
            )
        return self


class Continuity(BaseModel):
    previous_scene_id: Optional[str] = None
    character_state: str
    environment_state: str
    required_start_state: str
    ending_state: str
    expected_start: SceneStateDetails | None = None
    expected_end: SceneStateDetails | None = None


class Scene(BaseModel):
    id: str
    previous_scene_id: Optional[str]
    duration_seconds: int = Field(gt=0)

    location_id: str
    character_ids: List[str]
    prop_ids: List[str]

    action: str
    dialogue: Optional[str] = None
    visual_description: str

    camera: Camera
    continuity: Continuity
    blocking: str = ""
    shot_intent: str = ""
    visual_continuity: str = ""
    negative_prompt: str = ""
    initial_image_prompt_instructions: str = ""
    initial_image_negative_prompt: str = ""
    validation: SceneValidationSpec = Field(
        default_factory=SceneValidationSpec
    )

    @model_validator(mode="before")
    @classmethod
    def normalize_previous_scene_id(cls, values: Any) -> Any:
        if not isinstance(values, dict):
            return values

        normalized = dict(values)
        continuity = normalized.get("continuity")
        if isinstance(continuity, Continuity):
            nested_present = (
                "previous_scene_id" in continuity.model_fields_set
            )
            nested_link = continuity.previous_scene_id
            continuity_values = continuity.model_dump()
        elif isinstance(continuity, dict):
            nested_present = "previous_scene_id" in continuity
            nested_link = continuity.get("previous_scene_id")
            continuity_values = dict(continuity)
        else:
            nested_present = False
            nested_link = None
            continuity_values = continuity

        top_level_present = "previous_scene_id" in normalized
        if not top_level_present and not nested_present:
            raise ValueError(
                "Scene must define previous_scene_id at the scene level "
                "or in continuity."
            )
        if (
            top_level_present
            and nested_present
            and normalized["previous_scene_id"] != nested_link
        ):
            raise ValueError(
                "Top-level previous_scene_id conflicts with "
                "continuity.previous_scene_id."
            )

        canonical_link = (
            normalized["previous_scene_id"]
            if top_level_present
            else nested_link
        )
        normalized["previous_scene_id"] = canonical_link
        if isinstance(continuity_values, dict):
            continuity_values["previous_scene_id"] = canonical_link
            normalized["continuity"] = continuity_values
        return normalized


class Storyboard(BaseModel):
    video_type: Optional[str] = None
    genre_config: dict[str, Any] = Field(default_factory=dict)
    project: Project
    characters: List[Character]
    locations: List[Location]
    props: List[Prop]
    scenes: List[Scene]