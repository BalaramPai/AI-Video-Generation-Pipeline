from __future__ import annotations

import re
from dataclasses import dataclass

from app.storyboard.models import (
    Character,
    Location,
    Prop,
    Scene,
    Storyboard,
)


def _sentence(text: str) -> str:
    normalized = text.strip()
    if normalized.endswith((".", "!", "?")):
        return normalized
    return f"{normalized}."


@dataclass(frozen=True)
class ScenePromptContext:
    storyboard: Storyboard
    scene: Scene
    location: Location
    active_characters: tuple[Character, ...]
    props: tuple[Prop, ...]

    @classmethod
    def create(
        cls,
        storyboard: Storyboard,
        scene: Scene,
    ) -> ScenePromptContext:
        location = next(
            item for item in storyboard.locations
            if item.id == scene.location_id
        )
        active_characters = tuple(
            item for item in storyboard.characters
            if item.id in scene.character_ids
        )
        props = tuple(
            item for item in storyboard.props
            if item.id in scene.prop_ids
        )
        return cls(storyboard, scene, location, active_characters, props)

    @property
    def scene_text(self) -> str:
        return " ".join(
            value
            for value in (
                self.scene.action,
                self.scene.visual_description,
                self.scene.blocking,
                self.scene.shot_intent,
                self.scene.visual_continuity,
                self.scene.continuity.environment_state,
                self.scene.continuity.character_state,
                self.scene.continuity.required_start_state,
                self.scene.continuity.ending_state,
            )
            if value
        )

    def _is_named_in_scene(self, name: str) -> bool:
        return self._is_named_in_text(name, self.scene_text)

    def _is_named_in_action(self, name: str) -> bool:
        return bool(
            name
            and re.search(
                rf"(?<!\w){re.escape(name)}(?!\w)",
                self.scene.action,
                re.IGNORECASE,
            )
        )

    @property
    def persistent_characters(self) -> tuple[Character, ...]:
        character_scene_counts: dict[str, int] = {}
        for scene in self.storyboard.scenes:
            for character_id in set(scene.character_ids):
                character_scene_counts[character_id] = (
                    character_scene_counts.get(character_id, 0) + 1
                )
        return tuple(
            character
            for character in self.storyboard.characters
            if character_scene_counts.get(character.id, 0) > 1
        )

    @property
    def characters(self) -> tuple[Character, ...]:
        active_ids = {
            character.id for character in self.active_characters
        }
        named_in_scene = (
            character
            for character in self.storyboard.characters
            if character.id not in active_ids
            and self._is_named_in_scene(character.name)
        )
        return self.active_characters + tuple(named_in_scene)

    @property
    def action_characters(self) -> tuple[Character, ...]:
        action_ids = {
            character.id
            for character in self.characters
            if self._is_named_in_action(character.name)
        }
        return tuple(
            character
            for character in self.characters
            if character.id in action_ids
        )

    @property
    def persistent_props(self) -> tuple[Prop, ...]:
        prop_scene_counts: dict[str, int] = {}
        for scene in self.storyboard.scenes:
            for prop_id in set(scene.prop_ids):
                prop_scene_counts[prop_id] = (
                    prop_scene_counts.get(prop_id, 0) + 1
                )
        return tuple(
            prop
            for prop in self.storyboard.props
            if prop_scene_counts.get(prop.id, 0) > 1
        )

    @property
    def referenced_props(self) -> tuple[Prop, ...]:
        referenced_ids = {
            prop_id
            for scene in self.storyboard.scenes
            for prop_id in scene.prop_ids
        }
        return tuple(
            prop for prop in self.storyboard.props
            if prop.id in referenced_ids
        )

    @property
    def unused_props(self) -> tuple[Prop, ...]:
        referenced_ids = {
            prop.id for prop in self.referenced_props
        }
        return tuple(
            prop for prop in self.storyboard.props
            if prop.id not in referenced_ids
        )

    @property
    def relevant_props(self) -> tuple[Prop, ...]:
        active_ids = {prop.id for prop in self.props}
        named_in_scene = (
            prop
            for prop in self.storyboard.props
            if prop.id not in active_ids
            and self._is_named_in_scene(prop.name)
        )
        return self.props + tuple(named_in_scene)

    @property
    def action_props(self) -> tuple[Prop, ...]:
        action_ids = {
            prop.id
            for prop in self.relevant_props
            if self._is_named_in_action(prop.name)
        }
        return tuple(
            prop
            for prop in self.relevant_props
            if prop.id in action_ids
        )

    @property
    def character_identity(self) -> str:
        descriptions = []
        for character in self.characters:
            appearance = character.appearance
            details = [
                character.name,
                character.role,
                f"age {appearance.age}",
                appearance.physical_description,
                appearance.facial_features,
                f"{appearance.eye_color} eyes" if appearance.eye_color else "",
                appearance.hair,
                appearance.clothing,
                appearance.distinctive_features,
                appearance.wardrobe_anchor,
            ]
            descriptions.append(
                ", ".join(detail.strip() for detail in details if detail)
            )
        return "; ".join(descriptions)

    @property
    def participant_roster(self) -> str:
        if not self.characters:
            return ""
        names = ", ".join(character.name for character in self.characters)
        return f"{len(self.characters)} participant(s): {names}"

    @property
    def compact_character_identity(self) -> str:
        descriptions = []
        for character in self.characters:
            appearance = character.appearance
            details = (
                character.name,
                character.role,
                f"{appearance.eye_color} eyes" if appearance.eye_color else "",
                appearance.hair,
                appearance.clothing,
                appearance.distinctive_features,
                appearance.wardrobe_anchor,
            )
            descriptions.append(
                ", ".join(detail.strip() for detail in details if detail)
            )
        return "; ".join(descriptions)

    @property
    def participant_identity(self) -> str:
        if not self.characters:
            return ""
        return (
            f"{len(self.characters)} participant(s): "
            f"{self.compact_character_identity}"
        )

    @property
    def persistent_prop_identity(self) -> str:
        return self._describe_props(self.persistent_props)

    @property
    def relevant_persistent_prop_identity(self) -> str:
        persistent_ids = {
            prop.id for prop in self.persistent_props
        }
        return self._describe_props(
            tuple(
                prop for prop in self.relevant_props
                if prop.id in persistent_ids
            )
        )

    @property
    def referenced_prop_identity(self) -> str:
        return self._describe_props(self.referenced_props)

    @property
    def referenced_prop_names(self) -> str:
        return "; ".join(prop.name for prop in self.referenced_props)

    @property
    def relevant_prop_identity(self) -> str:
        return self._describe_props(self.relevant_props)

    @property
    def image_prop_identity(self) -> str:
        assigned_ids = {prop.id for prop in self.props}

        visually_described = {
            prop.id
            for prop in self.relevant_props
            if prop.id not in assigned_ids
            and self._is_named_in_scene(prop.name)
            and any(
                self._is_named_in_text(prop.name, value)
                for value in (
                    self.scene.visual_description,
                    self.scene.blocking,
                )
            )
        }

        image_props = (
            prop
            for prop in self.relevant_props
            if prop.id not in visually_described
        )

        return "; ".join(
            ", ".join(
                detail.strip()
                for detail in (prop.name, prop.description)
                if detail and detail.strip()
            )
            for prop in image_props
        )


    @staticmethod
    def _is_named_in_text(name: str, text: str) -> bool:
        return bool(
            name
            and re.search(
                rf"(?<!\w){re.escape(name)}(?!\w)",
                text,
                re.IGNORECASE,
            )
        )

    @property
    def relevant_prop_names(self) -> str:
        return "; ".join(prop.name for prop in self.relevant_props)

    @property
    def prop_names(self) -> str:
        return "; ".join(prop.name for prop in self.props)

    @property
    def prop_identity(self) -> str:
        return self._describe_props(self.props)

    @staticmethod
    def _describe_props(props: tuple[Prop, ...]) -> str:
        descriptions = []
        for prop in props:
            details = [
                prop.name,
                prop.description,
                prop.continuity_anchor,
            ]
            descriptions.append(
                ", ".join(detail.strip() for detail in details if detail)
            )
        return "; ".join(descriptions)

    @property
    def subject_identity(self) -> str:
        return (
            self.character_identity
            or self.prop_identity
            or self.scene.continuity.character_state
        )

    @property
    def composition(self) -> str:
        camera = ", ".join(
            value.strip()
            for value in (
                self.scene.camera.shot_type,
                self.scene.camera.angle,
            )
            if value and value.strip()
        )
        parts = [camera, self.scene.blocking.strip()]
        return "; ".join(part for part in parts if part)

    @property
    def visual_description(self) -> str:
        return self.scene.visual_description.strip()

    @property
    def opening_state(self) -> str:
        return "; ".join(
            value.strip()
            for value in (
                self.scene.continuity.required_start_state,
                self.scene.initial_image_prompt_instructions,
                (
                    "Image exclusions: "
                    f"{self.scene.initial_image_negative_prompt}"
                    if self.scene.initial_image_negative_prompt
                    else ""
                ),
            )
            if value and value.strip()
        )

    @property
    def environment(self) -> str:
        location_details = ", ".join(
            value.strip()
            for value in (
                self.location.name,
                self.location.description,
                self.location.lighting,
                self.location.continuity_anchor,
            )
            if value and value.strip()
        )
        if self.scene.continuity.environment_state:
            return (
                f"{location_details}; "
                f"{self.scene.continuity.environment_state.strip()}"
            ).strip("; ")
        return location_details

    @property
    def stable_environment(self) -> str:
        return "; ".join(
            value.strip()
            for value in (
                self.location.name,
                self.location.description,
                self.location.continuity_anchor,
            )
            if value and value.strip()
        )

    @property
    def visual_style(self) -> str:
        return "; ".join(
            value.strip()
            for value in (
                self.storyboard.project.visual_style,
                self.location.visual_style,
            )
            if value and value.strip()
        )

    @property
    def supplied_palette(self) -> str:
        config = self.storyboard.genre_config
        palette = config.get("color_palette", config.get("palette"))
        if isinstance(palette, str):
            return palette.strip()
        if isinstance(palette, (list, tuple)):
            return ", ".join(
                str(color).strip() for color in palette if str(color).strip()
            )
        return ""


@dataclass(frozen=True)
class MotionPromptSections:
    core: tuple[str, ...]
    prioritized: tuple[tuple[str, str], ...]
    optional: tuple[tuple[str, str], ...]


class GenreStrategy:
    video_type = ""
    initial_image_negative_prompt = ""
    image_priority: tuple[str, ...] = ()
    image_required_sections: tuple[str, ...] = ()
    motion_priority: tuple[str, ...] = ()
    motion_required_sections: tuple[str, ...] = ()
    motion_focus = ""
    default_negative_prompt = (
        "No identity changes, face morphing, duplicate people, extra limbs, "
        "warped hands, costume changes, prop teleportation, flicker, melting "
        "objects, or sudden camera cuts."
    )
    action_label = "Action"

    def _context(
        self,
        storyboard: Storyboard,
        scene: Scene,
    ) -> ScenePromptContext:
        return ScenePromptContext.create(storyboard, scene)

    def build_image_prompt(
        self,
        storyboard: Storyboard,
        scene: Scene,
        *,
        continuity: bool = False,
        compilation_diagnostics: dict | None = None,
    ) -> str:
        from app.assets.image_generator import (
            _image_prompt_length_diagnostics,
            _fit_image_prompt,
        )

        context = self._context(storyboard, scene)
        categories = self._image_categories(context)
        required: list[str] = []
        optional: list[tuple[str, str]] = []
        if continuity:
            required.append(
                "Reference: Preserve reference composition and object "
                "positions."
            )
        for key in self.image_priority:
            section = categories.get(key)
            if section is None:
                raise ValueError(
                    f"{self.video_type} image priority references unknown "
                    f"section {key!r}."
                )
            label, value = section
            if not value:
                continue
            component = f"{label}: {value}"
            if key in self.image_required_sections:
                required.append(component)
            else:
                optional.append((label, component))

        if not required:
            raise ValueError(
                f"{scene.id} has no image-prompt information for "
                f"{self.video_type}."
            )
        prompt = _fit_image_prompt(
            required,
            f"{self.video_type} image prompt for {scene.id}",
            optional_components=optional,
            strict_required=True,
            scene_id=scene.id,
            compilation_diagnostics=compilation_diagnostics,
        )
        if compilation_diagnostics is not None:
            compilation_diagnostics.update(
                {
                    "genre": self.video_type,
                    "scene_id": scene.id,
                }
            )
            compilation_diagnostics.update(
                _image_prompt_length_diagnostics(prompt)
            )
        return prompt

    def _image_categories(
        self,
        context: ScenePromptContext,
    ) -> dict[str, tuple[str, str]]:
        return {
            "subject": ("Subject identity", context.subject_identity),
            "participants": ("Participants", context.participant_identity),
            "objects": ("Objects", context.relevant_prop_names),
            "object_details": (
                "Object and component details",
                context.image_prop_identity,
            ),
            "composition": ("Composition", context.composition),
            "opening": ("Starting state", context.opening_state),
            "visual": ("Scene appearance", context.visual_description),
            "environment": ("Environment", context.environment),
            "style": ("Visual style", context.visual_style),
            "palette": ("Supplied colour palette", context.supplied_palette),
        }

    @staticmethod
    def _image_token_count(prompt: str) -> int:
        from app.assets.image_generator import _token_count

        return _token_count(prompt)

    def build_motion_sections(
        self,
        storyboard: Storyboard,
        scene: Scene,
    ) -> MotionPromptSections:
        context = self._context(storyboard, scene)
        subject = self._motion_subject(context)
        if self.motion_focus:
            subject = f"{subject} Genre constraints: {self.motion_focus}"
        core = (
            subject,
            (
                "Starting state: "
                f"{_sentence(scene.continuity.required_start_state)}"
            ),
            f"{self.action_label}: {_sentence(scene.action)}",
            f"Ending state: {_sentence(scene.continuity.ending_state)}",
            (
                f"Camera: {scene.camera.shot_type}, {scene.camera.angle}, "
                f"{_sentence(scene.camera.movement)}"
            ),
        )
        sections: dict[str, str] = {}
        if scene.visual_description:
            sections["visual"] = (
                f"Visual: {_sentence(scene.visual_description)}"
            )
        if scene.blocking:
            sections["blocking"] = f"Blocking: {_sentence(scene.blocking)}"
        if context.prop_identity:
            sections["prop_relationships"] = (
                "Objects/components: "
                f"{_sentence(context.relevant_prop_identity)}"
            )
        if context.relevant_persistent_prop_identity:
            sections["persistent_asset_identity"] = (
                "Recurring asset identities: "
                f"{_sentence(context.relevant_persistent_prop_identity)}"
            )
        if context.character_identity:
            sections["participant_appearance"] = (
                "Participant appearance: "
                f"{_sentence(context.character_identity)}"
            )
        if scene.dialogue:
            sections["dialogue"] = (
                f"Dialogue context: {_sentence(scene.dialogue)}"
            )
        negative_prompt = (
            scene.negative_prompt or self.default_negative_prompt
        )
        sections["safeguards"] = f"Avoid: {_sentence(negative_prompt)}"
        if context.visual_style:
            sections["visual_style"] = (
                f"Visual style: {_sentence(context.visual_style)}"
            )
        if context.environment:
            sections["environment"] = (
                f"Environment: {_sentence(context.environment)}"
            )
        if context.supplied_palette:
            sections["palette"] = (
                f"Palette: {_sentence(context.supplied_palette)}"
            )
        prioritized = tuple(
            (key, sections.pop(key))
            for key in self.motion_priority
            if key in sections
        )
        optional = tuple(
            (key, text) for key, text in sections.items()
        )
        return MotionPromptSections(
            core=core,
            prioritized=prioritized,
            optional=optional,
        )

    def _motion_subject(self, context: ScenePromptContext) -> str:
        return (
            f"Subject identity: {context.subject_identity}; preserve its "
            "appearance and structure."
        )
