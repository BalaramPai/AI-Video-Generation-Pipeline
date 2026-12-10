import re

from app.storyboard.models import Prop, Scene, Storyboard
from app.video.genres.base import (
    GenreStrategy,
    MotionPromptSections,
    ScenePromptContext,
)


class MachineAnimationStrategy(GenreStrategy):
    video_type = "machine_animation"
    image_priority = (
        "object_details",
        "objects",
        "composition",
        "opening",
        "visual",
        "environment",
        "style",
        "subject",
        "palette",
        "participants",
    )
    image_required_sections = ("object_details", "composition")
    motion_priority = (
        "safeguards",
        "prop_relationships",
        "visual",
        "blocking",
    )
    motion_required_sections = (
        "safeguards",
        "prop_relationships",
        "visual",
        "blocking",
    )
    motion_focus = "Move only named parts/materials; all others stay fixed."
    default_negative_prompt = (
        "No unintended part motion, duplicate components, geometry changes, "
        "or camera cuts."
    )
    initial_image_negative_prompt = (
        "cropped machinery, irregular walls or openings, duplicated "
        "equipment, decorative structures, overhead perspective, text, "
        "labels, annotations, watermarks"
    )
    action_label = "Mechanical sequence"

    @staticmethod
    def _opening_component_inventory(
        context: ScenePromptContext,
    ) -> tuple[Prop, ...]:
        assigned_prop_ids = set(context.scene.prop_ids)
        scene_words = {
            word.casefold().rstrip("s")
            for word in re.findall(r"\b[\w-]+\b", context.scene_text)
        }
        ignored_words = {
            "above",
            "after",
            "all",
            "and",
            "are",
            "below",
            "fixed",
            "from",
            "into",
            "keep",
            "only",
            "remain",
            "same",
            "stay",
            "the",
            "their",
            "through",
            "with",
        }
        inventory = []
        for prop in context.storyboard.props:
            if prop.id in assigned_prop_ids:
                inventory.append(prop)
                continue
            identifying_words = {
                word.casefold().rstrip("s")
                for word in re.findall(
                    r"\b[\w-]+\b",
                    f"{prop.name} {prop.description}",
                )
                if len(word) > 2 and word.casefold() not in ignored_words
            }
            if identifying_words & scene_words:
                inventory.append(prop)
        return tuple(inventory)

    def _image_categories(
        self,
        context: ScenePromptContext,
    ) -> dict[str, tuple[str, str]]:
        categories = super()._image_categories(context)
        if context.scene.id == context.storyboard.scenes[0].id:
            below_components = []
            layout_components = []
            for prop in self._opening_component_inventory(context):
                below_machine = bool(
                    re.search(
                        r"\b(?:lower|below|beneath|under)\b",
                        prop.continuity_anchor,
                        re.IGNORECASE,
                    )
                    or re.search(
                        r"\b(?:lower|below|beneath|under)\s+"
                        r"(?:the|a|an)\s+(?:machine|tank|frame|base)\b",
                        prop.description,
                        re.IGNORECASE,
                    )
                )
                (
                    below_components
                    if below_machine
                    else layout_components
                ).append(prop.name)
            component_inventory = "; ".join(layout_components)
            if below_components:
                component_inventory += (
                    f"; below: {'; '.join(below_components)}"
                )
            categories["object_details"] = (
                "Layout",
                component_inventory,
            )
            categories["composition"] = (
                "Composition",
                "; ".join(
                    value
                    for value in (
                        "Complete rectangular front engineering cutaway",
                        context.location.description.rstrip(".; "),
                        (
                            "Clean realistic industrial 3D, neutral "
                            "background, even lighting"
                        ),
                    )
                    if value
                ),
            )
        return categories

    def build_motion_sections(
        self,
        storyboard: Storyboard,
        scene: Scene,
    ) -> MotionPromptSections:
        context = self._context(storyboard, scene)
        sections = super().build_motion_sections(storyboard, scene)
        repeated_sections = {"environment", "persistent_asset_identity"}

        def compact_punctuation(text: str) -> str:
            return re.sub(r"(?<!\.)\.\.(?!\.)", ".", text)

        def unique_details(*values: str) -> list[str]:
            seen = set()
            result = []
            for value in values:
                for sentence in re.split(
                    r"(?<=[.!?])\s+",
                    " ".join(value.split()),
                ):
                    sentence = sentence.strip()
                    normalized = sentence.casefold().strip(".!? ")
                    if sentence and normalized not in seen:
                        seen.add(normalized)
                        result.append(sentence.rstrip(". "))
            return result

        already_described_sentences = {
            sentence.casefold().strip(".!? ")
            for value in (
                scene.action,
                scene.continuity.required_start_state,
                scene.continuity.ending_state,
                scene.visual_description,
            )
            for sentence in unique_details(value)
        }
        prioritized = []
        for label, text in sections.prioritized:
            if label in repeated_sections:
                continue
            if label == "prop_relationships":
                components = []
                for prop in context.relevant_props:
                    details = unique_details(
                        prop.continuity_anchor or prop.description
                    )
                    details = [
                        detail for detail in details
                        if detail.casefold().strip(".!? ")
                        not in already_described_sentences
                    ]
                    detail = "; ".join(details)
                    if not detail or detail.casefold().strip(". ") in {
                        "geometry remains fixed",
                        "geometry stays fixed",
                    }:
                        continue
                    components.append(
                        f"{prop.name}: {detail.rstrip('. ')}"
                    )
                if not components:
                    continue
                text = f"Component roles: {'; '.join(components)}."
            prioritized.append((label, compact_punctuation(text)))

        optional = []
        for label, text in sections.optional:
            if label in repeated_sections:
                continue
            optional.append((label, compact_punctuation(text)))
        core = tuple(
            compact_punctuation(text)
            .replace("System layout:", "System:")
            .replace("Genre constraints:", "Motion:")
            .replace("Starting state:", "Start:")
            .replace("Ending state:", "End:")
            for text in sections.core
        )
        return MotionPromptSections(
            core=core,
            prioritized=tuple(prioritized),
            optional=tuple(optional),
        )

    def _motion_subject(self, context: ScenePromptContext) -> str:
        system = "; ".join(
            detail.rstrip(". ")
            for detail in (
                context.location.description,
                context.location.continuity_anchor,
            )
            if detail
        )
        system = system or context.location.name or context.subject_identity
        return f"System layout: {system.rstrip('. ')}."
