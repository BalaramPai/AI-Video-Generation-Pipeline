from app.video.genres.base import GenreStrategy, ScenePromptContext


class CartoonStrategy(GenreStrategy):
    video_type = "cartoon"
    image_priority = (
        "subject",
        "style",
        "visual",
        "composition",
        "opening",
        "environment",
        "objects",
        "palette",
        "participants",
    )
    image_required_sections = (
        "subject",
        "style",
        "visual",
        "composition",
    )
    motion_priority = (
        "visual_style",
        "participant_appearance",
        "persistent_asset_identity",
        "visual",
        "blocking",
    )
    motion_required_sections = (
        "visual_style",
        "participant_appearance",
    )
    motion_focus = (
        "Maintain the supplied character design and art style; animate "
        "only the described pose, expression, and action."
    )
    action_label = "Character action"

    def _image_categories(
        self,
        context: ScenePromptContext,
    ) -> dict[str, tuple[str, str]]:
        categories = super()._image_categories(context)
        categories["subject"] = (
            "Characters",
            context.compact_character_identity or context.subject_identity,
        )
        categories["style"] = ("Style", context.visual_style)
        scene_details = "; ".join(
            detail
            for detail in (
                context.location.name,
                context.visual_description,
            )
            if detail
        )
        categories["visual"] = ("Scene", scene_details)
        framing = context.scene.camera.shot_type.strip()
        composition = "; ".join(
            detail for detail in (
                framing,
                context.scene.blocking.strip(),
            )
            if detail
        )
        categories["composition"] = ("Composition", composition)
        return categories

    def _motion_subject(self, context: ScenePromptContext) -> str:
        identity = context.participant_roster or context.subject_identity
        return (
            f"Character design: {identity}; "
            "preserve character proportions and identifying features."
        )
