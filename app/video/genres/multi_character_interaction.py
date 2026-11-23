from app.video.genres.base import GenreStrategy, ScenePromptContext


class MultiCharacterInteractionStrategy(GenreStrategy):
    video_type = "multi_character_interaction"
    image_priority = (
        "participants",
        "composition",
        "objects",
        "opening",
        "visual",
        "subject",
        "environment",
        "style",
        "palette",
    )
    image_required_sections = ("participants", "composition", "objects")
    motion_priority = (
        "blocking",
        "participant_appearance",
        "persistent_asset_identity",
        "prop_relationships",
        "visual",
    )
    motion_required_sections = (
        "blocking",
        "participant_appearance",
        "prop_relationships",
    )
    motion_focus = (
        "Preserve participant count, action ownership, and stated object "
        "relationships; change positions only when the action says so."
    )
    action_label = "Interaction"

    def _motion_subject(self, context: ScenePromptContext) -> str:
        return (
            "Participants: "
            f"{context.participant_roster or context.subject_identity}; "
            "preserve participant count and distinct identities."
        )
