from app.video.genres.base import GenreStrategy, ScenePromptContext


class AvatarExplainerStrategy(GenreStrategy):
    video_type = "avatar_explainer"
    image_priority = (
        "subject",
        "opening",
        "composition",
        "visual",
        "style",
        "environment",
        "objects",
        "palette",
        "participants",
    )
    image_required_sections = ("subject", "opening", "composition")
    motion_priority = (
        "participant_appearance",
        "blocking",
        "persistent_asset_identity",
        "visual",
        "environment",
    )
    motion_required_sections = (
        "participant_appearance",
        "dialogue",
    )
    motion_focus = (
        "Keep presenter identity and framing; animate supplied gestures, "
        "expressions, and mouth movement for dialogue."
    )
    action_label = "Presenter action"

    def _motion_subject(self, context: ScenePromptContext) -> str:
        identity = context.participant_roster or context.subject_identity
        return (
            f"Presenter: {identity}; preserve identity."
        )
