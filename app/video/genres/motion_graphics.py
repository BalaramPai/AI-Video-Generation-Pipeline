from app.video.genres.base import GenreStrategy, ScenePromptContext


class MotionGraphicsStrategy(GenreStrategy):
    video_type = "motion_graphics"
    image_priority = (
        "composition",
        "object_details",
        "palette",
        "visual",
        "style",
        "environment",
        "opening",
        "subject",
    )
    image_required_sections = ("composition", "object_details")
    motion_priority = (
        "blocking",
        "persistent_asset_identity",
        "palette",
        "visual",
        "visual_style",
    )
    motion_required_sections = ("blocking",)
    motion_focus = (
        "Preserve the supplied layout, hierarchy, and palette; animate only "
        "elements named in the scene action."
    )
    action_label = "Graphic animation"

    def _motion_subject(self, context: ScenePromptContext) -> str:
        target = context.relevant_prop_names or context.subject_identity
        return (
            f"Graphic elements: {target}; preserve the supplied layout "
            "and hierarchy."
        )
