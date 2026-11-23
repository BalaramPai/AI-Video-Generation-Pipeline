import re
from typing import TYPE_CHECKING

from app.video.genres.avatar_explainer import AvatarExplainerStrategy
from app.video.genres.base import GenreStrategy
from app.video.genres.cartoon import CartoonStrategy
from app.video.genres.machine_animation import MachineAnimationStrategy
from app.video.genres.motion_graphics import MotionGraphicsStrategy
from app.video.genres.multi_character_interaction import (
    MultiCharacterInteractionStrategy,
)

if TYPE_CHECKING:
    from app.storyboard.models import Storyboard


GENRE_STRATEGIES: dict[str, type[GenreStrategy]] = {
    strategy.video_type: strategy
    for strategy in (
        MotionGraphicsStrategy,
        AvatarExplainerStrategy,
        MultiCharacterInteractionStrategy,
        MachineAnimationStrategy,
        CartoonStrategy,
    )
}

GENRE_ALIASES = {
    "motion graphics": "motion_graphics",
    "avatar based": "avatar_explainer",
    "avatar explainer": "avatar_explainer",
    "interaction based": "multi_character_interaction",
    "multi character interaction": "multi_character_interaction",
    "machine based virtual animation": "machine_animation",
    "machine animation": "machine_animation",
    "cartoons": "cartoon",
}


def normalize_video_type(video_type: str | None) -> str | None:
    if video_type is None:
        return None
    normalized = re.sub(
        r"[^a-z0-9]+",
        "_",
        video_type.strip().casefold(),
    ).strip("_")
    if not normalized:
        if not video_type.strip():
            raise ValueError("video_type must not be blank.")
        return video_type.strip().casefold()
    return GENRE_ALIASES.get(normalized.replace("_", " "), normalized)


def strategy_for_storyboard(
    storyboard: Storyboard,
) -> GenreStrategy | None:
    canonical = normalize_video_type(storyboard.video_type)
    if canonical is None:
        return None
    strategy = GENRE_STRATEGIES.get(canonical)
    return strategy() if strategy is not None else None
