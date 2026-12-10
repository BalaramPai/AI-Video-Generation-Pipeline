from __future__ import annotations

from app.config import RUNWAY_MODEL
from app.video.model_context import resolve_runway_model
from app.video.backends.base import BackendCapabilities
from app.video.backends.registry import BackendRegistry
from app.video.blender import find_blender_executable
from app.video.providers.runway import RunwayVideoGenerationProvider
from app.video.providers.veo import VeoVideoGenerationProvider


def create_backend_registry(
    *,
    include_blender: bool = True,
    runway_model: str | None = None,
) -> BackendRegistry:
    runway_model = runway_model or resolve_runway_model(RUNWAY_MODEL)
    runway = RunwayVideoGenerationProvider(
        api_secret="capability-discovery",
        model=runway_model,
    )
    descriptors = [
        BackendCapabilities(
            backend_id="runway",
            backend_type="video",
            features=frozenset(
                {
                    "video.render",
                    "video.image_to_video",
                    "reference.first_frame",
                    "camera.prompted_motion",
                }
            ),
            supported_aspect_ratios=runway.capabilities.supported_aspect_ratios,
            supported_output_formats=(
                runway.capabilities.supported_output_formats
            ),
            minimum_duration_seconds=(
                runway.capabilities.minimum_duration_seconds
            ),
            maximum_duration_seconds=(
                runway.capabilities.maximum_duration_seconds
            ),
        ),
        BackendCapabilities(
            backend_id="veo",
            backend_type="video",
            features=frozenset(
                {
                    "video.render",
                    "video.text_to_video",
                    "video.image_to_video",
                    "reference.first_frame",
                    "reference.last_frame",
                    "reference.multiple_images",
                    "video.extension",
                    "camera.prompted_motion",
                }
            ),
            supported_aspect_ratios=(
                VeoVideoGenerationProvider.capabilities.supported_aspect_ratios
            ),
            supported_output_formats=(
                VeoVideoGenerationProvider.capabilities.supported_output_formats
            ),
            minimum_duration_seconds=(
                VeoVideoGenerationProvider.capabilities.minimum_duration_seconds
            ),
            maximum_duration_seconds=(
                VeoVideoGenerationProvider.capabilities.maximum_duration_seconds
            ),
            maximum_reference_images=(
                VeoVideoGenerationProvider.capabilities.maximum_reference_images
            ),
        ),
        BackendCapabilities(
            backend_id="ffmpeg",
            backend_type="video",
            features=frozenset(
                {
                    "video.render",
                    "video.image_to_video",
                    "reference.first_frame",
                    "video.local_fallback",
                    "media.local_input",
                    "video.alpha_composite",
                }
            ),
            supported_aspect_ratios=(),
            supported_output_formats=(".mp4",),
        ),
    ]
    blender_executable = (
        find_blender_executable() if include_blender else None
    )
    if include_blender:
        descriptors.append(
            BackendCapabilities(
                backend_id="blender",
                backend_type="video",
                features=frozenset(
                    {
                        "video.render",
                        "geometry.3d",
                        "geometry.precise",
                        "geometry.deterministic",
                        "animation.keyframes",
                        "camera.animation",
                        "render.still",
                        "render.animation",
                        "render.alpha_video",
                    }
                ),
                available=blender_executable is not None,
                unavailable_reason=(
                    None
                    if blender_executable is not None
                    else "Set BLENDER_EXECUTABLE or add Blender to PATH."
                ),
                supported_output_formats=(".mp4", ".mkv", ".mov"),
            )
        )
    descriptors.extend(
        (
            BackendCapabilities(
                backend_id="image:grok",
                backend_type="image",
                features=frozenset({"image.generate", "image.text_to_image"}),
                supported_output_formats=(".png",),
            ),
            BackendCapabilities(
                backend_id="image:stable_diffusion",
                backend_type="image",
                features=frozenset(
                    {
                        "image.generate",
                        "image.text_to_image",
                        "image.reference_conditioning",
                    }
                ),
                supported_output_formats=(".png",),
            ),
            BackendCapabilities(
                backend_id="image:blender",
                backend_type="image",
                features=frozenset(
                    {
                        "image.render",
                        "geometry.3d",
                        "geometry.deterministic",
                        "render.still",
                    }
                ),
                available=blender_executable is not None,
                unavailable_reason=(
                    None
                    if blender_executable is not None
                    else "Set BLENDER_EXECUTABLE or add Blender to PATH."
                ),
                supported_output_formats=(".png", ".jpg", ".jpeg"),
            ),
        )
    )
    return BackendRegistry(descriptors)
