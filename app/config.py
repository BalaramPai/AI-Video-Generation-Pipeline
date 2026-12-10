import math
import os

from dotenv import load_dotenv


load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.1:8b")
IMAGE_TO_IMAGE_STRENGTH = float(
    os.getenv("IMAGE_TO_IMAGE_STRENGTH", "0.30")
)
if (
    not math.isfinite(IMAGE_TO_IMAGE_STRENGTH)
    or not 0.0 <= IMAGE_TO_IMAGE_STRENGTH <= 1.0
):
    raise ValueError(
        "IMAGE_TO_IMAGE_STRENGTH must be a finite value between 0.0 and 1.0."
    )

CONTINUITY_IMAGE_MODE = os.getenv(
    "CONTINUITY_IMAGE_MODE",
    "previous_frame",
).strip().lower()
if CONTINUITY_IMAGE_MODE not in {"previous_frame", "img2img"}:
    raise ValueError(
        "CONTINUITY_IMAGE_MODE must be 'previous_frame' or 'img2img'."
    )

IMAGE_PROVIDER = os.getenv(
    "IMAGE_PROVIDER",
    "stable_diffusion",
).strip().lower()
if IMAGE_PROVIDER not in {"grok", "gen4_image", "stable_diffusion"}:
    raise ValueError(
        "IMAGE_PROVIDER must be 'grok', 'gen4_image' or 'stable_diffusion'."
    )

VIDEO_PROVIDER = os.getenv("VIDEO_PROVIDER", "runway").strip().lower()
RUNWAY_API_SECRET = os.getenv("RUNWAYML_API_SECRET")
RUNWAY_MODEL = os.getenv("RUNWAY_MODEL", "gen4.5").strip()
RUNWAY_POLL_INTERVAL_SECONDS = float(
    os.getenv("RUNWAY_POLL_INTERVAL_SECONDS", "5")
)
RUNWAY_TIMEOUT_SECONDS = float(
    os.getenv("RUNWAY_TIMEOUT_SECONDS", "900")
)
RUNWAY_IMAGE_POLL_INTERVAL_SECONDS = float(
    os.getenv("RUNWAY_IMAGE_POLL_INTERVAL_SECONDS", "5")
)
RUNWAY_IMAGE_TIMEOUT_SECONDS = float(
    os.getenv("RUNWAY_IMAGE_TIMEOUT_SECONDS", "900")
)
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
VISION_PROVIDER = os.getenv("VISION_PROVIDER", "manual").strip().lower()
VISION_MODEL = os.getenv("VISION_MODEL", "gpt-4.1-mini").strip()
VISION_TIMEOUT_SECONDS = float(os.getenv("VISION_TIMEOUT_SECONDS", "60"))
VISION_RETRY_LIMIT = int(os.getenv("VISION_RETRY_LIMIT", "1"))
VISION_MAX_IMAGE_BYTES = int(
    os.getenv("VISION_MAX_IMAGE_BYTES", str(20 * 1024 * 1024))
)
VISION_CACHE_DIR = os.getenv(
    "VISION_CACHE_DIR",
    "outputs/vision_cache",
).strip()
VISUAL_VALIDATION_SAMPLING_STRATEGY = os.getenv(
    "VISUAL_VALIDATION_SAMPLING_STRATEGY",
    "first_last",
).strip().lower()
VISUAL_VALIDATION_SAMPLING_INTERVAL_SECONDS = float(
    os.getenv("VISUAL_VALIDATION_SAMPLING_INTERVAL_SECONDS", "5")
)
VISUAL_VALIDATION_MAX_FRAMES = int(
    os.getenv("VISUAL_VALIDATION_MAX_FRAMES", "8")
)
if not VISION_PROVIDER:
    raise ValueError("VISION_PROVIDER must not be blank.")
if not VISION_MODEL:
    raise ValueError("VISION_MODEL must not be blank.")
if not math.isfinite(VISION_TIMEOUT_SECONDS) or VISION_TIMEOUT_SECONDS <= 0:
    raise ValueError("VISION_TIMEOUT_SECONDS must be a positive finite value.")
if VISION_RETRY_LIMIT < 0:
    raise ValueError("VISION_RETRY_LIMIT cannot be negative.")
if VISION_MAX_IMAGE_BYTES <= 0:
    raise ValueError("VISION_MAX_IMAGE_BYTES must be positive.")
if not VISION_CACHE_DIR:
    raise ValueError("VISION_CACHE_DIR must not be blank.")
if VISUAL_VALIDATION_SAMPLING_STRATEGY not in {
    "first_last",
    "periodic",
}:
    raise ValueError(
        "VISUAL_VALIDATION_SAMPLING_STRATEGY must be 'first_last' or "
        "'periodic'."
    )
if (
    not math.isfinite(VISUAL_VALIDATION_SAMPLING_INTERVAL_SECONDS)
    or VISUAL_VALIDATION_SAMPLING_INTERVAL_SECONDS <= 0
):
    raise ValueError(
        "VISUAL_VALIDATION_SAMPLING_INTERVAL_SECONDS must be a positive "
        "finite value."
    )
if not 1 <= VISUAL_VALIDATION_MAX_FRAMES <= 120:
    raise ValueError(
        "VISUAL_VALIDATION_MAX_FRAMES must be between 1 and 120."
    )
VEO_MODEL = os.getenv("VEO_MODEL", "veo-3.1-generate-preview")
VEO_POLL_INTERVAL_SECONDS = float(
    os.getenv("VEO_POLL_INTERVAL_SECONDS", "5")
)
VEO_TIMEOUT_SECONDS = float(
    os.getenv("VEO_TIMEOUT_SECONDS", "900")
)