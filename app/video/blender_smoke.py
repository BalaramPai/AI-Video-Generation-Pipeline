from __future__ import annotations

import argparse
from pathlib import Path
from uuid import uuid4

from app.video.blender import BlenderBackend
from app.video.demos.wastewater_separator import (
    wastewater_separator_preview_specifications,
    wastewater_separator_smoke_specifications,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Render either a quick wastewater smoke test or a high-quality "
            "local Blender preview."
        )
    )
    parser.add_argument(
        "--preset",
        choices=("smoke", "high-quality"),
        default="smoke",
        help="Quick smoke preset or 1920x1080/24 FPS production preview.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs")
        / f"blender_smoke_{uuid4().hex[:8]}",
        help="New output directory; it must not already exist.",
    )
    parser.add_argument(
        "--resolution",
        default=None,
        help="Optional WIDTHxHEIGHT override; high-quality defaults to 1920x1080.",
    )
    parser.add_argument(
        "--frame-rate",
        type=int,
        default=None,
        help="Optional frame-rate override; presets default to 12 or 24 FPS.",
    )
    parser.add_argument("--duration-seconds", type=int, default=10)
    parser.add_argument("--render-samples", type=int, default=None)
    args = parser.parse_args()

    default_resolution = (
        "1920x1080" if args.preset == "high-quality" else "640x360"
    )
    default_frame_rate = 24 if args.preset == "high-quality" else 12
    try:
        width, height = (
            int(value)
            for value in (args.resolution or default_resolution).lower().split("x")
        )
    except ValueError as exc:
        raise SystemExit("--resolution must be WIDTHxHEIGHT.") from exc
    frame_rate = args.frame_rate or default_frame_rate
    if width <= 0 or height <= 0 or frame_rate <= 0:
        raise SystemExit("Resolution and frame rate must be positive.")
    if args.duration_seconds <= 0:
        raise SystemExit("--duration-seconds must be positive.")
    if args.render_samples is not None and args.render_samples <= 0:
        raise SystemExit("--render-samples must be positive.")
    if args.output_dir.exists():
        raise SystemExit(
            f"Refusing to overwrite existing output directory: "
            f"{args.output_dir}"
        )

    if args.preset == "high-quality":
        still_specification, animation_specification = (
            wastewater_separator_preview_specifications(
                resolution=(width, height),
                frame_rate=frame_rate,
                duration_seconds=args.duration_seconds,
                render_samples=args.render_samples or 64,
            )
        )
    else:
        still_specification, animation_specification = (
            wastewater_separator_smoke_specifications(
                resolution=(width, height),
                frame_rate=frame_rate,
            )
        )
    backend = BlenderBackend(
        timeout_seconds=7200 if args.preset == "high-quality" else 1800
    )
    args.output_dir.mkdir(parents=True, exist_ok=False)

    is_preview = args.preset == "high-quality"
    still_path = args.output_dir / (
        "wastewater_separator_establishing.png"
        if is_preview
        else "wastewater_separator_still.png"
    )
    backend.render(still_specification, still_path, output_type="still")
    print(f"Still render complete: {still_path.resolve()}")

    animation_path = args.output_dir / (
        "wastewater_separator_preview.mp4"
        if is_preview
        else "wastewater_separator_smoke.mp4"
    )
    backend.render(
        animation_specification,
        animation_path,
        output_type="animation",
    )
    print(f"Animation render complete: {animation_path.resolve()}")


if __name__ == "__main__":
    main()
