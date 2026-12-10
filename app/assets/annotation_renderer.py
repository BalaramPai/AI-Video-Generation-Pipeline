from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import Iterable

from PIL import Image, ImageDraw, ImageFont, ImageOps

from app.assets.models import NormalizedPoint, VisualAnnotation


def normalized_to_pixel(
    point: NormalizedPoint,
    image_size: tuple[int, int],
) -> tuple[int, int]:
    width, height = image_size
    if width <= 0 or height <= 0:
        raise ValueError("Image dimensions must be positive.")
    return (
        round(point.x * max(width - 1, 0)),
        round(point.y * max(height - 1, 0)),
    )


def pixel_to_normalized(
    point: tuple[int, int],
    image_size: tuple[int, int],
) -> NormalizedPoint:
    width, height = image_size
    if width <= 0 or height <= 0:
        raise ValueError("Image dimensions must be positive.")
    x, y = point
    if not 0 <= x < width or not 0 <= y < height:
        raise ValueError("Pixel coordinates must be inside the image.")
    return NormalizedPoint(
        x=x / max(width - 1, 1),
        y=y / max(height - 1, 1),
    )


def _rgba(color: str, *, fallback_alpha: int = 255) -> tuple[int, int, int, int]:
    value = color.lstrip("#")
    if len(value) == 6:
        return (
            int(value[0:2], 16),
            int(value[2:4], 16),
            int(value[4:6], 16),
            fallback_alpha,
        )
    if len(value) == 8:
        return (
            int(value[0:2], 16),
            int(value[2:4], 16),
            int(value[4:6], 16),
            int(value[6:8], 16),
        )
    raise ValueError(f"Unsupported color value {color!r}.")


def _font(size: int) -> ImageFont.ImageFont:
    for candidate in (
        "segoeui.ttf",
        "arial.ttf",
        "DejaVuSans.ttf",
    ):
        try:
            return ImageFont.truetype(candidate, size=size)
        except OSError:
            continue
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def _map_point(
    point: NormalizedPoint,
    *,
    resized_size: tuple[int, int],
    offset: tuple[int, int],
) -> tuple[int, int]:
    x, y = normalized_to_pixel(point, resized_size)
    return x + offset[0], y + offset[1]


def _draw_arrowhead(
    draw: ImageDraw.ImageDraw,
    start: tuple[int, int],
    end: tuple[int, int],
    color: tuple[int, int, int, int],
    line_width: int,
) -> None:
    dx, dy = end[0] - start[0], end[1] - start[1]
    length = math.hypot(dx, dy)
    if length == 0:
        return
    size = max(8, line_width * 4)
    unit_x, unit_y = dx / length, dy / length
    base_x = end[0] - unit_x * size
    base_y = end[1] - unit_y * size
    perpendicular_x, perpendicular_y = -unit_y, unit_x
    draw.polygon(
        [
            end,
            (
                round(base_x + perpendicular_x * size * 0.45),
                round(base_y + perpendicular_y * size * 0.45),
            ),
            (
                round(base_x - perpendicular_x * size * 0.45),
                round(base_y - perpendicular_y * size * 0.45),
            ),
        ],
        fill=color,
    )


def _intersects(
    left: tuple[int, int, int, int],
    right: tuple[int, int, int, int],
) -> bool:
    return not (
        left[2] <= right[0]
        or right[2] <= left[0]
        or left[3] <= right[1]
        or right[3] <= left[1]
    )


def _place_label(
    requested: tuple[int, int],
    text_size: tuple[int, int],
    canvas_size: tuple[int, int],
    placed: list[tuple[int, int, int, int]],
) -> tuple[int, int]:
    width, height = canvas_size
    text_width, text_height = text_size
    candidates = [requested]
    for radius in (24, 48, 72, 96, 128, 160):
        candidates.extend(
            (
                (requested[0] + radius, requested[1]),
                (requested[0] - radius - text_width, requested[1]),
                (requested[0], requested[1] + radius),
                (requested[0], requested[1] - radius - text_height),
                (
                    requested[0] + radius,
                    requested[1] - radius - text_height,
                ),
                (
                    requested[0] - radius - text_width,
                    requested[1] + radius,
                ),
            )
        )
    for x, y in candidates:
        x = max(0, min(x, max(width - text_width - 8, 0)))
        y = max(0, min(y, max(height - text_height - 8, 0)))
        box = (x, y, x + text_width + 8, y + text_height + 8)
        if not any(_intersects(box, other) for other in placed):
            placed.append(box)
            return x, y
    x = max(0, min(requested[0], max(width - text_width - 8, 0)))
    y = max(0, min(requested[1], max(height - text_height - 8, 0)))
    placed.append((x, y, x + text_width + 8, y + text_height + 8))
    return x, y


def render_annotated_preview(
    original_image_path: str | Path,
    annotations: Iterable[VisualAnnotation],
    output_path: str | Path,
    *,
    output_size: tuple[int, int] | None = None,
) -> Path:
    original_path = Path(original_image_path)
    if not original_path.is_file():
        raise FileNotFoundError(f"Original image was not found: {original_path}")
    original_hash = hashlib.sha256(original_path.read_bytes()).hexdigest()
    with Image.open(original_path) as source:
        original = source.convert("RGBA")
    source_size = original.size
    canvas_size = output_size or source_size
    if any(value <= 0 for value in canvas_size):
        raise ValueError("Preview dimensions must be positive.")
    fitted = ImageOps.contain(original, canvas_size, method=Image.Resampling.LANCZOS)
    canvas = Image.new("RGBA", canvas_size, (24, 24, 24, 255))
    offset = (
        (canvas_size[0] - fitted.width) // 2,
        (canvas_size[1] - fitted.height) // 2,
    )
    canvas.alpha_composite(fitted, dest=offset)
    overlay = Image.new("RGBA", canvas_size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay, "RGBA")
    annotations = tuple(annotations)
    placed_labels: list[tuple[int, int, int, int]] = []
    scale = min(
        fitted.width / source_size[0],
        fitted.height / source_size[1],
    )

    for index, annotation in enumerate(annotations, start=1):
        if not annotation.is_renderable:
            continue
        line_color = _rgba(annotation.style.line_color)
        fill_color = _rgba(annotation.style.fill_color, fallback_alpha=64)
        line_width = max(1, round(annotation.style.line_width * scale))
        if annotation.bounding_box is not None:
            box = annotation.bounding_box
            left, top = _map_point(
                NormalizedPoint(x=box.x, y=box.y),
                resized_size=fitted.size,
                offset=offset,
            )
            right, bottom = _map_point(
                NormalizedPoint(
                    x=box.x + box.width,
                    y=box.y + box.height,
                ),
                resized_size=fitted.size,
                offset=offset,
            )
            draw.rectangle(
                (left, top, right, bottom),
                outline=line_color,
                fill=(
                    fill_color
                    if annotation.annotation_type == "highlight"
                    else None
                ),
                width=line_width,
            )

        points = [
            _map_point(
                point,
                resized_size=fitted.size,
                offset=offset,
            )
            for point in annotation.leader_line
        ]
        if annotation.anchor_coordinates is not None:
            points.insert(
                0,
                _map_point(
                    annotation.anchor_coordinates,
                    resized_size=fitted.size,
                    offset=offset,
                ),
            )
        label_requested = (
            _map_point(
                annotation.label_coordinates,
                resized_size=fitted.size,
                offset=offset,
            )
            if annotation.label_coordinates is not None
            else (
                points[-1][0] + 16,
                points[-1][1] + 8,
            )
            if points
            else (8, 8)
        )
        if points and annotation.annotation_type in {
            "arrow",
            "leader_line",
            "label",
            "numbered_callout",
        }:
            draw.line(points, fill=line_color, width=line_width, joint="curve")
            if annotation.style.arrowhead and len(points) > 1:
                _draw_arrowhead(
                    draw,
                    points[-2],
                    points[-1],
                    line_color,
                    line_width,
                )
        if annotation.annotation_type in {"point", "marker"}:
            point = points[0] if points else label_requested
            radius = max(4, line_width * 2)
            draw.ellipse(
                (
                    point[0] - radius,
                    point[1] - radius,
                    point[0] + radius,
                    point[1] + radius,
                ),
                fill=line_color,
                outline=(0, 0, 0, 255),
                width=max(1, line_width // 2),
            )
        label = annotation.label
        if annotation.annotation_type == "numbered_callout":
            label = f"{index}. {label}"
        font = _font(max(8, round(annotation.style.font_size * scale)))
        bounds = draw.textbbox((0, 0), label, font=font)
        text_size = (bounds[2] - bounds[0], bounds[3] - bounds[1])
        label_position = _place_label(
            label_requested,
            text_size,
            canvas_size,
            placed_labels,
        )
        background = _rgba(annotation.style.label_background)
        text_color = _rgba(annotation.style.text_color)
        padding = max(3, round(4 * scale))
        x, y = label_position
        draw.rounded_rectangle(
            (
                x,
                y,
                x + text_size[0] + padding * 2,
                y + text_size[1] + padding * 2,
            ),
            radius=max(2, round(4 * scale)),
            fill=background,
            outline=line_color,
            width=max(1, round(scale)),
        )
        draw.text(
            (x + padding, y + padding - bounds[1]),
            label,
            font=font,
            fill=text_color,
        )
        if points and annotation.style.arrowhead and label_position != label_requested:
            draw.line(
                [points[-1], label_position],
                fill=line_color,
                width=line_width,
            )

    result = Image.alpha_composite(canvas, overlay).convert("RGB")
    destination = Path(output_path)
    if destination.resolve() == original_path.resolve():
        raise ValueError("Annotated previews must not overwrite original images.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    result.save(destination, format="PNG")
    if hashlib.sha256(original_path.read_bytes()).hexdigest() != original_hash:
        raise RuntimeError("The original reference image changed during rendering.")
    return destination
