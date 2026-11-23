from __future__ import annotations

import math
import re
from typing import Mapping

from app.video.blender import (
    BlenderBuildContext,
    BlenderLight,
    BlenderObject,
    BlenderSceneSpecification,
)


_TANK = (0.29, 0.34, 0.36, 1.0)
_STEEL = (0.62, 0.69, 0.73, 1.0)
_PIPE = (0.2, 0.28, 0.32, 1.0)
_DIRTY_WATER = (0.12, 0.39, 0.52, 0.3)
_CLARIFIED_WATER = (0.08, 0.48, 0.67, 0.22)
_WATER_SURFACE = (0.08, 0.42, 0.62, 0.78)
_OIL = (0.96, 0.55, 0.08, 0.92)
_SLUDGE = (0.16, 0.075, 0.035, 1.0)
_BELT = (0.12, 0.14, 0.15, 1.0)
_GROUND = (0.075, 0.095, 0.11, 1.0)

_TANK_FLOOR = 0.16
_WATER_HEIGHT = 2.2
_WATER_WIDTH = 2.82
_WATER_DEPTH = 1.48
_CHAMBER_CENTERS = (-3.0, 0.0, 3.0)


def _keyframe(
    frame: int,
    *,
    location: tuple[float, float, float] | None = None,
    rotation: tuple[float, float, float] | None = None,
    scale: tuple[float, float, float] | None = None,
    hide_render: bool | None = None,
) -> Mapping[str, object]:
    result: dict[str, object] = {"frame": frame}
    if location is not None:
        result["location"] = location
    if rotation is not None:
        result["rotation_euler"] = rotation
    if scale is not None:
        result["scale"] = scale
    if hide_render is not None:
        result["hide_render"] = hide_render
    return result


def _box(
    name: str,
    dimensions: tuple[float, float, float],
    location: tuple[float, float, float],
    color: tuple[float, float, float, float],
    *,
    rotation: tuple[float, float, float] = (0.0, 0.0, 0.0),
    object_id: str | None = None,
    keyframes: tuple[Mapping[str, object], ...] = (),
    bevel: float = 0.0,
    metallic: float = 0.0,
    roughness: float = 0.5,
    alpha: float | None = None,
    emission: float = 0.0,
    hide_render: bool = False,
    transmission: float = 0.0,
    ior: float = 1.45,
    surface_noise: float = 0.0,
    noise_scale: float = 12.0,
    wave_amplitude: float = 0.0,
    wave_frequency: float = 1.0,
) -> BlenderObject:
    return BlenderObject(
        name=name,
        object_id=object_id,
        primitive="cube",
        location=location,
        rotation_euler=rotation,
        dimensions=dimensions,
        color=color,
        keyframes=keyframes,
        bevel_width=bevel,
        metallic=metallic,
        roughness=roughness,
        material_alpha=color[3] if alpha is None else alpha,
        transmission=transmission,
        ior=ior,
        surface_noise=surface_noise,
        noise_scale=noise_scale,
        emission_strength=emission,
        hide_render=hide_render,
        wave_amplitude=wave_amplitude,
        wave_frequency=wave_frequency,
    )


def _cylinder(
    name: str,
    dimensions: tuple[float, float, float],
    location: tuple[float, float, float],
    color: tuple[float, float, float, float] = _PIPE,
    *,
    object_id: str | None = None,
    rotation: tuple[float, float, float] = (0.0, 0.0, 0.0),
    keyframes: tuple[Mapping[str, object], ...] = (),
    metallic: float = 0.0,
    smooth: bool = True,
    transmission: float = 0.0,
    surface_noise: float = 0.0,
    noise_scale: float = 36.0,
) -> BlenderObject:
    return BlenderObject(
        name=name,
        object_id=object_id,
        primitive="cylinder",
        location=location,
        rotation_euler=rotation,
        dimensions=dimensions,
        color=color,
        keyframes=keyframes,
        metallic=metallic,
        roughness=0.36,
        material_alpha=color[3],
        transmission=transmission,
        surface_noise=surface_noise,
        noise_scale=noise_scale,
        smooth_shading=smooth,
    )


def _wave_surface(
    name: str,
    dimensions: tuple[float, float, float],
    location: tuple[float, float, float],
    color: tuple[float, float, float, float],
    *,
    object_id: str | None = None,
    keyframes: tuple[Mapping[str, object], ...] = (),
    amplitude: float = 0.025,
    frequency: float = 1.0,
    roughness: float = 0.24,
    hide_render: bool = False,
    transmission: float = 0.0,
) -> BlenderObject:
    return BlenderObject(
        name=name,
        object_id=object_id,
        primitive="wave_surface",
        location=location,
        dimensions=dimensions,
        color=color,
        keyframes=keyframes,
        roughness=roughness,
        material_alpha=color[3],
        transmission=transmission,
        wave_amplitude=amplitude,
        wave_frequency=frequency,
        smooth_shading=True,
        hide_render=hide_render,
    )


def _fluid(
    name: str,
    center_x: float,
    color: tuple[float, float, float, float],
    frame_start: int,
    frame_end: int,
    *,
    start_level: float,
    end_level: float,
    start_frame: int,
    end_frame: int,
) -> BlenderObject:
    def pose(
        frame: int,
        level: float,
        *,
        hidden: bool,
    ) -> Mapping[str, object]:
        level = max(0.0, min(_WATER_HEIGHT, level))
        keyframe = _keyframe(
            frame,
            location=(
                center_x,
                0.0,
                _TANK_FLOOR + level / 2,
            ),
            scale=(1.0, 1.0, level / _WATER_HEIGHT),
        )
        return {**keyframe, "hide_render": hidden}

    start_level = max(0.0, start_level)
    end_level = max(0.0, end_level)
    if start_level == 0 and end_level == 0:
        keyframes = (
            pose(frame_start, 0.0, hidden=True),
            pose(frame_end, 0.0, hidden=True),
        )
    elif start_level == 0:
        active_frame = max(frame_start, start_frame)
        reveal_frame = min(
            frame_end,
            max(frame_start + 1, active_frame + 1),
        )
        fill_end_frame = max(
            reveal_frame,
            min(frame_end, end_frame),
        )
        keyframes = (
            pose(frame_start, 0.0, hidden=True),
            pose(active_frame, 0.0, hidden=True),
            pose(reveal_frame, 0.02, hidden=False),
            pose(fill_end_frame, end_level, hidden=False),
            pose(frame_end, end_level, hidden=False),
        )
    elif end_level == 0:
        active_frame = min(frame_end, max(frame_start, end_frame))
        keyframes = (
            pose(frame_start, start_level, hidden=False),
            pose(active_frame, 0.0, hidden=True),
            pose(frame_end, 0.0, hidden=True),
        )
    else:
        keyframes = (
            pose(frame_start, start_level, hidden=False),
            pose(max(frame_start, start_frame), start_level, hidden=False),
            pose(max(frame_start, end_frame), end_level, hidden=False),
            pose(frame_end, end_level, hidden=False),
        )
    return _box(
        name,
        (_WATER_WIDTH, _WATER_DEPTH, _WATER_HEIGHT),
        (center_x, 0.0, _TANK_FLOOR + end_level / 2),
        color,
        object_id=name.upper().replace(" ", "_"),
        keyframes=keyframes,
        roughness=0.22,
        alpha=color[3],
        transmission=0.12,
        bevel=0.1,
    )


def _fluid_surface(
    name: str,
    center_x: float,
    fluid: BlenderObject,
    color: tuple[float, float, float, float],
) -> BlenderObject:
    keyframes = []
    for fluid_keyframe in fluid.keyframes:
        scale = fluid_keyframe.get("scale", (1.0, 1.0, 0.0))
        level = float(scale[2]) * _WATER_HEIGHT
        keyframes.append(
            _keyframe(
                int(fluid_keyframe["frame"]),
                location=(center_x, 0.0, _TANK_FLOOR + level),
                hide_render=bool(fluid_keyframe.get("hide_render", False)),
            )
        )
    final_level = float(fluid.keyframes[-1].get("scale", (1, 1, 0))[2])
    return _wave_surface(
        name,
        (2.76, 1.42, 0.08),
        (center_x, 0.0, _TANK_FLOOR + final_level * _WATER_HEIGHT),
        color,
        object_id=name.upper().replace(" ", "_"),
        keyframes=tuple(keyframes),
        amplitude=0.026,
        frequency=0.72,
        roughness=0.2,
        hide_render=fluid.hide_render,
        transmission=0.04,
    )


def _animated_stream(
    name: str,
    center_x: float,
    frame_start: int,
    frame_end: int,
    start_frame: int,
    end_frame: int,
    *,
    center_z: float = 1.2,
) -> BlenderObject:
    def pose(
        frame: int,
        scale_length: float,
        *,
        hidden: bool,
    ) -> Mapping[str, object]:
        return {
            **_keyframe(
                frame,
                location=(center_x, -0.22, center_z),
                scale=(1.0, 1.0, scale_length),
            ),
            "hide_render": hidden,
        }

    return _cylinder(
        name,
        (1.1, 0.14, 0.14),
        (center_x, -0.22, center_z),
        _CLARIFIED_WATER,
        object_id=name.upper().replace(" ", "_"),
        rotation=(0.0, math.pi / 2, 0.0),
        keyframes=(
            pose(frame_start, 0.001, hidden=True),
            pose(start_frame, 0.001, hidden=False),
            pose(end_frame, 1.0, hidden=False),
            pose(frame_end, 1.0, hidden=False),
        ),
        transmission=0.2,
    )


def _animated_inlet_stream(
    frame_start: int,
    frame_end: int,
    fill_end_frame: int,
) -> BlenderObject:
    return _cylinder(
        "Wastewater entering inlet",
        (0.14, 0.14, 0.82),
        (-4.12, -0.18, 0.85),
        _DIRTY_WATER,
        object_id="INLET_TEE",
        keyframes=(
            _keyframe(
                frame_start,
                scale=(1.0, 1.0, 0.001),
                hide_render=True,
            ),
            _keyframe(
                min(frame_end, frame_start + 1),
                scale=(1.0, 1.0, 0.01),
                hide_render=False,
            ),
            _keyframe(
                fill_end_frame,
                scale=(1.0, 1.0, 1.0),
                hide_render=False,
            ),
            _keyframe(
                frame_end,
                scale=(1.0, 1.0, 1.0),
                hide_render=False,
            ),
        ),
        transmission=0.12,
    )


def _animated_outfall(
    frame_start: int,
    frame_end: int,
    discharge_start: int,
    discharge_end: int,
) -> BlenderObject:
    def pose(
        frame: int,
        length: float,
        *,
        hidden: bool,
    ) -> Mapping[str, object]:
        return {
            **_keyframe(
                frame,
                location=(5.55, -0.18, 1.5 - 0.45 * length),
                scale=(1.0, 1.0, length),
            ),
            "hide_render": hidden,
        }

    return _cylinder(
        "Clarified water outlet discharge",
        (0.13, 0.13, 0.95),
        (5.55, -0.18, 1.5),
        _CLARIFIED_WATER,
        object_id="OUTLET_DISCHARGE",
        keyframes=(
            pose(frame_start, 0.001, hidden=True),
            pose(discharge_start, 0.001, hidden=False),
            pose(discharge_end, 1.0, hidden=False),
            pose(frame_end, 1.0, hidden=False),
        ),
        transmission=0.16,
    )


def _frame_for(seconds: float, frame_rate: int) -> int:
    return max(1, round(seconds * frame_rate) + 1)


def _add_tank(objects: list[BlenderObject]) -> None:
    objects.extend(
        (
            _box(
                "Tank floor",
                (9.1, 1.94, 0.24),
                (0.0, 0.0, 0.0),
                _TANK,
                object_id="SEPARATOR_TANK",
                bevel=0.045,
                metallic=0.22,
                roughness=0.66,
                surface_noise=0.2,
                noise_scale=18.0,
            ),
            _box(
                "Tank back wall",
                (9.1, 0.14, 2.76),
                (0.0, 0.82, 1.48),
                _TANK,
                bevel=0.025,
                metallic=0.24,
                roughness=0.62,
                surface_noise=0.16,
                noise_scale=20.0,
            ),
            _box(
                "Tank left end wall",
                (0.16, 1.78, 2.76),
                (-4.43, 0.0, 1.48),
                _TANK,
                bevel=0.035,
                metallic=0.22,
                roughness=0.62,
                surface_noise=0.16,
                noise_scale=20.0,
            ),
            _box(
                "Tank right end wall",
                (0.16, 1.78, 2.76),
                (4.43, 0.0, 1.48),
                _TANK,
                bevel=0.035,
                metallic=0.22,
                roughness=0.62,
                surface_noise=0.16,
                noise_scale=20.0,
            ),
            _box(
                "Front top rail",
                (9.15, 0.15, 0.16),
                (0.0, -0.94, 2.91),
                _STEEL,
                bevel=0.035,
                metallic=0.7,
                roughness=0.24,
                surface_noise=0.05,
                noise_scale=42.0,
            ),
            _box(
                "Front lower rail",
                (9.15, 0.15, 0.12),
                (0.0, -0.94, 0.16),
                _STEEL,
                bevel=0.025,
                metallic=0.7,
                roughness=0.24,
                surface_noise=0.05,
                noise_scale=42.0,
            ),
            _box(
                "Rear top rail",
                (9.15, 0.15, 0.16),
                (0.0, 0.94, 2.91),
                _STEEL,
                bevel=0.035,
                metallic=0.7,
                roughness=0.24,
                surface_noise=0.05,
                noise_scale=42.0,
            ),
            _box(
                "Tank support skid",
                (9.35, 2.05, 0.14),
                (0.0, 0.0, -0.18),
                _STEEL,
                bevel=0.04,
                metallic=0.62,
                roughness=0.32,
                surface_noise=0.05,
                noise_scale=42.0,
            ),
            _box(
                "Industrial floor",
                (200.0, 200.0, 0.08),
                (0.0, 0.0, -1.12),
                _GROUND,
                roughness=0.82,
            ),
        )
    )
    for support_index, x in enumerate((-3.9, -1.5, 1.5, 3.9), 1):
        objects.extend(
            (
                _box(
                    f"Tank support leg {support_index} front",
                    (0.22, 0.22, 0.86),
                    (x, -0.67, -0.65),
                    _STEEL,
                    bevel=0.025,
                    metallic=0.62,
                    roughness=0.3,
                    surface_noise=0.05,
                    noise_scale=42.0,
                ),
                _box(
                    f"Tank support leg {support_index} rear",
                    (0.22, 0.22, 0.86),
                    (x, 0.67, -0.65),
                    _STEEL,
                    bevel=0.025,
                    metallic=0.62,
                    roughness=0.3,
                ),
            )
        )
    for corner_index, (x, y) in enumerate(
        ((-4.4, -0.91), (4.4, -0.91), (-4.4, 0.91), (4.4, 0.91)),
        1,
    ):
        objects.append(
            _box(
                f"Tank corner post {corner_index}",
                (0.13, 0.13, 2.82),
                (x, y, 1.49),
                _STEEL,
                bevel=0.025,
                metallic=0.68,
                roughness=0.26,
            )
        )
    for partition_index, x in enumerate((-1.5, 1.5), 1):
        if partition_index == 1:
            lower_height = 0.62
            lower_center = 0.47
            upper_height = 1.76
            upper_center = 2.04
        else:
            lower_height = 0.98
            lower_center = 0.65
            upper_height = 1.2
            upper_center = 2.16
        objects.extend(
            (
                _box(
                    f"Partition {partition_index} lower",
                    (0.14, 1.76, lower_height),
                    (x, 0.0, lower_center),
                    _TANK,
                    object_id=f"PARTITION_{partition_index}",
                    metallic=0.22,
                    roughness=0.62,
                    surface_noise=0.14,
                    noise_scale=20.0,
                ),
                _box(
                    f"Partition {partition_index} upper",
                    (0.14, 1.76, upper_height),
                    (x, 0.0, upper_center),
                    _TANK,
                    object_id=f"PARTITION_{partition_index}",
                    metallic=0.22,
                    roughness=0.62,
                    surface_noise=0.14,
                    noise_scale=20.0,
                ),
            )
        )


def _add_tees(objects: list[BlenderObject]) -> None:
    # The transfer risers sit in separate partition openings at their design levels.
    objects.extend(
        (
            _cylinder(
                "Inlet horizontal pipe",
                (1.25, 0.24, 0.24),
                (-4.8, -0.18, 2.35),
                object_id="INLET_TEE",
                rotation=(0.0, math.pi / 2, 0.0),
                metallic=0.82,
            ),
            _cylinder(
                "Inlet downleg",
                (0.24, 0.24, 1.55),
                (-4.12, -0.18, 1.77),
                object_id="INLET_TEE",
                metallic=0.82,
            ),
            _cylinder(
                "Transfer tee one cross-pipe",
                (1.28, 0.22, 0.22),
                (-1.5, -0.22, 0.95),
                object_id="FIRST_TRANSFER_TEE",
                rotation=(0.0, math.pi / 2, 0.0),
                metallic=0.82,
            ),
            _cylinder(
                "Transfer tee one intake",
                (0.22, 0.22, 0.76),
                (-2.0, -0.22, 0.53),
                object_id="FIRST_TRANSFER_TEE",
                metallic=0.82,
            ),
            _cylinder(
                "Transfer tee two cross-pipe",
                (1.28, 0.22, 0.22),
                (1.5, -0.22, 1.36),
                object_id="SECOND_TRANSFER_TEE",
                rotation=(0.0, math.pi / 2, 0.0),
                metallic=0.82,
            ),
            _cylinder(
                "Transfer tee two intake",
                (0.22, 0.22, 0.82),
                (1.0, -0.22, 0.95),
                object_id="SECOND_TRANSFER_TEE",
                metallic=0.82,
            ),
            _cylinder(
                "Outlet horizontal pipe",
                (1.28, 0.24, 0.24),
                (4.92, -0.18, 1.5),
                object_id="OUTLET_TEE",
                rotation=(0.0, math.pi / 2, 0.0),
                metallic=0.82,
            ),
            _cylinder(
                "Outlet downleg",
                (0.24, 0.24, 0.92),
                (4.38, -0.18, 1.16),
                object_id="OUTLET_TEE",
                metallic=0.82,
            ),
        )
    )
    for tee_name, x, z in (
        ("Inlet", -4.23, 2.35),
        ("First transfer", -1.5, 0.95),
        ("Second transfer", 1.5, 1.36),
        ("Outlet", 4.38, 1.5),
    ):
        objects.append(
            _cylinder(
                f"{tee_name} tee flange",
                (0.34, 0.34, 0.08),
                (x, -0.22, z),
                _STEEL,
                object_id=f"{tee_name.upper().replace(' ', '_')}_FLANGE",
                rotation=(0.0, math.pi / 2, 0.0),
                metallic=0.88,
            )
        )


def _add_skimmer(
    objects: list[BlenderObject],
    frame_end: int,
    motion_frames: tuple[int, int],
) -> None:
    motion_start, motion_end = motion_frames

    objects.extend(
        (
            _cylinder(
                "Skimmer roller left",
                (0.56, 0.56, 1.28),
                (-0.68, -0.55, 2.42),
                _STEEL,
                object_id="SKIMMER_BELT",
                rotation=(math.pi / 2, 0.0, 0.0),
                metallic=0.82,
            ),
            _cylinder(
                "Skimmer roller right",
                (0.56, 0.56, 1.28),
                (0.82, -0.55, 2.42),
                _STEEL,
                object_id="SKIMMER_BELT",
                rotation=(math.pi / 2, 0.0, 0.0),
                metallic=0.82,
            ),
            _box(
                "Skimmer belt top",
                (1.5, 0.1, 0.09),
                (0.07, -0.55, 2.7),
                _BELT,
                object_id="SKIMMER_BELT",
                bevel=0.025,
                roughness=0.76,
            ),
            _box(
                "Skimmer belt lower run",
                (1.5, 0.1, 0.09),
                (0.07, -0.55, 2.14),
                _BELT,
                object_id="SKIMMER_BELT",
                bevel=0.025,
                roughness=0.76,
            ),
            _box(
                "Skimmer belt left return",
                (0.1, 0.1, 0.56),
                (-0.68, -0.55, 2.42),
                _BELT,
                object_id="SKIMMER_BELT",
                bevel=0.02,
            ),
            _box(
                "Skimmer belt right return",
                (0.1, 0.1, 0.56),
                (0.82, -0.55, 2.42),
                _BELT,
                object_id="SKIMMER_BELT",
                bevel=0.02,
            ),
            _box(
                "Oil receiver",
                (0.82, 0.58, 0.1),
                (1.55, -0.38, 2.32),
                _STEEL,
                object_id="OIL_COLLECTION_SECTION",
                bevel=0.035,
                metallic=0.58,
                roughness=0.28,
            ),
            _box(
                "Oil receiver back wall",
                (0.82, 0.08, 0.38),
                (1.55, -0.08, 2.52),
                _STEEL,
                object_id="OIL_COLLECTION_SECTION",
                bevel=0.025,
                metallic=0.58,
                roughness=0.28,
            ),
            _box(
                "Oil receiver left wall",
                (0.08, 0.58, 0.32),
                (1.18, -0.38, 2.49),
                _STEEL,
                object_id="OIL_COLLECTION_SECTION",
                bevel=0.025,
                metallic=0.58,
                roughness=0.28,
            ),
            _box(
                "Oil receiver right wall",
                (0.08, 0.58, 0.32),
                (1.92, -0.38, 2.49),
                _STEEL,
                object_id="OIL_COLLECTION_SECTION",
                bevel=0.025,
                metallic=0.58,
                roughness=0.28,
            ),
            _box(
                "Sludge hopper front slope",
                (1.75, 0.12, 0.82),
                (0.0, -0.5, -0.54),
                _TANK,
                object_id="SLUDGE_DRAIN",
                rotation=(0.72, 0.0, 0.0),
                bevel=0.025,
                metallic=0.34,
                roughness=0.52,
            ),
            _box(
                "Sludge hopper rear slope",
                (1.75, 0.12, 0.82),
                (0.0, 0.5, -0.54),
                _TANK,
                object_id="SLUDGE_DRAIN",
                rotation=(-0.72, 0.0, 0.0),
                bevel=0.025,
                metallic=0.34,
                roughness=0.52,
            ),
            _box(
                "Sludge hopper left slope",
                (0.12, 1.1, 0.82),
                (-0.64, 0.0, -0.54),
                _TANK,
                object_id="SLUDGE_DRAIN",
                rotation=(0.0, -0.72, 0.0),
                bevel=0.025,
                metallic=0.34,
                roughness=0.52,
            ),
            _box(
                "Sludge hopper right slope",
                (0.12, 1.1, 0.82),
                (0.64, 0.0, -0.54),
                _TANK,
                object_id="SLUDGE_DRAIN",
                rotation=(0.0, 0.72, 0.0),
                bevel=0.025,
                metallic=0.34,
                roughness=0.52,
            ),
            _cylinder(
                "Sludge drain auger shaft",
                (1.35, 0.12, 0.12),
                (0.0, -0.6, -0.98),
                _PIPE,
                object_id="SLUDGE_DRAIN",
                rotation=(0.0, math.pi / 2, 0.0),
                metallic=0.82,
            ),
        )
    )
    for index in range(4):
        x_offset = index * 0.24
        start_x = -0.62 + x_offset
        end_x = min(0.78, start_x + 0.38)
        if motion_start == motion_end:
            scraper_keyframes = (
                _keyframe(1, location=(start_x, -0.63, 2.66)),
                _keyframe(frame_end, location=(start_x, -0.63, 2.66)),
            )
        else:
            duration = max(1, motion_end - motion_start)
            scraper_start = min(
                motion_end,
                motion_start + round(index * duration / 6),
            )
            scraper_end = min(motion_end, scraper_start + max(1, duration // 3))
            scraper_keyframes = (
                _keyframe(1, location=(start_x, -0.63, 2.66)),
                _keyframe(
                    scraper_start,
                    location=(start_x, -0.63, 2.66),
                ),
                _keyframe(
                    scraper_end,
                    location=(end_x, -0.63, 2.66),
                ),
                _keyframe(frame_end, location=(end_x, -0.63, 2.66)),
            )
        objects.append(
            _box(
                f"Skimmer scraper flight {index + 1}",
                (0.07, 0.12, 0.34),
                (start_x, -0.63, 2.66),
                _STEEL,
                object_id="SKIMMER_BELT",
                keyframes=scraper_keyframes,
                bevel=0.02,
                metallic=0.76,
                roughness=0.28,
            )
        )


def _add_separator_process(
    objects: list[BlenderObject],
    *,
    scene_id: str,
    frame_rate: int,
    frame_start: int,
    frame_end: int,
    full_process: bool,
) -> None:
    match = re.search(r"(\d+)$", scene_id)
    stage = int(match.group(1)) if match else 0

    if full_process:
        fill_one = (_frame_for(0.0, frame_rate), _frame_for(2.0, frame_rate))
        fill_two = (_frame_for(2.0, frame_rate), _frame_for(4.0, frame_rate))
        settle = (_frame_for(4.0, frame_rate), _frame_for(5.5, frame_rate))
        skim = (_frame_for(5.5, frame_rate), _frame_for(7.0, frame_rate))
        fill_three = (_frame_for(7.0, frame_rate), _frame_for(8.7, frame_rate))
        discharge = (_frame_for(8.7, frame_rate), frame_end)
        level_one = (0.0, 0.97)
        level_two = (0.0, 1.9)
        level_three = (0.0, 1.34)
        settling_enabled = True
        skimming_enabled = True
        separation_frames = settle
    else:
        fill_one = (frame_start, frame_end)
        fill_two = (frame_start, frame_end)
        settle = (frame_start, frame_end)
        skim = (frame_start, frame_end)
        fill_three = (frame_start, frame_end)
        discharge = (frame_start, frame_end)
        level_one = {
            1: (0.0, 0.0),
            2: (0.0, 0.78),
            3: (0.78, 0.97),
            4: (0.97, 0.97),
            5: (0.97, 0.97),
            6: (0.97, 0.97),
            7: (0.97, 0.97),
            8: (0.97, 0.97),
            9: (0.97, 0.97),
        }.get(stage, (0.0, 0.0))
        level_two = {
            1: (0.0, 0.0),
            2: (0.0, 0.0),
            3: (0.0, 0.0),
            4: (0.0, 1.1),
            5: (1.1, 1.9),
            6: (1.9, 1.9),
            7: (1.9, 1.9),
            8: (1.9, 1.9),
            9: (1.9, 1.9),
        }.get(stage, (0.0, 0.0))
        level_three = {
            1: (0.0, 0.0),
            2: (0.0, 0.0),
            3: (0.0, 0.0),
            4: (0.0, 0.0),
            5: (0.0, 0.0),
            6: (0.0, 0.0),
            7: (0.0, 0.0),
            8: (0.0, 1.34),
            9: (1.34, 1.34),
        }.get(stage, (0.0, 0.0))
        settling_enabled = stage in {6, 7, 8, 9}
        skimming_enabled = stage in {7, 8, 9}
        separation_frames = (
            (frame_start, frame_end)
            if stage == 6
            else (frame_start, frame_start)
        )
        if stage in {8, 9}:
            skim = (frame_start, frame_start)
        if stage == 2:
            fill_one = (_frame_for(0.0, frame_rate), frame_end)
        elif stage == 3:
            fill_one = (frame_start, frame_end)
        elif stage == 4:
            fill_two = (_frame_for(0.0, frame_rate), frame_end)
        elif stage == 5:
            fill_two = (_frame_for(0.0, frame_rate), frame_end)
        elif stage == 8:
            fill_three = (_frame_for(0.0, frame_rate), frame_end)

    fluids = (
        _fluid(
            "Wastewater chamber one",
            _CHAMBER_CENTERS[0],
            _DIRTY_WATER,
            frame_start,
            frame_end,
            start_level=level_one[0],
            end_level=level_one[1],
            start_frame=fill_one[0],
            end_frame=fill_one[1],
        ),
        _fluid(
            "Wastewater chamber two",
            _CHAMBER_CENTERS[1],
            _DIRTY_WATER,
            frame_start,
            frame_end,
            start_level=level_two[0],
            end_level=level_two[1],
            start_frame=fill_two[0],
            end_frame=fill_two[1],
        ),
        _fluid(
            "Clarified chamber three",
            _CHAMBER_CENTERS[2],
            _CLARIFIED_WATER,
            frame_start,
            frame_end,
            start_level=level_three[0],
            end_level=level_three[1],
            start_frame=fill_three[0],
            end_frame=fill_three[1],
        ),
    )
    objects.extend(fluids)
    objects.extend(
        _fluid_surface(
            f"Water surface chamber {index + 1}",
            _CHAMBER_CENTERS[index],
            fluid,
            _WATER_SURFACE
            if index < 2
            else (0.12, 0.58, 0.76, 0.66),
        )
        for index, fluid in enumerate(fluids)
    )

    transfer_one_active = full_process or stage in {4, 5}
    transfer_two_active = full_process or stage == 8
    discharge_active = full_process or stage == 9
    inlet_active = full_process or stage in {2, 3}
    if inlet_active:
        objects.append(
            _animated_inlet_stream(
                frame_start,
                frame_end,
                fill_one[1],
            )
        )
    if transfer_one_active:
        objects.append(
            _animated_stream(
                "Water transfer through tee one",
                -1.5,
                frame_start,
                frame_end,
                fill_two[0],
                fill_two[1],
                center_z=0.95,
            )
        )
    if transfer_two_active:
        objects.append(
            _animated_stream(
                "Water transfer through tee two",
                1.5,
                frame_start,
                frame_end,
                fill_three[0],
                fill_three[1],
                center_z=1.36,
            )
        )
    if discharge_active:
        objects.append(
            _animated_stream(
                "Clarified water outlet stream",
                5.35,
                frame_start,
                frame_end,
                discharge[0],
                discharge[1],
                center_z=1.5,
            )
        )
        objects.append(
            _animated_outfall(
                frame_start,
                frame_end,
                discharge[0],
                discharge[1],
            )
        )

    if settling_enabled:
        if full_process:
            sludge_keyframes = (
                _keyframe(
                    frame_start,
                    scale=(1.0, 1.0, 0.0),
                    hide_render=True,
                ),
                _keyframe(
                    separation_frames[0],
                    scale=(1.0, 1.0, 0.0),
                    hide_render=True,
                ),
                _keyframe(
                    separation_frames[1],
                    scale=(1.0, 1.0, 1.0),
                    hide_render=False,
                ),
                _keyframe(
                    frame_end,
                    scale=(1.0, 1.0, 1.0),
                    hide_render=False,
                ),
            )
            sludge_initially_hidden = True
            fog_start_scale = (1.0, 1.0, 0.0)
            fog_end_scale = (1.0, 1.0, 1.0)
        elif stage == 6:
            sludge_keyframes = (
                _keyframe(
                    frame_start,
                    scale=(1.0, 1.0, 0.0),
                    hide_render=True,
                ),
                _keyframe(
                    frame_end,
                    scale=(1.0, 1.0, 1.0),
                    hide_render=False,
                ),
            )
            sludge_initially_hidden = True
            fog_start_scale = (1.0, 1.0, 1.0)
            fog_end_scale = (1.0, 1.0, 1.0)
        elif stage == 7:
            sludge_keyframes = ()
            sludge_initially_hidden = False
            fog_start_scale = (1.0, 1.0, 1.0)
            fog_end_scale = (0.02, 0.02, 0.02)
        else:
            sludge_keyframes = ()
            sludge_initially_hidden = False
            fog_start_scale = (0.02, 0.02, 0.02)
            fog_end_scale = fog_start_scale

        fog_keyframes: tuple[Mapping[str, object], ...]
        if full_process:
            fog_keyframes = (
                _keyframe(
                    frame_start,
                    location=(0.0, 0.0, 1.95),
                    scale=fog_start_scale,
                    hide_render=True,
                ),
                _keyframe(
                    separation_frames[0],
                    location=(0.0, 0.0, 1.95),
                    scale=fog_start_scale,
                    hide_render=True,
                ),
                _keyframe(
                    separation_frames[1],
                    location=(0.0, 0.0, 2.18),
                    scale=fog_end_scale,
                    hide_render=False,
                ),
                _keyframe(
                    skim[1],
                    location=(0.0, 0.0, 2.18),
                    scale=(0.02, 0.02, 0.02),
                    hide_render=True,
                ),
                _keyframe(
                    frame_end,
                    location=(0.0, 0.0, 2.18),
                    scale=(0.02, 0.02, 0.02),
                    hide_render=True,
                ),
            )
            fog_initially_hidden = True
        elif stage == 6:
            fog_keyframes = (
                _keyframe(
                    frame_start,
                    location=(0.0, 0.0, 1.95),
                    scale=fog_start_scale,
                    hide_render=False,
                ),
                _keyframe(
                    frame_end,
                    location=(0.0, 0.0, 2.18),
                    scale=fog_end_scale,
                    hide_render=False,
                ),
            )
            fog_initially_hidden = False
        elif stage == 7:
            fog_keyframes = (
                _keyframe(
                    frame_start,
                    location=(0.0, 0.0, 2.18),
                    scale=fog_start_scale,
                    hide_render=False,
                ),
                _keyframe(
                    frame_end,
                    location=(0.0, 0.0, 2.18),
                    scale=fog_end_scale,
                    hide_render=True,
                ),
            )
            fog_initially_hidden = False
        else:
            fog_keyframes = ()
            fog_initially_hidden = True

        objects.extend(
            (
                _wave_surface(
                    "Settled sludge layer",
                    (2.68, 1.34, 0.1),
                    (0.0, 0.0, 0.36),
                    _SLUDGE,
                    object_id="SLUDGE_LAYER",
                    keyframes=sludge_keyframes,
                    amplitude=0.018,
                    frequency=1.1,
                    roughness=0.82,
                    hide_render=sludge_initially_hidden,
                ),
                _wave_surface(
                    "Floating FOG layer",
                    (2.68, 1.34, 0.1),
                    (0.0, 0.0, 2.18),
                    _OIL,
                    object_id="FOG_LAYER",
                    keyframes=fog_keyframes,
                    amplitude=0.035,
                    frequency=0.9,
                    roughness=0.18,
                    hide_render=fog_initially_hidden,
                ),
            )
        )
        for index in range(7):
            x = -1.0 + index * 0.32
            start_z = 1.0 + (index % 3) * 0.42
            end_z = 0.42 + (index % 2) * 0.06
            if full_process:
                solid_keyframes = (
                    _keyframe(
                        frame_start,
                        location=(x, -0.48, start_z),
                        scale=(0.0, 0.0, 0.0),
                        hide_render=True,
                    ),
                    _keyframe(
                        separation_frames[0],
                        location=(x, -0.48, start_z),
                        scale=(0.0, 0.0, 0.0),
                        hide_render=True,
                    ),
                    _keyframe(
                        separation_frames[1],
                        location=(x, -0.48, end_z),
                        scale=(1.0, 1.0, 1.0),
                        hide_render=False,
                    ),
                    _keyframe(
                        frame_end,
                        location=(x, -0.48, end_z),
                        scale=(1.0, 1.0, 1.0),
                        hide_render=False,
                    ),
                )
            elif stage == 6:
                solid_keyframes = (
                    _keyframe(
                        frame_start,
                        location=(x, -0.48, start_z),
                        hide_render=True,
                    ),
                    _keyframe(
                        frame_end,
                        location=(x, -0.48, end_z),
                        hide_render=False,
                    ),
                )
            else:
                solid_keyframes = ()
            objects.append(
                BlenderObject(
                    name=f"Settling solids {index + 1}",
                    primitive="uv_sphere",
                    location=(
                        (x, -0.48, start_z)
                        if full_process
                        else (x, -0.48, end_z)
                    ),
                    dimensions=(0.12, 0.12, 0.12),
                    color=_SLUDGE,
                    smooth_shading=True,
                    keyframes=solid_keyframes,
                    hide_render=full_process or stage == 6,
                )
            )
    if skimming_enabled:
        oil_end_location = (1.55, -0.38, 2.65)
        if full_process:
            oil_keyframes = (
                _keyframe(
                    frame_start,
                    location=(0.0, -0.45, 2.15),
                    scale=(0.0, 0.0, 0.0),
                    hide_render=True,
                ),
                _keyframe(
                    skim[0],
                    location=(0.0, -0.45, 2.15),
                    scale=(0.35, 0.35, 0.35),
                    hide_render=False,
                ),
                _keyframe(
                    skim[1],
                    location=oil_end_location,
                    scale=(0.75, 0.75, 1.0),
                    hide_render=False,
                ),
                _keyframe(
                    frame_end,
                    location=oil_end_location,
                    scale=(0.75, 0.75, 1.0),
                    hide_render=False,
                ),
            )
        elif stage == 7:
            oil_keyframes = (
                _keyframe(
                    frame_start,
                    location=(0.0, -0.45, 2.15),
                    hide_render=False,
                ),
                _keyframe(
                    frame_end,
                    location=oil_end_location,
                    scale=(0.75, 0.75, 1.0),
                    hide_render=False,
                ),
            )
        else:
            oil_keyframes = (
                _keyframe(
                    frame_start,
                    location=oil_end_location,
                    scale=(0.75, 0.75, 1.0),
                    hide_render=False,
                ),
                _keyframe(
                    frame_end,
                    location=oil_end_location,
                    scale=(0.75, 0.75, 1.0),
                    hide_render=False,
                ),
            )
        objects.append(
            _wave_surface(
                "Collected FOG",
                (0.62, 0.38, 0.08),
                oil_end_location,
                _OIL,
                object_id="OIL_COLLECTION_SECTION",
                keyframes=oil_keyframes,
                amplitude=0.04,
                frequency=1.8,
                roughness=0.18,
                hide_render=full_process,
            )
        )


class WastewaterSeparatorBuilder:
    def build(
        self,
        context: BlenderBuildContext,
    ) -> BlenderSceneSpecification:
        options = context.configuration.get("options", {})
        if not isinstance(options, Mapping):
            raise ValueError(
                "Wastewater separator Blender builder options must be an object."
            )
        full_process = (
            options.get("timeline") == "complete_process"
            or context.scene_id == "demo"
        )
        if options.get("timeline") not in {None, "scene", "complete_process"}:
            raise ValueError(
                "Wastewater separator timeline must be 'scene' or "
                "'complete_process'."
            )
        frame_rate = int(options.get("frame_rate", 24))
        frame_end = (
            int(options.get("frame_end", round(context.duration_seconds * frame_rate)))
            if full_process
            else max(1, round(context.duration_seconds * frame_rate))
        )
        resolution = tuple(options.get("resolution", (960, 540)))
        width, height = (int(value) for value in resolution)
        ratio = context.aspect_ratio.split(":")
        if len(ratio) != 2:
            raise ValueError(
                f"Unsupported storyboard aspect ratio {context.aspect_ratio!r}."
            )
        ratio_width, ratio_height = (int(value) for value in ratio)
        height = max(1, round(width * ratio_height / ratio_width))

        objects: list[BlenderObject] = []
        _add_tank(objects)
        _add_tees(objects)
        scene_match = re.search(r"(\d+)$", context.scene_id)
        scene_stage = int(scene_match.group(1)) if scene_match else 0
        if full_process:
            skimmer_motion = (
                _frame_for(5.5, frame_rate),
                _frame_for(7.0, frame_rate),
            )
        elif scene_stage == 7:
            skimmer_motion = (1, frame_end)
        else:
            skimmer_motion = (1, 1)
        _add_skimmer(objects, frame_end, skimmer_motion)
        _add_separator_process(
            objects,
            scene_id=context.scene_id,
            frame_rate=frame_rate,
            frame_start=1,
            frame_end=frame_end,
            full_process=full_process,
        )
        specification = BlenderSceneSpecification(
            scene_id=context.scene_id,
            description=context.description,
            genre=context.genre,
            visual_style=context.visual_style,
            objects=tuple(objects),
            camera_location=(6.2, -14.5, 7.0),
            camera_target=(0.0, -0.02, 1.0),
            camera_lens_mm=48.0,
            camera_keyframes=tuple(options.get("camera_keyframes", ())),
            resolution=(width, height),
            frame_rate=frame_rate,
            frame_start=1,
            frame_end=frame_end,
            still_frame=(
                int(options.get("still_frame", max(1, frame_end // 2)))
                if full_process
                else 1
            ),
            render_samples=int(options.get("render_samples", 32)),
            ambient_occlusion=bool(options.get("ambient_occlusion", True)),
            world_color=(0.12, 0.15, 0.18),
            lights=(
                BlenderLight(
                    light_type="AREA",
                    location=(-5.0, -7.0, 8.5),
                    color=(1.0, 0.86, 0.7),
                    energy=2400.0,
                    size=6.5,
                ),
                BlenderLight(
                    light_type="AREA",
                    location=(4.0, -5.0, 5.0),
                    color=(0.68, 0.82, 1.0),
                    energy=1550.0,
                    size=4.5,
                ),
                BlenderLight(
                    light_type="AREA",
                    location=(1.0, 4.0, 7.5),
                    color=(0.78, 0.88, 1.0),
                    energy=2600.0,
                    size=5.0,
                ),
            ),
        )
        specification.validate()
        return specification


def wastewater_separator_smoke_specifications(
    *,
    resolution: tuple[int, int] = (640, 360),
    frame_rate: int = 12,
) -> tuple[BlenderSceneSpecification, BlenderSceneSpecification]:
    builder = WastewaterSeparatorBuilder()
    options = {
        "options": {
            "timeline": "complete_process",
            "frame_rate": frame_rate,
            "frame_end": frame_rate * 10,
            "resolution": list(resolution),
            "still_frame": frame_rate * 6,
            "render_samples": 12,
            "ambient_occlusion": False,
        }
    }
    context = BlenderBuildContext(
        scene_id="demo",
        description="A short, sequential wastewater separator demo.",
        genre="machine_animation",
        visual_style="Clean engineering cutaway without labels or text.",
        duration_seconds=10,
        aspect_ratio=f"{resolution[0]}:{resolution[1]}",
        configuration=options,
    )
    animation = builder.build(context)
    still = animation
    return still, animation


def wastewater_separator_preview_specifications(
    *,
    resolution: tuple[int, int] = (1920, 1080),
    frame_rate: int = 24,
    duration_seconds: int = 10,
    render_samples: int = 64,
) -> tuple[BlenderSceneSpecification, BlenderSceneSpecification]:
    if duration_seconds < 9 or frame_rate <= 0 or render_samples <= 0:
        raise ValueError(
            "Preview duration must be at least nine seconds; frame rate and "
            "render samples must be positive."
        )
    camera_wide = (6.2, -14.5, 7.0)
    camera_close = (1.2, -8.8, 4.7)
    wide_target = (0.0, -0.02, 1.0)
    close_target = (0.1, -0.18, 2.0)
    builder = WastewaterSeparatorBuilder()
    options = {
        "options": {
            "timeline": "complete_process",
            "frame_rate": frame_rate,
            "frame_end": frame_rate * duration_seconds,
            "resolution": list(resolution),
            "still_frame": _frame_for(4.0, frame_rate),
            "render_samples": render_samples,
            "ambient_occlusion": True,
            "camera_keyframes": (
                {
                    "frame": 1,
                    "location": camera_wide,
                    "target": wide_target,
                    "lens_mm": 48.0,
                },
                {
                    "frame": _frame_for(4.5, frame_rate),
                    "location": camera_wide,
                    "target": wide_target,
                    "lens_mm": 48.0,
                },
                {
                    "frame": _frame_for(5.5, frame_rate),
                    "location": camera_close,
                    "target": close_target,
                    "lens_mm": 55.0,
                },
                {
                    "frame": _frame_for(7.0, frame_rate),
                    "location": camera_close,
                    "target": close_target,
                    "lens_mm": 55.0,
                },
                {
                    "frame": min(
                        frame_rate * duration_seconds,
                        _frame_for(8.5, frame_rate),
                    ),
                    "location": camera_wide,
                    "target": wide_target,
                    "lens_mm": 48.0,
                },
                {
                    "frame": frame_rate * duration_seconds,
                    "location": camera_wide,
                    "target": wide_target,
                    "lens_mm": 48.0,
                },
            ),
        }
    }
    context = BlenderBuildContext(
        scene_id="demo",
        description="High-quality sequential wastewater separator preview.",
        genre="machine_animation",
        visual_style=(
            "Photoreal industrial cutaway, metallic separator, translucent "
            "blue water and physically staged separation."
        ),
        duration_seconds=duration_seconds,
        aspect_ratio=f"{resolution[0]}:{resolution[1]}",
        configuration=options,
    )
    animation = builder.build(context)
    return animation, animation


__all__ = [
    "WastewaterSeparatorBuilder",
    "wastewater_separator_smoke_specifications",
    "wastewater_separator_preview_specifications",
]
