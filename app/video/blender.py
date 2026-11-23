from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import tempfile
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Mapping, Protocol, Sequence

from app.video.backends.base import (
    BackendCapabilities,
    BackendExecutionResult,
)
from app.video.scene_spec import SceneSpecification


_PRIMITIVES = {
    "cube",
    "uv_sphere",
    "cylinder",
    "plane",
    "wave_surface",
    "asset",
}
_SUPPORTED_ASSET_FORMATS = {
    ".abc",
    ".dae",
    ".fbx",
    ".glb",
    ".gltf",
    ".obj",
    ".ply",
    ".stl",
}


@dataclass(frozen=True)
class BlenderObject:
    name: str
    object_id: str | None = None
    primitive: str = "cube"
    location: tuple[float, float, float] = (0.0, 0.0, 0.0)
    rotation_euler: tuple[float, float, float] = (0.0, 0.0, 0.0)
    dimensions: tuple[float, float, float] = (1.0, 1.0, 1.0)
    color: tuple[float, float, float, float] = (0.2, 0.45, 0.8, 1.0)
    asset_path: str | None = None
    keyframes: tuple[Mapping[str, object], ...] = ()
    description: str = ""
    metallic: float = 0.0
    roughness: float = 0.5
    material_alpha: float = 1.0
    transmission: float = 0.0
    ior: float = 1.45
    surface_noise: float = 0.0
    noise_scale: float = 12.0
    emission_strength: float = 0.0
    bevel_width: float = 0.0
    wave_amplitude: float = 0.0
    wave_frequency: float = 1.0
    smooth_shading: bool = False
    hide_render: bool = False


@dataclass(frozen=True)
class BlenderLight:
    light_type: str = "AREA"
    location: tuple[float, float, float] = (4.0, -4.0, 7.0)
    color: tuple[float, float, float] = (1.0, 1.0, 1.0)
    energy: float = 1800.0
    size: float = 5.0


@dataclass(frozen=True)
class BlenderSceneSpecification:
    scene_id: str | None = None
    description: str = ""
    genre: str | None = None
    visual_style: str = ""
    objects: tuple[BlenderObject, ...] = field(
        default_factory=lambda: (BlenderObject(name="Object"),)
    )
    camera_location: tuple[float, float, float] = (7.0, -9.0, 6.0)
    camera_target: tuple[float, float, float] = (0.0, 0.0, 0.0)
    camera_lens_mm: float = 50.0
    camera_keyframes: tuple[Mapping[str, object], ...] = ()
    resolution: tuple[int, int] = (1280, 720)
    frame_rate: int = 24
    frame_start: int = 1
    frame_end: int = 48
    still_frame: int | None = None
    render_samples: int = 32
    ambient_occlusion: bool = False
    transparent_background: bool = False
    world_color: tuple[float, float, float] = (0.05, 0.05, 0.05)
    lights: tuple[BlenderLight, ...] = field(
        default_factory=lambda: (BlenderLight(),)
    )
    relationship_keyframes: tuple[Mapping[str, object], ...] = ()
    action_events: tuple[Mapping[str, object], ...] = ()

    def validate(self) -> None:
        if not self.objects:
            raise ValueError("Blender scene must contain at least one object.")
        names = [obj.name for obj in self.objects]
        if len(set(names)) != len(names):
            raise ValueError("Blender object names must be unique.")
        for obj in self.objects:
            if not obj.name.strip():
                raise ValueError("Blender object names must not be empty.")
            if not isinstance(obj.hide_render, bool):
                raise ValueError(
                    f"Object {obj.name!r} hide_render must be a boolean."
                )
            if obj.object_id is not None and not obj.object_id.strip():
                raise ValueError(
                    f"Object {obj.name!r} object_id must not be empty."
                )
            if obj.primitive not in _PRIMITIVES:
                raise ValueError(
                    f"Unsupported Blender primitive {obj.primitive!r}."
                )
            if len(obj.location) != 3 or len(obj.dimensions) != 3:
                raise ValueError(
                    f"Object {obj.name!r} location/dimensions must have "
                    "three coordinates."
                )
            if any(value <= 0 for value in obj.dimensions):
                raise ValueError(
                    f"Object {obj.name!r} dimensions must be positive."
                )
            if len(obj.location) != 3 or len(obj.rotation_euler) != 3:
                raise ValueError(
                    f"Object {obj.name!r} transforms must have three "
                    "coordinates."
                )
            if len(obj.color) != 4 or any(
                not math.isfinite(value) or not 0.0 <= value <= 1.0
                for value in obj.color
            ):
                raise ValueError(
                    f"Object {obj.name!r} color must be RGBA in [0, 1]."
                )
            if (
                not math.isfinite(obj.metallic)
                or not 0.0 <= obj.metallic <= 1.0
                or not math.isfinite(obj.roughness)
                or not 0.0 <= obj.roughness <= 1.0
                or not math.isfinite(obj.material_alpha)
                or not 0.0 <= obj.material_alpha <= 1.0
                or not math.isfinite(obj.transmission)
                or not 0.0 <= obj.transmission <= 1.0
                or not math.isfinite(obj.ior)
                or obj.ior < 1.0
                or not math.isfinite(obj.surface_noise)
                or not 0.0 <= obj.surface_noise <= 1.0
                or not math.isfinite(obj.noise_scale)
                or obj.noise_scale <= 0
                or not math.isfinite(obj.emission_strength)
                or obj.emission_strength < 0
                or not math.isfinite(obj.bevel_width)
                or obj.bevel_width < 0
                or not math.isfinite(obj.wave_amplitude)
                or obj.wave_amplitude < 0
                or not math.isfinite(obj.wave_frequency)
                or obj.wave_frequency <= 0
            ):
                raise ValueError(
                    f"Object {obj.name!r} material and bevel settings "
                    "are invalid."
                )
            if obj.primitive == "asset":
                if obj.asset_path is None:
                    raise ValueError(
                        f"Object {obj.name!r} must define asset_path."
                    )
                asset_path = Path(obj.asset_path).expanduser()
                if (
                    asset_path.suffix.casefold()
                    not in _SUPPORTED_ASSET_FORMATS
                ):
                    raise ValueError(
                        f"Unsupported Blender asset format: "
                        f"{asset_path.suffix or '(none)'}."
                    )
                if not asset_path.is_file():
                    raise FileNotFoundError(
                        f"Blender asset was not found: {asset_path}"
                    )
            for keyframe in obj.keyframes:
                frame = keyframe.get("frame")
                if (
                    isinstance(frame, bool)
                    or not isinstance(frame, int)
                    or frame < self.frame_start
                    or frame > self.frame_end
                ):
                    raise ValueError(
                        f"Object {obj.name!r} keyframes must have integer "
                        "frames inside the scene frame range."
                    )
                for channel in (
                    "location",
                    "rotation_euler",
                    "scale",
                ):
                    value = keyframe.get(channel)
                    if value is not None and (
                        not isinstance(value, Sequence)
                        or isinstance(value, (str, bytes))
                        or len(value) != 3
                    ):
                        raise ValueError(
                            f"Object {obj.name!r} keyframe {channel} must "
                            "contain three values."
                        )
                hide_render = keyframe.get("hide_render")
                if hide_render is not None and not isinstance(
                    hide_render,
                    bool,
                ):
                    raise ValueError(
                        f"Object {obj.name!r} keyframe hide_render must "
                        "be a boolean."
                    )
        for keyframe in self.camera_keyframes:
            frame = keyframe.get("frame")
            if (
                isinstance(frame, bool)
                or not isinstance(frame, int)
                or frame < self.frame_start
                or frame > self.frame_end
            ):
                raise ValueError(
                    "Camera keyframes must have integer frames inside the "
                    "scene frame range."
                )
            for channel in ("location", "target"):
                value = keyframe.get(channel)
                if value is not None and (
                    not isinstance(value, Sequence)
                    or isinstance(value, (str, bytes))
                    or len(value) != 3
                    or any(not math.isfinite(float(item)) for item in value)
                ):
                    raise ValueError(
                        f"Camera keyframe {channel} must contain three "
                        "finite coordinates."
                    )
            lens_mm = keyframe.get("lens_mm")
            if lens_mm is not None and (
                not math.isfinite(float(lens_mm)) or float(lens_mm) <= 0
            ):
                raise ValueError(
                    "Camera keyframe lens_mm must be positive and finite."
                )
        object_ids = {
            obj.object_id for obj in self.objects if obj.object_id is not None
        }
        for relationship in self.relationship_keyframes:
            entity_id = relationship.get("entity_id")
            parent_id = relationship.get("parent_entity_id")
            frame = relationship.get("frame")
            operation = relationship.get("operation")
            if entity_id not in object_ids:
                raise ValueError(
                    "Blender relationship references an unknown child "
                    f"object {entity_id!r}."
                )
            if parent_id not in object_ids:
                raise ValueError(
                    "Blender relationship references an unknown parent "
                    f"object {parent_id!r}."
                )
            if entity_id == parent_id:
                raise ValueError(
                    "Blender relationship cannot be self-referential."
                )
            if (
                isinstance(frame, bool)
                or not isinstance(frame, int)
                or not self.frame_start <= frame <= self.frame_end
            ):
                raise ValueError(
                    "Blender relationship frame is outside the scene range."
                )
            if operation not in {"initial", "attach", "detach", "place", "transfer"}:
                raise ValueError(
                    f"Unsupported Blender relationship operation "
                    f"{operation!r}."
                )
        if self.camera_lens_mm <= 0:
            raise ValueError("Camera lens must be positive.")
        if any(
            not math.isfinite(value)
            for value in (
                self.camera_lens_mm,
                *self.camera_location,
                *self.camera_target,
                *self.world_color,
            )
        ):
            raise ValueError("Blender scene coordinates must be finite.")
        if (
            len(self.resolution) != 2
            or any(value <= 0 for value in self.resolution)
        ):
            raise ValueError("Resolution dimensions must be positive.")
        if self.frame_rate <= 0 or self.frame_end < self.frame_start:
            raise ValueError("Blender frame range and rate are invalid.")
        if self.render_samples <= 0:
            raise ValueError("Blender render_samples must be positive.")
        if not isinstance(self.ambient_occlusion, bool):
            raise ValueError("Blender ambient_occlusion must be a boolean.")
        if not isinstance(self.transparent_background, bool):
            raise ValueError(
                "Blender transparent_background must be a boolean."
            )
        if self.still_frame is not None and not (
            self.frame_start <= self.still_frame <= self.frame_end
        ):
            raise ValueError("Blender still_frame must be inside the frame range.")
        if any(
            light.light_type not in {"AREA", "POINT", "SUN", "SPOT"}
            or not math.isfinite(light.energy)
            or light.energy <= 0
            or not math.isfinite(light.size)
            or light.size <= 0
            or len(light.location) != 3
            or len(light.color) != 3
            or any(
                not math.isfinite(value) or not 0.0 <= value <= 1.0
                for value in light.color
            )
            for light in self.lights
        ):
            raise ValueError("Blender light specifications are invalid.")


@dataclass(frozen=True)
class BlenderBuildContext:
    scene_id: str
    description: str
    genre: str | None
    visual_style: str
    duration_seconds: int
    aspect_ratio: str
    configuration: Mapping[str, object]
    approved_object_context: Mapping[str, str] = field(default_factory=dict)
    scene_specification: SceneSpecification | None = None


class BlenderSceneBuilder(Protocol):
    def build(
        self,
        context: BlenderBuildContext,
    ) -> BlenderSceneSpecification: ...


_BLENDER_SCENE_BUILDERS: dict[str, BlenderSceneBuilder] = {}


def register_blender_scene_builder(
    builder_id: str,
    builder: BlenderSceneBuilder,
) -> None:
    normalized_id = builder_id.strip().lower()
    if not normalized_id:
        raise ValueError("Blender scene builder ID must not be empty.")
    if normalized_id in _BLENDER_SCENE_BUILDERS:
        raise ValueError(
            f"Blender scene builder {normalized_id!r} is already registered."
        )
    _BLENDER_SCENE_BUILDERS[normalized_id] = builder


def blender_scene_builder(
    builder_id: str,
) -> BlenderSceneBuilder:
    normalized_id = builder_id.strip().lower()
    if normalized_id not in _BLENDER_SCENE_BUILDERS:
        if normalized_id == "wastewater_separator":
            from app.video.demos.wastewater_separator import (
                WastewaterSeparatorBuilder,
            )

            register_blender_scene_builder(
                normalized_id,
                WastewaterSeparatorBuilder(),
            )
    try:
        return _BLENDER_SCENE_BUILDERS[normalized_id]
    except KeyError as exc:
        raise ValueError(
            f"Unknown Blender scene builder {builder_id!r}. Registered "
            f"builders: {', '.join(sorted(_BLENDER_SCENE_BUILDERS)) or '(none)'}."
        ) from exc


def find_blender_executable() -> str | None:
    configured = os.getenv("BLENDER_EXECUTABLE")
    if configured:
        executable = Path(configured).expanduser()
        if not executable.is_file():
            raise FileNotFoundError(
                "BLENDER_EXECUTABLE does not point to a file: "
                f"{executable}"
            )
        return str(executable.resolve())
    return shutil.which("blender")


class BlenderBackend:
    backend_id = "blender"
    capabilities = BackendCapabilities(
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
                "asset.import",
            }
        ),
        supported_output_formats=(".mp4", ".mkv", ".png", ".jpg", ".jpeg"),
    )

    def __init__(
        self,
        executable: str | Path | None = None,
        *,
        timeout_seconds: float = 1800,
        script_path: str | Path | None = None,
    ) -> None:
        resolved = str(executable) if executable is not None else find_blender_executable()
        if not resolved:
            raise FileNotFoundError(
                "Blender is not available. Set BLENDER_EXECUTABLE or add "
                "Blender to PATH."
            )
        if timeout_seconds <= 0:
            raise ValueError("Blender timeout must be greater than zero.")
        self.executable = resolved
        self.timeout_seconds = timeout_seconds
        self.script_path = (
            Path(script_path)
            if script_path is not None
            else Path(__file__).with_name("blender_scene_builder.py")
        )
        if not self.script_path.is_file():
            raise FileNotFoundError(
                f"Blender scene builder script was not found: "
                f"{self.script_path}"
            )

    def render(
        self,
        specification: BlenderSceneSpecification,
        output_path: str | Path,
        *,
        output_type: str = "animation",
    ) -> BackendExecutionResult:
        specification.validate()
        if output_type not in {"still", "animation"}:
            raise ValueError(
                "Blender output_type must be 'still' or 'animation'."
            )
        output = Path(output_path).resolve()
        if output_type == "still" and output.suffix.casefold() not in {
            ".png",
            ".jpg",
            ".jpeg",
        }:
            raise ValueError("Blender still output must be a PNG or JPEG.")
        if output_type == "animation":
            supported_formats = (
                {".mov"}
                if specification.transparent_background
                else {".mp4", ".mkv"}
            )
            if output.suffix.casefold() not in supported_formats:
                raise ValueError(
                    "Transparent Blender animation output must be MOV; "
                    "opaque animation output must be MP4 or MKV."
                )
        output.parent.mkdir(parents=True, exist_ok=True)

        with tempfile.TemporaryDirectory(
            prefix="ai-video-blender-",
            dir=output.parent,
        ) as temporary_directory:
            temporary_path = Path(temporary_directory)
            specification_path = Path(temporary_directory) / "scene.json"
            specification_path.write_text(
                json.dumps(asdict(specification), indent=2),
                encoding="utf-8",
            )
            frame_prefix = temporary_path / "frame_"
            blender_output = (
                frame_prefix if output_type == "animation" else output
            )
            command = [
                self.executable,
                "--background",
                "--python",
                str(self.script_path.resolve()),
                "--",
                str(specification_path),
                str(blender_output),
                output_type,
            ]
            result = subprocess.run(
                command,
                check=False,
                capture_output=True,
                text=True,
                timeout=self.timeout_seconds,
            )
            if result.returncode != 0:
                raise RuntimeError(
                    "Blender rendering failed "
                    f"(exit {result.returncode}): {result.stderr.strip()}"
                )
            ffmpeg_stdout = ""
            ffmpeg_stderr = ""
            if output_type == "animation":
                from app.video.composer import get_ffmpeg

                ffmpeg = get_ffmpeg()
                frame_count = (
                    specification.frame_end - specification.frame_start + 1
                )
                ffmpeg_command = [
                    ffmpeg,
                    "-y",
                    "-framerate",
                    str(specification.frame_rate),
                    "-start_number",
                    str(specification.frame_start),
                    "-i",
                    str(temporary_path / "frame_%04d.png"),
                    "-frames:v",
                    str(frame_count),
                    "-c:v",
                    (
                        "qtrle"
                        if specification.transparent_background
                        else "libx264"
                    ),
                    "-pix_fmt",
                    (
                        "argb"
                        if specification.transparent_background
                        else "yuv420p"
                    ),
                    "-movflags",
                    "+faststart",
                    str(output),
                ]
                ffmpeg_result = subprocess.run(
                    ffmpeg_command,
                    check=False,
                    capture_output=True,
                    text=True,
                    timeout=self.timeout_seconds,
                )
                ffmpeg_stdout = ffmpeg_result.stdout[-4000:]
                ffmpeg_stderr = ffmpeg_result.stderr[-4000:]
                if ffmpeg_result.returncode != 0:
                    raise RuntimeError(
                        "FFmpeg failed to encode the Blender frame sequence "
                        f"(exit {ffmpeg_result.returncode}): "
                        f"{ffmpeg_result.stderr.strip()}"
                    )
        if not output.is_file() or output.stat().st_size == 0:
            raise RuntimeError(
                f"Blender {output_type} rendering produced no output: "
                f"{output}. Blender stdout: {result.stdout[-4000:]}; "
                f"Blender stderr: {result.stderr[-4000:]}; "
                f"FFmpeg stdout: {ffmpeg_stdout}; "
                f"FFmpeg stderr: {ffmpeg_stderr}"
            )
        return BackendExecutionResult(
            backend_id=self.backend_id,
            output_path=str(output),
            output_type=output_type,
            metadata={
                "executable": self.executable,
                "scene_object_names": [
                    obj.name for obj in specification.objects
                ],
                "resolution": list(specification.resolution),
                "frame_rate": specification.frame_rate,
                "transparent_background": specification.transparent_background,
                "frame_range": [
                    specification.frame_start,
                    specification.frame_end,
                ],
                "scene_specification": asdict(specification),
                "stdout": result.stdout[-4000:],
                "stderr": result.stderr[-4000:],
                "ffmpeg_stdout": ffmpeg_stdout,
                "ffmpeg_stderr": ffmpeg_stderr,
            },
        )


def blender_specification_from_mapping(
    payload: Mapping[str, object],
) -> BlenderSceneSpecification:
    raw_objects = payload.get("objects")
    if not isinstance(raw_objects, Sequence) or isinstance(raw_objects, (str, bytes)):
        raise ValueError("Blender specification objects must be a list.")
    objects = []
    for raw_object in raw_objects:
        if not isinstance(raw_object, Mapping):
            raise ValueError("Each Blender object specification must be an object.")
        objects.append(
            BlenderObject(
                name=str(raw_object.get("name", "")),
                object_id=(
                    str(raw_object["object_id"])
                    if raw_object.get("object_id") is not None
                    else None
                ),
                description=str(raw_object.get("description", "")),
                primitive=str(raw_object.get("primitive", "cube")),
                location=tuple(raw_object.get("location", (0, 0, 0))),
                rotation_euler=tuple(
                    raw_object.get("rotation_euler", (0, 0, 0))
                ),
                dimensions=tuple(raw_object.get("dimensions", (1, 1, 1))),
                color=tuple(raw_object.get("color", (0.2, 0.45, 0.8, 1))),
                metallic=float(raw_object.get("metallic", 0.0)),
                roughness=float(raw_object.get("roughness", 0.5)),
                material_alpha=float(raw_object.get("material_alpha", 1.0)),
                transmission=float(raw_object.get("transmission", 0.0)),
                ior=float(raw_object.get("ior", 1.45)),
                surface_noise=float(raw_object.get("surface_noise", 0.0)),
                noise_scale=float(raw_object.get("noise_scale", 12.0)),
                emission_strength=float(
                    raw_object.get("emission_strength", 0.0)
                ),
                bevel_width=float(raw_object.get("bevel_width", 0.0)),
                wave_amplitude=float(raw_object.get("wave_amplitude", 0.0)),
                wave_frequency=float(raw_object.get("wave_frequency", 1.0)),
                smooth_shading=bool(raw_object.get("smooth_shading", False)),
                hide_render=bool(raw_object.get("hide_render", False)),
                asset_path=(
                    str(raw_object["asset_path"])
                    if raw_object.get("asset_path") is not None
                    else None
                ),
                keyframes=tuple(raw_object.get("keyframes", ())),
            )
        )
    resolution = tuple(payload.get("resolution", (1280, 720)))
    return BlenderSceneSpecification(
        objects=tuple(objects),
        camera_location=tuple(payload.get("camera_location", (7, -9, 6))),
        camera_target=tuple(payload.get("camera_target", (0, 0, 0))),
        camera_lens_mm=float(payload.get("camera_lens_mm", 50)),
        camera_keyframes=tuple(payload.get("camera_keyframes", ())),
        resolution=resolution,
        frame_rate=int(payload.get("frame_rate", 24)),
        frame_start=int(payload.get("frame_start", 1)),
        frame_end=int(payload.get("frame_end", 48)),
        still_frame=(
            int(payload["still_frame"])
            if payload.get("still_frame") is not None
            else None
        ),
        render_samples=int(payload.get("render_samples", 32)),
        ambient_occlusion=bool(payload.get("ambient_occlusion", False)),
        world_color=tuple(payload.get("world_color", (0.05, 0.05, 0.05))),
        scene_id=(
            str(payload["scene_id"])
            if payload.get("scene_id") is not None
            else None
        ),
        description=str(payload.get("description", "")),
        genre=(
            str(payload["genre"]) if payload.get("genre") is not None else None
        ),
        visual_style=str(payload.get("visual_style", "")),
        relationship_keyframes=tuple(
            item
            for item in payload.get("relationship_keyframes", ())
            if isinstance(item, Mapping)
        ),
        action_events=tuple(
            item
            for item in payload.get("action_events", ())
            if isinstance(item, Mapping)
        ),
        lights=tuple(
            BlenderLight(
                light_type=str(light.get("light_type", "AREA")),
                location=tuple(light.get("location", (4, -4, 7))),
                color=tuple(light.get("color", (1, 1, 1))),
                energy=float(light.get("energy", 1800)),
                size=float(light.get("size", 5)),
            )
            for light in payload.get("lights", ({"light_type": "AREA"},))
            if isinstance(light, Mapping)
        ),
    )


def blender_specification_for_scene(
    backend_configuration: Mapping[str, object],
    *,
    scene_id: str,
    description: str,
    genre: str | None,
    visual_style: str,
    duration_seconds: int,
    aspect_ratio: str,
    approved_object_context: Mapping[str, str] | None = None,
    scene_specification: SceneSpecification | None = None,
) -> BlenderSceneSpecification:
    raw_specification = backend_configuration.get("blender")
    if raw_specification is None and scene_specification is not None:
        from app.video.blender_scene_adapter import (
            blender_specification_from_scene,
        )

        specification = blender_specification_from_scene(scene_specification)
    elif not isinstance(raw_specification, Mapping):
        raise ValueError(
            f"Scene {scene_id!r} selects Blender but has no "
            "backend_configuration.blender object specification or "
            "executable scene IR."
        )
    else:
        object_context = dict(approved_object_context or {})
        builder_id = raw_specification.get("builder")
        if builder_id is None:
            specification = blender_specification_from_mapping(
                raw_specification
            )
        else:
            if not isinstance(builder_id, str) or not builder_id.strip():
                raise ValueError(
                    f"Scene {scene_id!r} Blender builder must be a "
                    "non-empty ID."
                )
            specification = blender_scene_builder(builder_id).build(
                BlenderBuildContext(
                    scene_id=scene_id,
                    description=description,
                    genre=genre,
                    visual_style=visual_style,
                    duration_seconds=duration_seconds,
                    aspect_ratio=aspect_ratio,
                    configuration=raw_specification,
                    approved_object_context=object_context,
                    scene_specification=scene_specification,
                )
            )
        if object_context:
            specification = replace(
                specification,
                objects=tuple(
                    replace(
                        item,
                        description="; ".join(
                            part
                            for part in (
                                item.description,
                                object_context.get(item.object_id or "", ""),
                            )
                            if part
                        ),
                    )
                    for item in specification.objects
                ),
            )
    width = specification.resolution[0]
    ratio_parts = aspect_ratio.split(":")
    if len(ratio_parts) != 2:
        raise ValueError(f"Unsupported storyboard aspect ratio {aspect_ratio!r}.")
    ratio_width, ratio_height = (int(value) for value in ratio_parts)
    if ratio_width <= 0 or ratio_height <= 0:
        raise ValueError(f"Unsupported storyboard aspect ratio {aspect_ratio!r}.")
    height = max(1, round(width * ratio_height / ratio_width))
    specification = replace(
        specification,
        scene_id=scene_id,
        description=description,
        genre=genre,
        visual_style=visual_style,
        resolution=(width, height),
        frame_start=1,
        frame_end=max(
            1,
            round(duration_seconds * specification.frame_rate),
        ),
    )
    specification.validate()
    return specification
