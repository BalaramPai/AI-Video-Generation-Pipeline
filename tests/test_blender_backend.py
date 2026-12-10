import json
import importlib.util
import subprocess
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

from app.video.blender import (
    BlenderBuildContext,
    BlenderBackend,
    BlenderObject,
    BlenderSceneSpecification,
    blender_specification_from_mapping,
    blender_specification_for_scene,
    find_blender_executable,
)
from app.video.demos.wastewater_separator import (
    WastewaterSeparatorBuilder,
    wastewater_separator_preview_specifications,
    wastewater_separator_smoke_specifications,
)
from app.storyboard.io import load_storyboard_file


def _wastewater_scene_spec(scene_id):
    storyboard_path = (
        Path(__file__).parents[1]
        / "storyboards"
        / "wastewater_treatment_machine_animation_final.json"
    )
    storyboard = load_storyboard_file(storyboard_path)
    scene = next(item for item in storyboard.scenes if item.id == scene_id)
    scene_configuration = storyboard.genre_config["scene_planning"][scene_id]
    return blender_specification_for_scene(
        scene_configuration["backend_configuration"],
        scene_id=scene.id,
        description=scene.visual_description,
        genre=storyboard.video_type,
        visual_style=storyboard.project.visual_style,
        duration_seconds=scene.duration_seconds,
        aspect_ratio=storyboard.project.aspect_ratio,
    )


def _object(specification, name):
    return next(
        item for item in specification.objects if item.name == name
    )


def _fluid_level(keyframe):
    return keyframe["scale"][2] * 2.2


def test_blender_backend_renders_structured_animation_without_real_process(
    monkeypatch,
    tmp_path,
):
    executable = tmp_path / "blender.exe"
    executable.write_bytes(b"mock executable")
    output = tmp_path / "animation.mp4"
    captured = {}

    def fake_run(command, **kwargs):
        if "--" in command:
            captured["blender_command"] = command
            captured["blender_kwargs"] = kwargs
            separator_index = command.index("--")
            spec_path = command[separator_index + 1]
            payload = json.loads(open(spec_path, encoding="utf-8").read())
            assert payload["objects"][0]["name"] == "Cube A"
        else:
            captured["ffmpeg_command"] = command
            captured["ffmpeg_kwargs"] = kwargs
            Path(command[-1]).write_bytes(b"rendered animation")
        return subprocess.CompletedProcess(command, 0, "ok", "")

    from pathlib import Path

    monkeypatch.setattr("app.video.blender.subprocess.run", fake_run)
    monkeypatch.setattr(
        "app.video.composer.get_ffmpeg",
        lambda: "ffmpeg.exe",
    )
    backend = BlenderBackend(executable, timeout_seconds=30)
    result = backend.render(
        BlenderSceneSpecification(
            objects=(BlenderObject(name="Cube A"),),
        ),
        output,
    )

    assert result.backend_id == "blender"
    assert result.output_path == str(output.resolve())
    assert result.output_type == "animation"
    assert result.metadata["scene_object_names"] == ["Cube A"]
    assert captured["blender_command"][1:3] == ["--background", "--python"]
    assert captured["blender_kwargs"]["timeout"] == 30
    assert captured["ffmpeg_command"][-1] == str(output.resolve())
    assert captured["ffmpeg_command"][
        captured["ffmpeg_command"].index("-frames:v") + 1
    ] == "48"
    assert output.read_bytes() == b"rendered animation"


def test_blender_is_optional_and_invalid_explicit_path_is_reported(
    monkeypatch,
    tmp_path,
):
    monkeypatch.delenv("BLENDER_EXECUTABLE", raising=False)
    monkeypatch.setattr("app.video.blender.shutil.which", lambda _: None)
    assert find_blender_executable() is None
    with pytest.raises(FileNotFoundError, match="not available"):
        BlenderBackend()

    missing = tmp_path / "missing-blender.exe"
    monkeypatch.setenv("BLENDER_EXECUTABLE", str(missing))
    with pytest.raises(FileNotFoundError, match="does not point to a file"):
        find_blender_executable()


def test_blender_specification_validates_generic_objects():
    specification = blender_specification_from_mapping(
        {
            "objects": [
                {
                    "name": "Sphere",
                    "primitive": "uv_sphere",
                    "location": [1, 2, 3],
                    "dimensions": [2, 2, 2],
                }
            ],
            "resolution": [640, 360],
            "frame_end": 24,
        }
    )
    specification.validate()
    assert specification.objects[0].primitive == "uv_sphere"
    assert specification.resolution == (640, 360)

    wave_surface = BlenderSceneSpecification(
        objects=(
            BlenderObject(
                name="Water surface",
                primitive="wave_surface",
                dimensions=(2.0, 1.0, 0.1),
                wave_amplitude=0.03,
                transmission=0.2,
            ),
        )
    )
    wave_surface.validate()
    parsed = blender_specification_from_mapping(
        {
            "objects": [
                {
                    "name": "Water surface",
                    "primitive": "wave_surface",
                    "dimensions": [2, 1, 0.1],
                    "wave_amplitude": 0.03,
                    "transmission": 0.2,
                }
            ],
            "render_samples": 64,
            "ambient_occlusion": True,
        }
    )
    parsed.validate()
    assert parsed.objects[0].wave_amplitude == pytest.approx(0.03)
    assert parsed.objects[0].transmission == pytest.approx(0.2)
    assert parsed.render_samples == 64
    assert parsed.ambient_occlusion is True

    invalid = BlenderSceneSpecification(
        objects=(BlenderObject(name="Broken", primitive="teapot"),)
    )
    with pytest.raises(ValueError, match="Unsupported Blender primitive"):
        invalid.validate()


def test_wastewater_builder_keeps_scenes_003_to_005_sequential():
    scene_002 = _wastewater_scene_spec("scene_002")
    scene_003 = _wastewater_scene_spec("scene_003")
    scene_004 = _wastewater_scene_spec("scene_004")
    scene_005 = _wastewater_scene_spec("scene_005")

    chamber_one = _object(scene_003, "Wastewater chamber one")
    chamber_two = _object(scene_003, "Wastewater chamber two")
    chamber_three = _object(scene_003, "Clarified chamber three")
    assert _fluid_level(chamber_one.keyframes[-1]) == pytest.approx(0.97)
    assert _fluid_level(chamber_two.keyframes[-1]) == pytest.approx(0.0)
    assert _fluid_level(chamber_three.keyframes[-1]) == pytest.approx(0.0)
    assert _object(
        scene_002,
        "Wastewater chamber one",
    ).keyframes[0]["hide_render"] is True
    assert _object(
        scene_002,
        "Wastewater chamber one",
    ).keyframes[-1]["hide_render"] is False
    assert not any(
        "Water transfer" in item.name
        or item.name in {"Floating FOG layer", "Settled sludge layer", "Collected FOG"}
        for item in scene_003.objects
    )
    liquid_objects = {
        item.name
        for item in scene_003.objects
        if any(
            term in item.name.casefold()
            for term in (
                "wastewater",
                "clarified",
                "fog",
                "sludge layer",
            )
        )
    }
    assert liquid_objects == {
        "Wastewater chamber one",
        "Wastewater chamber two",
        "Clarified chamber three",
        "Wastewater entering inlet",
    }
    assert "Wastewater entering inlet" in {
        item.name for item in scene_003.objects
    }

    transfer_one = _object(scene_004, "Water transfer through tee one")
    assert transfer_one.keyframes[0]["hide_render"] is True
    assert transfer_one.keyframes[1]["hide_render"] is False
    assert "Wastewater entering inlet" not in {
        item.name for item in scene_004.objects
    }
    assert _fluid_level(
        _object(scene_004, "Wastewater chamber two").keyframes[-1]
    ) == pytest.approx(1.1)
    assert _fluid_level(
        _object(scene_004, "Clarified chamber three").keyframes[-1]
    ) == pytest.approx(0.0)
    assert "Water transfer through tee two" not in {
        item.name for item in scene_004.objects
    }

    chamber_two_keyframes = _object(
        scene_005,
        "Wastewater chamber two",
    ).keyframes
    assert _fluid_level(chamber_two_keyframes[0]) == pytest.approx(1.1)
    assert _fluid_level(chamber_two_keyframes[-1]) == pytest.approx(1.9)
    assert _fluid_level(
        _object(scene_005, "Clarified chamber three").keyframes[-1]
    ) == pytest.approx(0.0)
    assert "Water transfer through tee one" in {
        item.name for item in scene_005.objects
    }
    assert "Water transfer through tee two" not in {
        item.name for item in scene_005.objects
    }


def test_wastewater_builder_keeps_outlet_dry_until_final_scene():
    for scene_number in range(1, 8):
        specification = _wastewater_scene_spec(
            f"scene_{scene_number:03d}"
        )
        assert _fluid_level(
            _object(specification, "Clarified chamber three").keyframes[-1]
        ) == pytest.approx(0.0)
        assert "Clarified water outlet stream" not in {
            item.name for item in specification.objects
        }
        assert "Clarified water outlet discharge" not in {
            item.name for item in specification.objects
        }
    scene_008 = _wastewater_scene_spec("scene_008")
    assert _fluid_level(
        _object(scene_008, "Clarified chamber three").keyframes[0]
    ) == pytest.approx(0.0)
    assert _object(
        scene_008,
        "Clarified chamber three",
    ).keyframes[0]["hide_render"] is True
    assert _fluid_level(
        _object(scene_008, "Clarified chamber three").keyframes[-1]
    ) == pytest.approx(1.34)
    assert "Water transfer through tee two" in {
        item.name for item in scene_008.objects
    }
    assert "Clarified water outlet stream" not in {
        item.name for item in scene_008.objects
    }
    final_specification = _wastewater_scene_spec("scene_009")
    assert "Clarified water outlet stream" in {
        item.name for item in final_specification.objects
    }
    outfall = _object(final_specification, "Clarified water outlet discharge")
    assert outfall.keyframes[0]["hide_render"] is True
    assert outfall.keyframes[1]["hide_render"] is False
    assert outfall.keyframes[-1]["hide_render"] is False


def test_wastewater_layers_are_hidden_until_their_process_stage():
    before_separation = _wastewater_scene_spec("scene_003")
    separation = _wastewater_scene_spec("scene_006")
    skimming = _wastewater_scene_spec("scene_007")

    assert not any(
        item.name in {"Settled sludge layer", "Floating FOG layer"}
        or item.name.startswith("Settling solids ")
        for item in before_separation.objects
    )

    sludge = _object(separation, "Settled sludge layer")
    fog = _object(separation, "Floating FOG layer")
    assert sludge.keyframes[0]["hide_render"] is True
    assert sludge.keyframes[-1]["hide_render"] is False
    assert fog.keyframes[0]["hide_render"] is False
    assert all(
        item.keyframes[0]["hide_render"] is True
        and item.keyframes[-1]["hide_render"] is False
        for item in separation.objects
        if item.name.startswith("Settling solids ")
    )

    fog = _object(skimming, "Floating FOG layer")
    collected_fog = _object(skimming, "Collected FOG")
    assert fog.keyframes[0]["hide_render"] is False
    assert fog.keyframes[-1]["hide_render"] is True
    assert collected_fog.keyframes[0]["hide_render"] is False


def test_wastewater_smoke_specs_build_still_before_animation_spec():
    still, animation = wastewater_separator_smoke_specifications(
        resolution=(320, 180),
        frame_rate=8,
    )
    still.validate()
    animation.validate()
    assert still.still_frame == 48
    assert animation.frame_end == 80
    assert len(still.objects) == len(animation.objects)
    assert any(item.name == "Skimmer belt top" for item in still.objects)
    assert _fluid_level(
        _object(animation, "Wastewater chamber two").keyframes[0]
    ) == pytest.approx(0.0)
    assert _fluid_level(
        _object(animation, "Clarified chamber three").keyframes[0]
    ) == pytest.approx(0.0)
    assert _object(
        animation,
        "Wastewater chamber two",
    ).keyframes[0]["hide_render"] is True
    fog = _object(animation, "Floating FOG layer")
    sludge = _object(animation, "Settled sludge layer")
    collected_fog = _object(animation, "Collected FOG")
    assert fog.keyframes[0]["scale"][2] == 0.0
    assert fog.keyframes[0]["hide_render"] is True
    assert fog.keyframes[2]["hide_render"] is False
    assert fog.keyframes[-2]["hide_render"] is True
    assert sludge.keyframes[0]["scale"][2] == 0.0
    assert sludge.keyframes[0]["hide_render"] is True
    assert sludge.keyframes[2]["hide_render"] is False
    assert collected_fog.keyframes[0]["scale"][2] == 0.0
    assert collected_fog.keyframes[0]["hide_render"] is True
    assert collected_fog.keyframes[1]["hide_render"] is False


def test_wastewater_high_quality_preview_preset():
    still, animation = wastewater_separator_preview_specifications()

    assert still is animation
    assert animation.resolution == (1920, 1080)
    assert animation.frame_rate == 24
    assert animation.frame_end == 240
    assert animation.render_samples == 64
    assert animation.ambient_occlusion is True
    assert animation.still_frame == 97
    assert len(animation.camera_keyframes) == 6
    assert animation.camera_keyframes[2]["lens_mm"] == pytest.approx(55.0)


def test_wastewater_model_has_three_bays_and_realistic_surface_materials():
    specification = _wastewater_scene_spec("scene_006")
    fluids = [
        item
        for item in specification.objects
        if item.name in {
            "Wastewater chamber one",
            "Wastewater chamber two",
            "Clarified chamber three",
        }
    ]
    surfaces = [
        item
        for item in specification.objects
        if item.name.startswith("Water surface chamber ")
    ]
    partition_ids = {
        item.object_id
        for item in specification.objects
        if item.object_id in {"PARTITION_1", "PARTITION_2"}
    }

    assert len(fluids) == 3
    assert len(surfaces) == 3
    assert partition_ids == {"PARTITION_1", "PARTITION_2"}
    assert all(item.primitive == "wave_surface" for item in surfaces)
    assert all(item.transmission > 0 for item in fluids)
    assert _object(specification, "Floating FOG layer").primitive == "wave_surface"
    assert _object(specification, "Settled sludge layer").primitive == "wave_surface"
    assert {
        item.name
        for item in specification.objects
        if item.name.startswith("Skimmer scraper flight ")
    } == {
        "Skimmer scraper flight 1",
        "Skimmer scraper flight 2",
        "Skimmer scraper flight 3",
        "Skimmer scraper flight 4",
    }


def test_wastewater_builder_is_a_generic_scene_builder():
    specification = WastewaterSeparatorBuilder().build(
        BlenderBuildContext(
            scene_id="scene_003",
            description="Sequential tank filling.",
            genre="machine_animation",
            visual_style="Engineering cutaway.",
            duration_seconds=4,
            aspect_ratio="16:9",
            configuration={"builder": "wastewater_separator"},
        )
    )
    specification.validate()
    assert specification.scene_id == "scene_003"


def test_approved_object_context_is_attached_to_blender_scene_spec():
    specification = blender_specification_for_scene(
        {
            "blender": {
                "objects": [
                    {
                        "name": "Pump housing",
                        "object_id": "PUMP",
                        "primitive": "cube",
                    }
                ]
            }
        },
        scene_id="scene_001",
        description="A machine scene.",
        genre="machine_animation",
        visual_style="clean technical illustration",
        duration_seconds=4,
        aspect_ratio="16:9",
        approved_object_context={
            "PUMP": "Blue housing; inlet flange on the left.",
        },
    )

    assert specification.objects[0].description == (
        "Blue housing; inlet flange on the left."
    )


def test_blender_scene_builder_persists_pipeline_object_id(
    monkeypatch,
):
    class FakeObject(dict):
        def __init__(self):
            super().__init__()
            self.name = ""
            self.location = None
            self.rotation_euler = None
            self.dimensions = None
            self.data = SimpleNamespace(materials=[])

        def keyframe_insert(self, **kwargs):
            del kwargs
            return None

    context = SimpleNamespace(object=None)

    def add_cube(**kwargs):
        del kwargs
        context.object = FakeObject()

    def new_material(**kwargs):
        del kwargs
        shader_inputs = {
            "Base Color": SimpleNamespace(default_value=None),
            "Metallic": SimpleNamespace(default_value=None),
            "Roughness": SimpleNamespace(default_value=None),
            "Alpha": SimpleNamespace(default_value=None),
            "Emission Color": SimpleNamespace(default_value=None),
            "Emission Strength": SimpleNamespace(default_value=None),
        }
        shader = SimpleNamespace(inputs=shader_inputs)
        nodes = SimpleNamespace(get=lambda _: shader)
        return SimpleNamespace(
            diffuse_color=None,
            use_nodes=False,
            node_tree=SimpleNamespace(nodes=nodes),
        )

    bpy = ModuleType("bpy")
    bpy.context = context
    bpy.ops = SimpleNamespace(
        mesh=SimpleNamespace(primitive_cube_add=add_cube),
        object=SimpleNamespace(
            transform_apply=lambda **kwargs: kwargs.clear()
        ),
    )
    bpy.data = SimpleNamespace(
        materials=SimpleNamespace(
            new=new_material
        )
    )
    monkeypatch.setitem(sys.modules, "bpy", bpy)
    monkeypatch.setitem(
        sys.modules,
        "mathutils",
        SimpleNamespace(Vector=object),
    )
    script_path = (
        Path(__file__).parents[1]
        / "app"
        / "video"
        / "blender_scene_builder.py"
    )
    spec = importlib.util.spec_from_file_location(
        "blender_scene_builder_test",
        script_path,
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    result = module._create_object(
        {
            "primitive": "cube",
            "name": "Pump housing",
            "object_id": "PUMP_HOUSING",
            "description": "Blue housing with a visible inlet.",
            "location": [0, 0, 0],
            "rotation_euler": [0, 0, 0],
            "dimensions": [1, 1, 1],
            "color": [0.2, 0.3, 0.4, 1],
            "hide_render": True,
            "keyframes": [],
        }
    )

    assert result["pipeline_object_id"] == "PUMP_HOUSING"
    assert result.hide_render is True
    assert result["pipeline_description"] == (
        "Blue housing with a visible inlet."
    )
