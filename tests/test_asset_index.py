import hashlib
import json
from pathlib import Path

import pytest
from PIL import Image
from pydantic import ValidationError

from app.assets.annotation_renderer import (
    normalized_to_pixel,
    pixel_to_normalized,
)
from app.assets.annotations import AnnotationService
from app.assets.models import NormalizedPoint, RegisteredObject
from app.assets.pipeline_assets import (
    approved_reference_images,
    register_file_asset,
    scene_prompt_context,
    sync_storyboard_objects,
    video_reference_images,
)
from app.assets.registry import AssetRegistry
from app.video.backends.base import BackendCapabilities
from app.video.backends.registry import BackendRegistry
from app.video.pipeline import _build_motion_prompt
from app.video.planning import plan_storyboard
from tests.genre_fixtures import genre_storyboard


def _project(registry: AssetRegistry, name: str = "Asset index test") -> str:
    return registry.resolve_project_id(name, f"project_{name.casefold().replace(' ', '_')}")


def _register_object(
    registry: AssetRegistry,
    project_id: str,
    *,
    object_id: str = "PUMP",
    scene_ids: tuple[str, ...] = ("scene_001",),
) -> None:
    registry.register_object(
        RegisteredObject(
            project_id=project_id,
            object_id=object_id,
            name="Pump",
            description="A fixed blue pump.",
            object_type="prop",
            scene_ids=scene_ids,
            source="manual",
        )
    )


def test_registry_versions_assets_and_rejects_duplicate_object_identity(tmp_path):
    registry = AssetRegistry(tmp_path / "asset_registry.json")
    project_id = _project(registry)
    _register_object(registry, project_id)
    with pytest.raises(ValueError, match="already registered"):
        registry.register_object(
            RegisteredObject(
                project_id=project_id,
                object_id="PUMP",
                name="Different object",
                object_type="prop",
                source="manual",
            )
        )

    image_path = tmp_path / "reference.png"
    image_path.write_bytes(b"first version")
    first = register_file_asset(
        registry,
        project_id=project_id,
        logical_key="reference:scene_001",
        asset_type="reference_image",
        name="Scene 1 reference",
        description="A clean reference.",
        file_path=image_path,
        version=1,
        scene_ids=("scene_001",),
        object_ids=("PUMP",),
        generation_backend="user_import",
        approval_status="approved",
    )
    image_path.write_bytes(b"second version")
    second = register_file_asset(
        registry,
        project_id=project_id,
        logical_key="reference:scene_001",
        asset_type="reference_image",
        name="Scene 1 reference",
        description="A clean reference.",
        file_path=image_path,
        version=1,
        scene_ids=("scene_001",),
        object_ids=("PUMP",),
        generation_backend="user_import",
        approval_status="approved",
    )

    assert second.asset_id == first.asset_id
    assert second.version == 2
    assert len(registry.asset_history(first.asset_id)) == 2
    assert registry.search_assets(
        project_id=project_id,
        object_id="PUMP",
        approval_status="approved",
    )[0]["content_hash"] == hashlib.sha256(b"second version").hexdigest()


def test_annotation_rendering_uses_normalized_coordinates_without_overwriting(
    tmp_path,
):
    registry = AssetRegistry(tmp_path / "asset_registry.json")
    project_id = _project(registry)
    _register_object(registry, project_id)
    image_path = tmp_path / "original.png"
    Image.new("RGB", (120, 60), (30, 50, 70)).save(image_path)
    asset = register_file_asset(
        registry,
        project_id=project_id,
        logical_key="image:run_1:scene_001",
        asset_type="generated_image",
        name="Scene 1 image",
        description="Reference composition.",
        file_path=image_path,
        version=1,
        scene_ids=("scene_001",),
        object_ids=("PUMP",),
        generation_backend="manual",
        approval_status="pending",
    )
    original_hash = hashlib.sha256(image_path.read_bytes()).hexdigest()
    service = AnnotationService(registry)
    service.add(
        {
            "asset_id": asset.asset_id,
            "project_id": project_id,
            "scene_id": "scene_001",
            "object_id": "PUMP",
            "label": "Pump inlet",
            "anchor_coordinates": {"x": 0.5, "y": 0.5},
            "label_coordinates": {"x": 0.1, "y": 0.1},
        }
    )

    preview = service.render(
        asset.asset_id,
        tmp_path / "preview.png",
        output_size=(240, 120),
    )

    assert preview.is_file()
    with Image.open(preview) as rendered:
        assert rendered.size == (240, 120)
    assert hashlib.sha256(image_path.read_bytes()).hexdigest() == original_hash
    assert normalized_to_pixel(NormalizedPoint(x=0.5, y=0.5), (120, 60)) == (
        60,
        30,
    )
    assert pixel_to_normalized((119, 59), (120, 60)) == NormalizedPoint(
        x=1,
        y=1,
    )
    with pytest.raises(ValidationError):
        NormalizedPoint(x=1.1, y=0.5)


def test_storyboard_suggestions_are_pending_and_not_visual_recognition(
    tmp_path,
):
    registry = AssetRegistry(tmp_path / "asset_registry.json")
    project_id = _project(registry)
    _register_object(registry, project_id)
    image_path = tmp_path / "scene.png"
    Image.new("RGB", (80, 48), "white").save(image_path)
    asset = register_file_asset(
        registry,
        project_id=project_id,
        logical_key="image:run:scene_001",
        asset_type="generated_image",
        name="Scene image",
        description="Scene image.",
        file_path=image_path,
        version=1,
        scene_ids=("scene_001",),
        object_ids=("PUMP",),
        generation_backend="test",
        approval_status="pending",
    )
    service = AnnotationService(registry)

    suggestions = service.suggest(asset.asset_id)

    assert len(suggestions) == 1
    assert suggestions[0].source == "system_generated"
    assert suggestions[0].approval_status == "pending"
    assert suggestions[0].anchor_coordinates is None
    assert service.suggest(asset.asset_id) == []


def test_injected_annotation_analyzer_remains_pending_with_provenance(tmp_path):
    registry = AssetRegistry(tmp_path / "asset_registry.json")
    project_id = _project(registry)
    _register_object(registry, project_id)
    image_path = tmp_path / "scene.png"
    Image.new("RGB", (80, 48), "white").save(image_path)
    asset = register_file_asset(
        registry,
        project_id=project_id,
        logical_key="image:run:scene_001",
        asset_type="generated_image",
        name="Scene image",
        description="Scene image.",
        file_path=image_path,
        version=1,
        scene_ids=("scene_001",),
        object_ids=("PUMP",),
        generation_backend="test",
        approval_status="pending",
    )

    class FakeAnalyzer:
        def suggest_annotations(self, image_path, objects):
            assert image_path == Path(asset.file_location).resolve()
            assert [item.object_id for item in objects] == ["PUMP"]
            return [
                {
                    "object_id": "PUMP",
                    "label": "Possible pump inlet",
                    "anchor_coordinates": {"x": 0.3, "y": 0.5},
                    "confidence": 0.7,
                }
            ]

    suggestion = AnnotationService(registry).suggest(
        asset.asset_id,
        analyzer=FakeAnalyzer(),
    )[0]

    assert suggestion.source == "ai_generated"
    assert suggestion.confidence == 0.7
    assert suggestion.approval_status == "pending"


def test_annotation_review_records_reviewer_and_version(tmp_path):
    registry = AssetRegistry(tmp_path / "asset_registry.json")
    project_id = _project(registry)
    _register_object(registry, project_id)
    image_path = tmp_path / "scene.png"
    Image.new("RGB", (80, 48), "white").save(image_path)
    asset = register_file_asset(
        registry,
        project_id=project_id,
        logical_key="image:run:scene_001",
        asset_type="generated_image",
        name="Scene image",
        description="Scene image.",
        file_path=image_path,
        version=1,
        scene_ids=("scene_001",),
        object_ids=("PUMP",),
        generation_backend="test",
        approval_status="pending",
    )
    service = AnnotationService(registry)
    annotation = service.add(
        {
            "asset_id": asset.asset_id,
            "project_id": project_id,
            "object_id": "PUMP",
            "label": "Pump",
            "anchor_coordinates": {"x": 0.4, "y": 0.6},
        }
    )

    reviewed = service.approve(annotation.annotation_id, reviewer="reviewer@example.test")
    current = registry.annotation(annotation.annotation_id)

    assert reviewed["annotation"]["approval_status"] == "approved"
    assert current.reviewed_by == "reviewer@example.test"
    assert current.reviewed_at is not None
    assert current.version == 2
    assert [item["version"] for item in service.versions(
        annotation.annotation_id
    )] == [1, 2]
    assert service.audit(annotation.annotation_id)[-1]["reason"] == (
        "human approval"
    )


def test_presentation_edit_does_not_stale_video_but_semantics_do(tmp_path):
    registry = AssetRegistry(tmp_path / "asset_registry.json")
    project_id = _project(registry)
    _register_object(
        registry,
        project_id,
        scene_ids=("scene_001",),
    )
    registry.set_scene_graph(
        project_id,
        {"scene_001": (), "scene_002": ("scene_001",)},
        {"PUMP": ("scene_001",)},
    )
    manifest_path = tmp_path / "generation_manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "scenes": {
                    "scene_001": {"is_stale": False},
                    "scene_002": {"is_stale": False},
                },
                "potentially_stale_scenes": [],
            }
        ),
        encoding="utf-8",
    )
    video_path = tmp_path / "scene_001.mp4"
    video_path.write_bytes(b"video")
    video = register_file_asset(
        registry,
        project_id=project_id,
        logical_key="video:run:scene_001",
        asset_type="video_clip",
        name="Scene 1 video",
        description="Pump animation.",
        file_path=video_path,
        version=1,
        scene_ids=("scene_001",),
        object_ids=("PUMP",),
        generation_backend="test",
        approval_status="pending",
        metadata={"run_manifest_path": str(manifest_path)},
    )
    service = AnnotationService(registry)
    annotation = service.add(
        {
            "asset_id": video.asset_id,
            "project_id": project_id,
            "scene_id": "scene_001",
            "object_id": "PUMP",
            "label": "Pump housing",
            "anchor_coordinates": {"x": 0.5, "y": 0.5},
            "label_coordinates": {"x": 0.2, "y": 0.2},
            "approval_status": "approved",
        }
    )

    service.edit(
        annotation.annotation_id,
        {"label_coordinates": {"x": 0.25, "y": 0.3}},
    )
    assert registry.get_asset(video.asset_id).is_stale is False
    assert json.loads(manifest_path.read_text(encoding="utf-8"))[
        "potentially_stale_scenes"
    ] == []

    service.edit(annotation.annotation_id, {"label": "Motor housing"})
    assert registry.get_asset(video.asset_id).is_stale is True
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["scenes"]["scene_001"]["is_stale"] is True
    assert manifest["scenes"]["scene_002"]["is_stale"] is True


def test_scene_index_includes_blender_object_ids_and_dependencies(tmp_path):
    storyboard = genre_storyboard("machine_animation")
    scene = storyboard.scenes[0]
    storyboard.genre_config["scene_planning"] = {
        scene.id: {
            "object_ids": ["PUMP_ASSEMBLY"],
            "backend_configuration": {
                "blender": {
                    "objects": [
                        {"object_id": "BLENDER_IMPELLER", "name": "Impeller"}
                    ]
                }
            },
            "objects": [
                {
                    "object_id": "VALVE",
                    "name": "Isolation valve",
                    "description": "A fixed red valve.",
                    "object_type": "prop",
                }
            ],
        }
    }
    registry = AssetRegistry(tmp_path / "asset_registry.json")

    project_id, scene_objects = sync_storyboard_objects(storyboard, registry)

    assert set(scene_objects[scene.id]) >= {
        "PUMP_ASSEMBLY",
        "BLENDER_IMPELLER",
        "VALVE",
        scene.location_id,
    }
    blender_object = registry.get_object(project_id, "BLENDER_IMPELLER")
    assert blender_object is not None
    assert blender_object.object_type == "blender_object"
    assert registry.get_object(project_id, "VALVE").object_type == "prop"
    assert set(registry.dependent_scenes(project_id, "VALVE")) == {scene.id}


def test_only_approved_clean_references_are_selected(tmp_path):
    registry = AssetRegistry(tmp_path / "asset_registry.json")
    project_id = _project(registry)
    _register_object(registry, project_id)
    approved_path = tmp_path / "approved.jpg"
    pending_path = tmp_path / "pending.jpg"
    approved_path.write_bytes(b"approved clean reference")
    pending_path.write_bytes(b"pending clean reference")
    for path, logical_key, approval in (
        (approved_path, "reference:approved", "approved"),
        (pending_path, "reference:pending", "pending"),
    ):
        register_file_asset(
            registry,
            project_id=project_id,
            logical_key=logical_key,
            asset_type="reference_image",
            name=logical_key,
            description="Clean source image.",
            file_path=path,
            version=1,
            scene_ids=("scene_001",),
            object_ids=("PUMP",),
            generation_backend="user_import",
            approval_status=approval,
        )
    pending_path.write_bytes(b"new pending reference")
    register_file_asset(
        registry,
        project_id=project_id,
        logical_key="reference:approved",
        asset_type="reference_image",
        name="New pending version",
        description="Not yet approved.",
        file_path=pending_path,
        version=2,
        scene_ids=("scene_001",),
        object_ids=("PUMP",),
        generation_backend="user_import",
        approval_status="pending",
    )

    references = approved_reference_images(
        registry,
        project_id,
        ("PUMP",),
    )

    assert references == (approved_path.resolve(),)
    assert pending_path.resolve() not in references


def test_video_references_are_gated_by_backend_capability(tmp_path):
    registry = AssetRegistry(tmp_path / "asset_registry.json")
    project_id = _project(registry)
    _register_object(registry, project_id)
    approved_path = tmp_path / "approved.jpg"
    first_frame = tmp_path / "first_frame.jpg"
    approved_path.write_bytes(b"approved clean reference")
    first_frame.write_bytes(b"provider first frame")
    register_file_asset(
        registry,
        project_id=project_id,
        logical_key="reference:scene_001",
        asset_type="reference_image",
        name="Approved reference",
        description="Clean image.",
        file_path=approved_path,
        version=1,
        scene_ids=("scene_001",),
        object_ids=("PUMP",),
        generation_backend="user_import",
        approval_status="approved",
    )

    runway_images = video_reference_images(
        registry,
        project_id,
        ("PUMP",),
        backend_features={"reference.first_frame"},
        maximum_reference_images=None,
        first_frame_path=first_frame,
    )
    veo_images = video_reference_images(
        registry,
        project_id,
        ("PUMP",),
        backend_features={"reference.multiple_images"},
        maximum_reference_images=2,
        first_frame_path=first_frame,
    )

    assert runway_images == ()
    assert veo_images == (str(approved_path.resolve()),)
    first_frame.write_bytes(approved_path.read_bytes())
    duplicate_images = video_reference_images(
        registry,
        project_id,
        ("PUMP",),
        backend_features={"reference.multiple_images"},
        maximum_reference_images=2,
        first_frame_path=first_frame,
    )
    assert duplicate_images == ()


def test_prompt_context_uses_only_approved_annotations(tmp_path):
    registry = AssetRegistry(tmp_path / "asset_registry.json")
    project_id = _project(registry)
    _register_object(registry, project_id)
    image_path = tmp_path / "reference.png"
    Image.new("RGB", (64, 40), "white").save(image_path)
    asset = register_file_asset(
        registry,
        project_id=project_id,
        logical_key="reference:scene_001",
        asset_type="reference_image",
        name="Approved reference",
        description="Clean source.",
        file_path=image_path,
        version=1,
        scene_ids=("scene_001",),
        object_ids=("PUMP",),
        generation_backend="user_import",
        approval_status="approved",
    )
    service = AnnotationService(registry)
    service.add(
        {
            "asset_id": asset.asset_id,
            "project_id": project_id,
            "scene_id": "scene_001",
            "object_id": "PUMP",
            "label": "Approved inlet",
            "description": "Water enters here.",
            "anchor_coordinates": {"x": 0.4, "y": 0.5},
            "approval_status": "approved",
        }
    )
    service.add(
        {
            "asset_id": asset.asset_id,
            "project_id": project_id,
            "scene_id": "scene_001",
            "object_id": "PUMP",
            "label": "Pending outlet",
            "anchor_coordinates": {"x": 0.6, "y": 0.5},
        }
    )

    context = scene_prompt_context(
        registry,
        project_id,
        "scene_001",
        ("PUMP",),
    )

    assert "PUMP is Pump (A fixed blue pump.)" in context
    assert "Approved inlet" in context
    assert "Pending outlet" not in context


def test_registered_context_fits_runway_limit_and_preserves_scene_core():
    storyboard = genre_storyboard("machine_animation")
    scene = storyboard.scenes[0]
    scene.negative_prompt = (
        "No text, labels, captions, arrows, logos, or annotations."
    )
    diagnostics = {}

    prompt = _build_motion_prompt(
        storyboard,
        scene,
        diagnostics,
        provider_name="runway",
        model_name="gen4_turbo",
        registered_context="Registered object details. " * 200,
    )

    assert diagnostics["video_prompt_character_count"] <= 1000
    assert scene.action in prompt
    assert scene.continuity.ending_state in prompt
    assert diagnostics["video_prompt_omitted_context"][
        -1
    ] == "registered_object_context"


def test_all_genre_plans_keep_explicit_scene_object_ids():
    for genre in (
        "motion_graphics",
        "avatar_explainer",
        "multi_character_interaction",
        "machine_animation",
        "cartoon",
    ):
        storyboard = genre_storyboard(genre)
        scene = storyboard.scenes[0]
        scene.camera.movement = "Locked camera"
        storyboard.genre_config["scene_planning"] = {
            scene.id: {"object_ids": ["STABLE_OBJECT"]}
        }
        backends = BackendRegistry(
            [
                BackendCapabilities(
                    backend_id="offline",
                    backend_type="video",
                    features=frozenset({"video.render"}),
                )
            ]
        )

        plan = plan_storyboard(
            storyboard,
            backends,
            default_backend="offline",
        )[0]

        assert "STABLE_OBJECT" in plan.object_ids


def test_asset_cli_is_available_through_main_entrypoint(
    monkeypatch,
    capsys,
    tmp_path,
):
    registry_path = tmp_path / "asset_registry.json"
    registry = AssetRegistry(registry_path)
    project_id = _project(registry)
    _register_object(registry, project_id)
    monkeypatch.setattr(
        "sys.argv",
        [
            "app.main",
            "assets",
            "--registry",
            str(registry_path),
            "search-objects",
            "--project-id",
            project_id,
        ],
    )

    from app.main import main

    main()

    output = json.loads(capsys.readouterr().out)
    assert len(output) == 1
    assert output[0]["object_id"] == "PUMP"
