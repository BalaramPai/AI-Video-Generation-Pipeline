from __future__ import annotations

import base64
import hashlib
import json
import threading
from http.server import ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest
from PIL import Image
from pydantic import ValidationError

from app.assets.annotations import AnnotationService
from app.assets.image_generator import append_scene_image_context
from app.assets.models import (
    RegisteredObject,
    VisualAnalysisResult,
    VisualObjectSuggestion,
)
from app.assets.pipeline_assets import register_file_asset
from app.assets.registry import AssetRegistry
from app.assets.review_server import create_review_handler
from app.assets.vision import (
    CachedVisionAnalyzer,
    OpenAIVisionAnalyzer,
    VisionAnalyzerError,
    create_vision_analyzer,
)
from app.video.backends.base import BackendCapabilities
from app.video.backends.registry import BackendRegistry
from app.video.planning import plan_storyboard
from app.assets.pipeline_assets import scene_prompt_context
from tests.genre_fixtures import genre_storyboard


def _image(path: Path, color: str = "blue") -> Path:
    Image.new("RGB", (96, 64), color).save(path)
    return path


def _project_and_pump(registry: AssetRegistry) -> str:
    project_id = registry.resolve_project_id("Vision workbench", "vision_test")
    registry.register_object(
        RegisteredObject(
            project_id=project_id,
            object_id="PUMP",
            name="Pump",
            description="A fixed blue pump.",
            object_type="prop",
            scene_ids=("scene_001",),
            source="manual",
        )
    )
    return project_id


def _asset(
    registry: AssetRegistry,
    project_id: str,
    image_path: Path,
    *,
    asset_id: str = "asset_reference",
    scene_id: str = "scene_001",
    object_ids: tuple[str, ...] = ("PUMP",),
):
    return register_file_asset(
        registry,
        project_id=project_id,
        logical_key=f"reference:{asset_id}",
        asset_type="reference_image",
        name="Reference image",
        description="Clean source reference.",
        file_path=image_path,
        version=1,
        scene_ids=(scene_id,),
        object_ids=object_ids,
        generation_backend="manual",
        approval_status="approved",
    )


def _analysis_json(
    *,
    proposed_object_id: str | None = "PUMP",
    identity_assessment: str = "likely_existing",
) -> str:
    return json.dumps(
        {
            "summary": "A blue pump is visible.",
            "objects": [
                {
                    "label": "Blue pump",
                    "description": "A compact blue pump housing.",
                    "object_category": "prop",
                    "proposed_object_id": proposed_object_id,
                    "identity_assessment": identity_assessment,
                    "annotation_type": "label",
                    "anchor_coordinates": {"x": 0.35, "y": 0.42},
                    "label_coordinates": {"x": 0.12, "y": 0.2},
                    "bounding_box": None,
                    "confidence": 0.83,
                    "evidence": "Blue housing and circular inlet are visible.",
                    "suggested_relationships": [],
                }
            ],
        }
    )


def _validation_json() -> str:
    return json.dumps(
        {
            "summary": "Possible unexpected state.",
            "findings": [
                {
                    "category": "scene_state",
                    "object_id": "PUMP",
                    "expected_condition": "Pump is inactive.",
                    "observed_condition": "Pump may be active.",
                    "evidence_image_role": "generated_ending_frame",
                    "timestamp_seconds": 4.8,
                    "confidence": 0.72,
                    "severity": "WARNING",
                    "explanation": "The indicator light appears illuminated.",
                    "recommended_action": "review",
                }
            ],
        }
    )


class FakeResponses:
    def __init__(self, outputs):
        self.outputs = list(outputs)
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        output = self.outputs.pop(0)
        if isinstance(output, Exception):
            raise output
        return SimpleNamespace(output_text=output)


class FakeClient:
    def __init__(self, outputs):
        self.responses = FakeResponses(outputs)


def test_openai_adapter_sends_image_and_validates_normalized_result(tmp_path):
    image_path = _image(tmp_path / "input.png")
    client = FakeClient([_analysis_json()])
    analyzer = OpenAIVisionAnalyzer(
        model="test-vision",
        client=client,
        retry_limit=0,
    )

    result = analyzer.analyze_image(image_path)

    assert result.image_hash == hashlib.sha256(image_path.read_bytes()).hexdigest()
    assert result.objects[0].confidence == 0.83
    assert result.objects[0].anchor_coordinates.x == 0.35
    request = client.responses.calls[0]
    assert request["model"] == "test-vision"
    image_block = request["input"][0]["content"][1]
    sent_bytes = base64.b64decode(image_block["image_url"].split(",", 1)[1])
    assert sent_bytes == image_path.read_bytes()
    assert request["text"] == {"format": {"type": "json_object"}}


@pytest.mark.parametrize(
    "updates",
    [
        {"confidence": 1.1},
        {"anchor_coordinates": {"x": -0.1, "y": 0.4}},
        {"identity_assessment": "likely_existing", "proposed_object_id": None},
        {"annotation_type": "bounding_box", "bounding_box": None},
        {"label": "  "},
    ],
)
def test_analysis_suggestions_reject_invalid_fields(updates):
    payload = {
        "label": "Pump",
        "object_category": "prop",
        "confidence": 0.5,
        "evidence": "visible evidence",
    }
    payload.update(updates)
    with pytest.raises(ValidationError):
        VisualObjectSuggestion.model_validate(payload)


@pytest.mark.parametrize("output", ["{bad json", "[]", '{"objects":[{}]}'])
def test_analyzer_rejects_malformed_or_incomplete_provider_responses(
    tmp_path,
    output,
):
    analyzer = OpenAIVisionAnalyzer(
        model="test-vision",
        client=FakeClient([output]),
        retry_limit=0,
    )

    with pytest.raises(VisionAnalyzerError):
        analyzer.analyze_image(_image(tmp_path / "bad.png"))


def test_analyzer_retries_transient_timeout_then_succeeds(tmp_path, monkeypatch):
    monkeypatch.setattr("app.assets.vision.time.sleep", lambda _: None)
    client = FakeClient([TimeoutError("temporary timeout"), _analysis_json()])
    analyzer = OpenAIVisionAnalyzer(
        model="test-vision",
        client=client,
        retry_limit=1,
    )

    result = analyzer.analyze_image(_image(tmp_path / "retry.png"))

    assert result.objects[0].confidence == 0.83
    assert len(client.responses.calls) == 2


def test_analyzer_reports_nonretryable_provider_failure(tmp_path):
    analyzer = OpenAIVisionAnalyzer(
        model="test-vision",
        client=FakeClient([RuntimeError("provider unavailable")]),
        retry_limit=2,
    )

    with pytest.raises(VisionAnalyzerError, match="provider unavailable"):
        analyzer.analyze_image(_image(tmp_path / "failure.png"))


def test_comparison_returns_validated_suggestion_only_findings(tmp_path):
    first = _image(tmp_path / "first.png", "blue")
    second = _image(tmp_path / "second.png", "green")
    client = FakeClient(
        [
            json.dumps(
                {
                    "summary": "Possible color change.",
                    "findings": [
                        {
                            "category": "appearance_change",
                            "description": "The housing may have a different color.",
                            "object_id": "PUMP",
                            "confidence": 0.6,
                            "evidence": "Blue in the first image, green in the second.",
                        }
                    ],
                }
            )
        ]
    )
    analyzer = OpenAIVisionAnalyzer(
        model="test-vision",
        client=client,
        retry_limit=0,
    )

    comparison = analyzer.compare_images(first, second)

    assert comparison.first_image_hash == hashlib.sha256(first.read_bytes()).hexdigest()
    assert comparison.findings[0].suggestion_only is True
    assert client.responses.calls[0]["input"][0]["content"][1]["type"] == "input_image"


def test_scene_validation_sends_labeled_images_and_validates_findings(tmp_path):
    image_path = _image(tmp_path / "ending.png")
    client = FakeClient([_validation_json()])
    analyzer = OpenAIVisionAnalyzer(
        model="test-vision",
        client=client,
        retry_limit=0,
    )

    result = analyzer.validate_scene(
        [("generated_ending_frame", image_path)],
        {"expected_state": "Pump is inactive."},
    )

    assert result.findings[0].suggestion_only is True
    assert result.findings[0].evidence_image_role == "generated_ending_frame"
    content = client.responses.calls[0]["input"][0]["content"]
    assert content[0]["type"] == "input_text"
    assert content[1]["text"] == "Image role: generated_ending_frame"
    assert content[2]["type"] == "input_image"


@pytest.mark.parametrize(
    "output",
    [
        "{malformed",
        json.dumps(
            {
                "findings": [
                    {
                        "category": "scene_state",
                        "observed_condition": "unexpected",
                        "evidence_image_role": "unknown",
                        "confidence": 2,
                        "explanation": "bad confidence",
                    }
                ]
            }
        ),
    ],
)
def test_scene_validation_rejects_malformed_or_invalid_output(tmp_path, output):
    analyzer = OpenAIVisionAnalyzer(
        model="test-vision",
        client=FakeClient([output]),
        retry_limit=0,
    )

    with pytest.raises(VisionAnalyzerError):
        analyzer.validate_scene(
            [("generated_ending_frame", _image(tmp_path / "input.png"))],
            {"expected_state": "idle"},
        )


def test_scene_validation_cache_keys_include_images_and_expectations(tmp_path):
    image_path = _image(tmp_path / "cache_validation.png")
    client = FakeClient([_validation_json(), _validation_json()])
    base = OpenAIVisionAnalyzer(
        model="test-vision",
        client=client,
        retry_limit=0,
    )
    cached = CachedVisionAnalyzer(base, tmp_path / "validation-cache")

    first = cached.validate_scene(
        [("generated_ending_frame", image_path)],
        {"expected_state": "idle"},
    )
    second = cached.validate_scene(
        [("generated_ending_frame", image_path)],
        {"expected_state": "idle"},
    )
    changed = cached.validate_scene(
        [("generated_ending_frame", image_path)],
        {"expected_state": "active"},
    )

    assert first == second
    assert changed == first
    assert len(client.responses.calls) == 2


def test_cache_uses_content_and_analyzer_configuration(tmp_path):
    image_path = _image(tmp_path / "cached.png")
    client = FakeClient([_analysis_json(), _analysis_json()])
    base = OpenAIVisionAnalyzer(
        model="test-vision",
        client=client,
        retry_limit=0,
    )
    cached = CachedVisionAnalyzer(base, tmp_path / "cache")

    first = cached.analyze_image(image_path)
    second = cached.analyze_image(image_path)

    assert first == second
    assert len(client.responses.calls) == 1
    image_path = _image(image_path, "red")
    changed = cached.analyze_image(image_path)
    assert changed.image_hash != first.image_hash
    assert len(client.responses.calls) == 2


def test_provider_selection_keeps_manual_mode_offline(tmp_path, monkeypatch):
    import app.config
    import app.assets.vision as vision

    monkeypatch.setattr(app.config, "VISION_PROVIDER", "manual")
    assert create_vision_analyzer() is None

    class MockAnalyzer:
        provider = "mock"
        model = "offline"

        def analyze_image(self, image_path, objects=()):
            del image_path, objects
            raise AssertionError("This test must not analyze an image.")

        def compare_images(self, first_image_path, second_image_path, objects=()):
            del first_image_path, second_image_path, objects
            raise AssertionError("This test must not compare images.")

        def validate_scene(self, images, context, objects=()):
            del images, context, objects
            raise AssertionError("This test must not validate a scene.")

    monkeypatch.setattr(app.config, "VISION_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setitem(
        vision._ANALYZER_FACTORIES,
        "mock",
        MockAnalyzer,
    )
    selected = create_vision_analyzer("mock")
    assert isinstance(selected, CachedVisionAnalyzer)
    assert selected.provider == "mock"
    assert not (tmp_path / "cache").exists()


def test_ai_suggestions_remain_pending_until_human_identity_confirmation(
    tmp_path,
):
    registry = AssetRegistry(tmp_path / "registry.json")
    project_id = _project_and_pump(registry)
    asset = _asset(registry, project_id, _image(tmp_path / "review.png"))

    class Analyzer:
        def analyze_image(self, image_path, objects):
            del objects
            return VisualAnalysisResult.model_validate(
                {
                    "image_hash": hashlib.sha256(
                        Path(image_path).read_bytes()
                    ).hexdigest(),
                    "provider": "mock",
                    "model": "offline-test",
                    "objects": json.loads(_analysis_json())["objects"],
                }
            )

    service = AnnotationService(registry)
    suggestion = service.suggest(asset.asset_id, analyzer=Analyzer())[0]

    assert suggestion.approval_status == "pending"
    assert suggestion.object_id is None
    assert suggestion.proposed_object_id == "PUMP"
    linked = service.link_object(
        suggestion.annotation_id,
        "PUMP",
        reviewer="reviewer",
    )
    assert linked["annotation"]["identity_assessment"] == "confirmed_existing"
    assert registry.annotation(suggestion.annotation_id).approval_status == "pending"


def test_invalid_ai_identity_does_not_partially_write_suggestions(tmp_path):
    registry = AssetRegistry(tmp_path / "registry.json")
    project_id = _project_and_pump(registry)
    asset = _asset(registry, project_id, _image(tmp_path / "invalid.png"))

    class Analyzer:
        def suggest_annotations(self, image_path, objects):
            del image_path, objects
            return [
                {
                    "object_id": "DOES_NOT_EXIST",
                    "label": "Unknown match",
                    "confidence": 0.7,
                }
            ]

    with pytest.raises(ValueError, match="not registered"):
        AnnotationService(registry).suggest(
            asset.asset_id,
            analyzer=Analyzer(),
        )
    assert registry.search_annotations(asset_id=asset.asset_id) == []


def test_manual_object_creation_and_merge_preserve_versions(tmp_path):
    registry = AssetRegistry(tmp_path / "registry.json")
    project_id = _project_and_pump(registry)
    registry.register_object(
        RegisteredObject(
            project_id=project_id,
            object_id="PUMP_DUPLICATE",
            name="Similar-looking pump",
            description="A separate registered object.",
            object_type="prop",
            scene_ids=("scene_001",),
            source="manual",
        )
    )
    asset = _asset(
        registry,
        project_id,
        _image(tmp_path / "merge.png"),
        object_ids=("PUMP_DUPLICATE",),
    )
    service = AnnotationService(registry)
    annotation = service.add(
        {
            "asset_id": asset.asset_id,
            "project_id": project_id,
            "scene_id": "scene_001",
            "object_id": "PUMP_DUPLICATE",
            "label": "Pump",
            "anchor_coordinates": {"x": 0.5, "y": 0.5},
        }
    )

    result = registry.merge_objects(
        project_id,
        "PUMP_DUPLICATE",
        "PUMP",
        reviewer="reviewer",
        reason="confirmed same physical object",
    )

    assert result["source"]["status"] == "merged"
    assert result["target"]["aliases"] == ["PUMP_DUPLICATE"]
    assert registry.annotation(annotation.annotation_id).object_id == "PUMP"
    assert len(registry.annotation_history(annotation.annotation_id)) == 2
    assert registry.get_asset(asset.asset_id).object_ids == ("PUMP",)
    assert len(registry.asset_history(asset.asset_id)) == 2
    assert len(registry.object_history(project_id, "PUMP_DUPLICATE")) == 2


def test_split_moves_selected_annotations_without_deleting_source(tmp_path):
    registry = AssetRegistry(tmp_path / "registry.json")
    project_id = _project_and_pump(registry)
    asset = _asset(registry, project_id, _image(tmp_path / "split.png"))
    service = AnnotationService(registry)
    first = service.add(
        {
            "asset_id": asset.asset_id,
            "project_id": project_id,
            "scene_id": "scene_001",
            "object_id": "PUMP",
            "label": "Pump A",
            "anchor_coordinates": {"x": 0.2, "y": 0.4},
        }
    )
    second = service.add(
        {
            "asset_id": asset.asset_id,
            "project_id": project_id,
            "scene_id": "scene_001",
            "object_id": "PUMP",
            "label": "Pump B",
            "anchor_coordinates": {"x": 0.7, "y": 0.4},
        }
    )

    created = registry.split_object(
        project_id,
        "PUMP",
        RegisteredObject(
            project_id=project_id,
            object_id="PUMP_B",
            name="Second pump",
            object_type="prop",
            source="manual",
        ),
        [second.annotation_id],
        reviewer="reviewer",
        reason="two visually distinct pumps",
    )

    assert created.scene_ids == ("scene_001",)
    assert registry.annotation(first.annotation_id).object_id == "PUMP"
    assert registry.annotation(second.annotation_id).object_id == "PUMP_B"
    assert registry.get_object(project_id, "PUMP").status == "active"
    assert set(registry.get_asset(asset.asset_id).object_ids) == {"PUMP", "PUMP_B"}
    assert len(registry.annotation_history(second.annotation_id)) == 2
    assert registry.object_audit(project_id, "PUMP_B")[-1]["reason"] == (
        "two visually distinct pumps"
    )


def test_approved_annotations_feed_relevant_scene_context_and_plans(tmp_path):
    registry = AssetRegistry(tmp_path / "registry.json")
    project_id = _project_and_pump(registry)
    asset = _asset(registry, project_id, _image(tmp_path / "context.png"))
    AnnotationService(registry).add(
        {
            "asset_id": asset.asset_id,
            "project_id": project_id,
            "scene_id": "scene_001",
            "object_id": "PUMP",
            "label": "Inlet flange",
            "description": "Circular inlet on the left side.",
            "object_category": "prop",
            "anchor_coordinates": {"x": 0.2, "y": 0.5},
            "approval_status": "approved",
        }
    )
    context = scene_prompt_context(
        registry,
        project_id,
        "scene_001",
        ("PUMP",),
    )
    storyboard = genre_storyboard("machine_animation")
    scene = storyboard.scenes[0]
    scene.camera.movement = "Locked camera"
    routes = BackendRegistry(
        [
            BackendCapabilities(
                backend_id="video:test",
                backend_type="video",
                features=frozenset({"video.render"}),
            )
        ]
    )

    plan = plan_storyboard(
        storyboard,
        routes,
        default_backend="video:test",
        registered_contexts={scene.id: context},
    )[0]

    assert "Inlet flange" in context
    assert "normalized position (0.20, 0.50)" in context
    assert plan.registered_visual_context == context
    assert plan.to_dict()["registered_visual_context"] == context


def test_annotations_are_bound_to_the_image_version_they_describe(tmp_path):
    registry = AssetRegistry(tmp_path / "registry.json")
    project_id = _project_and_pump(registry)
    image_path = _image(tmp_path / "versioned.png")
    asset = _asset(registry, project_id, image_path)
    AnnotationService(registry).add(
        {
            "asset_id": asset.asset_id,
            "project_id": project_id,
            "scene_id": "scene_001",
            "object_id": "PUMP",
            "label": "Old image inlet",
            "description": "Position on the first reference version.",
            "anchor_coordinates": {"x": 0.2, "y": 0.5},
            "approval_status": "approved",
        }
    )
    _image(image_path, "red")
    current_asset = _asset(registry, project_id, image_path)

    assert current_asset.version == 2
    assert registry.search_annotations(
        asset_id=asset.asset_id,
        asset_version=1,
    )[0]["label"] == "Old image inlet"
    assert registry.search_annotations(
        asset_id=asset.asset_id,
        asset_version=2,
    ) == []
    context = scene_prompt_context(
        registry,
        project_id,
        "scene_001",
        ("PUMP",),
    )
    assert "Old image inlet" not in context


def test_image_context_respects_existing_provider_limit(monkeypatch):
    import app.assets.image_generator as image_generator

    monkeypatch.setattr(image_generator, "IMAGE_PROVIDER", "grok")
    monkeypatch.setattr(image_generator, "GROK_IMAGE_PROMPT_MAX_CHARACTERS", 60)
    prompt, added = append_scene_image_context("short prompt", "pump is blue")
    assert added is True
    assert "Approved visual context" in prompt
    prompt, added = append_scene_image_context("a" * 59, "pump is blue")
    assert added is False
    assert prompt == "a" * 59


def test_review_api_serves_clean_original_and_manual_annotation(
    tmp_path,
    monkeypatch,
):
    import app.config

    monkeypatch.setattr(app.config, "VISION_PROVIDER", "manual")
    registry = AssetRegistry(tmp_path / "registry.json")
    project_id = _project_and_pump(registry)
    image_path = _image(tmp_path / "api.png")
    original_hash = hashlib.sha256(image_path.read_bytes()).hexdigest()
    asset = _asset(registry, project_id, image_path)
    service = AnnotationService(registry)
    server = ThreadingHTTPServer(
        ("127.0.0.1", 0),
        create_review_handler(registry, service),
    )
    server.allowed_hosts = {"127.0.0.1"}
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_port}"
    try:
        with urlopen(f"{base}/api/assets/{asset.asset_id}/image?kind=original") as response:
            original_bytes = response.read()
        assert hashlib.sha256(original_bytes).hexdigest() == original_hash

        payload = {
            "asset_id": asset.asset_id,
            "project_id": project_id,
            "scene_id": "scene_001",
            "label": "Manual label",
            "anchor_coordinates": {"x": 0.4, "y": 0.6},
            "source": "manual",
        }
        request = Request(
            f"{base}/api/annotations",
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(request) as response:
            annotation = json.loads(response.read())
        assert annotation["approval_status"] == "pending"
        with urlopen(f"{base}/api/assets/{asset.asset_id}/annotations") as response:
            annotations = json.loads(response.read())
        assert [item["label"] for item in annotations] == ["Manual label"]

        untrusted_host_request = Request(
            f"{base}/api/projects",
            headers={"Host": "attacker.example"},
        )
        with pytest.raises(HTTPError) as host_error:
            urlopen(untrusted_host_request)
        assert host_error.value.code == 403

        error_request = Request(
            f"{base}/api/analyze",
            data=json.dumps({"asset_id": asset.asset_id}).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with pytest.raises(HTTPError) as error:
            urlopen(error_request)
        assert error.value.code == 400
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=3)
