import hashlib
import json
import threading
from fractions import Fraction
from pathlib import Path
from http.server import ThreadingHTTPServer
from urllib.request import Request, urlopen

import pytest
from PIL import Image

from app.assets.annotations import AnnotationService
from app.assets.models import VisualValidationAnalysisResult, VisualValidationObservation
from app.assets.registry import AssetRegistry
from app.assets.review_server import create_review_handler
from app.storyboard.io import parse_storyboard_json
from app.video.composer import VideoInfo
from app.video.frame_sampling import SampledVideoFrame
from app.video.validation import (
    evidence_image_for_sample,
    request_validation_regeneration,
    review_validation_finding,
    validate_run,
    validation_state_for_run,
)
from app.video.validation_models import ValidationEvidenceImage, ValidationFinding


def _storyboard(scene_count=1):
    data = {
        "project": {
            "title": "Visual validation fixture",
            "description": "Test scene states.",
            "duration_seconds": 5 * scene_count,
            "aspect_ratio": "16:9",
            "visual_style": "Test animation",
        },
        "characters": [],
        "locations": [
            {
                "id": "MACHINE",
                "name": "Machine",
                "description": "A test machine.",
                "lighting": "Even",
                "visual_style": "Test",
            }
        ],
        "props": [],
        "scenes": [],
    }
    for index in range(scene_count):
        scene_id = f"SCENE_{index + 1:03d}"
        previous_id = f"SCENE_{index:03d}" if index else None
        data["scenes"].append(
            {
                "id": scene_id,
                "previous_scene_id": previous_id,
                "duration_seconds": 5,
                "location_id": "MACHINE",
                "character_ids": [],
                "prop_ids": [],
                "action": "The machine changes state.",
                "visual_description": "A consistent machine in a studio.",
                "camera": {
                    "shot_type": "Medium",
                    "angle": "Front",
                    "movement": "Static",
                },
                "continuity": {
                    "previous_scene_id": previous_id,
                    "character_state": "No characters are present.",
                    "environment_state": "Stable studio lighting.",
                    "required_start_state": "Machine idle.",
                    "ending_state": "Machine operating."
                    if index == 0
                    else "Machine stopped.",
                    "expected_start": {
                        "summary": "Idle" if index == 0 else "Operating",
                        "object_states": {
                            "MACHINE": "idle" if index == 0 else "operating"
                        },
                    },
                    "expected_end": {
                        "summary": "Operating"
                        if index == 0
                        else "Stopped",
                        "object_states": {
                            "MACHINE": "operating"
                            if index == 0
                            else "stopped"
                        },
                    },
                },
                "validation": {
                    "state_transition": (
                        "idle to operating"
                        if index == 0
                        else "operating to stopped"
                    ),
                    "object_requirements": [
                        {
                            "object_id": "MACHINE",
                            "presence": "required",
                            "identity_required": True,
                            "appearance_requirements": ["same blue casing"],
                            "position_constraint": "centered",
                            "orientation_constraint": "front-facing",
                            "state_requirement": (
                                "operating"
                                if index == 0
                                else "stopped"
                            ),
                        }
                    ],
                },
            }
        )
    return parse_storyboard_json(json.dumps(data))


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _video_info(duration=5):
    return VideoInfo(
        frame_rate=Fraction(30, 1),
        frame_count=150,
        duration_seconds=Fraction(duration, 1),
        video_codec="h264",
        width=1600,
        height=900,
        pixel_format="yuv420p",
        audio_codec=None,
        audio_sample_rate=None,
        audio_channels=None,
    )


def _create_run(tmp_path, storyboard):
    run_path = tmp_path / "run_validation_test"
    run_path.mkdir()
    (run_path / "storyboard.json").write_text(
        json.dumps(storyboard.model_dump(mode="json")),
        encoding="utf-8",
    )
    registry = AssetRegistry(tmp_path / "asset_registry.json")
    project_id = registry.resolve_project_id(storyboard.project.title, None)
    scene_records = {}
    for index, scene in enumerate(storyboard.scenes):
        video_path = run_path / f"{scene.id}.mp4"
        video_path.write_bytes(f"synthetic-video-{scene.id}".encode())
        first_frame = run_path / f"{scene.id}_first.png"
        Image.new("RGB", (1600, 900), (40, 90 + index, 130)).save(first_frame)
        scene_records[scene.id] = {
            "scene_id": scene.id,
            "status": "completed",
            "active_video_path": str(video_path),
            "active_video_sha256": _sha(video_path),
            "active_first_frame_image_path": str(first_frame),
            "active_first_frame_image_sha256": _sha(first_frame),
            "expected_video_dimensions": [1600, 900],
            "depends_on_scene_ids": (
                [scene.previous_scene_id]
                if scene.previous_scene_id
                else []
            ),
            "asset_ids": {},
        }
    manifest = {
        "run_id": "run_validation_test",
        "status": "completed",
        "asset_registry_project_id": project_id,
        "scenes": scene_records,
    }
    (run_path / "generation_manifest.json").write_text(
        json.dumps(manifest),
        encoding="utf-8",
    )
    return run_path, registry


def test_deterministic_validation_persists_report_and_checks_dependencies(
    tmp_path,
    monkeypatch,
):
    import app.video.composer as composer

    storyboard = _storyboard(2)
    run_path, registry = _create_run(tmp_path, storyboard)
    monkeypatch.setattr(composer, "probe_video", lambda _path: _video_info())

    result = validate_run(
        storyboard,
        run_path,
        mode="deterministic",
        registry=registry,
    )

    assert result.status == "validated"
    assert set(result.scenes) == {"SCENE_001", "SCENE_002"}
    assert result.findings == ()
    report_path = run_path / "visual_validation_report_v001.md"
    assert report_path.is_file()
    assert "SCENE_002 — validated" in report_path.read_text(encoding="utf-8")
    manifest = json.loads(
        (run_path / "generation_manifest.json").read_text(encoding="utf-8")
    )
    assert manifest["validation"]["status"] == "validated"
    assert len(manifest["validation"]["attempts"]) == 1


def test_deterministic_errors_and_metadata_checks_are_measurable(
    tmp_path,
    monkeypatch,
):
    import app.video.composer as composer

    storyboard = _storyboard(1)
    storyboard.scenes[0].validation.required_asset_ids = ["required-ref"]
    run_path, registry = _create_run(tmp_path, storyboard)
    scene_record = json.loads(
        (run_path / "generation_manifest.json").read_text(encoding="utf-8")
    )["scenes"]["SCENE_001"]
    scene_record["observed_object_ids"] = []
    scene_record["expected_video_dimensions"] = [1280, 720]
    scene_record["required_asset_ids"] = ["required-ref"]
    manifest_path = run_path / "generation_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["scenes"]["SCENE_001"].update(scene_record)
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    monkeypatch.setattr(
        composer,
        "probe_video",
        lambda _path: _video_info(duration=3),
    )

    result = validate_run(
        storyboard,
        run_path,
        mode="deterministic",
        registry=registry,
    )

    categories = {item.category for item in result.findings}
    assert result.status == "failed_validation"
    assert {
        "duration_mismatch",
        "resolution_mismatch",
        "missing_required_asset",
        "object_presence",
    }.issubset(categories)


class _FakeAnalyzer:
    provider = "offline"
    model = "fixture"

    def __init__(self):
        self.images = []
        self.contexts = []

    def analyze_image(self, _path, objects=()):
        raise AssertionError("This test exercises scene validation only.")

    def compare_images(self, *_args, **_kwargs):
        raise AssertionError("This test does not compare arbitrary assets.")

    def validate_scene(self, images, context, _objects=()):
        self.images = list(images)
        self.contexts.append(context)
        return VisualValidationAnalysisResult(
            provider=self.provider,
            model=self.model,
            summary="Possible state discrepancy.",
            findings=(
                VisualValidationObservation(
                    category="scene_state",
                    object_id="MACHINE",
                    expected_condition="Machine stopped.",
                    observed_condition="Machine appears to be operating.",
                    evidence_image_role="generated_ending_frame",
                    timestamp_seconds=4.9,
                    confidence=0.61,
                    severity="CRITICAL",
                    explanation="The observed state may not match the storyboard.",
                    recommended_action="regenerate_video",
                ),
            ),
        )


def _install_fake_sampling(monkeypatch, validation):
    def fake_sample(video_path, output_directory, _config):
        output = Path(output_directory)
        output.mkdir(parents=True)
        image_path = output / "ending.png"
        Image.new("RGB", (1600, 900), (30, 40, 50)).save(image_path)
        source_hash = _sha(Path(video_path))
        return [
            SampledVideoFrame(
                source_video=str(video_path),
                source_video_sha256=source_hash,
                timestamp_seconds=4.9,
                frame_number=147,
                is_first_frame=False,
                is_last_frame=True,
                sampling_configuration={"strategy": "first_last"},
                image_path=str(image_path),
                sha256=_sha(image_path),
                width=1600,
                height=900,
            )
        ]

    monkeypatch.setattr(validation, "sample_video_frames", fake_sample)


def test_ai_continuity_finding_stays_suggestion_until_human_review(
    tmp_path,
    monkeypatch,
):
    import app.video.validation as validation
    import app.video.composer as composer

    storyboard = _storyboard(2)
    run_path, registry = _create_run(tmp_path, storyboard)
    monkeypatch.setattr(composer, "probe_video", lambda _path: _video_info())
    _install_fake_sampling(monkeypatch, validation)
    analyzer = _FakeAnalyzer()
    paid_request_checks = []

    result = validate_run(
        storyboard,
        run_path,
        mode="ai",
        scene_ids=["SCENE_002"],
        analyzer=analyzer,
        registry=registry,
        before_paid_request=lambda *args: paid_request_checks.append(args),
    )

    assert paid_request_checks == [
        ("SCENE_002", "offline", "visual_validation", True)
    ]
    assert result.status == "requires_review"
    finding = result.findings[0]
    assert finding.source == "ai"
    assert finding.confidence == 0.61
    assert finding.severity == "CRITICAL"
    assert finding.review_status == "pending"
    assert finding.object_id == "MACHINE"
    assert finding.affected_downstream_scene_ids == ()
    assert analyzer.contexts[0]["state_transition"] == "operating to stopped"
    assert {
        "generated_first_frame",
        "generated_ending_frame",
    }.issubset({role for role, _path in analyzer.images})

    request = request_validation_regeneration(
        run_path,
        finding.finding_id,
        reviewer="reviewer",
        reason="Confirming the scene needs a retry.",
    )
    assert request["generation_executed"] is False
    assert "--regenerate-scene" in request["command"]

    reviewed = review_validation_finding(
        run_path,
        finding.finding_id,
        decision="intentional",
        reviewer="reviewer",
        reason="The machine is intentionally still operating at the cut.",
    )
    assert reviewed["review_status"] == "intentional"
    assert len(reviewed["review_history"]) == 1
    with pytest.raises(ValueError, match="cannot trigger regeneration"):
        request_validation_regeneration(
            run_path,
            finding.finding_id,
            reviewer="reviewer",
            reason="This should be blocked.",
        )
    state = validation_state_for_run(run_path)
    assert state["regeneration_requests"][0]["status"] == "cancelled"


def test_ai_mode_does_not_run_deterministic_checks(tmp_path, monkeypatch):
    import app.video.validation as validation
    import app.video.composer as composer

    storyboard = _storyboard(1)
    run_path, registry = _create_run(tmp_path, storyboard)
    manifest_path = run_path / "generation_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["scenes"]["SCENE_001"]["active_video_sha256"] = "0" * 64
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    monkeypatch.setattr(
        composer,
        "probe_video",
        lambda _path: (_ for _ in ()).throw(
            AssertionError("AI-only mode must not run deterministic checks.")
        ),
    )
    _install_fake_sampling(monkeypatch, validation)

    result = validate_run(
        storyboard,
        run_path,
        mode="ai",
        analyzer=_FakeAnalyzer(),
        registry=registry,
    )

    assert "video_hash_mismatch" not in {
        finding.category for finding in result.findings
    }


def test_failed_ai_attempt_keeps_evidence_and_is_not_validated(
    tmp_path,
    monkeypatch,
):
    import app.video.validation as validation
    import app.video.composer as composer

    class FailingAnalyzer(_FakeAnalyzer):
        def validate_scene(self, _images, _context, _objects=()):
            raise RuntimeError("offline provider failure")

    storyboard = _storyboard(1)
    run_path, registry = _create_run(tmp_path, storyboard)
    monkeypatch.setattr(composer, "probe_video", lambda _path: _video_info())
    _install_fake_sampling(monkeypatch, validation)

    with pytest.raises(RuntimeError, match="offline provider failure"):
        validate_run(
            storyboard,
            run_path,
            mode="ai",
            analyzer=FailingAnalyzer(),
            registry=registry,
        )

    state = validation_state_for_run(run_path)
    attempt = state["attempts"][-1]
    assert attempt["status"] == "not_validated"
    assert len(attempt["sampled_frame_ids"]) >= 2
    assert len(state["sampled_frames"]) >= 2
    assert state["status"] == "not_validated"
    image_path = evidence_image_for_sample(
        run_path,
        attempt["sampled_frame_ids"][0],
    )
    assert image_path.is_file()


def test_manifest_retry_path_does_not_duplicate_completed_findings(
    tmp_path,
    monkeypatch,
):
    import app.video.composer as composer
    import app.video.validation as validation

    storyboard = _storyboard(1)
    run_path, registry = _create_run(tmp_path, storyboard)
    manifest_path = run_path / "generation_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["scenes"]["SCENE_001"]["active_video_sha256"] = "0" * 64
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    monkeypatch.setattr(composer, "probe_video", lambda _path: _video_info())
    write_count = 0
    original_write = validation._write_manifest

    def fail_once(path, data):
        nonlocal write_count
        write_count += 1
        if write_count == 2:
            raise PermissionError("temporary manifest replacement failure")
        original_write(path, data)

    monkeypatch.setattr(validation, "_write_manifest", fail_once)
    with pytest.raises(PermissionError, match="temporary manifest"):
        validate_run(
            storyboard,
            run_path,
            mode="deterministic",
            registry=registry,
        )

    state = validation_state_for_run(run_path)
    assert len(state["findings"]) == 1
    assert state["findings"][0]["category"] == "video_hash_mismatch"
    assert state["attempts"][-1]["status"] == "not_validated"


def test_manual_mode_is_explicitly_not_validated(tmp_path):
    storyboard = _storyboard(1)
    run_path, registry = _create_run(tmp_path, storyboard)

    result = validate_run(
        storyboard,
        run_path,
        mode="manual",
        registry=registry,
    )

    assert result.status == "not_validated"
    assert result.scenes["SCENE_001"].status == "not_validated"


def test_review_api_serves_evidence_and_records_decisions_and_requests(
    tmp_path,
    monkeypatch,
):
    import app.video.validation as validation

    class ComparisonResult:
        provider = "offline"
        model = "fixture"

        def model_dump(self, mode="json"):
            del mode
            return {"provider": self.provider, "model": self.model, "findings": []}

    class ComparisonAnalyzer:
        def compare_images(self, _first, _second, _objects=()):
            return ComparisonResult()

    storyboard = _storyboard(1)
    run_path, registry = _create_run(tmp_path, storyboard)
    evidence_path = run_path / "validation_evidence.png"
    Image.new("RGB", (40, 30), (10, 20, 30)).save(evidence_path)
    finding = ValidationFinding(
        validation_id="validation_api",
        run_id="run_validation_test",
        scene_id="SCENE_001",
        category="scene_state",
        source="ai",
        expected_condition="Machine stopped.",
        observed_condition="Machine may still be operating.",
        evidence_frame_ids=("evidence_api",),
        evidence_image_role="generated_ending_frame",
        confidence=0.8,
        severity="WARNING",
        explanation="Possible discrepancy.",
        recommended_action="regenerate_video",
        recommendation={
            "action": "regenerate_video",
            "reason": "Possible discrepancy.",
            "affected_downstream_scene_ids": [],
        },
    )
    evidence = ValidationEvidenceImage(
        sample_id="evidence_api",
        role="generated_ending_frame",
        source_kind="image",
        source_path=str(evidence_path),
        source_sha256=_sha(evidence_path),
        image_path=str(evidence_path),
        sha256=_sha(evidence_path),
        width=40,
        height=30,
    )
    second_evidence = ValidationEvidenceImage(
        sample_id="evidence_api_2",
        role="approved_scene_reference",
        source_kind="image",
        source_path=str(evidence_path),
        source_sha256=_sha(evidence_path),
        image_path=str(evidence_path),
        sha256=_sha(evidence_path),
        width=40,
        height=30,
    )
    manifest_path = run_path / "generation_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["validation"] = {
        "status": "requires_review",
        "attempts": [
            {
                "validation_id": "validation_api",
                "mode": "ai",
                "status": "requires_review",
                "scene_results": {
                    "SCENE_001": {"status": "requires_review"}
                },
            }
        ],
        "findings": [finding.model_dump(mode="json")],
        "sampled_frames": [
            evidence.model_dump(mode="json"),
            second_evidence.model_dump(mode="json"),
        ],
        "regeneration_requests": [],
        "comparisons": [],
    }
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    server = ThreadingHTTPServer(
        ("127.0.0.1", 0),
        create_review_handler(
            registry,
            AnnotationService(registry),
            run_directory=run_path,
        ),
    )
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_port}"
    monkeypatch.setattr(
        validation,
        "create_vision_analyzer",
        lambda: ComparisonAnalyzer(),
    )
    try:
        with urlopen(f"{base}/api/validation") as response:
            validation = json.loads(response.read())
        assert validation["findings"][0]["scene_id"] == "SCENE_001"

        with urlopen(
            f"{base}/api/validation/frames/evidence_api"
        ) as response:
            assert response.read() == evidence_path.read_bytes()

        comparison_request = Request(
            f"{base}/api/validation/compare",
            data=json.dumps(
                {
                    "first_sample_id": "evidence_api",
                    "second_sample_id": "evidence_api_2",
                }
            ).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(comparison_request) as response:
            comparison = json.loads(response.read())
        assert comparison["suggestion_only"] is True

        decision_request = Request(
            f"{base}/api/validation/findings/{finding.finding_id}/decision",
            data=json.dumps(
                {
                    "decision": "approved",
                    "reviewer": "reviewer",
                    "reason": "Checked the ending frame.",
                }
            ).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(decision_request) as response:
            decision = json.loads(response.read())
        assert decision["review_status"] == "approved"
        assert decision["review_history"][0]["reviewer"] == "reviewer"

        regeneration_request = Request(
            f"{base}/api/validation/findings/{finding.finding_id}/request-regeneration",
            data=json.dumps(
                {
                    "reviewer": "reviewer",
                    "reason": "Requesting a corrected version.",
                }
            ).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(regeneration_request) as response:
            request_result = json.loads(response.read())
        assert request_result["generation_executed"] is False
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=3)


def test_review_server_exposes_production_run_overview(tmp_path):
    run_path = tmp_path / "run-dashboard"
    run_path.mkdir()
    (run_path / "generation_manifest.json").write_text(
        json.dumps(
            {
                "run_id": run_path.name,
                "status": "completed",
                "workflow": {
                    "workflow_id": "workflow_dashboard",
                    "status": "COMPLETED",
                    "requires_final_approval": False,
                },
                "scenes": {
                    "SCENE_001": {
                        "status": "completed",
                        "provider": "ffmpeg",
                        "model": "local-ffmpeg",
                    }
                },
                "validation": {"status": "validated", "findings": []},
                "final_composition": {"path": "final_video.mp4"},
            }
        ),
        encoding="utf-8",
    )
    registry = AssetRegistry(tmp_path / "asset_registry.json")
    server = ThreadingHTTPServer(
        ("127.0.0.1", 0),
        create_review_handler(
            registry,
            AnnotationService(registry),
            run_directory=run_path,
        ),
    )
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        with urlopen(
            f"http://127.0.0.1:{server.server_port}/api/run"
        ) as response:
            overview = json.loads(response.read())
        assert overview["workflow_status"] == "COMPLETED"
        assert overview["scenes"][0]["scene_id"] == "SCENE_001"
        assert overview["final_composition"]["path"] == "final_video.mp4"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=3)
