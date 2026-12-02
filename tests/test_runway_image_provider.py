import json
from io import BytesIO

import httpx
import pytest
from PIL import Image

import app.assets.image_generator as image_generator
from app.assets.runway_image_provider import (
    GROK_IMAGE_MODEL,
    GROK_IMAGE_PROMPT_MAX_CHARACTERS,
    RUNWAY_API_VERSION,
    ImageGenerationProviderError,
    ImageGenerationTimeout,
    RunwayImageGenerationProvider,
    runway_image_ratio,
)


def _png_bytes() -> bytes:
    buffer = BytesIO()
    Image.new("RGB", (1280, 720), (20, 40, 60)).save(
        buffer,
        format="PNG",
    )
    return buffer.getvalue()


def _provider(client: httpx.Client, **overrides):
    return RunwayImageGenerationProvider(
        api_secret="test-runway-secret",
        poll_interval_seconds=0,
        timeout_seconds=5,
        client=client,
        **overrides,
    )


def test_grok_image_request_polls_and_saves_png_and_metadata(tmp_path):
    output_path = tmp_path / "run-a" / "scene_001.png"
    metadata_path = tmp_path / "run-a" / "scene_001_image_generation.json"
    requests = []

    def handle_request(request):
        requests.append(request)
        if request.url.path == "/v1/text_to_image":
            assert request.headers["Authorization"] == (
                "Bearer test-runway-secret"
            )
            assert request.headers["X-Runway-Version"] == RUNWAY_API_VERSION
            return httpx.Response(
                200,
                json={
                    "id": "image-task-1",
                    "estimatedCost": {"credits": 8},
                },
            )
        if request.url.path == "/v1/tasks/image-task-1":
            assert request.headers["Authorization"] == (
                "Bearer test-runway-secret"
            )
            return httpx.Response(
                200,
                json={
                    "id": "image-task-1",
                    "status": "SUCCEEDED",
                    "output": ["https://cdn.runwayml.com/image"],
                    "cost": {"credits": 8},
                },
            )
        if request.url.host == "cdn.runwayml.com":
            assert "Authorization" not in request.headers
            return httpx.Response(200, content=_png_bytes())
        raise AssertionError(f"Unexpected request: {request.url}")

    with httpx.Client(transport=httpx.MockTransport(handle_request)) as client:
        metadata = _provider(client).generate_image(
            prompt="A complete engineering cutaway.",
            output_path=output_path,
            aspect_ratio="16:9",
            metadata_path=metadata_path,
        )

    payload = json.loads(requests[0].content)
    assert requests[0].url.path == "/v1/text_to_image"
    assert payload == {
        "model": GROK_IMAGE_MODEL,
        "promptText": "A complete engineering cutaway.",
        "ratio": "1280:720",
        "quality": "medium",
        "outputCount": 1,
    }
    assert output_path.is_file()
    with Image.open(output_path) as image:
        assert image.format == "PNG"
        assert image.size == (1280, 720)
    assert metadata["task_id"] == "image-task-1"
    assert metadata["estimated_cost_credits"] == 8
    assert metadata["final_cost_credits"] == 8
    assert metadata["request_parameters"] == payload
    assert "Authorization" not in metadata
    assert json.loads(metadata_path.read_text(encoding="utf-8")) == metadata


@pytest.mark.parametrize(
    ("aspect_ratio", "api_ratio"),
    [
        ("1:1", "1024:1024"),
        ("16:9", "1280:720"),
        ("9:16", "720:1280"),
        ("4:3", "1152:864"),
        ("3:4", "864:1152"),
        ("3:2", "1248:832"),
        ("2:3", "832:1248"),
    ],
)
def test_grok_image_aspect_ratio_mapping(aspect_ratio, api_ratio):
    assert runway_image_ratio(aspect_ratio) == api_ratio


def test_grok_image_rejects_prompt_over_limit_before_request(tmp_path):
    transport = httpx.MockTransport(
        lambda request: pytest.fail(f"Unexpected request: {request.url}")
    )
    with httpx.Client(transport=transport) as client:
        with pytest.raises(ValueError, match="UTF-16 code units"):
            _provider(client).generate_image(
                prompt="😀" * (GROK_IMAGE_PROMPT_MAX_CHARACTERS // 2 + 1),
                output_path=tmp_path / "image.png",
                aspect_ratio="16:9",
            )


def test_grok_image_rejects_unsupported_aspect_and_overwrite(tmp_path):
    with httpx.Client(
        transport=httpx.MockTransport(
            lambda request: pytest.fail(f"Unexpected request: {request.url}")
        )
    ) as client:
        provider = _provider(client)
        with pytest.raises(ValueError, match="does not support"):
            provider.generate_image(
                prompt="A scene.",
                output_path=tmp_path / "image.png",
                aspect_ratio="5:4",
            )
        with pytest.raises(ValueError, match="does not support"):
            provider.generate_image(
                prompt="A scene.",
                output_path=tmp_path / "wide.png",
                aspect_ratio="21:9",
            )
        existing = tmp_path / "existing.png"
        existing.write_bytes(b"preserved")
        with pytest.raises(FileExistsError, match="Refusing to overwrite"):
            provider.generate_image(
                prompt="A scene.",
                output_path=existing,
                aspect_ratio="16:9",
            )
    assert existing.read_bytes() == b"preserved"


def test_grok_image_api_error_is_reported(tmp_path):
    def handle_request(_request):
        return httpx.Response(400, json={"error": "Unsupported image prompt"})

    with httpx.Client(transport=httpx.MockTransport(handle_request)) as client:
        with pytest.raises(
            ImageGenerationProviderError,
            match="Unsupported image prompt",
        ):
            _provider(client).generate_image(
                prompt="A scene.",
                output_path=tmp_path / "image.png",
                aspect_ratio="16:9",
            )


def test_grok_image_timeout_preserves_submitted_task_metadata(tmp_path):
    metadata_path = tmp_path / "image_metadata.json"

    def handle_request(request):
        if request.method == "POST":
            return httpx.Response(
                200,
                json={
                    "id": "image-task-timeout",
                    "estimatedCost": {"credits": 8},
                },
            )
        raise httpx.ReadTimeout("poll timed out", request=request)

    with httpx.Client(transport=httpx.MockTransport(handle_request)) as client:
        with pytest.raises(ImageGenerationTimeout):
            _provider(client).generate_image(
                prompt="A scene.",
                output_path=tmp_path / "image.png",
                aspect_ratio="16:9",
                metadata_path=metadata_path,
            )
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    assert metadata["task_id"] == "image-task-timeout"
    assert metadata["status"] == "generation_failed"
    assert not (tmp_path / "image.png").exists()


@pytest.mark.parametrize(
    ("task_status", "failure", "should_download"),
    [
        ("RUNNING", None, False),
        ("PENDING", None, False),
        ("FAILED", "Task creation timed out", False),
        ("SUCCEEDED", None, True),
    ],
)
def test_recover_existing_task_uses_get_only_and_records_status(
    tmp_path,
    task_status,
    failure,
    should_download,
):
    task_requests = []
    image_path = tmp_path / "recovered.png"

    def handle_request(request):
        if request.url.path == "/v1/tasks/existing-image-task":
            task_requests.append(request)
            assert request.method == "GET"
            assert request.headers["Authorization"].startswith("Bearer ")
            assert request.headers["X-Runway-Version"] == RUNWAY_API_VERSION
            body = {
                "id": "existing-image-task",
                "status": task_status,
                "estimatedCost": {"credits": 6},
                "cost": {"credits": 6},
            }
            if failure is not None:
                body["failure"] = failure
            if should_download:
                body["output"] = ["https://cdn.runwayml.com/recovered"]
            return httpx.Response(200, json=body)
        if request.url.host == "cdn.runwayml.com":
            assert should_download
            assert "Authorization" not in request.headers
            return httpx.Response(200, content=_png_bytes())
        raise AssertionError(f"Unexpected request: {request.method} {request.url}")

    with httpx.Client(transport=httpx.MockTransport(handle_request)) as client:
        result = _provider(client).recover_task(
            task_id="existing-image-task",
            output_path=image_path,
        )

    assert len(task_requests) == 1
    assert result["task_id"] == "existing-image-task"
    assert result["status"] == task_status
    assert result["estimated_cost_credits"] == 6
    assert result["final_cost_credits"] == 6
    assert result.get("failure") == failure
    assert image_path.is_file() is should_download


def test_recover_existing_task_timeout_does_not_submit_or_create_task(
    tmp_path,
):
    requests = []

    def handle_request(request):
        requests.append(request)
        raise httpx.ReadTimeout("status request timed out", request=request)

    with httpx.Client(transport=httpx.MockTransport(handle_request)) as client:
        with pytest.raises(ImageGenerationTimeout):
            _provider(client).recover_task(
                task_id="existing-image-task",
                output_path=tmp_path / "recovered.png",
            )

    assert len(requests) == 1
    assert requests[0].method == "GET"
    assert requests[0].url.path == "/v1/tasks/existing-image-task"


@pytest.mark.parametrize(
    ("create_body", "task_body", "message"),
    [
        ({}, None, "task ID"),
        (
            {"id": "image-task", "estimatedCost": {"credits": 1}},
            {
                "id": "image-task",
                "status": "SUCCEEDED",
                "output": [],
                "cost": {"credits": 1},
            },
            "output image URL",
        ),
        (
            {"id": "image-task", "estimatedCost": {"credits": 1}},
            {
                "id": "image-task",
                "status": "SUCCEEDED",
                "output": ["https://cdn.runwayml.com/image"],
                "cost": {"credits": 1},
            },
            "invalid image",
        ),
    ],
)
def test_grok_image_malformed_responses_are_explicit(
    tmp_path,
    create_body,
    task_body,
    message,
):
    def handle_request(request):
        if request.method == "POST":
            return httpx.Response(200, json=create_body)
        if request.url.path == "/v1/tasks/image-task":
            return httpx.Response(200, json=task_body)
        return httpx.Response(200, content=b"not an image")

    with httpx.Client(transport=httpx.MockTransport(handle_request)) as client:
        with pytest.raises(ImageGenerationProviderError, match=message):
            _provider(client).generate_image(
                prompt="A scene.",
                output_path=tmp_path / "image.png",
                aspect_ratio="16:9",
            )


def test_generate_scene_image_selects_runway_grok_provider(
    monkeypatch,
    tmp_path,
):
    captured = {}

    class FakeProvider:
        def __init__(self, **kwargs):
            captured["provider"] = kwargs

        def generate_image(self, **kwargs):
            captured["generation"] = kwargs

    monkeypatch.setattr(image_generator, "IMAGE_PROVIDER", "grok")
    monkeypatch.setattr(
        "app.assets.runway_image_provider.RunwayImageGenerationProvider",
        FakeProvider,
    )
    monkeypatch.setattr(image_generator, "RUNWAY_API_SECRET", "test-secret")
    output_path = tmp_path / "image.png"

    result = image_generator.generate_scene_image(
        prompt="A complete machine.",
        output_path=str(output_path),
        aspect_ratio="16:9",
    )

    assert result == str(output_path)
    assert captured["provider"]["api_secret"] == "test-secret"
    assert captured["provider"]["model"] == GROK_IMAGE_MODEL
    assert captured["generation"]["output_path"] == output_path
    assert captured["generation"]["aspect_ratio"] == "16:9"


def test_generate_scene_image_keeps_stable_diffusion_fallback(
    monkeypatch,
    tmp_path,
):
    class FakePipeline:
        tokenizer = object()

        def __call__(self, **_kwargs):
            return type(
                "Result",
                (),
                {"images": [Image.new("RGB", (8, 8))]},
            )()

    monkeypatch.setattr(
        image_generator,
        "IMAGE_PROVIDER",
        "stable_diffusion",
    )
    monkeypatch.setattr(
        image_generator,
        "_validate_pipeline_prompts",
        lambda *_args: None,
    )
    monkeypatch.setattr(
        image_generator,
        "get_pipeline",
        lambda: FakePipeline(),
    )
    monkeypatch.setattr(
        "app.assets.runway_image_provider.RunwayImageGenerationProvider",
        lambda **_kwargs: pytest.fail(
            "Stable Diffusion selection must not instantiate Runway."
        ),
    )

    output_path = tmp_path / "stable.png"
    image_generator.generate_scene_image(
        prompt="A test image.",
        output_path=str(output_path),
        aspect_ratio="16:9",
    )
    assert output_path.is_file()


def test_grok_edit_sends_the_base_image_and_edit_flag(tmp_path):
    base = tmp_path / "first.png"
    base.write_bytes(_png_bytes())
    sent = {}

    def handle(request):
        if request.method == "POST":
            sent.update(json.loads(request.content))
            return httpx.Response(200, json={"id": "edit-task", "estimatedCost": {"credits": 4}})
        if request.url.path == "/v1/tasks/edit-task":
            return httpx.Response(200, json={
                "id": "edit-task", "status": "SUCCEEDED", "cost": {"credits": 4},
                "output": ["https://cdn.runwayml.com/edit.png"]})
        return httpx.Response(200, content=_png_bytes())

    metadata = tmp_path / "meta.json"
    with httpx.Client(transport=httpx.MockTransport(handle)) as client:
        _provider(client).generate_image(
            prompt="Edit this exact image so that it shows: the tank is empty.",
            output_path=tmp_path / "end.png",
            aspect_ratio="16:9",
            metadata_path=metadata,
            edit_from=base,
        )
    assert sent["edit"] is True
    assert sent["referenceImages"][0]["uri"].startswith("data:image/png;base64,")
    assert sent["ratio"] == "1280:720"
    recorded = json.loads(metadata.read_text())["request_parameters"]
    assert "data:" not in json.dumps(recorded)  # no image bytes in metadata
    assert recorded["referenceImages"][0]["sha256"]
