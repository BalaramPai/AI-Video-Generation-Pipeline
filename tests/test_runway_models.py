"""Runway model catalog, request building per model, and per-job model isolation."""
from __future__ import annotations

import json
import threading
from pathlib import Path

import httpx
import pytest

from app.video.model_context import resolve_runway_model, use_runway_model
from app.video.providers.runway import RunwayVideoGenerationProvider
from app.video.providers.runway_models import RUNWAY_VIDEO_MODELS, enabled_models, get_model


def test_veo_is_opt_in_and_marks_verification(monkeypatch):
    monkeypatch.delenv("RUNWAY_ENABLED_MODELS", raising=False)
    # Veo 3.1 is registered (verified contract) but never offered by default.
    assert {"veo3.1", "veo3.1_fast"} <= set(RUNWAY_VIDEO_MODELS)
    assert all(get_model(m).opt_in for m in ("veo3.1", "veo3.1_fast"))
    assert not any(m.model_id.startswith("veo") for m in enabled_models("gen4.5"))
    monkeypatch.setenv("RUNWAY_ENABLED_MODELS", "veo3.1_fast")
    assert [m.model_id for m in enabled_models("gen4.5")] == ["gen4.5", "veo3.1_fast"]
    assert {m.model_id for m in RUNWAY_VIDEO_MODELS.values() if m.status == "proven"} == {
        "gen4.5", "grok_imagine_1_5", "kling3.0_standard"
    }


def test_veo_contract_uses_discrete_durations_and_keyframes():
    veo = get_model("veo3.1_fast")
    assert veo.generation_duration(5) == 6 and veo.generation_duration(8) == 8
    with pytest.raises(ValueError):
        veo.generation_duration(9)
    assert veo.accepts_last_frame and veo.audio_switch
    assert veo.frame_fields("16:9") == {"ratio": "1280:720"}


@pytest.mark.parametrize(
    "model_id, requested, expected",
    [("gen4.5", 1, 2), ("grok_imagine_1_5", 6, 6), ("kling2.5_turbo_pro", 6, 10),
     ("kling2.5_turbo_pro", 5, 5), ("seedance2_fast", 3, 4)],
)
def test_generation_duration_follows_each_contract(model_id, requested, expected):
    assert get_model(model_id).generation_duration(requested) == expected


def test_duration_beyond_model_is_refused():
    with pytest.raises(ValueError):
        get_model("gen4.5").generation_duration(12)
    with pytest.raises(ValueError):
        get_model("kling2.5_turbo_pro").generation_duration(11)


def test_enabled_models_env_filter(monkeypatch):
    monkeypatch.setenv("RUNWAY_ENABLED_MODELS", "seedance2_fast, gen4.5")
    ids = [m.model_id for m in enabled_models("grok_imagine_1_5")]
    assert ids == ["gen4.5", "grok_imagine_1_5", "seedance2_fast"]


def _capture_payload(model_id: str, aspect: str, tmp_path: Path) -> dict:
    sent = {}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            sent.update(json.loads(request.content))
            return httpx.Response(200, json={"id": "task-1"})
        return httpx.Response(200, json={"status": "FAILED", "failure": "stop here"})

    frame = tmp_path / "f.png"
    from PIL import Image

    Image.new("RGB", (64, 36)).save(frame)
    provider = RunwayVideoGenerationProvider(
        api_secret="k", model=model_id, poll_interval_seconds=0,
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    with pytest.raises(Exception):
        provider.generate_video(prompt="A test", output_path=tmp_path / "o.mp4",
                                duration_seconds=6, first_frame=frame, aspect_ratio=aspect)
    return sent


@pytest.mark.parametrize(
    "model_id, expected",
    [
        ("gen4.5", {"ratio": "1280:720", "duration": 6}),
        ("grok_imagine_1_5", {"resolution": "720p", "duration": 6}),
        ("grok_imagine_1_5_lite", {"ratio": "auto_720p"}),
        ("seedance2_fast", {"ratio": "1280:720"}),
        ("kling3.0_pro", {"ratio": "1920:1080"}),
        ("wan3", {"ratio": "auto_720p"}),
        ("kling2.5_turbo_pro", {"duration": 10}),
    ],
)
def test_request_payload_matches_the_published_contract(model_id, expected, tmp_path):
    payload = _capture_payload(model_id, "16:9", tmp_path)
    assert payload["model"] == model_id
    for key, value in expected.items():
        assert payload[key] == value
    if model_id == "kling2.5_turbo_pro":
        assert "ratio" not in payload and "resolution" not in payload


def test_model_override_is_isolated_per_thread():
    seen: dict[str, str] = {}
    barrier = threading.Barrier(2)

    def job(name: str, model: str) -> None:
        with use_runway_model(model):
            barrier.wait()
            seen[name] = resolve_runway_model("gen4.5")

    threads = [threading.Thread(target=job, args=("a", "seedance2_fast")),
               threading.Thread(target=job, args=("b", "grok_imagine_1_5"))]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert seen == {"a": "seedance2_fast", "b": "grok_imagine_1_5"}
    assert resolve_runway_model("gen4.5") == "gen4.5"


def test_unknown_model_is_rejected_before_work():
    with pytest.raises(ValueError):
        with use_runway_model("not_a_runway_model"):
            pass
