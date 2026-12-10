from __future__ import annotations

import copy
import io
import time
from pathlib import Path

import pytest
from PIL import Image

from app.studio.mock_providers import mock_patches
from app.studio.service import StudioConfig, StudioService

SUBJECTS = {
    "bakery": {
        "video_type": None,
        "title": "Sourdough in six steps",
        "style": "Warm documentary food photography",
        "location": ("kitchen", "Artisan bakery kitchen", "Warm tungsten light"),
        "prop": ("dough", "Sourdough boule", "A round proofed loaf of dough"),
        "beats": ["Flour is weighed on a scale", "Dough is folded on the bench",
                  "The loaf is scored with a blade"],
    },
    "ancient_rome": {
        "video_type": "historical_recreation",
        "title": "A day in the Forum",
        "style": "Painterly historical recreation",
        "location": ("forum", "Roman Forum", "Low golden morning sun"),
        "prop": ("scroll", "Papyrus scroll", "A rolled papyrus scroll"),
        "beats": ["Merchants open their stalls", "A senator crosses the square"],
    },
    "rocket_ad": {
        "video_type": "product_advertisement",
        "title": "Aurora rocket-boots launch",
        "style": "Glossy commercial look",
        "location": ("studio", "White cyclorama studio", "Soft even studio light"),
        "prop": ("boots", "Rocket boots", "Chrome boots with blue flame nozzles"),
        "beats": ["Boots rotate on a pedestal", "Blue flames ignite", "Boots lift off"],
    },
}


def make_storyboard(subject: str = "bakery", durations: list[int] | None = None) -> dict:
    spec = SUBJECTS[subject]
    beats = spec["beats"]
    durations = durations or [4] * len(beats)
    loc_id, loc_name, lighting = spec["location"]
    prop_id, prop_name, prop_desc = spec["prop"]
    scenes = []
    for index, (beat, duration) in enumerate(zip(beats, durations)):
        scenes.append(
            {
                "id": f"s{index + 1}",
                "previous_scene_id": f"s{index}" if index else None,
                "duration_seconds": duration,
                "location_id": loc_id,
                "character_ids": [],
                "prop_ids": [prop_id],
                "action": beat,
                "visual_description": f"{beat} in the {loc_name}.",
                "camera": {"shot_type": "Medium", "angle": "Eye level", "movement": "Static"},
                "continuity": {
                    "character_state": "No characters visible.",
                    "environment_state": f"{loc_name} unchanged.",
                    "required_start_state": f"State before step {index + 1}.",
                    "ending_state": f"State after step {index + 1}.",
                },
            }
        )
    for index in range(1, len(scenes)):
        scenes[index]["continuity"]["required_start_state"] = scenes[index - 1][
            "continuity"
        ]["ending_state"]
    document = {
        "project": {
            "title": spec["title"],
            "description": f"{spec['title']} test storyboard.",
            "duration_seconds": sum(durations),
            "aspect_ratio": "16:9",
            "visual_style": spec["style"],
        },
        "characters": [],
        "locations": [{"id": loc_id, "name": loc_name, "description": loc_name,
                       "lighting": lighting, "visual_style": spec["style"]}],
        "props": [{"id": prop_id, "name": prop_name, "description": prop_desc}],
        "scenes": scenes,
    }
    if spec["video_type"]:
        document["video_type"] = spec["video_type"]
    return document


def to_bytes(document: dict) -> bytes:
    import json

    return json.dumps(document).encode("utf-8")


def png_bytes(size=(1280, 720), color=(40, 90, 160)) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", size, color).save(buffer, "PNG")
    return buffer.getvalue()


@pytest.fixture(autouse=True)
def _no_real_blender(monkeypatch):
    import shutil

    real_which = shutil.which
    monkeypatch.delenv("BLENDER_EXECUTABLE", raising=False)
    monkeypatch.setattr(
        shutil,
        "which",
        lambda name, *a, **k: None if name == "blender" else real_which(name, *a, **k),
    )


@pytest.fixture
def mocked(monkeypatch):
    for module, name, replacement in mock_patches():
        monkeypatch.setattr(module, name, replacement)


@pytest.fixture
def service(tmp_path, mocked):
    svc = StudioService(StudioConfig(home=tmp_path / "studio", mock_providers=True))
    yield svc
    svc.shutdown(wait=True)


def wait_idle(svc: StudioService, project_id: str, timeout: float = 180.0) -> dict:
    deadline = time.time() + timeout
    while time.time() < deadline:
        view = svc.get_project(project_id)
        if view["active_job"] is None:
            return view
        time.sleep(0.4)
    raise AssertionError("timed out waiting for the studio job")


class Studio:
    """Small driver around StudioService used by the tests."""

    def __init__(self, svc: StudioService, project_id: str):
        self.svc = svc
        self.pid = project_id

    @property
    def view(self) -> dict:
        return self.svc.get_project(self.pid)

    def clip(self, index: int) -> dict:
        return self.view["clips"][index]

    def generate(self, index: int = 0, **kwargs) -> dict:
        clip = self.clip(index)
        self.svc.generate(self.pid, clip["clip_id"], **kwargs)
        wait_idle(self.svc, self.pid)
        return self.clip(index)

    def approve_latest(self, index: int = 0) -> dict:
        clip = self.clip(index)
        gen = clip["generations"][-1]
        self.svc.approve(self.pid, clip["clip_id"], gen["generation_id"])
        return self.clip(index)

    def use_backend(self, index: int, backend: str) -> None:
        self.svc.set_backend(self.pid, self.clip(index)["clip_id"], "manual", backend)

    def upload_reference(self, index: int = 0) -> None:
        self.svc.set_reference(self.pid, self.clip(index)["clip_id"], png_bytes(), "ref.png")


def new_studio(svc: StudioService, subject="bakery", backend="runway", **kw) -> Studio:
    project = svc.create_project(f"{subject} project")
    studio = Studio(svc, project["project_id"])
    svc.upload_storyboard(studio.pid, to_bytes(make_storyboard(subject, **kw)), f"{subject}.json")
    if backend:
        for index in range(len(studio.view["clips"])):
            studio.use_backend(index, backend)
    return studio
