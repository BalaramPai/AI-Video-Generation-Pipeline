from pathlib import Path

from PIL import Image

from app.video.composer import create_motion_clip


def test_create_motion_clip(tmp_path):
    image = tmp_path / "scene_001.png"
    Image.new("RGB", (640, 360), (40, 90, 140)).save(image)

    output = create_motion_clip(
        image_path=str(image),
        output_path=str(tmp_path / "test_scene.mp4"),
        duration=3,
    )

    assert Path(output).exists()
