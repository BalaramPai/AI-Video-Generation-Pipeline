from pathlib import Path

from PIL import Image

from app.video.composer import create_motion_clip


def test_create_scene2_video(tmp_path):
    image = tmp_path / "scene_002.png"
    Image.new("RGB", (640, 360), (120, 80, 40)).save(image)

    output = create_motion_clip(
        image_path=str(image),
        output_path=str(tmp_path / "scene_002.mp4"),
        duration=5,
    )

    assert Path(output).exists()
