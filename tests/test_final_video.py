from pathlib import Path

from PIL import Image

from app.video.composer import concatenate_clips, create_motion_clip


def test_create_final_video(tmp_path):
    clips = []
    for index, colour in enumerate([(40, 90, 140), (120, 80, 40)], start=1):
        image = tmp_path / f"scene_{index}.png"
        Image.new("RGB", (640, 360), colour).save(image)
        clips.append(
            create_motion_clip(
                image_path=str(image),
                output_path=str(tmp_path / f"scene_{index}.mp4"),
                duration=2,
            )
        )

    output = concatenate_clips(
        clip_paths=clips,
        output_path=str(tmp_path / "final_demo.mp4"),
    )

    assert Path(output).exists()
