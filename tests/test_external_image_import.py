import hashlib
import json
from fractions import Fraction
from pathlib import Path

import pytest
from PIL import Image

import app.assets.image_generator as image_generator
from app.video import pipeline
from app.video.composer import VideoInfo
from tests.genre_fixtures import machine_animation_storyboard


def _approved_jpeg(path: Path, size: tuple[int, int] = (1280, 720)) -> bytes:
    Image.new("RGB", size, (12, 34, 56)).save(path, format="JPEG")
    return path.read_bytes()


def _use_grok_image_provider(monkeypatch):
    monkeypatch.setattr(pipeline, "IMAGE_PROVIDER", "grok")
    monkeypatch.setattr(image_generator, "IMAGE_PROVIDER", "grok")


def test_external_jpeg_import_records_provenance_and_preserves_source(
    monkeypatch,
    tmp_path,
):
    _use_grok_image_provider(monkeypatch)
    storyboard = machine_animation_storyboard("conveyor")
    source_path = tmp_path / "approved.jpg"
    original_bytes = _approved_jpeg(source_path)
    source_sha256 = hashlib.sha256(original_bytes).hexdigest()

    image_path = pipeline.import_external_initial_image(
        storyboard,
        source_path,
        output_dir=tmp_path / "outputs",
        run_id="external-import",
    )

    run_directory = tmp_path / "outputs" / "external-import"
    manifest = json.loads(
        (run_directory / "generation_manifest.json").read_text(
            encoding="utf-8"
        )
    )
    metadata = json.loads(
        (run_directory / "scene_001_image_import.json").read_text(
            encoding="utf-8"
        )
    )
    scene_record = manifest["scenes"][storyboard.scenes[0].id]

    assert image_path == run_directory / "scene_001.jpg"
    assert image_path.read_bytes() == original_bytes
    assert source_path.read_bytes() == original_bytes
    assert hashlib.sha256(image_path.read_bytes()).hexdigest() == source_sha256
    assert manifest["operation"] == "external_initial_image_import"
    assert manifest["status"] == "successful_external_image_import"
    assert manifest["image_provider"] == "google_flow_external"
    assert manifest["image_model"] is None
    assert scene_record["image_provider"] == "google_flow_external"
    assert scene_record["image_model"] is None
    assert scene_record["image_format"] == "JPEG"
    assert scene_record["image_approval_status"] == "approved"
    assert scene_record["source_image_sha256"] == source_sha256
    assert scene_record["first_frame_image_sha256"] == source_sha256
    assert scene_record["image_dimensions"] == [1280, 720]
    assert metadata["status"] == "successful_external_image_import"
    assert metadata["image_sha256"] == source_sha256


def test_external_jpeg_import_records_missing_source_failure(
    monkeypatch,
    tmp_path,
):
    _use_grok_image_provider(monkeypatch)
    storyboard = machine_animation_storyboard("conveyor")
    output_dir = tmp_path / "outputs"

    with pytest.raises(FileNotFoundError, match="not found"):
        pipeline.import_external_initial_image(
            storyboard,
            tmp_path / "missing.jpg",
            output_dir=output_dir,
            run_id="missing-import",
        )

    manifest = json.loads(
        (
            output_dir
            / "missing-import"
            / "generation_manifest.json"
        ).read_text(encoding="utf-8")
    )
    assert manifest["status"] == "external_image_import_failed"


@pytest.mark.parametrize(
    ("filename", "content", "message"),
    [
        ("invalid.jpg", b"not an image", "not a readable image"),
        ("wrong-extension.png", None, "must use a .jpg or .jpeg"),
        ("png-content.jpg", "png", "content must both be JPEG"),
    ],
)
def test_external_import_rejects_non_jpeg_or_wrong_extension(
    monkeypatch,
    tmp_path,
    filename,
    content,
    message,
):
    _use_grok_image_provider(monkeypatch)
    storyboard = machine_animation_storyboard("conveyor")
    source_path = tmp_path / filename
    if content == "png" or filename.endswith(".png"):
        Image.new("RGB", (1280, 720), (1, 2, 3)).save(
            source_path,
            format="PNG",
        )
    else:
        source_path.write_bytes(content)

    with pytest.raises(ValueError, match=message):
        pipeline.import_external_initial_image(
            storyboard,
            source_path,
            output_dir=tmp_path / "outputs",
            run_id="invalid-import",
        )


def test_external_jpeg_import_validates_dimensions(
    monkeypatch,
    tmp_path,
):
    _use_grok_image_provider(monkeypatch)
    storyboard = machine_animation_storyboard("conveyor")
    source_path = tmp_path / "portrait.jpg"
    _approved_jpeg(source_path, size=(720, 1280))

    with pytest.raises(ValueError, match="do not match 16:9"):
        pipeline.import_external_initial_image(
            storyboard,
            source_path,
            output_dir=tmp_path / "outputs",
            run_id="wrong-dimensions",
        )


def test_video_run_uses_imported_jpeg_as_scene_001_first_frame(
    monkeypatch,
    tmp_path,
):
    _use_grok_image_provider(monkeypatch)
    storyboard = machine_animation_storyboard("conveyor")
    source_path = tmp_path / "approved.jpg"
    original_bytes = _approved_jpeg(source_path)
    import_image = pipeline.import_external_initial_image(
        storyboard,
        source_path,
        output_dir=tmp_path / "outputs",
        run_id="external-import",
    )
    video_first_frames = []

    def generate_video(**kwargs):
        video_first_frames.append(Path(kwargs["image_path"]))
        Path(kwargs["output_path"]).write_bytes(b"video")
        return kwargs["output_path"]

    monkeypatch.setattr(
        pipeline,
        "generate_scene_image",
        lambda **_kwargs: pytest.fail(
            "External image selection must not generate a new image."
        ),
    )
    monkeypatch.setattr(pipeline, "generate_scene_video", generate_video)
    monkeypatch.setattr(
        pipeline,
        "probe_video",
        lambda _: VideoInfo(
            frame_rate=Fraction(24, 1),
            frame_count=48,
            duration_seconds=Fraction(2, 1),
            video_codec="h264",
            width=1280,
            height=720,
            pixel_format="yuv420p",
            audio_codec=None,
            audio_sample_rate=None,
            audio_channels=None,
        ),
    )
    monkeypatch.setattr(
        pipeline,
        "normalize_video_clip",
        lambda _source, output, **_kwargs: Path(output).write_bytes(
            b"normalized"
        ),
    )
    monkeypatch.setattr(
        pipeline,
        "concatenate_clips",
        lambda **kwargs: Path(kwargs["output_path"]).write_bytes(b"final"),
    )

    pipeline.generate_video_from_storyboard(
        storyboard,
        output_dir=tmp_path / "outputs",
        initial_image_run_dir=import_image.parent,
        initial_image_approval_callback=lambda *_args: True,
        run_id="external-video",
    )

    video_run = tmp_path / "outputs" / "external-video"
    video_manifest = json.loads(
        (video_run / "generation_manifest.json").read_text(
            encoding="utf-8"
        )
    )
    scene_record = video_manifest["scenes"][storyboard.scenes[0].id]
    first_frame = video_run / "scene_001_first_frame.jpg"
    assert video_first_frames == [first_frame]
    assert first_frame.read_bytes() == original_bytes
    assert scene_record["image_provider"] == "google_flow_external"
    assert scene_record["image_model"] is None
    assert scene_record["image_approval_status"] == "approved"
    assert scene_record["first_frame_image_path"] == str(first_frame)
    assert scene_record["first_frame_image_sha256"] == hashlib.sha256(
        original_bytes
    ).hexdigest()
    assert scene_record["external_image_import"]["image_path"] == str(
        import_image
    )
    assert import_image.read_bytes() == original_bytes


def test_video_run_rejects_import_for_a_different_storyboard(
    monkeypatch,
    tmp_path,
):
    _use_grok_image_provider(monkeypatch)
    storyboard = machine_animation_storyboard("conveyor")
    source_path = tmp_path / "approved.jpg"
    _approved_jpeg(source_path)
    import_image = pipeline.import_external_initial_image(
        storyboard,
        source_path,
        output_dir=tmp_path / "outputs",
        run_id="external-import",
    )
    storyboard.scenes[0].action = "A changed action."

    with pytest.raises(ValueError, match="different storyboard"):
        pipeline.generate_video_from_storyboard(
            storyboard,
            output_dir=tmp_path / "outputs",
            initial_image_run_dir=import_image.parent,
            run_id="should-not-be-created",
        )

    assert not (tmp_path / "outputs" / "should-not-be-created").exists()
