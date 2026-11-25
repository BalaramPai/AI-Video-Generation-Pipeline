import pytest

from app.studio import service as service_module
from app.studio.errors import StudioError
from tests.studio.conftest import new_studio, wait_idle


def _approve_all(studio):
    studio.upload_reference(0)
    for index in range(len(studio.view["clips"])):
        studio.generate(index)
        studio.approve_latest(index)


def _compile(service, studio, **kwargs):
    service.compile(studio.pid, **kwargs)
    return wait_idle(service, studio.pid)["compile"]["latest"]


def test_compile_rejects_missing_and_unapproved_clips(service):
    studio = new_studio(service, "ancient_rome")
    with pytest.raises(StudioError) as caught:
        service.compile(studio.pid)
    assert caught.value.code == "compile_blocked"
    assert {b["code"] for b in caught.value.details["blockers"]} == {"not_approved"}
    studio.upload_reference(0)
    studio.generate(0)  # generated but not approved
    with pytest.raises(StudioError):
        service.compile(studio.pid)
    studio.approve_latest(0)
    with pytest.raises(StudioError) as caught:
        service.compile(studio.pid)
    assert len(caught.value.details["blockers"]) == 1  # clip 2 still missing


def test_compile_all_approved_produces_validated_final_video(service):
    studio = new_studio(service, "ancient_rome")
    _approve_all(studio)
    view = studio.view
    assert view["compile"]["ready"] and view["status"] == "ready_to_compile"
    latest = _compile(service, studio)
    assert latest["status"] == "completed" and latest["artifact_available"]
    report = latest["report"]
    assert report["validation"]["passed"] is True
    assert report["media"]["frame_count"] == 192 and report["media"]["duration_seconds"] == pytest.approx(8, abs=0.1)
    assert report["media"]["width"] == 1280
    assert report["mock_inputs"] == ["Clip 1", "Clip 2"]  # honest labelling
    assert [i["clip_id"] for i in latest["clip_inputs"]] == [c["clip_id"] for c in studio.view["clips"]]
    final = service.compilation_artifact(studio.pid, latest["compilation_id"])
    assert final.is_file() and final.stat().st_size > 0
    assert studio.view["status"] == "completed"


def test_missing_or_modified_artifacts_are_detected(service):
    studio = new_studio(service, "ancient_rome")
    _approve_all(studio)
    project = service.store.load(studio.pid)
    first = service.store.resolve(studio.pid, project.clips[0].generations[0].output_path)
    original = first.read_bytes()
    first.write_bytes(original + b"tamper")
    with pytest.raises(StudioError) as caught:
        service.compile(studio.pid)
    assert caught.value.details["blockers"][0]["code"] == "artifact_modified"
    first.unlink()
    with pytest.raises(StudioError) as caught:
        service.compile(studio.pid)
    assert caught.value.details["blockers"][0]["code"] == "artifact_missing"
    assert studio.view["compile"]["ready"] is False


def test_compile_failure_then_recovery(service, monkeypatch):
    studio = new_studio(service, "ancient_rome")
    _approve_all(studio)
    real = service_module.compile_clips
    monkeypatch.setattr(service_module, "compile_clips",
                        lambda *a, **k: (_ for _ in ()).throw(RuntimeError("ffmpeg crashed")))
    failed = _compile(service, studio)
    assert failed["status"] == "failed" and "ffmpeg crashed" in failed["error"]
    assert all(c["status"] == "approved" for c in studio.view["clips"])  # clips unaffected
    monkeypatch.setattr(service_module, "compile_clips", real)
    ok = _compile(service, studio)
    assert ok["status"] == "completed" and ok["number"] == 2
    assert len(studio.view["compile"]["compilations"]) == 2


def test_replacing_one_clip_makes_compilation_stale_without_regenerating_others(service):
    studio = new_studio(service, "ancient_rome")
    _approve_all(studio)
    first = _compile(service, studio)
    second_gen_before = studio.clip(1)["generations"][0]["generation_id"]
    cid = studio.clip(0)["clip_id"]
    service.reopen(studio.pid, cid)
    service.generate(studio.pid, cid)
    wait_idle(service, studio.pid)
    studio.approve_latest(0)
    view = studio.view
    assert view["compile"]["compilations"][0]["stale"] is True
    assert view["status"] == "ready_to_compile"
    assert studio.clip(1)["generations"][0]["generation_id"] == second_gen_before
    assert len(studio.clip(1)["generations"]) == 1  # untouched clip not regenerated
    second = _compile(service, studio)
    assert second["number"] == 2 and second["stale"] is False
    assert first["compilation_id"] != second["compilation_id"]


def test_interrupted_compilation_is_recovered_on_restart(tmp_path, mocked):
    from app.studio.models import CompilationRecord
    from app.studio.service import StudioConfig, StudioService

    home = tmp_path / "studio"
    svc = StudioService(StudioConfig(home=home, mock_providers=True))
    studio = new_studio(svc, "ancient_rome")
    with svc.store.locked(studio.pid) as project:
        project.compilations.append(
            CompilationRecord(compilation_id="comp_0123456789", number=1,
                              status="running", created_at="2026-01-01T00:00:00+00:00"))
    svc.shutdown(wait=True)
    revived = StudioService(StudioConfig(home=home, mock_providers=True))
    record = revived.get_project(studio.pid)["compile"]["compilations"][0]
    assert record["status"] == "interrupted" and "compile again" in record["error"]
    revived.shutdown(wait=True)


def _tone(path, seconds, freq=440):
    import subprocess

    from app.video.composer import get_ffmpeg
    subprocess.run([get_ffmpeg(), "-v", "error", "-y", "-f", "lavfi", "-i",
                    f"sine=frequency={freq}:duration={seconds}", str(path)], check=True)
    return path.read_bytes()


def test_music_and_voiceover_are_mixed_normalised_and_validated(service, tmp_path):
    studio = new_studio(service, "ancient_rome")
    _approve_all(studio)
    service.upload_audio(studio.pid, "music", _tone(tmp_path / "m.wav", 3), "music.wav", "audio/wav")
    service.upload_audio(studio.pid, "voiceover", _tone(tmp_path / "v.wav", 2, 880), "vo.wav", "audio/wav")
    service.set_audio_settings(studio.pid, {"music_volume_db": -10, "voiceover_offset_seconds": 1})
    with pytest.raises(StudioError):
        service.set_audio_settings(studio.pid, {"music_volume_db": 99})
    with pytest.raises(StudioError) as caught:
        service.upload_audio(studio.pid, "music", b"not audio", "x.wav", "audio/wav")
    assert caught.value.code == "not_audio"
    audio = studio.view["compile"]["audio"]
    assert audio["music"]["filename"] == "music.wav" and audio["settings"]["music_volume_db"] == -10

    latest = _compile(service, studio)
    report = latest["report"]
    checks = {c["name"]: c for c in report["validation"]["checks"]}
    assert checks["audio_track"]["passed"] and checks["duration"]["passed"]
    assert checks["frame_count"]["passed"]  # the picture is stream-copied
    assert checks["loudness"]["passed"], checks["loudness"]
    assert report["audio"]["mixed"] and "voiceover" in report["audio"]["sources"]
    assert any("ducked" in s for s in report["audio"]["sources"])  # music loops under VO


def test_clip_audio_can_be_removed(service):
    studio = new_studio(service, "ancient_rome")
    _approve_all(studio)
    service.set_audio_settings(studio.pid, {"keep_clip_audio": False})
    report = _compile(service, studio)["report"]
    assert report["media"]["audio_codec"] is None
    assert report["validation"]["passed"] is True
