import json
import sys

import pytest

from app import main
from tests.test_storyboard_io import _storyboard_data


def test_load_input_storyboard_from_path(tmp_path):
    path = tmp_path / "storyboard.json"
    path.write_text(json.dumps(_storyboard_data()), encoding="utf-8")

    storyboard = main._load_input_storyboard(str(path))

    assert storyboard.project.title == "Engine explainer"


def test_plan_only_cli_outputs_backend_routes_without_generation(
    monkeypatch,
    tmp_path,
    capsys,
):
    storyboard_path = tmp_path / "storyboard.json"
    storyboard_path.write_text(
        json.dumps(_storyboard_data()),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "app.main",
            str(storyboard_path),
            "--plan-only",
            "--scene-backend",
            "SCENE_001=ffmpeg",
        ],
    )
    monkeypatch.setattr(
        main,
        "generate_video_from_storyboard",
        lambda *_args, **_kwargs: pytest.fail(
            "Plan-only must not generate media."
        ),
    )
    monkeypatch.setattr(
        main,
        "generate_initial_image_only",
        lambda *_args, **_kwargs: pytest.fail(
            "Plan-only must not generate images."
        ),
    )

    main.main()

    output = json.loads(capsys.readouterr().out)
    assert output["scene_plans"][0]["backend_route"]["backend_id"] == (
        "ffmpeg"
    )
    assert output["scene_plans"][0]["objective"] == "The engine cover opens."
    assert any(item["backend_id"] == "blender" for item in output["backends"])


def test_scene_backend_override_parser_rejects_malformed_and_duplicate():
    with pytest.raises(ValueError, match="SCENE_ID=BACKEND_ID"):
        main._parse_backend_overrides(["missing-separator"])
    with pytest.raises(ValueError, match="provided twice"):
        main._parse_backend_overrides(
            ["SCENE_001=runway", "SCENE_001=veo"]
        )


def test_resume_run_cli_passes_existing_directory_to_pipeline(
    monkeypatch,
    tmp_path,
    capsys,
):
    captured = {}
    resume_directory = r"outputs\run_existing"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "app.main",
            "storyboard.json",
            "--resume-run-dir",
            resume_directory,
        ],
    )
    monkeypatch.setattr(
        main,
        "_load_input_storyboard",
        lambda _path: main.parse_storyboard_json(
            json.dumps(_storyboard_data())
        ),
    )

    def resume(storyboard, **kwargs):
        captured["title"] = storyboard.project.title
        captured.update(kwargs)
        return tmp_path / "final_video.mp4"

    monkeypatch.setattr(main, "generate_video_from_storyboard", resume)

    main.main()

    assert captured["title"] == "Engine explainer"
    assert captured["resume_run_dir"] == resume_directory
    assert captured["run_id"] is None
    assert "Final video saved to:" in capsys.readouterr().out


def test_scene_video_regeneration_cli_dispatches_existing_run(
    monkeypatch,
    tmp_path,
    capsys,
):
    captured = []
    storyboard = main.parse_storyboard_json(json.dumps(_storyboard_data()))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "app.main",
            "storyboard.json",
            "--resume-run-dir",
            "outputs\\run_existing",
            "--scene-reference-run-dir",
            "outputs\\approved_references",
            "--regenerate-scene",
            "SCENE_001",
            "--scene-backend",
            "SCENE_001=ffmpeg",
        ],
    )
    monkeypatch.setattr(main, "_load_input_storyboard", lambda _path: storyboard)
    monkeypatch.setattr(
        main,
        "regenerate_scene_video",
        lambda _storyboard, run_dir, scene_id, **kwargs: (
            captured.append((run_dir, scene_id, kwargs))
            or {"scene_id": scene_id, "video_version": 2}
        ),
    )
    monkeypatch.setattr(
        main,
        "generate_video_from_storyboard",
        lambda *_args, **_kwargs: pytest.fail(
            "Selective regeneration must not run the full pipeline."
        ),
    )

    main.main()

    assert captured == [
        (
            "outputs\\run_existing",
            "SCENE_001",
            {
                "backend_override": "ffmpeg",
                "scene_reference_run_dir": "outputs\\approved_references",
                "image_review_callback": None,
                "continuity_review_callback": None,
            },
        )
    ]
    assert json.loads(capsys.readouterr().out)[0]["video_version"] == 2


def test_check_blender_cli_does_not_require_a_storyboard(
    monkeypatch,
    capsys,
):
    from app.video import blender

    monkeypatch.setattr(sys, "argv", ["app.main", "--check-blender"])
    monkeypatch.setattr(blender, "find_blender_executable", lambda: None)

    main.main()

    assert json.loads(capsys.readouterr().out) == {
        "available": False,
        "executable": None,
        "configuration": "BLENDER_EXECUTABLE or PATH",
    }


def test_load_input_storyboard_from_pasted_json(monkeypatch):
    json_lines = json.dumps(_storyboard_data(), indent=2).splitlines()
    lines = iter(["", *json_lines, "END"])
    prompts = []
    monkeypatch.setattr(
        "builtins.input",
        lambda *args: (prompts.append(args), next(lines))[1],
    )

    storyboard = main._load_input_storyboard(None)

    assert storyboard.project.title == "Engine explainer"
    assert prompts[0][0].startswith("Storyboard JSON file path")


def test_pasted_storyboard_requires_content(monkeypatch):
    lines = iter(["END"])
    monkeypatch.setattr(
        "builtins.input",
        lambda *args: (tuple(args), next(lines))[1],
    )

    with pytest.raises(ValueError, match="No storyboard JSON"):
        main._read_pasted_storyboard()


def test_image_only_cli_dispatches_without_calling_video_pipeline(
    monkeypatch,
    tmp_path,
    capsys,
):
    image_path = tmp_path / "run-image-only" / "scene_001.png"
    captured = {}
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "app.main",
            "storyboard.json",
            "--generate-initial-image-only",
            "--review-images",
        ],
    )
    monkeypatch.setattr(main, "IMAGE_PROVIDER", "grok")
    monkeypatch.setattr(
        main,
        "_load_input_storyboard",
        lambda _path: main.parse_storyboard_json(
            json.dumps(_storyboard_data())
        ),
    )

    def generate_image_only(storyboard, **kwargs):
        captured["storyboard"] = storyboard
        captured.update(kwargs)
        return image_path

    monkeypatch.setattr(
        main,
        "generate_initial_image_only",
        generate_image_only,
    )
    monkeypatch.setattr(
        main,
        "generate_video_from_storyboard",
        lambda *_args, **_kwargs: pytest.fail(
            "Image-only CLI must not invoke the video pipeline."
        ),
    )

    main.main()

    assert captured["image_generation_approval_callback"] is (
        main._approve_paid_image_generation
    )
    assert captured["storyboard"].project.title == "Engine explainer"
    assert "Initial reference image saved to:" in capsys.readouterr().out


def test_external_image_import_cli_dispatches_without_video_generation(
    monkeypatch,
    tmp_path,
    capsys,
):
    imported_path = tmp_path / "import-run" / "scene_001.jpg"
    captured = {}
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "app.main",
            "storyboard.json",
            "--import-initial-image",
            "assets\\references\\initial.jpg",
            "--run-id",
            "import-run",
        ],
    )
    monkeypatch.setattr(
        main,
        "_load_input_storyboard",
        lambda _path: main.parse_storyboard_json(
            json.dumps(_storyboard_data())
        ),
    )

    def import_image(storyboard, source_image_path, **kwargs):
        captured["storyboard"] = storyboard
        captured["source_image_path"] = source_image_path
        captured.update(kwargs)
        return imported_path

    monkeypatch.setattr(main, "import_external_initial_image", import_image)
    monkeypatch.setattr(
        main,
        "generate_video_from_storyboard",
        lambda *_args, **_kwargs: pytest.fail(
            "External image import must not invoke video generation."
        ),
    )

    main.main()

    assert captured["source_image_path"] == "assets\\references\\initial.jpg"
    assert captured["run_id"] == "import-run"
    assert captured["storyboard"].project.title == "Engine explainer"
    assert "Approved external initial image imported to:" in (
        capsys.readouterr().out
    )


def test_video_cli_forwards_external_initial_image_run(
    monkeypatch,
    tmp_path,
):
    captured = {}
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "app.main",
            "storyboard.json",
            "--initial-image-run-dir",
            "outputs\\external-import",
        ],
    )
    monkeypatch.setattr(
        main,
        "_load_input_storyboard",
        lambda _path: main.parse_storyboard_json(
            json.dumps(_storyboard_data())
        ),
    )

    def generate_video(_storyboard, **kwargs):
        captured.update(kwargs)
        return tmp_path / "video.mp4"

    monkeypatch.setattr(
        main,
        "generate_video_from_storyboard",
        generate_video,
    )

    main.main()

    assert captured["initial_image_run_dir"] == (
        "outputs\\external-import"
    )


def test_paid_image_approval_displays_exact_request_and_requires_phrase(
    monkeypatch,
    capsys,
    tmp_path,
):
    monkeypatch.setattr(
        "builtins.input",
        lambda _prompt: "APPROVE PAID IMAGE",
    )
    image_path = tmp_path / "scene_001.png"
    request_parameters = {
        "model": "grok_imagine_image_2",
        "promptText": "A complete engineering cutaway.",
        "ratio": "1280:720",
        "quality": "medium",
        "outputCount": 1,
    }
    scene = main.parse_storyboard_json(
        json.dumps(_storyboard_data())
    ).scenes[0]

    approved = main._approve_paid_image_generation(
        scene,
        "A complete engineering cutaway.",
        image_path,
        request_parameters,
    )

    output = capsys.readouterr().out
    assert approved is True
    assert "grok_imagine_image_2" in output
    assert "Resolution: 1280:720 (1K)" in output
    assert "Quality: medium" in output
    assert "Output count: 1" in output
    assert "Expected cost before submission: unavailable" in output
    assert "A complete engineering cutaway." in output


def test_recovery_cli_queries_existing_task_without_storyboard(
    monkeypatch,
    capsys,
):
    task_id = "existing-image-task"
    captured = {}
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "app.main",
            "--recover-image-task",
            task_id,
            "--run-dir",
            "outputs\\run-existing",
        ],
    )

    def recover(run_directory, requested_task_id):
        captured["run_directory"] = run_directory
        captured["task_id"] = requested_task_id
        return {
            "task_id": requested_task_id,
            "status": "RUNNING",
            "estimated_cost_credits": 6,
            "final_cost_credits": None,
        }

    monkeypatch.setattr(main, "recover_runway_image_task", recover)
    monkeypatch.setattr(
        main,
        "_load_input_storyboard",
        lambda _path: pytest.fail("Recovery must not load a storyboard."),
    )
    monkeypatch.setattr(
        main,
        "generate_video_from_storyboard",
        lambda *_args, **_kwargs: pytest.fail(
            "Recovery must not invoke video generation."
        ),
    )

    main.main()

    assert captured == {
        "run_directory": "outputs\\run-existing",
        "task_id": task_id,
    }
    assert "RUNNING" in capsys.readouterr().out


def test_cli_reports_interrupted_generation_and_saved_task(
    monkeypatch,
    tmp_path,
    capsys,
):
    output_dir = tmp_path / "outputs"
    output_dir.mkdir()
    (output_dir / "scene_001.runway-task.json").write_text(
        "{}",
        encoding="utf-8",
    )

    def interrupt_generation(*_args, **_kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(sys, "argv", ["app.main"])
    monkeypatch.setattr(
        main,
        "_load_input_storyboard",
        lambda _: main.parse_storyboard_json(
            json.dumps(_storyboard_data())
        ),
    )
    monkeypatch.setattr(
        main,
        "generate_video_from_storyboard",
        interrupt_generation,
    )
    monkeypatch.chdir(tmp_path)

    main.main()

    captured = capsys.readouterr()
    assert "Generation interrupted" in captured.err
    assert "resume without submitting another" in captured.err
    assert "scene_001.runway-task.json" in captured.err
