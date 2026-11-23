import json
from types import SimpleNamespace

from app.workflow import cli


def test_workflow_run_dry_run_never_executes(tmp_path, monkeypatch, capsys):
    calls = []

    class FakeCoordinator:
        def __init__(self, output_dir):
            calls.append(("init", output_dir))

        def plan_file(self, storyboard, **options):
            calls.append(("plan", storyboard, options))
            return SimpleNamespace(
                plan=SimpleNamespace(can_execute=True),
                workflow_id="workflow_test",
                status=SimpleNamespace(value="AWAITING_APPROVAL"),
                model_dump=lambda **_: {
                    "workflow_id": "workflow_test",
                    "plan": {
                        "scenes": [
                            {
                                "scene_specification": {
                                    "scene_id": "SCENE_A",
                                }
                            }
                        ]
                    },
                },
            )

        def execute(self, *_args, **_kwargs):
            raise AssertionError("Dry-run must not execute a workflow.")

    monkeypatch.setattr(cli, "WorkflowCoordinator", FakeCoordinator)

    cli.main(
        [
            "run",
            "--storyboard",
            "storyboards\\demo.json",
            "--output-dir",
            str(tmp_path),
            "--dry-run",
            "--backend",
            "SCENE_A=blender",
        ]
    )

    output = json.loads(capsys.readouterr().out)
    assert output["plan"]["scenes"][0]["scene_specification"]["scene_id"] == (
        "SCENE_A"
    )
    assert calls[0] == ("init", str(tmp_path))
    assert calls[1][0:2] == ("plan", "storyboards\\demo.json")
    assert calls[1][2]["backend_overrides"] == {"SCENE_A": "blender"}
