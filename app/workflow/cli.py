from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Sequence

from app.storyboard.io import load_storyboard_file
from app.storyboard.models import Scene
from app.workflow.budget import BudgetPolicy
from app.workflow.models import WorkflowState
from app.workflow.orchestrator import (
    WorkflowCoordinator,
    build_run_overview,
)


def _review_image(scene: Scene, image_path: Path) -> bool:
    print(
        f"\nReview the first-frame image for {scene.id}: {image_path}\n"
        "Type APPROVE to continue; any other response rejects it."
    )
    try:
        return input("> ").strip() == "APPROVE"
    except EOFError:
        return False


def _approve_paid_image(
    scene: Scene,
    prompt: str,
    image_path: Path,
    request_parameters: dict[str, str | int],
) -> bool:
    print(
        "\nThis image-generation request uses paid provider credits.\n"
        f"Scene: {scene.id}\n"
        f"Model: {request_parameters.get('model', 'unknown')}\n"
        f"Image: {image_path}\n"
        f"Prompt: {prompt}"
    )
    try:
        return input("Type APPROVE PAID IMAGE to continue: ").strip() == (
            "APPROVE PAID IMAGE"
        )
    except EOFError:
        return False


def _review_continuity(
    previous_scene: Scene,
    next_scene: Scene,
    image_path: Path,
) -> bool:
    print(
        f"\nReview the ending frame from {previous_scene.id} "
        f"before using it for {next_scene.id}: {image_path}"
    )
    try:
        return input("Type APPROVE to continue: ").strip() == "APPROVE"
    except EOFError:
        return False


def _read_budget_policy(path: str | None) -> BudgetPolicy | None:
    if path is None:
        return None
    try:
        value: Any = json.loads(
            Path(path).expanduser().read_text(encoding="utf-8")
        )
    except json.JSONDecodeError as exc:
        raise ValueError(f"Budget policy is invalid JSON: {path}") from exc
    if not isinstance(value, dict):
        raise ValueError("Budget policy must be a JSON object.")
    return BudgetPolicy.model_validate(value)


def _state_payload(state: WorkflowState) -> dict[str, Any]:
    return state.model_dump(mode="json")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m app.main workflow",
        description="Plan, approve, execute, resume, and report production workflows.",
    )
    commands = parser.add_subparsers(dest="command", required=True)

    plan = commands.add_parser(
        "plan",
        help="Create an offline execution plan and preflight report.",
    )
    plan.add_argument("storyboard")
    plan.add_argument("--output-dir", default="outputs")
    plan.add_argument("--reference-run-dir")
    plan.add_argument(
        "--backend",
        action="append",
        metavar="SCENE_ID=BACKEND_ID",
    )
    plan.add_argument("--require-references", action="store_true")
    plan.add_argument("--require-annotations", action="store_true")
    plan.add_argument("--require-final-approval", action="store_true")
    plan.add_argument(
        "--validation-mode",
        choices=("deterministic", "ai", "both"),
        default="deterministic",
    )
    plan.add_argument("--budget-policy-json")
    plan.add_argument("--auto-approve-plan", action="store_true")

    run = commands.add_parser(
        "run",
        help="Plan, approve, and execute one complete workflow.",
    )
    run.add_argument("--storyboard", required=True)
    run.add_argument("--output-dir", default="outputs")
    run.add_argument("--reference-run-dir")
    run.add_argument(
        "--backend",
        action="append",
        metavar="SCENE_ID=BACKEND_ID",
    )
    run.add_argument("--dry-run", action="store_true")
    run.add_argument("--allow-provider-calls", action="store_true")
    run.add_argument("--review-images", action="store_true")
    run.add_argument("--review-continuity", action="store_true")
    run.add_argument("--require-references", action="store_true")
    run.add_argument("--require-annotations", action="store_true")
    run.add_argument("--require-final-approval", action="store_true")
    run.add_argument(
        "--validation-mode",
        choices=("deterministic", "ai", "both"),
        default="deterministic",
    )
    run.add_argument("--budget-policy-json")
    run.add_argument("--auto-approve-plan", action="store_true")
    run.add_argument("--auto-approve-validation", action="store_true")
    run.add_argument("--auto-approve-final", action="store_true")

    approve = commands.add_parser("approve-plan", help="Approve or reject a plan.")
    approve.add_argument("workflow_id")
    approve.add_argument("--reviewer", required=True)
    approve.add_argument("--reason", required=True)
    approve.add_argument("--reject", action="store_true")
    approve.add_argument("--output-dir", default="outputs")

    attach = commands.add_parser(
        "attach-references",
        help="Attach a completed, fully approved scene-reference run.",
    )
    attach.add_argument("workflow_id")
    attach.add_argument("reference_run_dir")
    attach.add_argument("--output-dir", default="outputs")

    execute = commands.add_parser("execute", help="Execute an approved workflow.")
    execute.add_argument("workflow_id")
    execute.add_argument("--output-dir", default="outputs")
    execute.add_argument("--allow-provider-calls", action="store_true")
    execute.add_argument("--resume", action="store_true")
    execute.add_argument("--review-images", action="store_true")
    execute.add_argument("--review-continuity", action="store_true")
    execute.add_argument("--auto-approve-validation", action="store_true")
    execute.add_argument("--auto-approve-final", action="store_true")
    execute.add_argument(
        "--validation-mode",
        choices=("deterministic", "ai", "both"),
    )

    cancel = commands.add_parser("cancel", help="Request workflow cancellation.")
    cancel.add_argument("workflow_id")
    cancel.add_argument("--reason", default="User requested cancellation.")
    cancel.add_argument("--output-dir", default="outputs")

    final_approval = commands.add_parser(
        "approve-final",
        help="Approve or reject a composed final video.",
    )
    final_approval.add_argument("workflow_id")
    final_approval.add_argument("--reviewer", required=True)
    final_approval.add_argument("--reason", required=True)
    final_approval.add_argument("--reject", action="store_true")
    final_approval.add_argument("--output-dir", default="outputs")

    regenerate = commands.add_parser(
        "regenerate",
        help="Regenerate one scene while preserving prior versions.",
    )
    regenerate.add_argument("workflow_id")
    regenerate.add_argument("scene_id")
    regenerate.add_argument("--output-dir", default="outputs")
    regenerate.add_argument("--backend")
    regenerate.add_argument("--allow-provider-calls", action="store_true")

    regeneration_request = commands.add_parser(
        "request-regeneration",
        help="Record a validation finding as a workflow regeneration request.",
    )
    regeneration_request.add_argument("workflow_id")
    regeneration_request.add_argument("finding_id")
    regeneration_request.add_argument("--reviewer", required=True)
    regeneration_request.add_argument("--reason", required=True)
    regeneration_request.add_argument("--output-dir", default="outputs")

    status = commands.add_parser("status", help="Show workflow or run status.")
    status.add_argument("workflow_or_run")
    status.add_argument("--output-dir", default="outputs")

    report = commands.add_parser(
        "report",
        help="Write a versioned workflow report.",
    )
    report.add_argument("workflow_id")
    report.add_argument("--output-dir", default="outputs")

    return parser


def main(argv: Sequence[str] | None = None) -> None:
    parser = _build_parser()
    args = parser.parse_args(argv)
    coordinator = WorkflowCoordinator(args.output_dir)
    try:
        if args.command == "plan":
            overrides: dict[str, str] = {}
            for value in args.backend or []:
                scene_id, separator, backend_id = value.partition("=")
                if not separator or not scene_id.strip() or not backend_id.strip():
                    raise ValueError(
                        "--backend values must use SCENE_ID=BACKEND_ID."
                    )
                if scene_id.strip() in overrides:
                    raise ValueError(
                        f"Backend override for {scene_id.strip()} was repeated."
                    )
                overrides[scene_id.strip()] = backend_id.strip()
            policy = {
                "require_approved_references": args.require_references,
                "require_approved_annotations": args.require_annotations,
                "require_final_approval": args.require_final_approval,
                "validation_mode": args.validation_mode,
            }
            state = coordinator.plan_file(
                args.storyboard,
                backend_overrides=overrides,
                reference_run_directory=args.reference_run_dir,
                policy=policy,
                budget_policy=_read_budget_policy(args.budget_policy_json),
                auto_approve_plan=args.auto_approve_plan,
            )
            print(json.dumps(_state_payload(state), indent=2))
            return
        if args.command == "run":
            overrides: dict[str, str] = {}
            for value in args.backend or []:
                scene_id, separator, backend_id = value.partition("=")
                if not separator or not scene_id.strip() or not backend_id.strip():
                    raise ValueError(
                        "--backend values must use SCENE_ID=BACKEND_ID."
                    )
                if scene_id.strip() in overrides:
                    raise ValueError(
                        f"Backend override for {scene_id.strip()} was repeated."
                    )
                overrides[scene_id.strip()] = backend_id.strip()
            policy = {
                "require_approved_references": args.require_references,
                "require_approved_annotations": args.require_annotations,
                "require_final_approval": args.require_final_approval,
                "validation_mode": args.validation_mode,
            }
            state = coordinator.plan_file(
                args.storyboard,
                backend_overrides=overrides,
                reference_run_directory=args.reference_run_dir,
                policy=policy,
                budget_policy=_read_budget_policy(args.budget_policy_json),
                auto_approve_plan=args.auto_approve_plan,
            )
            if args.dry_run:
                print(json.dumps(_state_payload(state), indent=2))
                return
            if not state.plan.can_execute:
                print(json.dumps(_state_payload(state), indent=2))
                raise ValueError(
                    "Dry-run found blocking configuration issues; no scene "
                    "execution was started."
                )
            print(json.dumps(_state_payload(state), indent=2))
            if state.status.value == "REFERENCES_PENDING":
                return
            if state.status.value == "AWAITING_APPROVAL":
                try:
                    approve = (
                        input(
                            "Review the plan above. Type APPROVE WORKFLOW "
                            "to execute it; anything else leaves it pending: "
                        ).strip()
                        == "APPROVE WORKFLOW"
                    )
                except EOFError:
                    approve = False
                state = coordinator.approve_plan(
                    state.workflow_id,
                    reviewer="interactive CLI user",
                    reason=(
                        "Interactive workflow-run approval."
                        if approve
                        else "Interactive approval was not granted."
                    ),
                    approve=approve,
                )
                if not approve:
                    print(json.dumps(_state_payload(state), indent=2))
                    return
            storyboard = load_storyboard_file(state.storyboard_snapshot)
            output_path = coordinator.execute(
                state.workflow_id,
                allow_provider_calls=args.allow_provider_calls,
                image_review_callback=(
                    _review_image if args.review_images else None
                ),
                initial_image_approval_callback=(
                    _review_image
                    if args.review_images
                    or storyboard.video_type == "machine_animation"
                    else None
                ),
                paid_image_approval_callback=_approve_paid_image,
                review_continuity_callback=(
                    _review_continuity if args.review_continuity else None
                ),
                auto_approve_validation=args.auto_approve_validation,
                auto_approve_final=args.auto_approve_final,
                validation_mode=args.validation_mode,
            )
            print(
                json.dumps(
                    {
                        "output": str(output_path),
                        "workflow_id": state.workflow_id,
                        "status": coordinator.load(
                            state.workflow_id
                        ).status.value,
                    },
                    indent=2,
                )
            )
            return
        if args.command == "approve-plan":
            state = coordinator.approve_plan(
                args.workflow_id,
                reviewer=args.reviewer,
                reason=args.reason,
                approve=not args.reject,
            )
            print(json.dumps(_state_payload(state), indent=2))
            return
        if args.command == "attach-references":
            state = coordinator.attach_approved_references(
                args.workflow_id,
                args.reference_run_dir,
            )
            print(json.dumps(_state_payload(state), indent=2))
            return
        if args.command == "execute":
            state = coordinator.load(args.workflow_id)
            storyboard = load_storyboard_file(state.storyboard_snapshot)
            output_path = coordinator.execute(
                args.workflow_id,
                allow_provider_calls=args.allow_provider_calls,
                image_review_callback=(
                    _review_image if args.review_images else None
                ),
                initial_image_approval_callback=(
                    _review_image
                    if args.review_images
                    or storyboard.video_type == "machine_animation"
                    else None
                ),
                paid_image_approval_callback=_approve_paid_image,
                review_continuity_callback=(
                    _review_continuity if args.review_continuity else None
                ),
                auto_approve_validation=args.auto_approve_validation,
                auto_approve_final=args.auto_approve_final,
                resume=args.resume,
                validation_mode=args.validation_mode,
            )
            print(
                json.dumps(
                    {
                        "output": str(output_path),
                        "workflow_id": args.workflow_id,
                        "status": coordinator.load(args.workflow_id).status.value,
                        "scene_count": len(storyboard.scenes),
                    },
                    indent=2,
                )
            )
            return
        if args.command == "cancel":
            state = coordinator.cancel(args.workflow_id, reason=args.reason)
            print(json.dumps(_state_payload(state), indent=2))
            return
        if args.command == "approve-final":
            state = coordinator.approve_final(
                args.workflow_id,
                reviewer=args.reviewer,
                reason=args.reason,
                approve=not args.reject,
            )
            print(json.dumps(_state_payload(state), indent=2))
            return
        if args.command == "regenerate":
            result = coordinator.regenerate_scene(
                args.workflow_id,
                args.scene_id,
                allow_provider_calls=args.allow_provider_calls,
                backend_override=args.backend,
            )
            print(json.dumps(result, indent=2))
            return
        if args.command == "request-regeneration":
            result = coordinator.request_regeneration(
                args.workflow_id,
                args.finding_id,
                reviewer=args.reviewer,
                reason=args.reason,
            )
            print(json.dumps(result, indent=2))
            return
        if args.command == "status":
            if args.workflow_or_run.startswith("workflow_"):
                state = coordinator.load(args.workflow_or_run)
            else:
                overview = build_run_overview(args.workflow_or_run)
                print(overview.model_dump_json(indent=2))
                return
            payload = _state_payload(state)
            if state.run_directory:
                try:
                    payload["run_overview"] = build_run_overview(
                        state.run_directory
                    ).model_dump(mode="json")
                except FileNotFoundError:
                    pass
            print(json.dumps(payload, indent=2))
            return
        if args.command == "report":
            state = coordinator.load(args.workflow_id)
            print(coordinator._write_report(state))
            return
    except (OSError, ValueError, RuntimeError, PermissionError) as exc:
        print(f"Workflow {args.command} failed: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
