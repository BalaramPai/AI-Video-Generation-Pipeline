import argparse
import json
import sys
from pathlib import Path

from app.storyboard.io import load_storyboard_file, parse_storyboard_json
from app.storyboard.models import Scene, Storyboard
from app.config import IMAGE_PROVIDER, RUNWAY_MODEL, VIDEO_PROVIDER
from app.video.pipeline import (
    ContinuityReviewDeclined,
    ImageGenerationApprovalDeclined,
    ImageGenerationApprovalRequired,
    ImageReviewDeclined,
    ImageReviewRequired,
    generate_initial_image_only,
    generate_video_from_storyboard,
    import_external_initial_image,
    preflight_storyboard,
    recover_runway_image_task,
    PreflightValidationError,
)
from app.video.backends import create_backend_registry
from app.video.genres import strategy_for_storyboard
from app.video.planning import plan_storyboard
from app.video.reference_pipeline import (
    prepare_scene_reference_run,
    regenerate_scene_reference,
    review_scene_references,
)
from app.video.regeneration import regenerate_scene_video


def _read_pasted_storyboard() -> Storyboard:
    print(
        "Paste the complete storyboard JSON below. "
        "When finished, enter END on its own line:"
    )
    lines: list[str] = []
    while True:
        try:
            line = input()
        except EOFError:
            break
        if line.strip() == "END":
            break
        lines.append(line)

    if not lines or not any(line.strip() for line in lines):
        raise ValueError("No storyboard JSON was provided.")
    return parse_storyboard_json("\n".join(lines))


def _load_input_storyboard(file_argument: str | None) -> Storyboard:
    if file_argument == "-":
        return parse_storyboard_json(sys.stdin.read())
    if file_argument:
        return load_storyboard_file(file_argument)

    source = input(
        "Storyboard JSON file path (or press Enter to paste JSON): "
    ).strip()
    if source:
        return load_storyboard_file(source)
    return _read_pasted_storyboard()


def _review_scene_image(scene: Scene, image_path: Path) -> bool:
    print(
        f"\nReview the first-frame image for {scene.id}: {image_path}\n"
        "Open this exact image. Approve only if its geometry and composition "
        "are suitable for the next video request."
    )
    answer = input("Type APPROVE to continue; anything else rejects it: ")
    return answer.strip() == "APPROVE"


def _review_continuity_frame(
    previous_scene: Scene,
    next_scene: Scene,
    image_path: Path,
) -> bool:
    print(
        f"\nReview the selected ending frame from {previous_scene.id} "
        f"before using it as {next_scene.id}'s first frame:\n{image_path}"
    )
    answer = input("Type APPROVE to continue; anything else rejects it: ")
    return answer.strip() == "APPROVE"


def _approve_paid_image_generation(
    scene: Scene,
    prompt: str,
    image_path: Path,
    request_parameters: dict[str, str | int],
) -> bool:
    print(
        "\nA Runway image-generation task will use API credits.\n"
        f"Scene: {scene.id}\n"
        "Provider/model: Runway / "
        f"{request_parameters['model']}\n"
        f"Resolution: {request_parameters['ratio']} (1K)\n"
        f"Quality: {request_parameters['quality']}\n"
        f"Output count: {request_parameters['outputCount']}\n"
        "Expected cost before submission: unavailable. The public Runway "
        "pricing guide does not list this model's base credit price; its "
        "estimatedCost is returned only after task submission.\n"
        f"Output image: {image_path}\n"
        "Prompt sent to Runway:\n"
        f"{prompt}\n"
        "The Runway task response will report estimated and final credit "
        "costs."
    )
    try:
        answer = input(
            "Type APPROVE PAID IMAGE to submit this request; "
            "anything else rejects it: "
        )
    except EOFError:
        return False
    return answer.strip() == "APPROVE PAID IMAGE"


def _parse_backend_overrides(values: list[str] | None) -> dict[str, str]:
    overrides: dict[str, str] = {}
    for value in values or []:
        scene_id, separator, backend_id = value.partition("=")
        if not separator or not scene_id.strip() or not backend_id.strip():
            raise ValueError(
                "Scene backend overrides must use SCENE_ID=BACKEND_ID."
            )
        scene_id = scene_id.strip()
        backend_id = backend_id.strip().lower()
        if scene_id in overrides:
            raise ValueError(
                f"Backend override for scene {scene_id!r} was provided twice."
            )
        overrides[scene_id] = backend_id
    return overrides


def _parse_scene_value_options(
    values: list[str] | None,
    option_name: str,
) -> dict[str, str]:
    result: dict[str, str] = {}
    for value in values or []:
        scene_id, separator, item_value = value.partition("=")
        if not separator or not scene_id.strip() or not item_value.strip():
            raise ValueError(
                f"{option_name} values must use SCENE_ID=VALUE."
            )
        scene_id = scene_id.strip()
        if scene_id in result:
            raise ValueError(
                f"{option_name} for scene {scene_id!r} was provided twice."
            )
        result[scene_id] = item_value.strip()
    return result


def main() -> None:
    if len(sys.argv) > 1 and sys.argv[1] == "assets":
        from app.assets.cli import main as assets_main

        assets_main(sys.argv[2:])
        return
    if len(sys.argv) > 1 and sys.argv[1] == "workflow":
        from app.workflow.cli import main as workflow_main

        workflow_main(sys.argv[2:])
        return
    if len(sys.argv) > 1 and sys.argv[1] == "studio":
        from app.studio.cli import main as studio_main

        studio_main(sys.argv[2:])
        return
    parser = argparse.ArgumentParser(
        description="Generate a video from an existing storyboard JSON."
    )
    parser.add_argument(
        "storyboard",
        nargs="?",
        help=(
            "Path to storyboard JSON. Use '-' to read JSON from standard "
            "input; omit to choose a file or paste interactively."
        ),
    )
    parser.add_argument(
        "--output-dir",
        default="outputs",
        help=(
            "Root directory for unique generation-run directories "
            "(default: outputs)."
        ),
    )
    parser.add_argument(
        "--run-id",
        help=(
            "Optional unique directory name for this run. Existing run "
            "directories are never overwritten."
        ),
    )
    parser.add_argument(
        "--resume-run-dir",
        help=(
            "Resume an existing run from its first uncompleted scene after "
            "validating the storyboard snapshot and completed clips."
        ),
    )
    parser.add_argument(
        "--plan-only",
        action="store_true",
        help=(
            "Build per-scene requirements and route them to available "
            "backends without generating media or calling providers."
        ),
    )
    parser.add_argument(
        "--check-blender",
        action="store_true",
        help=(
            "Report Blender executable availability without requiring a "
            "storyboard or starting a generation run."
        ),
    )
    parser.add_argument(
        "--prepare-scene-references",
        action="store_true",
        help=(
            "Prepare independent scene reference images and a review contact "
            "sheet without generating videos."
        ),
    )
    parser.add_argument(
        "--scene-reference-run-dir",
        help=(
            "Use the complete, approved per-scene references from a "
            "--prepare-scene-references run."
        ),
    )
    parser.add_argument(
        "--review-scene-references",
        action="store_true",
        help=(
            "Interactively approve/reject the active references in "
            "--scene-reference-run-dir without generating media."
        ),
    )
    parser.add_argument(
        "--reference-backend",
        action="append",
        metavar="SCENE_ID=BACKEND_ID",
        help=(
            "Select a scene-reference backend (blender, grok, or "
            "stable_diffusion). Repeat for multiple scenes."
        ),
    )
    parser.add_argument(
        "--import-scene-reference",
        action="append",
        metavar="SCENE_ID=IMAGE_PATH",
        help=(
            "Import an existing reference image for one scene while "
            "preparing references or regenerating a reference."
        ),
    )
    parser.add_argument(
        "--regenerate-scene-reference",
        metavar="SCENE_ID",
        help=(
            "Create a new immutable reference version for one scene in "
            "--scene-reference-run-dir."
        ),
    )
    parser.add_argument(
        "--regenerate-scene",
        action="append",
        metavar="SCENE_ID",
        help=(
            "Regenerate one scene video in --resume-run-dir without "
            "overwriting other scene outputs. Repeat in storyboard order."
        ),
    )
    parser.add_argument(
        "--scene-backend",
        action="append",
        metavar="SCENE_ID=BACKEND_ID",
        help=(
            "Override a scene's planned video backend. Repeat for multiple "
            "scenes; use with --plan-only to inspect routes."
        ),
    )
    parser.add_argument(
        "--review-images",
        action="store_true",
        help=(
            "Pause before each new video request so you can inspect its "
            "first-frame image. Existing Runway tasks resume without review."
        ),
    )
    parser.add_argument(
        "--review-continuity",
        action="store_true",
        help=(
            "Pause before each subsequent video request to review the exact "
            "ending frame selected from the preceding scene."
        ),
    )
    parser.add_argument(
        "--validate-before-compose",
        action="store_true",
        help=(
            "Run visual validation for completed scene outputs before final "
            "composition. Validation never triggers regeneration."
        ),
    )
    parser.add_argument(
        "--validation-mode",
        choices=("deterministic", "ai", "both"),
        default="deterministic",
        help=(
            "Validation mode used with --validate-before-compose. AI modes "
            "require an explicitly configured VISION_PROVIDER."
        ),
    )
    parser.add_argument(
        "--preflight",
        action="store_true",
        help=(
            "Validate storyboard references and compile all image/video "
            "prompts without generating images or videos."
        ),
    )
    parser.add_argument(
        "--show-image-prompt",
        action="store_true",
        help=(
            "Print the compiled initial-image prompt during local preflight."
        ),
    )
    parser.add_argument(
        "--generate-initial-image-only",
        action="store_true",
        help=(
            "Generate only the storyboard's initial image with Grok Image 2; "
            "requires IMAGE_PROVIDER=grok and paid-request approval."
        ),
    )
    parser.add_argument(
        "--import-initial-image",
        metavar="JPEG_PATH",
        help=(
            "Register an approved external JPEG as the storyboard's initial "
            "image without making image-generation API calls."
        ),
    )
    parser.add_argument(
        "--initial-image-run-dir",
        help=(
            "Use the approved external initial image from a successful "
            "external-image import run when generating video."
        ),
    )
    parser.add_argument(
        "--recover-image-task",
        metavar="TASK_ID",
        help=(
            "Check and recover an already-submitted Runway image task "
            "without creating another task."
        ),
    )
    parser.add_argument(
        "--run-dir",
        help="Existing generation run directory for task recovery.",
    )
    args = parser.parse_args()

    if args.check_blender:
        conflicting_options = (
            args.storyboard
            or args.preflight
            or args.plan_only
            or args.prepare_scene_references
            or args.scene_reference_run_dir
            or args.review_scene_references
            or args.regenerate_scene_reference
            or args.regenerate_scene
            or args.scene_backend
            or args.reference_backend
            or args.import_scene_reference
            or args.resume_run_dir
            or args.run_id
            or args.review_images
            or args.review_continuity
            or args.show_image_prompt
            or args.generate_initial_image_only
            or args.import_initial_image
            or args.initial_image_run_dir
            or args.recover_image_task
            or args.run_dir
        )
        if conflicting_options:
            parser.error("--check-blender cannot be combined with other options.")
        from app.video.blender import find_blender_executable

        try:
            executable = find_blender_executable()
        except (OSError, ValueError) as exc:
            print(
                json.dumps(
                    {"available": False, "error": str(exc)},
                    indent=2,
                )
            )
            raise SystemExit(1) from exc
        print(
            json.dumps(
                {
                    "available": executable is not None,
                    "executable": executable,
                    "configuration": "BLENDER_EXECUTABLE or PATH",
                },
                indent=2,
            )
        )
        return

    try:
        reference_backend_overrides = _parse_scene_value_options(
            args.reference_backend,
            "--reference-backend",
        )
        imported_scene_references = _parse_scene_value_options(
            args.import_scene_reference,
            "--import-scene-reference",
        )
    except ValueError as exc:
        parser.error(str(exc))

    if (
        reference_backend_overrides or imported_scene_references
    ) and not (
        args.prepare_scene_references or args.regenerate_scene_reference
    ):
        parser.error(
            "--reference-backend and --import-scene-reference require "
            "--prepare-scene-references or --regenerate-scene-reference."
        )

    if args.recover_image_task:
        if not args.run_dir:
            parser.error("--recover-image-task requires --run-dir.")
        if (
            args.preflight
            or args.generate_initial_image_only
            or args.import_initial_image
            or args.initial_image_run_dir
            or args.review_images
            or args.review_continuity
            or args.show_image_prompt
            or args.run_id
            or args.resume_run_dir
            or args.plan_only
            or args.prepare_scene_references
            or args.scene_reference_run_dir
            or args.review_scene_references
            or args.scene_backend
            or args.reference_backend
            or args.import_scene_reference
            or args.regenerate_scene_reference
            or args.regenerate_scene
        ):
            parser.error(
                "--recover-image-task cannot be combined with generation, "
                "review, or preflight options."
            )
        try:
            recovery = recover_runway_image_task(
                args.run_dir,
                args.recover_image_task,
            )
        except (OSError, ValueError, RuntimeError) as exc:
            print(f"Image task recovery failed: {exc}", file=sys.stderr)
            raise SystemExit(1) from exc
        status = recovery["status"]
        print(
            f"Runway image task {args.recover_image_task}: {status}; "
            f"estimated cost: "
            f"{recovery.get('estimated_cost_credits')!s} credits; "
            f"final cost: {recovery.get('final_cost_credits')!s} credits."
        )
        if recovery.get("failure") is not None:
            print(f"Provider failure: {recovery['failure']}", file=sys.stderr)
        if recovery.get("output_path"):
            print(f"Recovered image saved to: {recovery['output_path']}")
        if status in {"FAILED", "CANCELLED", "CANCELED"}:
            raise SystemExit(1)
        return

    if args.preflight and (
        args.generate_initial_image_only
        or args.import_initial_image
        or args.regenerate_scene
        or args.regenerate_scene_reference
        or args.reference_backend
        or args.import_scene_reference
    ):
        parser.error(
            "Image and regeneration options cannot be combined with "
            "--preflight."
        )
    try:
        backend_overrides = _parse_backend_overrides(args.scene_backend)
    except ValueError as exc:
        parser.error(str(exc))
    try:
        storyboard = _load_input_storyboard(args.storyboard)
    except (OSError, ValueError) as exc:
        if args.preflight:
            print(f"Preflight failed: {exc}", file=sys.stderr)
            raise SystemExit(1) from exc
        raise
    if args.plan_only:
        if (
            args.preflight
            or args.generate_initial_image_only
            or args.import_initial_image
            or args.initial_image_run_dir
            or args.resume_run_dir
            or args.run_id
            or args.review_images
            or args.review_continuity
            or args.prepare_scene_references
            or args.scene_reference_run_dir
            or args.review_scene_references
            or args.reference_backend
            or args.import_scene_reference
            or args.regenerate_scene_reference
            or args.regenerate_scene
        ):
            parser.error(
                "--plan-only cannot be combined with preflight, generation, "
                "resume, import, or review options."
            )
        registry = create_backend_registry(runway_model=RUNWAY_MODEL)
        try:
            plans = plan_storyboard(
                storyboard,
                registry,
                backend_overrides=backend_overrides,
                default_backend=VIDEO_PROVIDER,
            )
        except ValueError as exc:
            print(f"Planning failed: {exc}", file=sys.stderr)
            raise SystemExit(1) from exc
        print(
            json.dumps(
                {
                    "backends": [
                        descriptor.to_dict() for descriptor in registry.list()
                    ],
                    "scene_plans": [plan.to_dict() for plan in plans],
                },
                indent=2,
            )
        )
        return
    if args.review_scene_references:
        if (
            not args.scene_reference_run_dir
            or args.preflight
            or args.prepare_scene_references
            or args.generate_initial_image_only
            or args.import_initial_image
            or args.initial_image_run_dir
            or args.resume_run_dir
            or args.run_id
            or args.scene_backend
            or args.review_continuity
            or args.reference_backend
            or args.import_scene_reference
            or args.regenerate_scene_reference
            or args.regenerate_scene
        ):
            parser.error(
                "--review-scene-references requires "
                "--scene-reference-run-dir and cannot be combined with "
                "generation, import, resume, or backend-routing options."
            )
        try:
            results = review_scene_references(
                storyboard,
                args.scene_reference_run_dir,
                review_callback=_review_scene_image,
            )
        except (OSError, ValueError, RuntimeError) as exc:
            print(f"Scene reference review failed: {exc}", file=sys.stderr)
            raise SystemExit(1) from exc
        print(json.dumps(results, indent=2))
        return
    if args.prepare_scene_references:
        if (
            args.preflight
            or args.generate_initial_image_only
            or args.import_initial_image
            or args.initial_image_run_dir
            or args.resume_run_dir
            or args.scene_reference_run_dir
            or args.scene_backend
            or args.review_continuity
            or args.regenerate_scene_reference
            or args.regenerate_scene
        ):
            parser.error(
                "--prepare-scene-references cannot be combined with "
                "generation, import, resume, or backend-routing options."
            )
        try:
            reference_directory = prepare_scene_reference_run(
                storyboard,
                output_dir=Path(args.output_dir),
                run_id=args.run_id,
                image_review_callback=(
                    _review_scene_image if args.review_images else None
                ),
                image_generation_approval_callback=(
                    _approve_paid_image_generation
                ),
                reference_backend_overrides=reference_backend_overrides,
                imported_reference_images=imported_scene_references,
            )
        except (FileExistsError, OSError, ValueError, RuntimeError) as exc:
            print(f"Scene reference preparation failed: {exc}", file=sys.stderr)
            raise SystemExit(1) from exc
        print(
            "Scene references saved to: "
            f"{reference_directory}\n"
            "Review the contact sheet and approve every reference before "
            "using --scene-reference-run-dir."
        )
        return
    if args.regenerate_scene_reference:
        if (
            not args.scene_reference_run_dir
            or args.prepare_scene_references
            or args.review_scene_references
            or args.preflight
            or args.generate_initial_image_only
            or args.import_initial_image
            or args.initial_image_run_dir
            or args.resume_run_dir
            or args.run_id
            or args.scene_backend
            or args.regenerate_scene
            or args.review_continuity
        ):
            parser.error(
                "--regenerate-scene-reference requires "
                "--scene-reference-run-dir and cannot be combined with "
                "video generation, reference preparation/review, or "
                "video-backend options."
            )
        imported_reference = imported_scene_references.get(
            args.regenerate_scene_reference
        )
        if set(reference_backend_overrides) - {
            args.regenerate_scene_reference
        }:
            parser.error(
                "--reference-backend may specify only the scene being "
                "regenerated."
            )
        if set(imported_scene_references) - {
            args.regenerate_scene_reference
        }:
            parser.error(
                "--import-scene-reference may specify only the scene being "
                "regenerated."
            )
        try:
            result = regenerate_scene_reference(
                storyboard,
                args.scene_reference_run_dir,
                args.regenerate_scene_reference,
                reference_backend=reference_backend_overrides.get(
                    args.regenerate_scene_reference
                ),
                imported_image_path=imported_reference,
                image_review_callback=(
                    _review_scene_image if args.review_images else None
                ),
                image_generation_approval_callback=(
                    _approve_paid_image_generation
                ),
            )
        except (FileExistsError, OSError, ValueError, RuntimeError) as exc:
            print(f"Scene reference regeneration failed: {exc}", file=sys.stderr)
            raise SystemExit(1) from exc
        print(json.dumps(result, indent=2))
        return
    if args.generate_initial_image_only and (
        args.import_initial_image or args.initial_image_run_dir or backend_overrides
    ):
        parser.error(
            "--generate-initial-image-only cannot be combined with "
            "external-image import options or --scene-backend."
        )
    if args.import_initial_image and args.initial_image_run_dir:
        parser.error(
            "--import-initial-image cannot be combined with "
            "--initial-image-run-dir."
        )
    if args.initial_image_run_dir and args.scene_reference_run_dir:
        parser.error(
            "--initial-image-run-dir cannot be combined with "
            "--scene-reference-run-dir."
        )
    if args.resume_run_dir and (
        not args.storyboard
        or args.preflight
        or args.generate_initial_image_only
        or args.import_initial_image
        or args.initial_image_run_dir
        or args.run_id
        or (
            args.scene_reference_run_dir
            and not args.regenerate_scene
        )
        or args.regenerate_scene_reference
    ):
        parser.error(
            "--resume-run-dir requires a storyboard and cannot be combined "
            "with preflight, image-only, import, or --run-id options."
        )

    if args.regenerate_scene:
        if (
            not args.resume_run_dir
            or args.preflight
            or args.plan_only
            or args.prepare_scene_references
            or args.review_scene_references
            or args.generate_initial_image_only
            or args.import_initial_image
            or args.initial_image_run_dir
            or args.run_id
            or imported_scene_references
            or args.reference_backend
            or args.regenerate_scene_reference
        ):
            parser.error(
                "--regenerate-scene requires --resume-run-dir and cannot be "
                "combined with preflight, planning, reference preparation, "
                "or image-only operations."
            )
        if len(set(args.regenerate_scene)) != len(args.regenerate_scene):
            parser.error("--regenerate-scene scene IDs must be unique.")
        scene_order = {
            scene.id: index for index, scene in enumerate(storyboard.scenes)
        }
        unknown = set(args.regenerate_scene) - set(scene_order)
        if unknown:
            parser.error(
                "Unknown --regenerate-scene IDs: "
                + ", ".join(sorted(unknown))
            )
        indices = [scene_order[scene_id] for scene_id in args.regenerate_scene]
        if indices != sorted(indices):
            parser.error(
                "Multiple --regenerate-scene options must follow storyboard "
                "order."
            )
        if set(backend_overrides) - set(args.regenerate_scene):
            parser.error(
                "--scene-backend may only target scenes listed with "
                "--regenerate-scene."
            )
        try:
            results = []
            for scene_id in args.regenerate_scene:
                results.append(
                    regenerate_scene_video(
                        storyboard,
                        args.resume_run_dir,
                        scene_id,
                        backend_override=backend_overrides.get(scene_id),
                        scene_reference_run_dir=args.scene_reference_run_dir,
                        image_review_callback=(
                            _review_scene_image
                            if args.review_images
                            else None
                        ),
                        continuity_review_callback=(
                            _review_continuity_frame
                            if args.review_continuity
                            else None
                        ),
                    )
                )
        except (FileExistsError, OSError, ValueError, RuntimeError) as exc:
            print(f"Scene video regeneration failed: {exc}", file=sys.stderr)
            raise SystemExit(1) from exc
        print(json.dumps(results, indent=2))
        return

    if args.preflight and backend_overrides:
        parser.error("--scene-backend requires --plan-only or generation.")
    if args.preflight:
        try:
            report = preflight_storyboard(storyboard)
        except PreflightValidationError as exc:
            print(str(exc), file=sys.stderr)
            raise SystemExit(1) from exc
        scene_label = (
            "scene" if len(report.motion_prompts) == 1 else "scenes"
        )
        print(
            "Preflight passed: "
            f"{len(report.motion_prompts)} {scene_label}; "
            f"{len(report.scene_image_prompts)} image prompts; "
            "initial image prompt "
            f"{report.image_prompt_diagnostics[0]['image_prompt_length']}/"
            f"{report.image_prompt_diagnostics[0]['image_prompt_length_limit']} "
            f"{report.image_prompt_diagnostics[0]['image_prompt_counting_unit']}."
        )
        if args.show_image_prompt:
            print(
                "\nCompiled initial-image prompt:\n"
                f"{report.initial_image_prompt}"
            )
        for scene, diagnostics in zip(
            storyboard.scenes,
            report.motion_prompt_diagnostics,
        ):
            count = diagnostics["video_prompt_character_count"]
            limit = diagnostics["video_prompt_character_limit"]
            unit = diagnostics["video_prompt_character_count_unit"]
            if limit is None:
                print(
                    f"  {scene.id}: motion prompt {count} ({unit}; "
                    "provider limit not declared)."
                )
            else:
                print(
                    f"  {scene.id}: motion prompt {count}/{limit} {unit}."
                )
        return
    if args.generate_initial_image_only:
        try:
            image_path = generate_initial_image_only(
                storyboard,
                output_dir=Path(args.output_dir),
                image_generation_approval_callback=(
                    _approve_paid_image_generation
                ),
                run_id=args.run_id,
            )
        except PreflightValidationError as exc:
            print(str(exc), file=sys.stderr)
            raise SystemExit(1) from exc
        except (
            ImageGenerationApprovalDeclined,
            ImageGenerationApprovalRequired,
        ) as exc:
            print(f"\n{exc}", file=sys.stderr)
            return
        except (FileExistsError, ValueError) as exc:
            print(str(exc), file=sys.stderr)
            raise SystemExit(1) from exc
        print(f"\nInitial reference image saved to: {image_path}")
        return
    if args.import_initial_image:
        try:
            image_path = import_external_initial_image(
                storyboard,
                args.import_initial_image,
                output_dir=Path(args.output_dir),
                run_id=args.run_id,
            )
        except PreflightValidationError as exc:
            print(str(exc), file=sys.stderr)
            raise SystemExit(1) from exc
        except (OSError, ValueError, RuntimeError) as exc:
            print(f"External image import failed: {exc}", file=sys.stderr)
            raise SystemExit(1) from exc
        print(f"\nApproved external initial image imported to: {image_path}")
        return
    try:
        strategy = strategy_for_storyboard(storyboard)
        output_path = generate_video_from_storyboard(
            storyboard,
            output_dir=Path(args.output_dir),
            image_review_callback=(
                _review_scene_image if args.review_images else None
            ),
            initial_image_approval_callback=(
                _review_scene_image
                if strategy is not None
                and strategy.video_type == "machine_animation"
                else None
            ),
            image_generation_approval_callback=(
                _approve_paid_image_generation
                if IMAGE_PROVIDER == "grok"
                else None
            ),
            continuity_review_callback=(
                _review_continuity_frame
                if args.review_continuity
                else None
            ),
            initial_image_run_dir=args.initial_image_run_dir,
            run_id=args.run_id,
            resume_run_dir=args.resume_run_dir,
            backend_overrides=backend_overrides,
            scene_reference_run_dir=args.scene_reference_run_dir,
            pre_composition_validation_mode=(
                args.validation_mode
                if args.validate_before_compose
                else None
            ),
        )
    except PreflightValidationError as exc:
        print(str(exc), file=sys.stderr)
        raise SystemExit(1) from exc
    except (
        ImageReviewDeclined,
        ImageReviewRequired,
        ImageGenerationApprovalDeclined,
        ImageGenerationApprovalRequired,
        ContinuityReviewDeclined,
    ) as exc:
        print(f"\n{exc}", file=sys.stderr)
        return
    except (FileExistsError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        raise SystemExit(1) from exc
    except KeyboardInterrupt:
        task_states = sorted(
            Path(args.output_dir).rglob("*.runway-task.json")
        )
        print(
            "\nGeneration interrupted. A submitted Runway task may continue "
            "remotely.",
            file=sys.stderr,
        )
        if task_states:
            print(
                "Saved task state found. Rerun with the same storyboard and "
                "output directory to resume without submitting another "
                "generation request:",
                file=sys.stderr,
            )
            for task_state in task_states:
                print(f"  {task_state}", file=sys.stderr)
        else:
            print(
                "No resumable task state was found; check your Runway task "
                "history before retrying to avoid duplicate generation.",
                file=sys.stderr,
            )
        return
    print(f"\nFinal video saved to: {output_path}")


if __name__ == "__main__":
    main()
