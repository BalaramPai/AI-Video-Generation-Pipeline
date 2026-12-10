"""Bring an existing keyframe project up to date with its storyboard file and
keyframe folder, without touching anything that has not changed.

* Scene text: for each clip whose action, description, intent or
  continuity states differ from the storyboard file, those fields are updated (the clip is then marked as changed, so
  its old video stays in the history and a new version can be generated).
* Keyframes: clip N's first frame should be keyframe N and its end frame
  keyframe N+1. Where the approved image differs (by content hash) from the
  file in the folder, the file is uploaded as a new version and approved.
  Unchanged images are left alone, so approved clips stay approved unless
  their own inputs changed.

``--first-frame N=path`` gives clip N its own first frame instead of
keyframe N (for example the same picture with a stream just starting, to
show the model exactly where a flow begins).

``--clip-model N=MODEL`` selects a Runway model for clip N.

``--append`` adds the scenes the storyboard has and the project lacks as new
clips at the end (for a project whose clips are already generated); add one
keyframe per new clip to the folder. ``--model`` selects a model for those
new clips (the existing clips keep theirs).

Nothing is generated and no provider is called. Stop the studio first.

    python scripts/update_keyframe_project.py --project "Grease interceptor v2" ^
        --storyboard storyboards/samples/grease_interceptor_keyframes.json ^
        --keyframes storyboards/samples/grease_keyframes
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.create_keyframe_project import IMAGE_TYPES, _studio_running  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--project", required=True, help="project name or id")
    parser.add_argument("--storyboard", required=True, type=Path)
    parser.add_argument("--keyframes", required=True, type=Path)
    parser.add_argument("--home", default=os.getenv("STUDIO_HOME", "outputs/studio"))
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--dry-run", action="store_true", help="only report")
    parser.add_argument("--append", action="store_true",
                        help="add the storyboard's new scenes as clips at the end")
    parser.add_argument("--model", default=None,
                        help="Runway model id for clips added by --append")
    parser.add_argument("--first-frame", action="append", default=[], metavar="N=PATH",
                        help="use PATH as clip N's first frame (repeatable)")
    parser.add_argument("--clip-model", action="append", default=[], metavar="N=MODEL",
                        help="select Runway model MODEL for clip N (repeatable)")
    args = parser.parse_args()

    if _studio_running(args.port):
        print(f"The studio is running on port {args.port}. Stop it first "
              "(Ctrl+C in its window), run this script, then start it again.")
        return 2
    frames = sorted(p for p in args.keyframes.iterdir() if p.suffix.lower() in IMAGE_TYPES)
    overrides: dict[int, Path] = {}
    for item in args.first_frame:
        number, _, path = item.partition("=")
        if not number.strip().isdigit() or not Path(path).is_file():
            print(f"--first-frame expects N=PATH to an existing image; got {item!r}.")
            return 1
        overrides[int(number)] = Path(path)
    clip_models: dict[int, str] = {}
    for item in args.clip_model:
        number, _, model = item.partition("=")
        if not number.strip().isdigit() or not model.strip():
            print(f"--clip-model expects N=MODEL; got {item!r}.")
            return 1
        clip_models[int(number)] = model.strip()
    scenes = json.loads(args.storyboard.read_text(encoding="utf-8-sig"))["scenes"]

    from app.studio.service import StudioConfig, StudioService

    service = StudioService(StudioConfig(home=Path(args.home)))
    try:
        matches = [p for p in service.list_projects()
                   if args.project in (p["project_id"], p["name"])]
        if len(matches) != 1:
            print(f"Found {len(matches)} projects named {args.project!r}.")
            return 1
        pid = matches[0]["project_id"]
        clips = service.get_project(pid)["clips"]
        appended: list[str] = []
        if args.append and len(scenes) > len(clips):
            if len(frames) != len(scenes) + 1:
                print(f"Storyboard has {len(scenes)} scenes; {len(frames)} keyframes "
                      f"(need scenes + 1). Nothing changed.")
                return 1
            if args.dry_run:
                print(f"  Would add {len(scenes) - len(clips)} clip(s) for the new scenes.")
                return 0
            result = service.append_scenes(pid, args.storyboard.read_bytes(),
                                           args.storyboard.name)
            clips = result["project"]["clips"]
            appended = result["appended"]
            for clip in clips:
                if clip["clip_id"] in result["appended"]:
                    print(f"  {clip['name']}: added")
                    if args.model:
                        service.set_backend(pid, clip["clip_id"], "manual", "runway",
                                            model_id=args.model)
            if args.model:
                print(f"  Model for the new clips: {args.model}")
            clips = service.get_project(pid)["clips"]
        if len(clips) != len(scenes) or len(frames) != len(clips) + 1:
            print(f"Project has {len(clips)} clips; storyboard {len(scenes)} scenes; "
                  f"{len(frames)} keyframes (need clips + 1). Nothing changed."
                  + (" Use --append to add the new scenes as clips."
                     if len(scenes) > len(clips) else ""))
            return 1
        changed = 0
        for index, (clip, scene) in enumerate(zip(clips, scenes)):
            patch: dict = {}
            for field in ("action", "visual_description", "shot_intent"):
                if scene.get(field) is not None and clip["scene"].get(field) != scene.get(field):
                    patch[field] = scene[field]
            continuity = {
                key: value
                for key, value in (scene.get("continuity") or {}).items()
                if key in ("required_start_state", "ending_state",
                           "character_state", "environment_state")
                and (clip["scene"].get("continuity") or {}).get(key) != value
            }
            if continuity:
                patch["continuity"] = continuity
            if patch:
                print(f"  {clip['name']}: scene text updated ({', '.join(sorted(patch))})")
                changed += 1
                if not args.dry_run:
                    service.update_clip(pid, clip["clip_id"], patch)
        service.references.prepare(pid)
        for slot in service.references.view(pid)["slots"]:
            if slot["role"] not in ("first_frame", "end_state"):
                if slot.get("clip_id") in appended and not slot["required"]:
                    service.references.set_skipped(pid, slot["slot_id"], True)
                continue
            ids = [c["clip_id"] for c in clips]
            index = ids.index(slot["clip_id"])
            frame = frames[index + (slot["role"] == "end_state")]
            if slot["role"] == "first_frame" and index + 1 in overrides:
                frame = overrides[index + 1]
            data = frame.read_bytes()
            digest = hashlib.sha256(data).hexdigest()
            approved = next((v for v in slot["versions"]
                             if v["version_id"] == slot.get("approved_version_id")), None)
            if approved is not None and approved.get("sha256") == digest:
                continue
            print(f"  {slot['label']:<28} <- {frame.name} (image changed)")
            changed += 1
            if args.dry_run:
                continue
            service.references.upload(pid, slot["slot_id"], data, frame.name)
            latest = next(s for s in service.references.view(pid)["slots"]
                          if s["slot_id"] == slot["slot_id"])["versions"][-1]
            service.references.approve(pid, slot["slot_id"], latest["version_id"])
        for number, model in sorted(clip_models.items()):
            if not 1 <= number <= len(clips):
                print(f"  --clip-model {number}: there is no clip {number}.")
                continue
            clip = clips[number - 1]
            if (clip.get("backend_selection") or {}).get("model_id") == model:
                continue
            print(f"  {clip['name']}: model -> {model}")
            changed += 1
            if not args.dry_run:
                service.set_backend(pid, clip["clip_id"], "manual", "runway",
                                    model_id=model)
        verb = "Would change" if args.dry_run else "Changed"
        print(f"\n{verb} {changed} item(s) in {matches[0]['name']} ({pid}). "
              "Nothing was generated. Regenerate the clips marked as changed.")
        return 0
    finally:
        service.shutdown(wait=True)


if __name__ == "__main__":
    raise SystemExit(main())
