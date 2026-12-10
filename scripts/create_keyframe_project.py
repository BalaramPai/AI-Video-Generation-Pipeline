"""Create a studio project from a storyboard plus a folder of keyframe images.

Keyframes are used in name order: clip N gets keyframe N as its approved first
frame and keyframe N+1 as its approved end frame, so every clip ends exactly
where the next one begins. A storyboard with C clips needs C+1 keyframes.

Nothing is generated and no provider is called: the script only creates the
project, uploads and approves the images, skips the optional subject images
and (optionally) selects one model for every clip. Generate in the studio.

Stop the studio first (it is checked), then for example:

    python scripts/create_keyframe_project.py ^
        --storyboard storyboards/samples/grease_interceptor_keyframes.json ^
        --keyframes storyboards/samples/grease_keyframes ^
        --name "Grease interceptor (keyframes)" --model kling3.0_standard
"""
from __future__ import annotations

import argparse
import os
import socket
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

IMAGE_TYPES = {".png", ".jpg", ".jpeg", ".webp"}


def _studio_running(port: int) -> bool:
    with socket.socket() as sock:
        sock.settimeout(0.5)
        return sock.connect_ex(("127.0.0.1", port)) == 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--storyboard", required=True, type=Path)
    parser.add_argument("--keyframes", required=True, type=Path, help="folder of images")
    parser.add_argument("--name", default=None)
    parser.add_argument("--model", default=None, help="Runway model id for every clip")
    parser.add_argument("--home", default=os.getenv("STUDIO_HOME", "outputs/studio"))
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()

    if _studio_running(args.port):
        print(f"The studio is running on port {args.port}. Stop it first "
              "(Ctrl+C in its window), run this script, then start it again.")
        return 2
    frames = sorted(p for p in args.keyframes.iterdir() if p.suffix.lower() in IMAGE_TYPES)

    from app.studio.service import StudioConfig, StudioService

    service = StudioService(StudioConfig(home=Path(args.home)))
    try:
        name = args.name or args.storyboard.stem.replace("_", " ")
        pid = service.create_project(name)["project_id"]
        service.upload_storyboard(pid, args.storyboard.read_bytes(), args.storyboard.name)
        clips = [c["clip_id"] for c in service.get_project(pid)["clips"]]
        if len(frames) != len(clips) + 1:
            print(f"{len(clips)} clips need {len(clips) + 1} keyframes; "
                  f"found {len(frames)} in {args.keyframes}. The project was "
                  f"created ({pid}) but no images were added.")
            return 1
        service.references.prepare(pid)
        for slot in service.references.view(pid)["slots"]:
            role = slot["role"]
            if role in ("first_frame", "end_state"):
                index = clips.index(slot["clip_id"]) + (role == "end_state")
                frame = frames[index]
                service.references.upload(pid, slot["slot_id"], frame.read_bytes(), frame.name)
                refreshed = next(
                    s for s in service.references.view(pid)["slots"]
                    if s["slot_id"] == slot["slot_id"]
                )
                service.references.approve(
                    pid, slot["slot_id"], refreshed["versions"][-1]["version_id"]
                )
                print(f"  {slot['label']:<28} <- {frame.name}")
            elif not slot["required"]:
                service.references.set_skipped(pid, slot["slot_id"], True)
        if not any(s["role"] == "end_state" for s in service.references.view(pid)["slots"]):
            print("  Note: no end-frame slots (clips need 6 s or more and a changing "
                  "scene), so only first frames were set.")
        if args.model:
            for cid in clips:
                service.set_backend(pid, cid, "manual", "runway", model_id=args.model)
            plan = service.clip_options(pid, clips[0])["end_frame"]
            print(f"  Model for all clips: {args.model} — end frame: {plan['reason']}")
        print(f"\nCreated project {pid} ({name}). Start the studio and open it; "
              "nothing has been generated yet.")
        return 0
    finally:
        service.shutdown(wait=True)


if __name__ == "__main__":
    raise SystemExit(main())
