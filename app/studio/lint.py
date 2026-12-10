"""Generic storyboard checks that predict poor generation results.

These never block a storyboard; they explain likely problems before any paid
request. Every rule works from storyboard structure (IDs, states), never from
what a storyboard is about.
"""
from __future__ import annotations

from typing import Any, Sequence


def _norm(text: Any) -> str:
    return " ".join(str(text or "").lower().split()).strip(" .")


def _subjects(scene: dict[str, Any]) -> set[str]:
    return set(scene.get("character_ids") or []) | set(scene.get("prop_ids") or [])


def inherited_start_state_findings(
    scenes: Sequence[dict[str, Any]],
    names: Sequence[str] | None = None,
) -> list[dict[str, Any]]:
    """Flag scenes whose start state is a verbatim copy of the previous
    scene's ending while the two scenes show different subjects.

    Image and video generators render the start state literally, so a copied
    ending describes the *previous* scene's subjects and they appear in this
    scene's first frame (e.g. the last stage's equipment inside the next one).
    """
    findings: list[dict[str, Any]] = []
    for index in range(1, len(scenes)):
        scene, previous = scenes[index], scenes[index - 1]
        start = _norm((scene.get("continuity") or {}).get("required_start_state"))
        previous_end = _norm((previous.get("continuity") or {}).get("ending_state"))
        if not start or start != previous_end:
            continue
        current, before = _subjects(scene), _subjects(previous)
        if not current or current & before:
            continue  # same subjects continue: copying the ending is correct
        label = names[index] if names else scene.get("id", f"scene {index + 1}")
        previous_label = names[index - 1] if names else previous.get("id")
        findings.append(
            {
                "code": "start_state_describes_previous_scene",
                "severity": "warning",
                "scene_id": scene.get("id"),
                "message": (
                    f"{label}: the required start state repeats {previous_label}'s "
                    "ending state, but the two scenes show different subjects "
                    f"({', '.join(sorted(before))} → {', '.join(sorted(current))}). "
                    "Generators draw the start state literally, so the first frame "
                    f"may show {previous_label}'s subjects. Describe how this "
                    "scene's own subjects look when it starts."
                ),
            }
        )
    return findings
