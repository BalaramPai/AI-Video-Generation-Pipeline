from __future__ import annotations

from collections import defaultdict
import math
from typing import Any, Mapping

from pydantic import BaseModel, ConfigDict, Field, field_validator


class BudgetPolicy(BaseModel):
    model_config = ConfigDict(extra="forbid")

    run_limits: dict[str, float] = Field(default_factory=dict)
    scene_limits: dict[str, dict[str, float]] = Field(default_factory=dict)
    hard_limits: bool = True

    @field_validator("run_limits")
    @classmethod
    def finite_run_limits(cls, values: dict[str, float]) -> dict[str, float]:
        return _validate_limits(values)

    @field_validator("scene_limits")
    @classmethod
    def finite_scene_limits(
        cls,
        values: dict[str, dict[str, float]],
    ) -> dict[str, dict[str, float]]:
        return {
            scene_id: _validate_limits(limits)
            for scene_id, limits in values.items()
        }


class BudgetLimitExceeded(RuntimeError):
    pass


def _validate_limits(values: Mapping[str, float]) -> dict[str, float]:
    result = {}
    for domain, value in values.items():
        if (
            not domain.strip()
            or isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or value < 0
        ):
            raise ValueError("Budget limits require non-negative values and domains.")
        result[domain] = float(value)
    return result


def cost_domain(provider: str, unit: str = "credits") -> str:
    return f"{provider.strip().lower()}:{unit}"


def _reported_number(value: object) -> float | None:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value < 0
    ):
        return None
    return float(value)


def summarize_costs(manifest: Mapping[str, Any]) -> dict[str, Any]:
    estimated: dict[str, float] = defaultdict(float)
    final: dict[str, float] = defaultdict(float)
    estimated_by_scene: dict[str, dict[str, float]] = defaultdict(
        lambda: defaultdict(float)
    )
    final_by_scene: dict[str, dict[str, float]] = defaultdict(
        lambda: defaultdict(float)
    )
    unknown: list[dict[str, str]] = []
    scenes = manifest.get("scenes", {})
    if not isinstance(scenes, Mapping):
        scenes = {}

    def record(
        scene_id: str,
        provider: object,
        kind: str,
        estimate: object,
        actual: object,
        generation_id: object,
    ) -> None:
        if not isinstance(provider, str) or provider.lower() in {
            "ffmpeg",
            "blender",
            "stable_diffusion",
            "scene_reference",
            "google_flow_external",
            "continuity",
            "hybrid",
        }:
            return
        estimate_value = _reported_number(estimate)
        final_value = _reported_number(actual)
        if estimate_value is not None:
            estimated[cost_domain(provider)] += estimate_value
            estimated_by_scene[scene_id][cost_domain(provider)] += estimate_value
        if final_value is not None:
            final[cost_domain(provider)] += final_value
            final_by_scene[scene_id][cost_domain(provider)] += final_value
        if estimate_value is None and final_value is None and generation_id:
            unknown.append(
                {
                    "scene_id": scene_id,
                    "provider": provider,
                    "operation": kind,
                    "domain": cost_domain(provider),
                    "reason": "Provider cost was not reported.",
                }
            )

    for scene_id, raw_record in scenes.items():
        if not isinstance(raw_record, Mapping):
            continue
        record(
            str(scene_id),
            raw_record.get("image_provider"),
            "image",
            raw_record.get("image_estimated_cost_credits"),
            raw_record.get("image_final_cost_credits"),
            raw_record.get("image_provider_task_id"),
        )
        video_versions = raw_record.get("video_versions")
        if isinstance(video_versions, list) and video_versions:
            for version in video_versions:
                if not isinstance(version, Mapping):
                    continue
                is_active = version.get("version") == raw_record.get(
                    "active_video_version"
                )
                metadata = version.get("provider_generation_metadata")
                metadata = metadata if isinstance(metadata, Mapping) else {}
                record(
                    str(scene_id),
                    version.get("provider"),
                    "video",
                    version.get(
                        "estimated_cost_credits",
                        metadata.get("estimated_cost_credits")
                        if metadata
                        else (
                            raw_record.get("video_estimated_cost_credits")
                            if is_active
                            else None
                        ),
                    ),
                    version.get(
                        "final_cost_credits",
                        metadata.get("final_cost_credits")
                        if metadata
                        else (
                            raw_record.get("video_final_cost_credits")
                            if is_active
                            else None
                        ),
                    ),
                    version.get("provider_task_id")
                    or (
                        raw_record.get("provider_task_id")
                        if is_active
                        else None
                    ),
                )
        else:
            record(
                str(scene_id),
                raw_record.get("provider"),
                "video",
                raw_record.get("video_estimated_cost_credits"),
                raw_record.get("video_final_cost_credits"),
                raw_record.get("provider_task_id"),
            )
        layers = raw_record.get("layers")
        if isinstance(layers, Mapping):
            for layer in layers.values():
                if not isinstance(layer, Mapping):
                    continue
                record(
                    str(scene_id),
                    layer.get("provider"),
                    "video_layer",
                    layer.get("estimated_cost_credits"),
                    layer.get("final_cost_credits"),
                    layer.get("provider_task_id"),
                )
    return {
        "unit": "provider-reported credits; provider domains are not converted",
        "estimated_by_domain": dict(sorted(estimated.items())),
        "final_by_domain": dict(sorted(final.items())),
        "estimated_by_scene": {
            scene_id: dict(sorted(values.items()))
            for scene_id, values in sorted(estimated_by_scene.items())
        },
        "final_by_scene": {
            scene_id: dict(sorted(values.items()))
            for scene_id, values in sorted(final_by_scene.items())
        },
        "unknown": unknown,
        "unknown_count": len(unknown),
    }


class BudgetManager:
    def __init__(
        self,
        manifest: Mapping[str, Any],
        policy: BudgetPolicy | None = None,
    ) -> None:
        self.policy = policy or BudgetPolicy()
        self.summary = summarize_costs(manifest)

    def authorize_request(
        self,
        *,
        scene_id: str,
        provider: str,
        estimated_cost: float | None = None,
        is_new_request: bool = True,
    ) -> None:
        if not is_new_request:
            return
        domain = cost_domain(provider)
        run_limit = self.policy.run_limits.get(domain)
        scene_limit = self.policy.scene_limits.get(scene_id, {}).get(domain)
        if run_limit is None and scene_limit is None:
            return
        unknown_for_domain = [
            item
            for item in self.summary["unknown"]
            if item["domain"] == domain
        ]
        if estimated_cost is None:
            message = (
                f"Cannot authorize a new {provider} request for {scene_id}: "
                "the provider supplied no pre-request cost estimate, so a "
                "hard budget cannot guarantee the configured limit."
            )
            if self.policy.hard_limits:
                raise BudgetLimitExceeded(message)
            return
        if estimated_cost < 0:
            raise ValueError("A request cost estimate cannot be negative.")
        if unknown_for_domain and self.policy.hard_limits:
            raise BudgetLimitExceeded(
                f"Cannot authorize {provider}: prior provider costs are "
                "unknown within the configured hard-budget domain."
            )
        current = max(
            self.summary["estimated_by_domain"].get(domain, 0.0),
            self.summary["final_by_domain"].get(domain, 0.0),
        )
        if run_limit is not None and current + estimated_cost > run_limit:
            raise BudgetLimitExceeded(
                f"Run budget for {domain} would be exceeded "
                f"({current + estimated_cost:g} > {run_limit:g})."
            )
        scene_current = max(
            self.summary["estimated_by_scene"]
            .get(scene_id, {})
            .get(domain, 0.0),
            self.summary["final_by_scene"]
            .get(scene_id, {})
            .get(domain, 0.0),
        )
        if (
            scene_limit is not None
            and scene_current + estimated_cost > scene_limit
        ):
            raise BudgetLimitExceeded(
                f"Scene {scene_id} budget for {domain} would be exceeded "
                f"({scene_current + estimated_cost:g} > {scene_limit:g})."
            )
