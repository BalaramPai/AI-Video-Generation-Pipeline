from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable, Mapping, Protocol, Sequence

from app.assets.annotation_renderer import render_annotated_preview
from app.assets.models import (
    RegisteredObject,
    VisualAnalysisResult,
    VisualAnnotation,
    utc_now,
)
from app.assets.registry import AssetRegistry


class AnnotationAnalyzer(Protocol):
    def suggest_annotations(
        self,
        image_path: Path,
        objects: Sequence[RegisteredObject],
    ) -> Iterable[Mapping[str, Any]]: ...


class StructuredAnnotationAnalyzer(Protocol):
    def analyze_image(
        self,
        image_path: str | Path,
        objects: Sequence[RegisteredObject],
    ) -> VisualAnalysisResult: ...


class AnnotationService:
    def __init__(self, registry: AssetRegistry) -> None:
        self.registry = registry

    def add(self, payload: Mapping[str, Any]) -> VisualAnnotation:
        annotation = VisualAnnotation.model_validate(payload)
        return self.registry.store_annotation(annotation)

    def edit(
        self,
        annotation_id: str,
        updates: Mapping[str, Any],
    ) -> dict[str, Any]:
        if not updates:
            raise ValueError("At least one annotation field must be provided.")
        return self.registry.revise_annotation(
            annotation_id,
            updates,
            reason="manual annotation edit",
        )

    def approve(
        self,
        annotation_id: str,
        *,
        reviewer: str | None = None,
    ) -> dict[str, Any]:
        return self.registry.revise_annotation(
            annotation_id,
            {
                "approval_status": "approved",
                "reviewed_by": reviewer,
                "reviewed_at": utc_now(),
            },
            reason="human approval",
        )

    def reject(
        self,
        annotation_id: str,
        *,
        reviewer: str | None = None,
    ) -> dict[str, Any]:
        return self.registry.revise_annotation(
            annotation_id,
            {
                "approval_status": "rejected",
                "reviewed_by": reviewer,
                "reviewed_at": utc_now(),
            },
            reason="human rejection",
        )

    def suggest(
        self,
        asset_id: str,
        *,
        analyzer: AnnotationAnalyzer | StructuredAnnotationAnalyzer | None = None,
    ) -> list[VisualAnnotation]:
        asset = self.registry.get_asset(asset_id)
        if asset is None:
            raise ValueError(f"Unknown asset ID {asset_id!r}.")
        registered_objects = [
            RegisteredObject.model_validate(item)
            for item in self.registry.search_objects(
                project_id=asset.project_id,
            )
        ]
        analysis_result: VisualAnalysisResult | None = None
        if analyzer is None:
            candidates: Iterable[Mapping[str, Any]] = (
                {
                    "object_id": item.object_id,
                    "label": item.name,
                    "description": item.description,
                    "source": "system_generated",
                }
                for item in registered_objects
            )
        else:
            if asset.file_location is None:
                raise ValueError(
                    f"Asset {asset_id!r} has no image file to analyze."
                )
            analyze_image = getattr(analyzer, "analyze_image", None)
            if callable(analyze_image):
                result = analyze_image(
                    Path(asset.file_location),
                    registered_objects,
                )
                if not isinstance(result, VisualAnalysisResult):
                    result = VisualAnalysisResult.model_validate(result)
                analysis_result = result
                candidates = [
                    {
                        "label": item.label,
                        "description": item.description,
                        "proposed_object_id": item.proposed_object_id,
                        "object_category": item.object_category,
                        "identity_assessment": item.identity_assessment,
                        "annotation_type": item.annotation_type,
                        "anchor_coordinates": (
                            item.anchor_coordinates.model_dump()
                            if item.anchor_coordinates
                            else None
                        ),
                        "label_coordinates": (
                            item.label_coordinates.model_dump()
                            if item.label_coordinates
                            else None
                        ),
                        "bounding_box": (
                            item.bounding_box.model_dump()
                            if item.bounding_box
                            else None
                        ),
                        "suggested_relationships": [
                            item.model_dump()
                            for item in item.suggested_relationships
                        ],
                        "confidence": item.confidence,
                        "evidence": item.evidence,
                    }
                    for item in result.objects
                ]
            else:
                suggest_annotations = getattr(
                    analyzer,
                    "suggest_annotations",
                    None,
                )
                if not callable(suggest_annotations):
                    raise TypeError(
                        "Annotation analyzer must implement analyze_image "
                        "or suggest_annotations."
                    )
                candidates = suggest_annotations(
                    Path(asset.file_location),
                    registered_objects,
                )
        suggestions: list[VisualAnnotation] = []
        existing = {
            (
                item.get("object_id") or item.get("proposed_object_id"),
                item.get("label"),
            )
            for item in self.registry.search_annotations(
                project_id=asset.project_id,
                asset_id=asset_id,
                asset_version=asset.version,
            )
        }
        for candidate in candidates:
            payload = dict(candidate)
            proposed_object_id = payload.get(
                "proposed_object_id",
                payload.get("object_id") if analyzer is not None else None,
            )
            if analyzer is not None:
                payload["object_id"] = None
                payload["proposed_object_id"] = proposed_object_id
                payload.setdefault("identity_assessment", "uncertain")
                if analysis_result is not None:
                    payload.update(
                        {
                            "analyzer_provider": analysis_result.provider,
                            "analyzer_model": analysis_result.model,
                            "analysis_image_hash": analysis_result.image_hash,
                        }
                    )
            payload.setdefault("scene_id", asset.scene_ids[0] if asset.scene_ids else None)
            payload["asset_id"] = asset.asset_id
            payload["project_id"] = asset.project_id
            payload["approval_status"] = "pending"
            payload["source"] = (
                "ai_generated"
                if analyzer is not None
                else "system_generated"
            )
            key = (
                payload.get("object_id") or payload.get("proposed_object_id"),
                payload.get("label"),
            )
            if key in existing:
                continue
            annotation = VisualAnnotation.model_validate(payload)
            suggestions.append(annotation)
            existing.add(key)
        return self.registry.store_annotations(suggestions)

    def link_object(
        self,
        annotation_id: str,
        object_id: str,
        *,
        reviewer: str | None = None,
    ) -> dict[str, Any]:
        annotation = self.registry.annotation(annotation_id)
        if annotation is None:
            raise ValueError(f"Unknown annotation ID {annotation_id!r}.")
        selected_object = self.registry.get_object(
            annotation.project_id,
            object_id,
        )
        if selected_object is None or selected_object.status != "active":
            raise ValueError(
                f"Object ID {object_id!r} is not an active object in this "
                "project."
            )
        return self.registry.revise_annotation(
            annotation_id,
            {
                "object_id": object_id,
                "proposed_object_id": object_id,
                "identity_assessment": "confirmed_existing",
                "reviewed_by": reviewer,
            },
            reason="human confirmed object identity",
        )

    def create_object_for_annotation(
        self,
        annotation_id: str,
        *,
        object_id: str,
        name: str | None = None,
        reviewer: str | None = None,
    ) -> RegisteredObject:
        annotation = self.registry.annotation(annotation_id)
        if annotation is None:
            raise ValueError(f"Unknown annotation ID {annotation_id!r}.")
        asset = self.registry.get_asset(annotation.asset_id)
        if asset is None:
            raise ValueError(
                f"Annotation asset {annotation.asset_id!r} is not registered."
            )
        object_type = (
            annotation.object_category
            if annotation.object_category
            in {"character", "prop", "blender_object", "location", "generic"}
            else "generic"
        )
        registered = self.registry.register_object(
            RegisteredObject(
                object_id=object_id,
                project_id=annotation.project_id,
                name=(name or annotation.label).strip(),
                description=annotation.description,
                object_type=object_type,
                scene_ids=(
                    (annotation.scene_id,)
                    if annotation.scene_id
                    else asset.scene_ids
                ),
                source="manual",
            )
        )
        self.link_object(
            annotation_id,
            registered.object_id,
            reviewer=reviewer,
        )
        return registered

    def render(
        self,
        asset_id: str,
        output_path: str | Path | None = None,
        *,
        output_size: tuple[int, int] | None = None,
        include_pending: bool = True,
    ) -> Path:
        asset = self.registry.get_asset(asset_id)
        if asset is None:
            raise ValueError(f"Unknown asset ID {asset_id!r}.")
        if asset.file_location is None:
            raise ValueError(
                f"Asset {asset_id!r} has no image file to annotate."
            )
        if asset.asset_type not in {"reference_image", "generated_image"}:
            raise ValueError(
                "Annotated previews can only be rendered for image assets."
            )
        annotations = [
            VisualAnnotation.model_validate(item)
            for item in self.registry.search_annotations(
                project_id=asset.project_id,
                asset_id=asset_id,
                asset_version=asset.version,
            )
            if item.get("approval_status") != "rejected"
            and (
                include_pending
                or item.get("approval_status") == "approved"
            )
        ]
        if output_path is None:
            output_path = Path(asset.file_location).with_name(
                f"{Path(asset.file_location).stem}.annotated.v{asset.version:03d}.png"
            )
        return render_annotated_preview(
            asset.file_location,
            annotations,
            output_path,
            output_size=output_size,
        )

    def versions(self, annotation_id: str) -> list[dict[str, Any]]:
        return self.registry.annotation_history(annotation_id)

    def audit(self, annotation_id: str) -> list[dict[str, Any]]:
        return self.registry.annotation_audit(annotation_id)


def annotations_for_render(
    values: Iterable[Mapping[str, Any]],
) -> list[VisualAnnotation]:
    return [VisualAnnotation.model_validate(value) for value in values]
