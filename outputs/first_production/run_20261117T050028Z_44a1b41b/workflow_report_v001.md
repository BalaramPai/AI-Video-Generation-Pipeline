# Production workflow workflow_44a1b41b18e14a47b8ca1196c19cd263

- Run: `run_20261117T050028Z_44a1b41b`
- Status: **FAILED**
- Output: `D:\IOOLabs\Ai_dev\ai-video-pipeline\outputs\first_production\run_20261117T050028Z_44a1b41b`
- Error: `ImageReviewDeclined: Image review declined for scene_001; no video request was made.`

## Approval gates

- Plan: **approved** (User)
- Final composition: **pending** (no reviewer)
- Reference approval required: False
- Annotation approval required: False

## Scenes

| Scene | Status | Backend / layers | Dependencies |
|---|---|---|---|
| scene_001 | FAILED | blender | none |
| scene_002 | PENDING | blender | scene_001 |
| scene_003 | PENDING | blender | scene_002 |
| scene_004 | PENDING | blender | scene_003 |
| scene_005 | PENDING | blender | scene_004 |
| scene_006 | PENDING | blender | scene_005 |
| scene_007 | PENDING | blender | scene_006 |
| scene_008 | PENDING | blender | scene_007 |
| scene_009 | PENDING | blender | scene_008 |

## Preflight issues

- **warning / action_not_recognized** scene_001: No registered operation was found in the scene action; the natural-language action remains for review.
- **warning / action_not_recognized** scene_002: No registered operation was found in the scene action; the natural-language action remains for review.
- **warning / action_target_ambiguous** scene_003: Could not reliably identify the target entity for operation 'fill'; confirm it before deterministic execution.
- **warning / action_timing_unspecified** scene_003: Operation 'fill' has no explicit timing; the compiler did not invent keyframe times.
- **warning / action_target_ambiguous** scene_004: Could not reliably identify the target entity for operation 'transfer'; confirm it before deterministic execution.
- **warning / action_source_ambiguous** scene_004: Could not reliably identify the source entity for operation 'transfer'.
- **warning / action_destination_ambiguous** scene_004: Could not reliably identify the destination entity for operation 'transfer'.
- **warning / action_timing_unspecified** scene_004: Operation 'transfer' has no explicit timing; the compiler did not invent keyframe times.
- **warning / action_target_ambiguous** scene_005: Could not reliably identify the target entity for operation 'fill'; confirm it before deterministic execution.
- **warning / action_timing_unspecified** scene_005: Operation 'fill' has no explicit timing; the compiler did not invent keyframe times.
- **warning / action_target_ambiguous** scene_006: Could not reliably identify the target entity for operation 'settle'; confirm it before deterministic execution.
- **warning / action_timing_unspecified** scene_006: Operation 'settle' has no explicit timing; the compiler did not invent keyframe times.
- **warning / action_target_ambiguous** scene_006: Could not reliably identify the target entity for operation 'rise'; confirm it before deterministic execution.
- **warning / action_timing_unspecified** scene_006: Operation 'rise' has no explicit timing; the compiler did not invent keyframe times.
- **warning / action_not_recognized** scene_007: No registered operation was found in the scene action; the natural-language action remains for review.
- **warning / action_target_ambiguous** scene_008: Could not reliably identify the target entity for operation 'flow'; confirm it before deterministic execution.
- **warning / action_timing_unspecified** scene_008: Operation 'flow' has no explicit timing; the compiler did not invent keyframe times.
- **warning / action_target_ambiguous** scene_008: Could not reliably identify the target entity for operation 'fill'; confirm it before deterministic execution.
- **warning / action_timing_unspecified** scene_008: Operation 'fill' has no explicit timing; the compiler did not invent keyframe times.
- **warning / action_target_ambiguous** scene_009: Could not reliably identify the target entity for operation 'exit'; confirm it before deterministic execution.
- **warning / action_timing_unspecified** scene_009: Operation 'exit' has no explicit timing; the compiler did not invent keyframe times.

## Budget warnings

None.

## Scene failures

- **scene_001 / image_rejected** Image review declined before video generation.

## Layer execution

No layered scene executions recorded.

## Local rendering resources

No local render metrics recorded.

## Validation

- Status: **not validated**
- Latest validation ID: `none`


## Costs

Provider-reported values only; unknown amounts are not estimated or converted.

```json
{
  "unit": "provider-reported credits; provider domains are not converted",
  "estimated_by_domain": {},
  "final_by_domain": {},
  "estimated_by_scene": {},
  "final_by_scene": {},
  "unknown": [],
  "unknown_count": 0
}
```

## Final composition

null
