# Production workflow workflow_1549ee132dd14b67ba063aba742260ce

- Run: `run_20261202T054951Z_1549ee13`
- Status: **COMPLETED**
- Output: `D:\IOOLabs\Ai_dev\ai-video-pipeline\outputs\studio\projects\proj_fcddbb2372\clips\clip_cdee989f\generations\gen_99d612ae1e\run_20261202T054951Z_1549ee13`
- Error: `none`

## Approval gates

- Plan: **approved** (studio-user)
- Final composition: **pending** (no reviewer)
- Reference approval required: False
- Annotation approval required: False

## Scenes

| Scene | Status | Backend / layers | Dependencies |
|---|---|---|---|
| scene_006 | COMPLETED | runway | none |

## Preflight issues

- **warning / action_source_ambiguous** scene_006: Could not reliably identify the source entity for operation 'transfer'.
- **warning / action_timing_unspecified** scene_006: Operation 'transfer' has no explicit timing; the compiler did not invent keyframe times.
- **warning / action_timing_unspecified** scene_006: Operation 'scale' has no explicit timing; the compiler did not invent keyframe times.
- **warning / action_timing_unspecified** scene_006: Operation 'flow' has no explicit timing; the compiler did not invent keyframe times.
- **warning / action_destination_ambiguous** scene_006: Could not reliably identify the destination entity for operation 'pour'.
- **warning / action_timing_unspecified** scene_006: Operation 'pour' has no explicit timing; the compiler did not invent keyframe times.
- **warning / action_timing_unspecified** scene_006: Operation 'fill' has no explicit timing; the compiler did not invent keyframe times.
- **warning / action_timing_unspecified** scene_006: Operation 'rise' has no explicit timing; the compiler did not invent keyframe times.

## Budget warnings

None.

## Scene failures

None recorded.

## Layer execution

No layered scene executions recorded.

## Local rendering resources

No local render metrics recorded.

## Validation

- Status: **validated**
- Latest validation ID: `validation_bb9ad5d15b9a4cd9b3a8072bda394a40`


## Costs

Provider-reported values only; unknown amounts are not estimated or converted.

```json
{
  "unit": "provider-reported credits; provider domains are not converted",
  "estimated_by_domain": {
    "runway:credits": 54.0
  },
  "final_by_domain": {
    "runway:credits": 54.0
  },
  "estimated_by_scene": {
    "scene_006": {
      "runway:credits": 54.0
    }
  },
  "final_by_scene": {
    "scene_006": {
      "runway:credits": 54.0
    }
  },
  "unknown": [],
  "unknown_count": 0
}
```

## Final composition

{
  "path": "D:\\IOOLabs\\Ai_dev\\ai-video-pipeline\\outputs\\studio\\projects\\proj_fcddbb2372\\clips\\clip_cdee989f\\generations\\gen_99d612ae1e\\run_20261202T054951Z_1549ee13\\final_video.mp4",
  "sha256": "2efd5763eec99edc99472b84bba8a1cb5a6fc29acf44d5cfbf5464ae5d303077",
  "size_bytes": 651073
}
