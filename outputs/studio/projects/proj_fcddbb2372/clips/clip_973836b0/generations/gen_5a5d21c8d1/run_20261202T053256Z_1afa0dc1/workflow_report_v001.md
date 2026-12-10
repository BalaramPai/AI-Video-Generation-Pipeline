# Production workflow workflow_1afa0dc14db943cbbff560c3ad3cbdb5

- Run: `run_20261202T053256Z_1afa0dc1`
- Status: **COMPLETED**
- Output: `D:\IOOLabs\Ai_dev\ai-video-pipeline\outputs\studio\projects\proj_fcddbb2372\clips\clip_973836b0\generations\gen_5a5d21c8d1\run_20261202T053256Z_1afa0dc1`
- Error: `none`

## Approval gates

- Plan: **approved** (studio-user)
- Final composition: **pending** (no reviewer)
- Reference approval required: False
- Annotation approval required: False

## Scenes

| Scene | Status | Backend / layers | Dependencies |
|---|---|---|---|
| scene_003 | COMPLETED | runway | none |

## Preflight issues

- **warning / action_timing_unspecified** scene_003: Operation 'settle' has no explicit timing; the compiler did not invent keyframe times.
- **warning / action_timing_unspecified** scene_003: Operation 'rise' has no explicit timing; the compiler did not invent keyframe times.
- **warning / action_source_ambiguous** scene_003: Could not reliably identify the source entity for operation 'transfer'.
- **warning / action_destination_ambiguous** scene_003: Could not reliably identify the destination entity for operation 'transfer'.
- **warning / action_timing_unspecified** scene_003: Operation 'transfer' has no explicit timing; the compiler did not invent keyframe times.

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
- Latest validation ID: `validation_70323bdcd1bc4c4d96bece5b2b3ce4c6`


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
    "scene_003": {
      "runway:credits": 54.0
    }
  },
  "final_by_scene": {
    "scene_003": {
      "runway:credits": 54.0
    }
  },
  "unknown": [],
  "unknown_count": 0
}
```

## Final composition

{
  "path": "D:\\IOOLabs\\Ai_dev\\ai-video-pipeline\\outputs\\studio\\projects\\proj_fcddbb2372\\clips\\clip_973836b0\\generations\\gen_5a5d21c8d1\\run_20261202T053256Z_1afa0dc1\\final_video.mp4",
  "sha256": "a2211c00b96e0f4a631e4720b87038b44cd44f451fbba028fafb16ff6fb5524d",
  "size_bytes": 585112
}
