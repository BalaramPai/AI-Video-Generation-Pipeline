# Production workflow workflow_4d06f1dd6d2348cfb8a92a595916de66

- Run: `run_20261202T052603Z_4d06f1dd`
- Status: **COMPLETED**
- Output: `D:\IOOLabs\Ai_dev\ai-video-pipeline\outputs\studio\projects\proj_fcddbb2372\clips\clip_083b273a\generations\gen_fd26d5d35c\run_20261202T052603Z_4d06f1dd`
- Error: `none`

## Approval gates

- Plan: **approved** (studio-user)
- Final composition: **pending** (no reviewer)
- Reference approval required: False
- Annotation approval required: False

## Scenes

| Scene | Status | Backend / layers | Dependencies |
|---|---|---|---|
| scene_004 | COMPLETED | runway | none |

## Preflight issues

- **warning / action_timing_unspecified** scene_004: Operation 'drain' has no explicit timing; the compiler did not invent keyframe times.
- **warning / action_timing_unspecified** scene_004: Operation 'rotate' has no explicit timing; the compiler did not invent keyframe times.
- **warning / action_source_ambiguous** scene_004: Could not reliably identify the source entity for operation 'pull'.
- **warning / action_timing_unspecified** scene_004: Operation 'pull' has no explicit timing; the compiler did not invent keyframe times.
- **warning / action_timing_unspecified** scene_004: Operation 'move' has no explicit timing; the compiler did not invent keyframe times.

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
- Latest validation ID: `validation_3a5d9d24a440474fbb92a45a8306142f`


## Costs

Provider-reported values only; unknown amounts are not estimated or converted.

```json
{
  "unit": "provider-reported credits; provider domains are not converted",
  "estimated_by_domain": {
    "runway:credits": 60.0
  },
  "final_by_domain": {
    "runway:credits": 60.0
  },
  "estimated_by_scene": {
    "scene_004": {
      "runway:credits": 60.0
    }
  },
  "final_by_scene": {
    "scene_004": {
      "runway:credits": 60.0
    }
  },
  "unknown": [],
  "unknown_count": 0
}
```

## Final composition

{
  "path": "D:\\IOOLabs\\Ai_dev\\ai-video-pipeline\\outputs\\studio\\projects\\proj_fcddbb2372\\clips\\clip_083b273a\\generations\\gen_fd26d5d35c\\run_20261202T052603Z_4d06f1dd\\final_video.mp4",
  "sha256": "805af9d91f6168bd1aa8b12372bc0a6db034dc62b516d4d37d0b3afddbf117fa",
  "size_bytes": 488260
}
