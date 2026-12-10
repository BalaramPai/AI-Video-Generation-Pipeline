# Production workflow workflow_ec1c1dcf2f544df985a00bd2b2b49348

- Run: `run_20261202T053456Z_ec1c1dcf`
- Status: **COMPLETED**
- Output: `D:\IOOLabs\Ai_dev\ai-video-pipeline\outputs\studio\projects\proj_fcddbb2372\clips\clip_083b273a\generations\gen_42f95c73c0\run_20261202T053456Z_ec1c1dcf`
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
- Latest validation ID: `validation_d1e39807837244b8ba148f3bf980180d`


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
    "scene_004": {
      "runway:credits": 54.0
    }
  },
  "final_by_scene": {
    "scene_004": {
      "runway:credits": 54.0
    }
  },
  "unknown": [],
  "unknown_count": 0
}
```

## Final composition

{
  "path": "D:\\IOOLabs\\Ai_dev\\ai-video-pipeline\\outputs\\studio\\projects\\proj_fcddbb2372\\clips\\clip_083b273a\\generations\\gen_42f95c73c0\\run_20261202T053456Z_ec1c1dcf\\final_video.mp4",
  "sha256": "5c8866fa9630480f7c95a490ea2c3d1db1dc886281ee068a52df54e98bfb551b",
  "size_bytes": 613191
}
