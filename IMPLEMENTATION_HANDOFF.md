# Implementation handoff — AI Video Production Studio

Last updated: 2026-11-24 (session 4: AI-native studio). Read this first; it replaces a repo re-audit.

## How to resume

```powershell
cd D:\IOOLabs\Ai_dev\ai-video-pipeline
.\.venv\Scripts\Activate.ps1
pytest                                   # full mocked suite
python -m app.main studio --mock-providers --home outputs\studio_dev   # UI at http://127.0.0.1:8765
```

Rules carried from the brief: no git reset/clean/stash, no staging/commits,
never overwrite versions, no paid provider calls without the user's explicit
approval, mocks must be labelled MOCK.

## 1. What the project is

A storyboard-JSON → video pipeline. A validated `Storyboard` (pydantic,
`app/storyboard/models.py`) is compiled per scene into prompts (genre
strategies, `app/video/genres/`) and a backend-neutral Scene IR
(`app/video/scene_spec.py`), routed by capability (`app/video/planning.py`,
`app/video/backends/`), executed on Runway / Veo / Blender / FFmpeg fallback
or as hybrid layers (`app/video/layer_execution.py`), checked for continuity
and validated (`app/video/validation.py`), and concatenated with FFmpeg
(`app/video/composer.py`). `app/workflow/` wraps this in a persisted
plan → approve → execute → review → regenerate workflow with budgets.
Everything is CLI-driven via `python -m app.main …`.

## 2. Providers — what is really implemented

| Provider | Status | Notes |
|---|---|---|
| Runway video (`gen4.5`) | Implemented | image-to-video only; first frame, no reference list. |
| **Grok Imagine Video 1.5** | Implemented **only via Runway** | Runway model id `grok_imagine_1_5`, chosen globally by `RUNWAY_MODEL`. There is **no direct xAI API integration**. |
| **Grok Imagine Image 2** | Implemented via Runway | `IMAGE_PROVIDER=grok`; `/v1/text_to_image`; returns PNG; credits reported after submission only. |
| Stable Diffusion | Implemented (local) | needs torch/diffusers + model download; 75 CLIP-token prompt limit. |
| Veo | Implemented, likely dead | the preview model it targets was shut down per Google docs (see README). Interface supports reference images. |
| Blender | Implemented (local) | deterministic only when Scene IR has explicit geometry/camera/timing. No physics. |
| FFmpeg still-motion | Implemented | local fallback, not generative. |
| OpenAI vision | Optional | validation/annotation suggestions only. |

`RUNWAY_MODEL` is imported as a module constant in `pipeline.py`,
`providers/factory.py`, `workflow/orchestrator.py`, `backends/catalog.py`
(default arg). Per-clip Grok-vs-Gen-4.5 selection therefore needs a small
refactor to thread the model through `create_backend_registry` /
`create_video_provider`; not done yet (see roadmap).

## 3. State found at the start of session 2 (interrupted work)

* Large uncommitted change set (see `git status`): the whole
  `app/studio/` package, `app/workflow/`, backends, Blender adapter,
  references, validation, etc. Last commit is `cb2131d`.
* `app/studio/` (session 1) is a substantial, working UI/API:
  stdlib `ThreadingHTTPServer` + vanilla-JS SPA (`app/studio/web`), SSE events,
  per-project JSON store with atomic writes and locks, storyboard upload +
  validation (original preserved, working copy separate), breakdown edit /
  split / merge / reorder / revert, per-clip backend recommendation + manual
  override + hybrid (only when layers exist), never-substitute rule,
  paid-call confirmation, background single-worker jobs that run the
  **existing WorkflowCoordinator** per clip, versioned generations,
  approve / reject / reopen, downstream flags, resume/cancel, restart
  recovery, master review with sequence playback, compilation via the
  existing composer with a validation report, mock providers (labelled).
  Entry: `python -m app.main studio` (also `python -m app.studio`).
* Evidence on disk: `outputs/studio_dev/projects/` — a 3-clip solar-system
  project rendered with real Blender and compiled; a mock "Rocket boots ad"
  project stopped after clip 1 of 3. Screenshots `outputs/studio_*.png`.
* Not done in session 1: image-first reference stage, README docs for the
  studio, this handoff file, editable generation prompt.
* Test baseline (session 2, Linux container, py3.13 with a
  `from __future__ import annotations` compat shim and torch/diffusers/CLIP
  stubs — the real target is Windows py3.14): **465 passed, 6 failed, 1
  skipped**. The 6 failures are environmental: tests that need pre-existing
  files in `outputs/`, a Windows-only WinGet path test, and one exact
  CLIP-token-count test that my tokenizer stub cannot reproduce.

## 4. Gaps against the brief

1. **Image-first reference stage** — only one uploaded image per clip; no
   generation, versions, prompt editing, approvals, completion state, or
   cross-scene continuity subjects. → session 2 work.
2. Video prompt is shown but not editable (compiled from scene fields).
3. Per-clip Grok model selection (see §2).
4. Studio not documented in README.
5. Minor domain leaks: `build_initial_scene_negative_prompt` special-cases
   sun/moon/earth props; `blender_smoke` is a wastewater demo (opt-in);
   `blender_scene_builder("wastewater_separator")` is lazily registered,
   opt-in only. The default studio path is generic.

## 5. Roadmap (smallest steps)

* [x] Phase 1–2 audit (this file).
* [x] Phase 5 reference stage (see log).
* [x] Tests with 4 unrelated subjects (bakery, ancient Rome, product ad,
      character story).
* [x] E2E (mock providers + real FFmpeg) incl. restart — see log.
* [x] README studio section.
* [ ] **Next, in order:**
  1. Editable video-prompt override per clip (store on `Clip.settings`,
     pass through `EngineRequest`; today the motion prompt is compiled only).
  2. Per-clip Runway model (Gen-4.5 vs Grok Imagine 1.5): thread `model`
     through `create_backend_registry` / `create_video_provider` /
     `WorkflowCoordinator` instead of module-level `RUNWAY_MODEL`.
  3. Pass approved *subject* references to Veo, whose provider interface
     supports reference images (Runway does not).
  4. Blender reference stills as a reference provider for structured clips
     (`reference_pipeline` already renders Blender stills).
  5. Real local verification on Windows: `pytest`, then the studio with a
     Blender-structured storyboard (`storyboards/generic_solar_system_test.json`).

## 6. Progress log

(newest last)

* Session 2 — audit complete; see sections above.
* Session 2 — image-first reference stage implemented.
  - New `app/studio/references.py`: generic slot planning
    (`planned_slots`/`sync_slots`), prompt compilation (reuses
    `build_initial_scene_image_prompt` for first frames; composed from
    storyboard fields for end-state/subject slots), provider availability
    (`mock` | `stable_diffusion` | `grok`, honest labels and cost notes),
    background jobs on the studio's single worker calling the existing
    `generate_scene_image`, uploads, approve/unapprove (first frame →
    `Clip.reference_image`, which invalidates the clip's video approval
    through `mark_clip_changed`), skip, restart recovery, duplicate-request
    and busy-slot guards, prompt-length checks per provider before any
    submission, paid confirmation for Grok.
  - Models: `ReferenceSlot`, `ReferenceVersion`, `Project.reference_slots`
    (old project files load unchanged).
  - API: `GET/POST /api/projects/{id}/references[...]` (prepare, generate,
    PATCH slot, skip, PUT upload, approve, unapprove, image).
  - UI: new **References** tab (gallery per clip, subjects, version strip,
    prompt editor, upload, approve/skip, provider picker with paid
    checkbox); "Next" hint points to references before any clip exists.
  - **Bug fixed (pre-existing):** endpoints that ignore their JSON body
    (reopen, cancel, dismiss-flags, unapprove) left it on the keep-alive
    socket, so the browser's next request was parsed as `{}GET` → 501 and the
    UI silently missed refreshes. `server.py` now drains unread bodies.
  - Tests: `tests/studio/test_references.py` (21), keep-alive regression in
    `test_server.py`, 5 new Node UI tests. Container result: 487 passed,
    same 6 environmental failures; Node UI 22/22.
  - E2E via Playwright + Chrome on the real UI, mock mode, sample
    `storyboards/samples/coral_reef_explainer.json`: create project → upload
    → validate → breakdown → plan 7 references (3 first frames, 1 end state,
    character/location/prop subjects) → generate (MOCK) → edit prompt and
    regenerate (v1 kept) → approve → stage complete → 3 clips generated
    (MOCK Runway, first frame = approved reference) and approved →
    regenerate clip 2 (v1 kept, approval invalidated) → compare → approve →
    **server restart** → state intact → compile with the existing composer
    (**real FFmpeg**): 15.00 s, 1280×720, 24 fps, validation passed.
    Nothing contacted a real provider; Blender was not available there.
  - Working files: `outputs/_claude_transfer/` holds two tarballs used to
    copy the source into the test container; safe to delete.
* Session 2 — first E2E test storyboard added (no generation run):
  `storyboards/samples/wastewater_treatment_basic.json` — 3 scenes (6+6+5 s),
  `video_type: process_explainer` (generic prompt path), no wastewater
  builder. Scenes 1–2 carry explicit Scene IR geometry + timed generic
  actions (flow/follow_path/settle/scale/camera_move); scene 3 is
  prompt-only. Validator: valid (3 expected timing warnings on scene 3).
  Planner: scene_001 → Blender, scene_002 → Blender, scene_003 → Runway
  (alt. Veo). Workflow plan can_execute=True given Blender + Runway secret.
* Session 2 — first real E2E (wastewater, Grok via Runway) completed: 17 s
  final video compiled from 3 approved Grok clips. Lessons turned into
  generic safeguards:
  - `app/studio/lint.py`: warn when a scene's start state copies the previous
    ending but the scenes show different subjects (caused wrong first frames).
    Shown in the storyboard report and on first-frame reference cards; the
    old "start state differs" warning is now info when subjects differ.
  - References: bulk generate = required only (`include_optional` opt-in);
    queued versions cancellable (`POST .../versions/{id}/cancel`, status
    `cancelled`).
  - Clips: `repeat_of_rejected` 409 when inputs equal a rejected version
    (`confirm_repeat` to override); Generate disabled with no executable route.
  - Fixed: production page loaded options for clip 1 while showing the
    next-action clip (stuck "Analysing…").
  - Samples: scene start states rewritten per scene; AI-video variant uses
    the clip texts proven in the run and a photorealistic style.
  - Helper scripts used during the run: scripts/fix_clip2_settling.ps1,
    scripts/fix_clip3_aeration.ps1 (project-specific; safe to delete).
  Still open: editable video prompt in UI; per-clip Runway model; optional
  crossfades; per-clip first-frame mode (reference vs previous clip).
* Session 2 — reference prompt quality:
  - Found: with IMAGE_PROVIDER unset (= stable_diffusion), first-frame
    prompts were fitted to SD's 75-token budget even when sent to Grok
    (setting, style and location dropped), and Grok silently ignored the
    negative prompt (Runway text_to_image has no such field).
  - `app/assets/image_generator.py`: `image_prompt_provider(name)` context
    manager (ContextVar) overrides the provider budget for prompts built in
    that context; unset = previous behaviour. Only the 5 prompt-fitting reads
    use it; provider selection in generate_scene_image is unchanged.
  - `app/studio/references.py`: prompts compiled for the provider chosen on
    the page (`GET .../references?provider=`); `apply_negative_prompt` folds
    exclusions into the prompt as "Avoid: ..." for providers flagged
    `negative_prompt: False`, never exceeding the limit; result recorded in
    `version.settings.negative_prompt_handling`.

## 7. Directive v2 ("physics-aware studio") — status

### Done (session 3)
* Research (2026-11-23): Runway catalog = 69 models (~30 video). No
  account-model listing endpoint exists. Contracts read from
  docs.dev.runwayml.com/openapi.json (image_to_video branches).
* `app/video/providers/runway_models.py`: catalog of 14 video models with
  exact request contracts (prompt max, duration range/enum, ratio vs
  resolution vs auto_ratio vs none, last frame, refs, audio, cost when
  published). status: proven = gen4.5, grok_imagine_1_5; others
  spec_verified (never test-generated). `RUNWAY_ENABLED_MODELS` narrows it.
  `runway.py` derives its old tables from it; Gen-4.5/Grok payloads unchanged.
* `app/video/model_context.py`: `use_runway_model()` ContextVar override;
  every former `RUNWAY_MODEL` read (pipeline, orchestrator, factory, catalog)
  goes through `resolve_runway_model(RUNWAY_MODEL)`. Unset = old behaviour.
* Pipeline: `genre_config.scene_planning.<scene>.video_prompt` = authored
  prompt, sent verbatim (whitespace normalised), validated against the
  model limit, PromptLimitError if too long (`_authored_video_prompt`).
* Studio: `BackendSelection.model_id`; options list per-model compatibility
  (duration/aspect) + plain-language recommendation (`recommend_model`:
  configured default if it fits, else first fitting model, proven first);
  generation runs under `use_runway_model`, model stored in
  `generation.settings.runway_model`; `PUT /clips/{id}/video-prompt`;
  Veo removed from studio options/recommendation/validation.
* Tests: tests/test_runway_models.py, tests/studio/test_models_prompts.py;
  Veo-based studio tests rewritten to Runway models.

### Superseded
The Blender physics plan that stood here is withdrawn: the final master
prompt (session 4) removed Blender from the studio core. See section 8.

## 8. Final master prompt — AI-native studio (session 4, 2026-11-24)

### Research that drove the design
Runway's Image-to-Video Prompting Guide (Gen-4.5) and Gen-4 prompting guide:
the image fixes subject, composition, lighting and style, so the prompt should
describe motion only (subject action, environmental motion, camera motion,
pacing, direction/speed); shape "The camera [motion] as the subject [action]";
order events "X, then Y. Finally Z."; negative phrasing is unsupported and can
produce the opposite result; "Continuous, seamless shot" against cuts; "The
locked-off camera remains perfectly still" for a static camera. The old
pipeline prompt was ~2,000-2,250 characters, re-described the image and
ended with "Avoid: No mud or sludge pouring from the pipe …". That is a
likely cause of the clip-2 "mud from the pipe" result. Director prompts for
the same scenes are ~560-630 characters with no negatives.

### Done
* **Blender out of the core** — `app/studio/legacy.py`:
  `STUDIO_LEGACY_BLENDER` (default off). With the flag off: studio routes are
  runway plus ffmpeg (`studio_backends()`), automatic routing always plans with
  runway (`ClipPlanner.plan` → `run_ai`), `scene_specification`/`layers`/
  deterministic capabilities are stripped before planning
  (`ai_native_planning`, used by `breakdown._settings_planning`), and
  `has_layers` is False. First-frame references are always required,
  manual blender/hybrid are rejected (`invalid_backend` /
  `backend_not_offered`), and the UI shows no Blender guidance. Stored clip
  data is untouched, and the CLI is unchanged.
* **Scene director** — `app/studio/director.py`. `shot_plan()` builds a
  deterministic plan: subjects plus anchors, start, beats, end, camera
  sentence, pacing, style, kept-out exclusions, references, warnings
  (negative phrasing, no action, too many beats). `compose_prompt()` writes a
  motion-first prompt within 1000 characters; low-priority parts are dropped
  whole and listed in `omitted`. `interpret_refinement()` turns a note into
  structured changes (pacing, camera move, or an extra positive beat) and
  refuses negative phrasing. The studio uses it as the default prompt
  (`breakdown.director_prompt` → `planning.video_prompt`) unless the user
  authored one or set `settings.prompt_style="detailed"`. Endpoint:
  `POST /clips/{id}/direction {text|reset}`. No LLM is called.
* **Last frame** — `runway.py` sends `promptImage: [{uri, position:first},
  {uri, position:last}]` for models with `accepts_last_frame`. Other models
  reject before any request, and the last-frame hash is part of the resume
  fingerprint. The pipeline reads `scene_planning.<scene>.last_frame_image`
  (`_planned_last_frame`). In the studio, approving an end_state reference
  sets `Clip.end_frame_image`. `service.end_frame_plan()` decides whether it
  is used (model support, `settings.use_end_frame`), and
  `Generation.end_frame_used` records it. The mock provider mirrors the
  model's keyframe support. Status: spec-verified, **not yet proven with a
  real call**.
* **Frame-quality engine** — `app/studio/quality.py`, using FFmpeg and NumPy
  on 24 sampled frames. Checks: nearly_static, possible_cut, flicker,
  camera_moving (locked shots), exposure, duration_mismatch,
  first_frame_drift, end_state_missed. Each finding has a severity, a
  confidence and a suggestion, plus a one-click refinement. It runs
  automatically after every generation (`Generation.quality`, local and free)
  and again via `POST …/generations/{g}/quality`. **Limits:** these are
  signal-level checks only and do not judge content. An optional vision
  model (`app/assets/vision.py`, OpenAI) exists, but it is NOT wired: it
  could be billable, and the user must opt in.
* **Continuity** — `GET /projects/{id}/continuity` compares the last frame
  of each clip with the first frame of the next shown or approved version:
  continuous, noticeable_change or hard_jump.
* **Audio** — `app/studio/audio.py` plus `Project.audio`
  (music/voiceover `AudioAsset`, settings). Endpoints: `PUT/DELETE
  /audio/{music|voiceover}`, `PATCH /audio`. At compile time, music loops to
  the timeline and fades out, the voiceover gets an offset, the music is
  ducked under the voiceover (sidechaincompress), clip audio is kept or
  removed, and loudness is measured and gained to −16 LUFS with a −1.5 dBTP
  limiter. The picture is stream-copied. The validation checks are
  audio_track and loudness (±2 LU). `CompilationRecord.audio_inputs`
  snapshots the inputs, verified by sha256.
* **UI** — six stages: Projects, Storyboard (+ Clip breakdown), Visual
  development, Production, Review (+ Whole sequence), Final video.
  * Production has the Shot plan with direction buttons and a free-text
    note, Frames (first frame plus end-frame use), Model (Automatic plus the
    model table), Generate with a pre-flight checklist, and a collapsed
    Advanced section (exact prompt, prompt style, settings).
  * Review shows the automatic checks with one-click fixes.
  * Whole sequence has the measured continuity at each cut.
  * Final video has the Sound card.
* **Tests (mock):**
  * New: tests/studio/test_director.py, test_quality.py; audio tests in
    test_compilation.py; the end-frame test in test_references.py; keyframe
    tests in test_runway_provider.py; 4 new Node UI tests.
  * Updated: test_backends.py (AI-native default; Blender tests now run
    under the legacy flag) and test_lifecycle.py (the motion prompt follows
    the action, not the visual description).

### Not done / next
1. **Real verification** (needs the user's approval for paid calls): one
   Gen-4.5 or Grok clip with the director prompt, compared against the old
   prompt on the same reference. One keyframe model (e.g.
   `kling3.0_standard` or `seedance2_fast`) with first and last frame, to
   move it from spec-verified to proven. Subjects named in the brief
   (wastewater, nature, product, cinematic, scientific) are covered only by
   mock E2E so far.
2. Reference images (`max_reference_images`, Kling O3 / Kling 4) are not
   sent. The request schema for references was not verified, so they stay
   off.
3. The optional vision-model review stays unwired by design (billable). Add
   it only as an explicit button with a cost note.
4. Model-specific extras (seed, native audio toggle) are not exposed yet.
5. Crossfade transitions: hard cuts only, as the brief allows.
6. Run the Windows Python 3.14 suite on the user's machine (the container
   runs 3.13 with a compat shim).

### Files changed in session 4
* New: app/studio/legacy.py, director.py, quality.py, audio.py,
  tests/studio/test_director.py, tests/studio/test_quality.py.
* Modified:
  * Studio: app/studio/breakdown.py, clip_planning.py, service.py,
    models.py, references.py, lifecycle.py, views.py, server.py,
    compilation.py, mock_providers.py.
  * Web: app/studio/web/js/views.js, app.js, api.js, styles.css, and
    tests/ui.test.mjs.
  * Pipeline and provider: app/video/providers/runway.py,
    app/video/pipeline.py.
  * Tests: tests/test_runway_provider.py, tests/studio/test_backends.py,
    test_references.py, test_lifecycle.py, test_compilation.py.
  * Docs: README.md, IMPLEMENTATION_HANDOFF.md.

### Resume commands
```powershell
cd D:\IOOLabs\Ai_dev\ai-video-pipeline
.\.venv\Scripts\Activate.ps1
pytest tests\studio -q
pytest tests\test_runway_provider.py tests\test_runway_models.py -q
node --test app\studio\web\tests\ui.test.mjs
python -m app.main studio --mock-providers --home outputs\studio_dev
python -m app.main studio            # real providers; paid calls ask first
```

### Session 4b (2026-11-25): grease interceptor, keyframe workflow
* User's first Grok test (single reference = full-state diagram) moved water
  correctly but the story made no sense: the tanks were already full. Fix:
  7 keyframes built deterministically from the user's diagram
  (`storyboards/samples/grease_keyframes/k0..k6`, pixel-identical structure:
  empty → tank 1 dirty → tank 2 dirty → sludge → FOG rises → tank 2 clears
  → tank 3 clean). `grease_interceptor_keyframes.json` has 6 clips × 6 s;
  each clip uses keyframe N as its first frame and N+1 as its end frame.
  The end frame only applies on keyframe models (Kling 3.0 Standard
  recommended).
* `runway_models.py`: `audio_switch` field (verified in the OpenAPI schema
  for kling3.0_standard and seedance2_fast, whose `audio` defaults to true).
  `runway.py` sends `audio: false` for those models: silent clip, no-audio
  price (Kling 9 cr/s instead of 13). Costs are recorded per model.
* Mock E2E: every clip received both of its keyframes, the chain is
  continuous, and the compile passes. Real Kling keyframe generation is
  still unproven.
