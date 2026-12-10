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
  - Helper scripts used during the run (fix_clip2_settling.ps1,
    fix_clip3_aeration.ps1) were removed in session 5; they are in git
    history (commit ee30fbf).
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


## 9. Session 5 (2026-11-26): cleanup, research, keyframe product

### Commit
`ee30fbf Usage_1_check` on `feature/genre-aware-prompt-engine` (not pushed):
the state before this session's cleanup. Committed from the Linux bridge
with `core.autocrlf=input`, because the repo stores LF and the Windows
working copy has CRLF. Everything below is uncommitted.

### Cleanup (nothing in use removed)
* Repo: builder_search.txt, builder_structure.txt, solar_plan_output.txt,
  solar_storyboard.txt (debug dumps); three storyboards/*.preflight-backup*;
  scripts/fix_clip2_settling.ps1, fix_clip3_aeration.ps1,
  generate_initial_image.py (hard-coded lunar demo, duplicated by
  `--generate-initial-image-only`); the superseded grease single-image
  sample; empty app/audio/ package; __pycache__, .pytest_cache;
  _backup_session4/ and Claude outputs/ (scratch).
* outputs/ (with the user's approval, "debug leftovers only"): Blender
  smoke and probe folders, 11 old CLI run_* folders, scene_* working files,
  test videos, transfers, mock studios, screenshots. **Kept**: outputs/studio
  (projects), 17 final_video_*.mp4, wastewater_approved_refs,
  asset_registry.json (live), workflows/ and first_production/ (CLI records).
* Four tests that read old files from outputs/ (test_continuity,
  test_final_video, test_scene2_video, test_video_pipeline) now build their
  own inputs in tmp_path and pass anywhere.

### Read-through (static analysis of all 45k lines plus targeted reading)
* No syntax errors or undefined names. Five unused imports were removed.
  Sixteen B023 loop-closure warnings are false positives (the closures run
  synchronously in the same iteration). The F821 `StudioHandler` is a string
  annotation for a class defined inside the server function.
* No orphan modules except the empty app/audio (removed).
  blender_scene_builder.py runs inside Blender. blender_smoke.py is a
  documented, tested legacy tool, so it was kept.
* Known subject-specific code, left as is: `image_generator.py`
  special-cases storyboards whose props are named Sun, Moon and Earth (tests
  rely on it), and `app/video/demos/wastewater_separator.py` is the legacy
  Blender demo.

### Research → design
* Modern video models are latent diffusion transformers: video is
  compressed to a latent, cut into spacetime patches and denoised with text,
  image and keyframe conditioning; Veo 3 also denoises audio jointly.
* The polished "Instagram" AI videos use a two-step workflow:
  1. An image editor (Nano Banana and similar) makes consistent start and
     end keyframes.
  2. A start-and-end-frame video model (Kling and similar) animates
     between them.
* Runway now hosts 74 models, including Veo 3.1 and 3.1 Fast (first and last
  keyframes, 4/6/8 s, audio on by default) and many image editors. Grok
  Imagine Image 2 has `edit: true` plus `referenceImages` (up to 3), ratio
  1280:720.

### Built (all generic, mock-tested)
* **Edit-based end keyframes**:
  * `runway_image_provider.generate_image(edit_from=)` sends the base image
    as `referenceImages` with `edit: true`. Metadata records the path and
    sha256, never the data.
  * `image_generator.generate_scene_image(edit_from=)` uses Grok edit mode,
    or Stable Diffusion img2img.
  * `references.py`:
    * `edit_base()` and `edit_instruction()`: an end_state slot whose clip
      has an approved first frame is generated as a positive edit of it,
      with no "Avoid" list.
    * The version records `settings.edit_from`, and the run checks that the
      base sha256 hasn't changed.
    * The mock writes a tinted copy (`write_mock_edit`).
* **End keyframe for every clip whose state changes**: `_needs_end_state`
  no longer requires 6 s or more.
* **Chaining**: `ReferenceManager.use_previous_end_frame()` and
  `POST …/references/{slot}/use-previous-end-frame` copy the previous
  clip's approved end keyframe as a new first-frame version (source
  "chained"), which the user then approves. The view exposes `can_chain` and
  `edits_first_frame`.
* **Automatic model choice with keyframes**: `recommend_model()` picks a
  model that accepts a last frame when both keyframes are approved. It uses
  the default if that model can; otherwise proven models first, then the
  cheapest known price. The reason is given in words. It never changes a
  manual selection.
* **Veo 3.1 / 3.1 Fast** are in the registry as `opt_in` (shown only when
  named in RUNWAY_ENABLED_MODELS), with `audio_switch` set (sent silent).
* **UI**:
  * Visual development: "Generate from first frame", "Use previous clip's
    end keyframe", the "Edited from" fact, and a "feeds last frame" chip.
  * Notes explain the keyframe workflow.
* **README**: opens with the studio quick start and workflow; the CLI
  pipeline follows as "advanced". `.env.example` documents the studio
  settings.

### Tests
* Full suite before the features (after cleanup): 540 passed, 2 failed.
  Both failures are container-only: a WinGet path test that fakes Windows,
  and a tokenizer-stub count of 76 vs 75.
* New tests:
  * test_references: edit keyframe, chain, keyframe recommendation.
  * test_runway_models: Veo opt-in and contract.
  * test_runway_image_provider: edit payload.
  * One new Node UI test (29 in total).

### Not done / next
1. Real runs, which need approval for credits:
   * a Grok edit keyframe (about $0.04);
   * a Kling first-to-last clip (about 54 credits for 6 s).
2. More image editors (Nano Banana 2, Seedream) as selectable keyframe
   providers. Their schemas are verified above (referenceImages up to 14 or
   10), but they're not wired yet.
3. Grok Imagine Video 1.5 reference images and Kling 4.0 multi-shot prompts
   aren't used yet.

### Resume
```powershell
cd D:\IOOLabs\Ai_dev\ai-video-pipeline
.\.venv\Scripts\Activate.ps1
pytest -q
node --test app\studio\web\tests\ui.test.mjs
python -m app.main studio --mock-providers --home outputs\studio_dev
```

## 10. Session 5b (2026-11-26): real grease-interceptor run, fixes, ending clips

### Real run ("Grease interceptor v2", proj_fcddbb2372, Kling 3.0 Standard)
* Clips 1–6 were generated for real and approved: clip 1 v1, clip 2 v4,
  clip 3 v3, clip 4 v2, clip 5 v1 and clip 6 v1. Kling first+last-keyframe
  generation is now marked "proven" in `runway_models.py` (54 credits for a
  silent 6 s clip).
* Clip 3 v2 failed with an uncertain submission
  (`…/gen_3345f60967/…/scene_001.runway-task.json`). Check the Runway task
  history around 22:22 IST on 2026-11-25 for a charge.

### What the runs taught (applied)
* Change one thing per clip. A large change between keyframes made Kling
  drain and refill the tank.
* Speckled textures read as sand, and "droplets" turned into pebbles: say
  "oil film". The model amplifies diagram artifacts such as blue lines and
  yellow residue, so remove them from the keyframes.
* Name exactly where a flow starts, and show it in the first frame. A
  stream that has just started (`--first-frame 2=…clip2_first_transfer_starts.png`)
  fixed the "wrong tee" problem.
* Subject continuity anchors are no longer added to video prompts: they
  re-described the end state and made oil appear early (`director.py`).
* `quality.py` gained `busiest_region_motion` (6×8 grid) and
  `net_region_change`. "Nearly static" now needs all three metrics below
  threshold, so a local change in a still diagram is no longer flagged.

### Final check of the 6 approved clips
Only the intended regions change (other tanks 1.1–1.4; structure and labels
0.5–1.0). Start and end frames are within 1.9–2.6 of the keyframes, and the
junctions within 1.0–1.4. Two steps of the brief were not shown: the skimmer
moving oil into the oil box, and water leaving the outlet. Those two get
their own clips (below).

### Ending clips 7 and 8 (built, not generated)
* `storyboards/samples/grease_interceptor_keyframes.json` has scene_007
  (skimmer → oil collection box) and scene_008 (clean water out of the outlet
  tee). Scenes 1–6 are unchanged.
* New keyframes are `grease_keyframes/k7_oil_skimmed.png` (thinner FOG layer,
  oil in the box) and `k8_clean_water_outflow.png` (k7 plus an outflow
  stream; the drawn outflow arrow is removed). Each differs from the
  previous keyframe only in that region.
* `StudioService.append_scenes()` adds the storyboard's scenes that a
  project lacks as new clips at the end. Existing clips, generations and
  approvals are untouched, the previous original storyboard is kept as
  `original.superseded-*.json`, and nothing is saved if the result is
  inconsistent.
* `scripts/update_keyframe_project.py --append [--model ID]` uses it. It
  skips the optional subject slots of the new clips. Tested end to end on a
  copy, and with `test_append_scenes_keeps_generated_clips_and_adds_new_ones`.
* Known pre-existing failure, also at commit ee30fbf:
  `tests/test_genre_strategies.py::test_interaction_context_resolves_handover_and_stationary_participant`
  (SD prompt is 76 tokens against a limit of 75 with the container's
  tokenizer stub).

## 11. Session 5c (2026-12-02): grease interceptor v3 story

### Review of the 8-clip final video (comp_1ca9b96621)
* Tank 1 stayed full the whole time. The brief wants it to drain into
  tank 2.
* The FOG layer ended at the second transfer tee, leaving a gap between the
  pipe and the wall.
* The skimmer belt and the screw pump never moved, and the FOG layer never
  left. Kling deprioritises small secondary mechanisms.
* Tank 3 filled with clean water while tank 2 was still oily, and the fill
  started from the curved arrow drawn near the outlet, not from the tee.
* The "Clean Water" label appeared on an empty tank. Labels drawn on
  liquids get animated, so they are removed from the keyframes.

### v3 plan (same project; clip 1 is unchanged and stays approved)
1. The inlet fills tank 1 (existing approved clip).
2. Tank 1 drains through the first transfer tee into tank 2. The first frame
   shows the stream starting (`grease_keyframes_extra/clip2_first_transfer_starts.png`).
3. Sludge sinks into the V-bottom and hopper while oil rises into a FOG
   layer across the full width.
4. The screw pump turns and draws the sludge out. The hopper empties, sludge
   is visible in the screw, and the water turns greenish brown.
5. The skimmer belt carries the oil, as a yellow coating, into the oil box.
   The FOG layer disappears and the water turns blue-green.
6. Clean water fills tank 3 from the second transfer tee. The first frame
   shows the stream starting (`grease_keyframes_extra/clip6_first_transfer_starts.png`).
7. Clean water flows out of the outlet tee.
8. Tank 1 refills from the inlet while the outflow continues, so all three
   tanks end full.

* Files:
  * `storyboards/samples/grease_interceptor_v3.json`: scene_001 is
    identical to the earlier storyboard. Actions avoid ";" because the
    director turns it into "Then …", which would sequence events that
    should happen together.
  * `storyboards/samples/grease_keyframes_v3/` holds k0–k8. k0 and k1 are
    byte copies of the approved ones.
* Model choice: Kling 3.0 Standard for the fluid clips (proven, faithful to
  keyframes). Veo 3.1 Fast for clips 4 and 5, where the mechanism itself
  is the subject; reviews report stronger prompt adherence on complex
  scenes. It is opt-in through `RUNWAY_ENABLED_MODELS` in `.env` and not
  yet proven here, so if it fails, retry those two clips on Kling.
* `scripts/update_keyframe_project.py` gained `--clip-model N=MODEL`.
* Generation gate (`views.generation_gate`, `rules.js generateState`): a clip
  with its own approved first-frame image can now be generated before the
  earlier clips are approved, because it does not use their output. Clips
  without one still wait for the previous clip, whose last frame they use.
  Compiling still needs every clip approved. Tests:
  `test_clip_with_its_own_first_frame_can_generate_before_earlier_clips`,
  plus a UI test.
* Veo 3.1 Fast, first run here (2026-12-02, clips 4 and 5, 60 credits each):
  both clips start and end on the keyframes (0.998), but in between Veo
  invented objects in the technical diagram. In clip 4 it drew a second pump
  with a motor and a large screw inside tanks 2 and 3. In clip 5 it added
  black arrows and text on the belt, and the oil sank through the water.
  Both were rejected. For locked technical cutaways, Kling 3.0 is the right
  model: it stays faithful to the keyframes, and the keyframes now carry
  the mechanical evidence (sludge in the screw, oil on the belt).
* Review of v3 (all on Kling, 2026-12-02):
  * Clips 1, 3, 4, 5, 7 and 8 follow the script: in clip 4 the sludge drains
    into the hopper and on into the screw; in clip 5 the oil climbs the belt,
    fills the box and the layer thins away. Junction jumps are 1.1–1.7.
  * Clip 2 drained tank 1 (0–2.5 s) before tank 2 filled (3–6 s).
  * In clip 6 the transfer stream stopped at 4.5 s while tank 3 was still
    filling.
  * Both actions were rewritten as single sentences, because the director
    turns a second sentence into "Then …".

## 12. Session 6 (2026-12-03): cast references (character consistency)

The client's complaint about their earlier AI clips was that "the dress and
appearance keep changing, and all the characters look the same". Keyframes
were drawn from text alone, so every image re-invented each person.

* `app/studio/cast.py`, a generic module: approved subject images
  (characters and locations) are attached to every keyframe of the clips that
  name that subject (`character_ids`, `location_id`).
  * Characters come first, then the location, up to 3 references (the Runway
    limit). An end keyframe that is edited from the first frame keeps one
    place for `@start`.
  * The prompt is prefixed with one sentence naming each reference.
  * An image that changed after approval is refused, not silently used.
* Character variants: `Character.reference_character_id` (optional
  storyboard field). The variant's sheet (the same person in PPE, for
  example) is generated from the approved base image.
* Subject slots are now planned for every character and location used by
  at least one clip, plus the base of any variant; props still need 2 uses.
  Variants that share a name are labelled with their role.
* Image provider `gen4_image` (Runway Gen-4 Image, 1080p, 8 credits) sends
  tagged references (`@tag`). Grok sends untagged references and names them
  by position. Stable Diffusion ignores them. Set `IMAGE_PROVIDER=gen4_image`.
* Reference data URIs over 5 MiB are re-encoded as JPEG.
* Kling 3.0 Pro (1080p): priced at 12 credits/s and sent silent.
* UI: the reference card lists "Cast references attached". A warning names
  subjects that aren't approved yet.
* Tests: `tests/studio/test_cast.py` (7).
* First project: `storyboards/cargill/cargill_visitor_scenarios.json`, with
  5 animated scenarios as 10 shots (56 s), 6 characters including 2 PPE
  variants, and 4 locations. The client's Rahul image is in
  `storyboards/cargill/refs/`.

### Session 6b: reference prompts lead with the style

- Character, location and scene reference prompts now put the project's visual style first. Image models weight the start of a prompt most. When the style came last, Gen-4 dropped it while fitting to 1000 characters and drew photoreal people.
- Character sheets order the parts as: style, header, build, face, clothing, hair, distinctive features, eyes, wardrobe anchor. Clothing now survives the fit.
- `_fit(parts, provider, room)` takes the space to reserve explicitly:
  - `SUBJECT_SENTENCE_ROOM = 180` for the "same person as @base" sentence on variant sheets;
  - `CAST_SENTENCE_ROOM = 320` for keyframes.
- The Cargill storyboard has a shorter 3D style, fit builds and "photograph, overweight, chubby" in its negative prompts.
