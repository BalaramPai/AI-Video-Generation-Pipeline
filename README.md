# AI Video Studio

Turn a storyboard into a finished video with hosted AI video models. The
studio plans each clip, builds consistent **keyframes** (the first and last
frame of every shot), animates between them with the model that fits, checks
the result frame by frame, and compiles the final video with sound. It works
for any subject: explainers, products, nature, cinematic or scientific
content.

## Quick start: the production studio

```powershell
pip install -r requirements.txt
copy .env.example .env          # then put your Runway key in RUNWAYML_API_SECRET
python -m app.main studio        # opens on http://127.0.0.1:8765
```

Try it without spending anything first:
`python -m app.main studio --mock-providers` simulates every provider and
labels all output MOCK.

How a video is made (the same start-and-end-frame workflow used for most
polished AI video):

1. **Storyboard** — upload a storyboard JSON (samples in `storyboards/samples/`).
2. **Visual development** — approve a first frame for clip 1 (generate or
   upload one). Generate each clip's **end keyframe**: it is made by *editing*
   the approved first frame, so layout, labels and style stay identical. Start
   the next clip from that end keyframe with one click, so clips join exactly.
3. **Production** — each clip animates from its first to its end keyframe.
   *Automatic* picks a model that can use both frames (Kling, Seedance, Veo,
   MiniMax) and explains why; every paid request shows a checklist and needs
   your confirmation.
4. **Review** — automatic frame checks (freezes, cuts, flicker, drift from the
   keyframes) with one-click fixes; you approve or regenerate.
5. **Final video** — add music or a voiceover, then compile and download.

To set up a project from your own keyframe images in one step (no uploads by
hand): `python scripts/create_keyframe_project.py --help`.

The rest of this README documents the underlying command-line pipeline,
which the studio builds on.

# Command-line pipeline (advanced)

The CLI takes a storyboard JSON, generates scene images with Stable
Diffusion or Runway's Grok Imagine Image 2, animates them with a selectable
video model, preserves visual continuity between scenes, and joins the
generated clips into one MP4.

## Setup

1. Install the dependencies:

   ```powershell
   pip install -r requirements.txt
   ```

2. Copy `.env.example` to `.env`.

3. Add your Runway API secret to `.env`:

   ```text
   RUNWAYML_API_SECRET=your_runway_api_secret
   ```

   The secret is sent only to Runway's API and must not be committed.

   To use Grok Imagine Image 2 for the initial image, set
   `IMAGE_PROVIDER=grok`. `IMAGE_PROVIDER=stable_diffusion` remains the
   default and local fallback. Before a Grok image request, the CLI displays
   the exact prompt and output path and requires typing `APPROVE PAID IMAGE`;
   declining or missing this approval stops before the Runway request. The
   API task response records estimated and final credit costs. The public
   pricing guide does not state this model's base image price.

   Later scenes use the previous clip's extracted ending frame directly by
   default. To use the existing Stable Diffusion img2img continuity path
   instead, set `CONTINUITY_IMAGE_MODE=img2img`; its denoise strength
   defaults to `0.30` and can be varied between `0.0` and `1.0`:

   ```text
   CONTINUITY_IMAGE_MODE=img2img
   IMAGE_TO_IMAGE_STRENGTH=0.30
   ```

4. Choose the provider and model in `.env`:

   ```text
   VIDEO_PROVIDER=runway
   RUNWAY_MODEL=gen4.5
   RUNWAY_POLL_INTERVAL_SECONDS=5
   RUNWAY_TIMEOUT_SECONDS=900
   ```

   To use Grok Imagine Video 1.5 through Runway instead, set
   `RUNWAY_MODEL=grok_imagine_1_5`. These are Runway API model IDs; no code
   changes are needed to switch between them. Both use the same Runway secret.
   `IMAGE_PROVIDER` selects only the initial-image generator; it does not
   change `VIDEO_PROVIDER`, `RUNWAY_MODEL`, or video-generation behavior.

## Generate a real video

Run from the project directory and provide a storyboard JSON file:

```powershell
python -m app.main path\to\storyboard.json
```

To paste JSON interactively instead, run without a path, press Enter at the
file-path prompt, paste the complete JSON, then enter `END` on its own line:

```powershell
python -m app.main
```

For scripts or another application, JSON can be piped through standard input:

```powershell
Get-Content -Raw path\to\storyboard.json | python -m app.main -
```

The input is parsed and validated as a storyboard; this pipeline does not call
Ollama or create, repair, or redistribute the storyboard. Scene durations must
sum to the project duration, and each generated scene must be at most 10
seconds. The provider validates its own model-specific duration limits before
making requests. Scene images, scene videos, continuity frames, a copy of the
validated storyboard, and the final MP4 are written to `outputs/` by default.
Use `--output-dir path\to\output` to select another output directory.
Add `--review-images` to pause before each new video request and inspect the
image that will be used as that scene's first frame. Declining stops without
submitting that scene's video request. When resuming an existing Runway task,
the review pause is skipped because Runway restores the input image saved with
the submitted task.

To continue a run after completed scenes, pass its existing directory with
`--resume-run-dir path\to\run_directory`. The pipeline verifies the saved
storyboard snapshot, provider/model, contiguous completed-scene records, clip
hashes, and normalized timing, then starts at the first uncompleted scene
without regenerating the completed prefix. A matching video-prompt file left
by an interrupted manifest write is preserved; other partial artifacts for
the next scene cause resume to stop rather than overwrite evidence. This
option cannot be combined with `--run-id` or image-import options.

Use `--preflight` to validate storyboard references, scene durations, and
continuity, then compile the actual image and motion prompts for every scene
without generating images or videos:

```powershell
python -m app.main path\to\storyboard.json --preflight --show-image-prompt
```

Preflight reports all prompt-limit failures together, including scene IDs,
measured lengths, limits, and required fields contributing to overflow. Normal
generation runs the same preflight before creating scene assets and then uses
the compiled prompts, so an invalid later-scene prompt cannot trigger earlier
paid generation requests.

Image prompts use the selected image provider's limit: Stable Diffusion uses
its 75 CLIP-token budget, while Grok Imagine Image 2 uses Runway's 2,500
UTF-16-code-unit maximum. Grok's output ratio is selected to match the
storyboard aspect ratio using the API's 1K resolution options. Ratios without
a sufficiently close API image size are rejected during local preflight.

For example, set `IMAGE_PROVIDER=grok` in `.env`, inspect the compiled prompt
locally, then start the normal interactive generation flow:

```powershell
python -m app.main storyboards\your_storyboard.json --preflight --show-image-prompt
python -m app.main storyboards\your_storyboard.json --review-images
```

The second command asks for `APPROVE PAID IMAGE` before the Runway image
request. Machine Animation also retains its separate post-generation image
review before any video request.

To generate just one initial reference image and exit without starting any
video generation, use the dedicated image-only mode:

```powershell
python -m app.main storyboards\your_storyboard.json --generate-initial-image-only
```

To register an already-approved external JPEG without making an image
generation API request, create a separate, unique import run:

```powershell
python -m app.main storyboards\your_storyboard.json --import-initial-image app\assets\references\initial.jpg
```

The import validates the JPEG extension and file contents, verifies its
dimensions against the storyboard aspect ratio, calculates SHA-256, preserves
the source, and records the external provider and approval provenance in the
run manifest. It copies the image as `scene_001.jpg`; it does not convert or
rename the image to PNG. To use that registered image in a separate video run,
pass the import run directory:

```powershell
python -m app.main storyboards\your_storyboard.json --initial-image-run-dir outputs\run_<import-id> --review-images
```

The pipeline validates that the import is successful and approved for the
same storyboard, verifies the image hash again, and copies the JPEG into the
new video run as scene 001's first frame. The normal scene review and paid
video-generation safeguards remain active; scenes after scene 001 continue to
use the existing previous-scene continuity workflow.

This mode requires `IMAGE_PROVIDER=grok`, shows the exact prompt, model,
resolution, quality, output count, and available cost information before
asking for `APPROVE PAID IMAGE`. The public pricing guide does not publish a
pre-submit base price for Grok Imagine Image 2; Runway returns its estimate
after task submission. The image, prompt, and task/cost metadata are preserved
in a unique run directory, and the command exits after printing the image
path. It does not generate later-scene images or submit video requests.

If image-task polling is interrupted or times out after Runway has returned a
task ID, recover that existing task without submitting another generation
request:

```powershell
python -m app.main --recover-image-task <task-id> --run-dir outputs\run_<run-id>
```

Recovery verifies that the task ID is recorded in the run manifest, makes a
single authenticated `GET /v1/tasks/{id}`, and downloads and validates the
image only when the provider reports `SUCCEEDED`. `RUNNING` and `PENDING`
statuses are recorded and reported without resubmission; provider failures
and available estimated/final costs are also preserved in the run evidence.

## Genre-aware prompt strategies

The storyboard may optionally specify a top-level `video_type` to select how
its existing structured content is prioritized when compiling prompts:

```json
{
  "video_type": "machine_animation",
  "genre_config": {
    "color_palette": ["steel gray", "copper"]
  },
  "project": {
    "title": "How a mechanism works",
    "description": "A concise mechanical explainer.",
    "duration_seconds": 5,
    "aspect_ratio": "16:9",
    "visual_style": "Clean technical animation"
  }
}
```

Registered strategies are `motion_graphics`, `avatar_explainer`,
`multi_character_interaction`, `machine_animation`, and `cartoon`. Common
names such as `Motion Graphics`, `Avatar Based`, `Interaction Based`,
`Machine Based Virtual Animation`, and `Cartoons` are normalized to their
canonical values. Any other nonblank `video_type` is accepted as a
user-defined genre and uses the shared generic prompt path; it does not need a
subject-specific Python strategy. If `video_type` is omitted, the existing
legacy prompt builders remain in use.

Each genre strategy only prepares prompts; the shared image/video generation,
provider, continuity, and FFmpeg pipeline remains responsible for execution.
The common context separates assets assigned to the current scene from
storyboard-referenced assets reused across scenes. Strategies select different
essential image sections and motion-context priorities for graphic layout,
presenter identity, participant interactions, complete machine systems, and
cartoon character/style continuity. Machine motion prompts include the stable
location geometry and names of props assigned anywhere in the storyboard,
while their active-component details come from the current scene. Unassigned
catalog props are excluded. The optional `genre_config.color_palette` (or
`palette`) value is included when provided; other unspecified details are not
invented.

Image prompts use the selected provider's documented limit: the existing
Stable Diffusion tokenizer and 75-token budget, or Grok's 2,500 UTF-16
code-unit maximum.
Genre-specific essential composition sections are never silently dropped; if
they do not fit, preflight reports the scene and overflow. Motion prompts use
the existing Runway UTF-16 counting convention and are capped at 1,000 code
units for genre-aware storyboards, including when a selected model supports a
higher legacy limit. Lower-priority context is omitted as whole sections, and
preflight diagnostics record the genre, scene, selected and omitted prompt
sections, final length, and whether optimization was needed.

An optional specialized genre strategy can be added by implementing a
`GenreStrategy` with its own image and motion priorities and registering its
canonical identifier and aliases. The shared prompt fitters and generation
engine remain common; new subjects do not require new strategies or builders.

Runway task IDs and the submitted first-frame image are saved beside each
scene video while generation is pending. A submission marker is written
before the request; if the connection fails before a task ID is received, the
CLI blocks resubmission until you check Runway task history and resolve the
marker. If polling times out or you interrupt the CLI, rerunning with the same
scene output path and identical request fingerprint lets the Runway provider
poll the saved task instead of submitting another paid request. If the model,
prompt, duration, or aspect ratio changed, the provider refuses to reuse that
task; inspect the remote task before manually removing its
`scene_NNN.runway-task.json` state file and matching
`scene_NNN.runway-input.*` snapshot. The run-level `--resume-run-dir` option
is for clean scene boundaries and deliberately refuses partial evidence for
the next scene, including a pending task sidecar. Successful diagnostics
record the task ID, status and request parameters. When Runway returns them,
the manifest records estimated and final video costs in credits; it leaves
either field null when that cost is unavailable. The submission estimate is
also retained with the resumable task state.

## Scene planning, backend routing, and references

Use `--plan-only` to inspect the structured requirements and available backend
route for every scene without generating media or calling a provider:

```powershell
python -m app.main path\to\storyboard.json --plan-only
python -m app.main path\to\storyboard.json --plan-only --scene-backend scene_002=veo
```

The planner derives scene objectives, geometry and motion requirements,
continuity, and storyboard references. Optional per-scene planning data lives
under `genre_config.scene_planning`, keyed by scene ID; it can declare
`required_capabilities`, `geometry_requirements`, `motion_requirements`,
`reference_requirements`, `backend`, and named `capability_groups`. Use
`--scene-backend SCENE_ID=BACKEND_ID` to override a route; repeat the option
for multiple scenes. The pipeline routes each scene independently and can
mix `runway`, `veo`, `ffmpeg`, and Blender scenes in one composition.

Capability groups expose additional compatible routes for inspection, but do
not by themselves define executable layer media or composition. A workflow
using multiple backends within one scene must declare those components as
`scene_specification.layers`; preflight blocks capability-group-only composite
plans rather than letting them fail after execution begins.

The ordinary video run currently uses the configured `IMAGE_PROVIDER` for its
initial generated frame. Per-scene image backend selection is available in the
separate scene-reference preparation flow through `reference_backend` or
`--reference-backend`; that flow checks the image backend capability catalog.
Continuity img2img currently uses Stable Diffusion, while direct predecessor
frame reuse makes no image-generation request.

Automatic deterministic Blender routing is deliberately conservative. It is
selected only when the compiled Scene IR is ready and explicitly specifies
renderable entity shapes, positions and dimensions, a camera position and
target, and timed actions when actions are present. Timed `follow_path` actions
and explicit `camera_move`/`camera_focus` actions are translated to Blender
keyframes. Free-text camera movement instead requires a backend with
`camera.prompted_motion` (Runway/Veo); this is prompt-based, not deterministic.
If a scene combines precise 3D requirements with unstructured camera motion,
preflight reports that no backend satisfies the combined requirements rather
than silently dropping either one. An explicit CLI or storyboard backend
choice takes precedence. Plans expose the selected backend, required
capabilities, selection rationale, alternatives, unsupported requirements,
and any available cost estimate.

### Hybrid per-scene layers

A scene can also declare multiple independent layers in its
`scene_specification.layers` array. The current executor supports exactly one
`base` plus zero or more `overlay` layers: the base can be Runway or Veo video,
or local video/image media; overlays can be Blender transparent animations or
local video/image graphics. The planner selects each layer's backend from its
capabilities and the layer's entity/action references, and an optional layer
`backend_id` pins that route. A generated Runway/Veo base can therefore be
combined with a deterministic Blender geometry overlay when both routes meet
their declared capabilities. Each route records its reason and alternatives.
Existing scenes without `layers` keep the single-backend execution path.

For example, the following layer definitions can be added to a scene
specification that also declares the `GEAR` entity and the timed
`rotate-gear` action:

```json
{
  "layers": [
    {
      "layer_id": "base-video",
      "layer_type": "video",
      "role": "base",
      "backend_id": "runway",
      "generation_requirements": {
        "prompt": "A clean, neutral product demonstration."
      }
    },
    {
      "layer_id": "gear-overlay",
      "layer_type": "animation",
      "role": "overlay",
      "backend_id": "blender",
      "dependencies": ["base-video"],
      "entity_ids": ["GEAR"],
      "action_ids": ["rotate-gear"],
      "start_time_seconds": 1.0,
      "end_time_seconds": 4.5,
      "z_order": 1,
      "position": [0.05, 0.05],
      "scale": [0.4, 0.4],
      "opacity": 1.0
    }
  ]
}
```

Layer IDs and dependencies are validated before execution. Layer artifacts,
provider task IDs, reported costs, fingerprints, attempts, and failures are
recorded in the run manifest; matching completed layer artifacts and a
verified composite are reused on resume. FFmpeg composites overlays in
`z_order`, applies their timing, position, scale and opacity, normalizes the
scene to its requested duration/resolution/frame rate, and preserves base
audio when present. The resulting composite is the scene clip passed to the
existing continuity, validation, and final-video composition steps.

`workflow plan` and `workflow run --dry-run` report planned layer routes and
reject unavailable or unsupported combinations without generating media. A
local-only scene can use a `source_uri` on its base layer and local overlay
media without hosted provider calls. If a layer uses Runway or Veo, execution
still requires the workflow's provider-call authorization and the usual
generation approvals. The current executor intentionally supports only the
`base` and `overlay` roles; automatic subject tracking and scene-aware
occlusion are not implemented.

Blender is optional and is discovered on `PATH` or through
`BLENDER_EXECUTABLE`. Check availability without loading a storyboard:

```powershell
python -m app.main --check-blender
```

The offline scene compiler now adds a backend-neutral scene specification to
each scene plan. It carries storyboard-declared characters, props, environment,
camera, continuity states, candidate actions, and dependencies. Its deterministic
verb/entity matching is deliberately conservative: missing targets, unknown
actions, and unspecified timing remain review findings rather than guessed
geometry or keyframes.

Generic Blender execution still requires enough explicit spatial information
to render faithfully. Declare entity `shape`, `position`, and `dimensions`,
camera `position` and `target`, and action timing plus operation parameters in
`genre_config.scene_planning.SCENE_ID.scene_specification`. The generic Blender
adapter translates timed paths and common transform/visibility operations,
and accepts explicit camera destinations for `camera_move` and
`camera_focus`. It does not provide a general physics simulator: collision or
buoyancy requirements are rejected unless a registered backend advertises
`physics.simulation`. Other registered actions need a suitable specialized
builder or operation adapter. For example:

```json
{
  "genre_config": {
    "scene_planning": {
      "scene_001": {
        "backend": "blender",
        "scene_specification": {
          "scene_id": "scene_001",
          "duration_seconds": 5,
          "environment": {
            "entity_id": "ROOM",
            "name": "Room",
            "description": "A neutral studio."
          },
          "camera": {
            "shot_type": "Three-quarter view",
            "position": [6, -8, 5],
            "target": [0, 0, 0]
          },
          "entities": [
            {
              "entity_id": "ROOM",
              "name": "Room",
              "entity_type": "environment"
            },
            {
              "entity_id": "GEAR",
              "name": "Gear",
              "entity_type": "object",
              "shape": "cylinder",
              "position": [0, 0, 0],
              "orientation": [0, 0, 0],
              "dimensions": [2, 0.3, 2],
              "appearance": {
                "color": [0.2, 0.45, 0.8, 1],
                "metallic": 0.6
              }
            }
          ],
          "actions": [
            {
              "action_id": "rotate-gear",
              "operation": "rotate",
              "sequence_order": 0,
              "start_time_seconds": 0.5,
              "end_time_seconds": 4.5,
              "target_entity_id": "GEAR",
              "parameters": {
                "destination_orientation": [0, 0, 6.28]
              }
            }
          ]
        },
        "required_capabilities": [
          "video.render",
          "geometry.3d",
          "geometry.deterministic",
          "animation.keyframes"
        ]
      }
    }
  }
}
```

For legacy scenes, the existing `backend_configuration.blender` object or
registered specialized builder remains supported. `workflow plan` includes the
compiled IR and validates that a Blender-routed scene has executable geometry
before execution; it remains offline and does not contact generation
providers.

The scene duration and storyboard aspect ratio set the animation frame range
and output dimensions. Object primitives, transforms, colors, keyframes, and
supported asset imports are validated before launching headless Blender.
Blender scenes render their own explicitly specified starting still and
animation. An external scene-reference image is retained as review evidence;
it is not converted into geometry or used as a Blender render plate.
Blender animation frames are rendered to a temporary PNG sequence and encoded
with the project's local FFmpeg installation; temporary frames are removed
after encoding.

The wastewater treatment storyboard also contains the reusable
`wastewater_separator` builder configuration for all nine scene states. It
models the three-compartment cutaway, partitions, inlet and transfer tees,
outlet, skimmer belt and receiver, and sludge drain. Its state-specific
animation keeps each transfer staged: tee one, chamber two fill and separation,
skimming, tee two, then final discharge. The storyboard's normal provider
routes are unchanged; select Blender explicitly for the scenes to render with
it.

Before routing a production scene to Blender, run a small local still render
followed by a ten-second animation. The smoke command never calls an image or
video provider and refuses to reuse an existing output directory:

```powershell
$env:BLENDER_EXECUTABLE = "C:\Program Files\Blender Foundation\Blender 5.2\blender.exe"
python -m app.video.blender_smoke --output-dir outputs\blender_smoke_test
```

The still is rendered first; an error stops the command before the animation.
For a high-quality local preview, use the separate 1920x1080, 24 FPS preset.
It renders a four-second establishing still and a ten-second animation with
64 EEVEE samples, enhanced lighting, and a smooth wide-to-skimming close-up
camera move:

```powershell
python -m app.video.blender_smoke --preset high-quality --output-dir outputs\wastewater_separator_preview_test
```

The output directory must be new. The preset writes
`wastewater_separator_establishing.png` and
`wastewater_separator_preview.mp4`. Resolution, frame rate, duration, and
sample count can be overridden with `--resolution`, `--frame-rate`,
`--duration-seconds`, and `--render-samples`. Keep the duration at nine
seconds or longer to include the final transfer and discharge stages. All
rendering is local.

For the wastewater storyboard, select Blender scene-by-scene only after the
smoke render and visual inspection:

```powershell
python -m app.main storyboards\wastewater_treatment_machine_animation_final.json --plan-only --scene-backend scene_001=blender --scene-backend scene_002=blender
```

Then run the same storyboard with desired per-scene
`--scene-backend scene_NNN=blender` overrides (and any required approval options). Blender
renders are local, but do not replace the pipeline's normal plan, review, and
validation steps.

Prepare independent references for every scene, inspect their contact sheet,
then explicitly review/approve them before using them in a video run:

```powershell
python -m app.main path\to\storyboard.json --prepare-scene-references
python -m app.main path\to\storyboard.json --scene-reference-run-dir outputs\run_<reference-run-id> --review-scene-references
python -m app.main path\to\storyboard.json --scene-reference-run-dir outputs\run_<reference-run-id>
```

You can route reference stills separately from video, or import an existing
scene image without an image-generation request:

```powershell
python -m app.main path\to\storyboard.json --prepare-scene-references --reference-backend scene_002=blender
python -m app.main path\to\storyboard.json --prepare-scene-references --import-scene-reference scene_002=path\to\scene_002.png
```

Reference preparation uses the configured image provider. With
`IMAGE_PROVIDER=grok`, each image request requires the separate paid-image
approval; `--review-images` additionally pauses for visual review. Only
references with approved status and matching recorded hashes are accepted by
the video run. These references intentionally replace the corresponding
scene-image step; they do not change the separate previous-scene ending-frame
continuity workflow when no scene-reference run is selected.

## Visual annotations and asset index

The pipeline maintains a project-scoped JSON index at
`outputs/asset_registry.json` by default. Override its location with
`AI_VIDEO_ASSET_REGISTRY` or the asset CLI's `--registry` option. Storyboard
objects, Blender object IDs, reference images, first-frame images, and video
versions are indexed with stable IDs, hashes, scene relationships, and
provenance. Video and image prompts, plus scene execution plans, include relevant
registered object descriptions and approved visual annotations when they fit
the provider's existing prompt limit. Clean approved reference images are
supplied only to video backends that advertise multi-image reference support;
annotation overlays are never used as provider inputs.

Synchronize a storyboard, search its objects or assets, and inspect scene
dependencies:

```powershell
python -m app.main assets sync-storyboard path\to\storyboard.json
python -m app.main assets search-objects --query pump
python -m app.main assets search-assets --asset-type reference_image --approval-status approved
python -m app.main assets dependencies <PROJECT_ID> <OBJECT_ID>
```

Annotations use normalized image coordinates and are tied to a specific asset
version. Add or edit annotations with JSON, review them explicitly, and render
a separate PNG preview:

```powershell
python -m app.main assets add-annotation --annotation-json '{"asset_id":"ASSET_ID","project_id":"PROJECT_ID","scene_id":"scene_001","object_id":"PUMP","label":"Pump inlet","anchor_coordinates":{"x":0.32,"y":0.48},"label_coordinates":{"x":0.12,"y":0.14}}'
python -m app.main assets review-annotation ANNOTATION_ID approve --reviewer "reviewer name"
python -m app.main assets render-annotations ASSET_ID
python -m app.main assets edit-annotation ANNOTATION_ID --updates-json '{"label_coordinates":{"x":0.18,"y":0.16}}'
python -m app.main assets annotation-history ANNOTATION_ID
```

## Vision analysis and review workbench

Visual analysis is opt-in. The default `VISION_PROVIDER=manual` makes no
vision-provider requests; storyboard-derived suggestions remain coordinate
free. To enable the optional OpenAI Responses vision adapter, configure
`OPENAI_API_KEY` and:

```powershell
$env:VISION_PROVIDER = "openai"
$env:VISION_MODEL = "gpt-4.1-mini"
$env:VISION_TIMEOUT_SECONDS = "60"
$env:VISION_RETRY_LIMIT = "1"
$env:VISION_CACHE_DIR = "outputs\vision_cache"
```

Analysis and reference comparison are initiated only by explicit
`suggest-annotations` or `compare-assets` commands, or the corresponding
workbench buttons. They use clean original images, not rendered annotation
previews. Validated suggestions stay pending until edited and approved.
Responses include normalized positions, optional boxes,
confidence, evidence, and tentative relationship and identity suggestions.
Name similarity alone never links a stable object ID; confirm an existing ID
or explicitly create a new one in the workbench. Cache entries are keyed by
image content hash, model/provider settings, and relevant object context, so
unchanged inputs do not incur repeated analysis. Cache files are local under
`VISION_CACHE_DIR`. Vision-provider requests may incur provider charges; the
manual default and explicit per-image action provide the primary cost control.

Start the local, loopback-only browser workbench:

```powershell
python -m app.main assets review-ui
```

Choose a project, scene, and indexed reference; inspect the original beside
the separate annotated preview; add/edit labels and descriptions; click to
move normalized anchors or labels; drag to create boxes; link/create object
IDs; approve/reject suggestions; and inspect annotation history. Reference
comparisons are explicit and produce suggestions, not claims of pixel-perfect
or physical correctness. To compare indexed images from the CLI:

```powershell
python -m app.main assets compare-assets FIRST_ASSET_ID SECOND_ASSET_ID
python -m app.main assets compare-assets ASSET_ID ASSET_ID --first-version 1 --second-version 2
```

Object merges and splits preserve old versions and audit reasons. A merge
redirects linked annotations and assets to the chosen target; a split creates
a distinct object and requires explicit annotation IDs to move:

```powershell
python -m app.main assets merge-objects PROJECT_ID DUPLICATE_ID CANONICAL_ID --reviewer "reviewer" --reason "confirmed same physical object"
python -m app.main assets split-object PROJECT_ID OBJECT_ID --new-object-json '{"project_id":"PROJECT_ID","object_id":"OBJECT_B","name":"Second object","object_type":"prop","source":"manual"}' --annotation-id ANNOTATION_ID --reviewer "reviewer" --reason "visually distinct object"
```

Rendering never overwrites the original. Changes to approved annotation
meaning or an object's visual identity mark dependent video scenes stale;
presentation-only changes such as moving a label do not.

Regenerate one scene's reference into a new immutable version, then review it
before it becomes active:

```powershell
python -m app.main path\to\storyboard.json --scene-reference-run-dir outputs\run_<reference-run-id> --regenerate-scene-reference scene_002
python -m app.main path\to\storyboard.json --scene-reference-run-dir outputs\run_<reference-run-id> --review-scene-references
```

To regenerate scene videos in an existing completed run without replacing
previous clips, use `--regenerate-scene` with that run's directory. Repeat the
option in storyboard order to regenerate a connected sequence:

```powershell
python -m app.main path\to\storyboard.json --resume-run-dir outputs\run_<video-run-id> --regenerate-scene scene_002 --review-images --review-continuity
python -m app.main path\to\storyboard.json --resume-run-dir outputs\run_<video-run-id> --scene-reference-run-dir outputs\run_<reference-run-id> --regenerate-scene scene_002
```

Each video regeneration writes a new versioned clip and records its input
image, prompt, provider task metadata, and hashes. The changed scene's
transitive dependents are marked stale; a dependent scene cannot be
regenerated while its immediate predecessor is stale. Review and regenerate
stale scenes in storyboard order. The final composition is written to a new
version only after all active scene clips are non-stale; previous clips and
compositions are not overwritten.

## Automated visual validation

Validation is separate from generation and is not run automatically by
default. Deterministic validation uses FFprobe, recorded hashes, dimensions,
durations, required asset approvals, and manifest dependency links. AI-assisted
validation reuses the configured vision analyzer and compares approved scene
references, generated first/ending/sampled frames, object-specific references,
and an ending frame from a predecessor only when that predecessor's video
asset is approved.

Validate a completed run offline/deterministically, or explicitly opt into
vision analysis:

```powershell
python -m app.main assets validate-run outputs\run_<video-run-id> --mode deterministic
python -m app.main assets validate-run outputs\run_<video-run-id> --mode ai --scene-id scene_002
python -m app.main assets validate-run outputs\run_<video-run-id> --mode both --sampling-strategy periodic --interval-seconds 3 --max-frames 8
python -m app.main assets validate-run outputs\run_<video-run-id> --mode ai --sampling-strategy timestamps --timestamp 0 --timestamp 4.5
```

For an explicit pre-composition pass, add `--validate-before-compose` to a
generation command. The default validation mode for this opt-in is
deterministic; `--validation-mode ai` or `both` explicitly enables vision
requests and requires `VISION_PROVIDER` to be configured. This option records
the report before composition and does not regenerate scenes automatically.

Sampling defaults are configurable with
`VISUAL_VALIDATION_SAMPLING_STRATEGY`,
`VISUAL_VALIDATION_SAMPLING_INTERVAL_SECONDS`, and
`VISUAL_VALIDATION_MAX_FRAMES`. Per-scene `validation` storyboard settings can
specify a state transition, object presence/identity/appearance/position/
orientation/state requirements, required asset IDs, and a sampling strategy.
Structured `continuity.expected_start` and `continuity.expected_end` may
describe object-level state without requiring scenes to remain visually
identical.

Each validation attempt appends findings and hashed evidence frames to
`generation_manifest.json` and writes a new
`visual_validation_report_vNNN.md`; prior reports and evidence are retained.
Statuses distinguish `validated`, `validated_with_warnings`,
`requires_review`, `failed_validation`, and `not_validated`. AI observations
remain suggestions with confidence and require human review; semantic analysis
does not establish physical correctness, exact geometry, or precise position.
Blender metadata can support deterministic checks where such measurements are
available.

Review results, compare evidence frames, and record a decision or a
selective-regeneration request without starting generation:

```powershell
python -m app.main assets review-ui --run-directory outputs\run_<video-run-id>
```

The workbench records reviewer identity, reason, and decision history.
Dismissed, intentional, and resolved findings cannot request regeneration.
Requests identify affected downstream scenes and are only recorded; the
displayed CLI command must be explicitly run to generate new versioned
evidence. Unchanged image inputs and validation context use the existing
vision cache. AI validation and evidence comparison can incur vision-provider
charges; no vision request occurs in manual or deterministic mode.

Other applications can call the generation stage directly after constructing
a validated `Storyboard` model:

```python
from app.storyboard.io import load_storyboard_file
from app.video.pipeline import generate_video_from_storyboard

storyboard = load_storyboard_file("path/to/storyboard.json")
video_path = generate_video_from_storyboard(storyboard, output_dir="outputs")
```

Before joining, each scene is normalized to the measured frame rate of the
first generated clip and to a calculated frame count. Fractional frame
boundaries use exact rational arithmetic and round to the nearest frame, with
half-frame ties rounded up; each scene receives the difference between its
rounded cumulative end and start boundaries. The final clip is checked against
the sum of those scene frame counts, avoiding per-scene rounding drift and
unnecessary re-encoding during concatenation. Normalization pads clips to the
storyboard aspect ratio without cropping or stretching, then verifies the
resulting dimensions before concatenation.

## Continuity and artifact controls

The storyboard is a production contract, not just a scene list. Each
character can carry immutable eye color, distinctive-feature, and wardrobe
anchors; each location and prop can carry a visual continuity anchor; and each
scene can specify blocking, shot intent, visual continuity, and a negative
prompt. The validator rejects broken scene references, duplicate IDs, and
duplicate character or prop assignments. Scenes without visible characters
are supported; their continuity subject state and visual description drive
the image and motion prompts.

Image prompts are compacted against a conservative Stable Diffusion 1.5 CLIP
limit (75 tokenizer IDs including special tokens) instead of allowing silent
model-side truncation. Scene 1 has a dedicated initial-composition prompt
builder that prioritizes its camera framing, character visibility, named
props, storyboard blocking, and required opening state. It keeps those
composition instructions complete and within the 75-token budget; optional
camera, visual, location, lighting, and style details are added only when
they fit, with omitted context logged. Its prompt describes the opening still,
not the scene's later action. Other scene and continuity prompt builders keep
their existing behavior. Short storyboard descriptions still produce the
best prompts. Continuation prompts prioritize the scene's required starting
state, visible props, and composition. Generated motion prompts repeat the
start state, action, and end state, name the storyboard props, and prioritize
safeguards against identity morphing, extra limbs, duplicate people or props,
costume changes, prop teleportation, flicker, and sudden cuts. Image prompts
retain action text only if it fits after the starting state, prop identities,
and composition. Constraints that do not fit the provider limit are reported.

Runway motion prompts use the model-specific limits from the Runway API
schema: 1,000 UTF-16 code units for Gen-4.5 and 2,500 for Grok Imagine 1.5.
The compiler keeps the subject, starting state, action, ending state, and
camera shot/angle/movement instructions complete, and uses concise identity
and camera wording when targeting Runway. It adds the highest-priority
blocking sentence (such as keeping visible props in frame) and camera lens
before fitting negative clauses and optional visual/context details. Omitted
sections and negative constraints are reported. If the required core alone is
too long, generation fails with a request to shorten the storyboard rather
than truncating an essential instruction.

Negative prompts are also kept within the model limit. Built-in quality and
character safeguards take priority; comma- or semicolon-separated storyboard
exclusions are included while space remains, and any omitted exclusions are
reported in a warning.

For each scene, the output directory also contains
`scene_NNN_image_prompt.txt`, `scene_NNN_video_prompt.txt`, and
`scene_NNN_generation.json`. These preserve the actual prompts, provider/model,
requested and measured timing, continuity references, and any generation
error, making it possible to inspect what the models received without
regenerating. Storyboard dialogue is retained as metadata; this pipeline does
not synthesize narration or render deterministic text labels/overlays.

These controls reduce, but cannot eliminate, artifacts from the underlying
video model. Each generated scene image is supplied as the video's starting
frame. Later scenes use verified decoded frames extracted from the normalized
previous scene video. By default, that frame is copied directly to the next
scene's first-frame image, avoiding a new image-generation step at the
continuity boundary. Set `CONTINUITY_IMAGE_MODE=img2img` to pass the extracted
frame through the existing Stable Diffusion img2img pipeline instead.
The extractor clears old frame files, validates image decoding and dimensions,
and falls back to the nearest earlier valid frame if the clip's final frame
cannot be used. If no valid reference can be extracted, generation stops.
Runway image-to-video supports a starting image but not a separate last frame
or reference-image list; the selected frame (or the img2img result) is
uploaded as Runway's first-frame input. Runway's API request does not contain
a separate reference-image field. Keep each scene to one primary action, one
camera movement, and a small number of characters and interacting props.

The current Runway Gen-4.5 and Grok Imagine 1.5 integration uses the
image-to-video endpoint and cannot take a preceding video as temporal
continuation input. The current Runway OpenAPI schema has a separate
video-to-video `extend` mode for `gemini_omni_flash_1.1`; that is a different
model and API operation and is not wired into this pipeline. Do not describe
the current Gen-4.5/Grok scene-by-scene workflow as provider-level temporal
continuation.

Each later scene's `scene_NNN_generation.json` also records the previous and
next scene IDs, source video timing, extracted candidate frame indexes and
timestamps, selected reference, continuity mode, reference and first-frame
SHA-256 hashes, provider generation ID, and transition status. In
`previous_frame` mode, matching reference and continuity-image hashes verify
that the image was copied directly; img2img mode records the distinct result
and the configured strength. Candidate timestamps are calculated from
decoded frame indexes and the normalized constant frame rate. The final MP4
currently uses hard cuts; no crossfade is applied automatically.

### Evaluating continuity changes

The automated suite verifies file handoffs and timing, not perceived motion
quality. For a visual comparison, use the same storyboard, provider, model,
scene durations, and prompt text in separate output directories. Compare
`CONTINUITY_IMAGE_MODE=previous_frame` with `CONTINUITY_IMAGE_MODE=img2img`;
when evaluating img2img, vary only its `IMAGE_TO_IMAGE_STRENGTH`. Each Runway
run incurs generation cost. The pipeline does not launch these paid
comparisons automatically.

For every scene boundary, inspect the last two seconds of the preceding clip
and the first two seconds of the next clip, then watch the complete output.
Record the storyboard version, provider/model, strength, selected reference
frame, prompt files, approximate cost, identity/pose changes, motion
direction, camera and lighting changes, flicker, and final duration. A still
frame that resembles the boundary does not prove that motion continues
smoothly.

The code retains an optional `VIDEO_PROVIDER=veo` integration; it requires
`GEMINI_API_KEY` and uses the `VEO_*` settings in `.env.example`. The current
Google Gemini video documentation states that the Veo 3.1 Preview in the
Gemini API has been shut down, so this older configured preview integration
may no longer be available. Check current Google documentation before using
it. Use
`VIDEO_PROVIDER=ffmpeg` only for the local still-image motion fallback; it is
not AI-generated motion.

## Local fallback

FFmpeg must be installed and available on `PATH`, configured with
`FFMPEG_PATH`, or installed in the standard Windows WinGet location. The join
step re-encodes the completed sequence as MP4/H.264 with optional AAC audio
for reliable playback.

To use the local still-image fallback instead of hosted generation, set:

```text
VIDEO_PROVIDER=ffmpeg
```

This fallback creates a camera effect from still images; it is not
AI-generated motion and is intended only for offline testing.

## Production workflow orchestration

Use the workflow commands to persist a dry-run plan, approve it, execute the
existing scene pipeline, review results, and resume or selectively regenerate
without replacing prior runs. Planning and preflight are configuration-only:
they do not call hosted providers or generate media.

Create a plan:

```powershell
python -m app.main workflow plan path\to\storyboard.json `
  --output-dir outputs `
  --validation-mode deterministic
```

The JSON response contains the workflow ID, per-scene backend and required
capabilities, references, object IDs, dependencies, expected outputs,
approval gates, validation steps, configuration findings, and each
backend-neutral compiled scene specification (including uncertainty findings).
It also includes backend-selection rationale and alternatives, structured
image/video/render/layer/continuity requirements, and explicit cost/resource
estimate status. Preflight does not invent provider prices: hosted-provider
cost is reported as unavailable when no estimate is available before
submission, and resource estimates are marked not calculated. Provider-reported
costs are recorded with task/layer results when the provider supplies them.
Route specific scenes with repeated `--backend SCENE_ID=BACKEND_ID` options. Use
`--require-references` or `--require-annotations` to make the corresponding
human approvals execution prerequisites. When references are required, first
use the existing `--prepare-scene-references` and
`--review-scene-references` commands, then attach the fully approved run:

```powershell
python -m app.main workflow attach-references WORKFLOW_ID `
  outputs\reference_run
python -m app.main workflow approve-plan WORKFLOW_ID `
  --reviewer "reviewer name" --reason "Plan and references reviewed"
```

For a single-command flow, `workflow run` creates and displays the same
offline plan first. Use `--dry-run` to stop there; without it, the CLI asks for
`APPROVE WORKFLOW` before execution unless `--auto-approve-plan` was explicitly
selected:

```powershell
python -m app.main workflow run --storyboard path\to\storyboard.json `
  --dry-run --output-dir outputs
```

To execute, omit `--dry-run`. Hosted provider requests additionally require
`--allow-provider-calls`; scene-image and continuity review options remain
available. Local-only Blender/FFmpeg runs do not need that permission:

```powershell
python -m app.main workflow run --storyboard path\to\storyboard.json `
  --output-dir outputs --review-images --review-continuity
```

Execute only after reviewing the plan:

```powershell
python -m app.main workflow execute WORKFLOW_ID `
  --allow-provider-calls `
  --review-images `
  --review-continuity
```

`--allow-provider-calls` is required when the plan includes hosted video or
image generation. Grok image generation also asks for the existing explicit
`APPROVE PAID IMAGE` confirmation. Machine Animation requires a first-frame
approval. Local-only workflows do not require provider-call permission.
Optional AI visual validation is also an external provider operation and is
guarded by the same `--allow-provider-calls` switch.

Validation defaults to deterministic checks. `--validation-mode ai` or
`both` is available only when `VISION_PROVIDER` and its credential are
configured. Validation findings remain pending until reviewed in the existing
workbench; pending or explicitly rejected findings cannot be bypassed by
automatic approval. To inspect or review results, start the workbench with
the run directory:

```powershell
python -m app.main assets review-ui --run-directory outputs\run_DIRECTORY
```

The dashboard reports scene state, reference and annotation counts,
validation findings, failures, composition state, provider-reported costs,
and measured local wall time. Final composition approval can be enabled in a
plan with `--require-final-approval`; approve or reject it in the dashboard or
with:

```powershell
python -m app.main workflow approve-final WORKFLOW_ID `
  --reviewer "reviewer name" --reason "Final video reviewed"
```

Resume an interrupted run explicitly:

```powershell
python -m app.main workflow execute WORKFLOW_ID `
  --resume --allow-provider-calls
```

Completed clips are validated against the manifest and their hashes before
reuse. A saved, submitted Runway task resumes from its task ID and approved
first-frame snapshot without creating another task. An uncertain
`submission_pending` marker, changed/missing evidence, or an interrupted
non-resumable provider task fails closed rather than overwriting evidence or
silently resubmitting. In those cases, inspect the provider task history and
start a new workflow only after resolving the original task outcome.

Request regeneration for a validation finding in the workbench, or record the
same reviewed request through the CLI:

```powershell
python -m app.main workflow request-regeneration WORKFLOW_ID FINDING_ID `
  --reviewer "reviewer name" --reason "Requesting a corrected scene"
```

Then run the selective regeneration:

```powershell
python -m app.main workflow regenerate WORKFLOW_ID SCENE_ID `
  --allow-provider-calls
```

For workflow-backed runs, submitting a regeneration request from the
workbench records the same workflow-state transition automatically.
Prior scene versions remain in the run manifest. Downstream scenes and
composition are marked stale when their dependencies change. Inspect status
and write a versioned report with:

```powershell
python -m app.main workflow status WORKFLOW_ID
python -m app.main workflow report WORKFLOW_ID
```

Provider costs are recorded only when the provider returns estimated or
final values. Values remain in provider-specific credit domains; the pipeline
does not convert credits to currency or invent missing prices. Configure an
optional budget policy as JSON:

```json
{
  "run_limits": {"runway:credits": 100},
  "scene_limits": {"SCENE_001": {"runway:credits": 25}},
  "hard_limits": true
}
```

Pass it with `--budget-policy-json path\to\budget.json`. A hard budget blocks
new paid requests when the provider supplies no pre-request estimate, because
the actual amount cannot be guaranteed in advance. With `hard_limits: false`,
unknown pre-request amounts are allowed and reported as warnings. Local
Blender and FFmpeg runs are not assigned provider credits; measured wall time
is recorded, while CPU time and peak memory remain unknown.

## Production studio (web UI)

The studio is a local browser application on top of the same pipeline. It
does not render anything itself: every clip is one ordinary workflow run
(plan → approve → execute) of the existing engine, and the final video is
joined by the existing FFmpeg composer. The CLI keeps working unchanged.

```powershell
python -m app.main studio                      # http://127.0.0.1:8765
python -m app.main studio --mock-providers     # offline: no provider is contacted
python -m app.main studio --home outputs\studio --port 8765
```

Mock mode replaces hosted video and all image generation with labelled
test patterns (`MOCK` in the UI, `mock: true` in every record). FFmpeg work
(compilation, audio mixing, frame checks) stays real. The server binds to
loopback and has no authentication; do not expose it on a network.

The studio is **AI-native**: every clip is generated by a hosted video model
(through Runway) from an approved first-frame image. Blender is not needed
and is not offered. The legacy Blender/hybrid routes remain for the CLI, and
can be shown in the studio again with `STUDIO_LEGACY_BLENDER=1`.

Stages of a project:

1. **Projects** — every project has its own workspace.
2. **Storyboard** — upload or paste JSON; it is validated with the existing
   rules (the original file is kept; edits go to a working copy). The *Clip
   breakdown* sub-page edits, splits, merges, reorders or reverts clips.
3. **Visual development** (keyframes) — *Plan references* derives the
   images the storyboard needs without generating anything: a first frame
   per clip (always required), an **end keyframe** for every clip whose
   state changes, and a shared anchor for subjects used in two or more clips.
   Generate (Stable Diffusion locally, or Grok Imagine Image 2 via Runway —
   billable, confirmed explicitly), edit prompts, upload, approve or skip.
   Once a clip's first frame is approved, its end keyframe is generated by
   **editing** that image (Grok's edit mode, or Stable Diffusion img2img), so
   both frames share layout, labels and style. *Use previous clip's end
   keyframe* makes the next clip start exactly where this one ends.
   An approved first frame is the clip's image-to-video input. An approved
   end keyframe is sent as the **last frame** to models that accept one
   (Kling, Seedance, Veo, MiniMax; spec-verified) and is a review aid for
   the others (Gen-4.5, Grok).
4. **Production** — per clip:
   * **Shot plan** from the scene director: start, ordered action beats,
     end, camera, pacing, subjects to keep consistent, and what is kept out
     of the video prompt. *Direct this shot* takes quick buttons (slower,
     lock the camera, push in…) or a plain-language note; notes become
     structured plan changes, never raw instructions, and negative phrasing
     is refused with a hint.
   * **Model**: Automatic (plain-language recommendation) or any enabled
     model, each with its duration and prompt limits, last-frame/reference/
     audio support, cost where known, and *proven here* vs *spec-verified*.
   * **Generate** with a pre-flight checklist (model, length, first frame,
     end frame, prompt length, credentials) and explicit approval for
     billable requests.
   * **Advanced** (collapsed): the exact prompt (editable; sent verbatim,
     checked against the model limit, never truncated), prompt style, output
     settings.
5. **Review** — play and compare versions, approve or reject. Each finished
   version gets **automatic frame checks** (freeze, cuts/jumps, flicker,
   exposure, duration, similarity to the approved first and end frames),
   each with a confidence and a one-click direction to fix it. The *Whole
   sequence* sub-page plays all clips and checks every cut on the actual
   frames.
6. **Final video** — sound (background music that loops and fades, a
   voiceover with offset, music ducked under the voice, clip audio on/off,
   loudness normalised to −16 LUFS) and compilation with hard cuts; the
   picture is stream-copied and the export is validated (frames, duration,
   audio track, loudness).

### How prompts are written for image-to-video

Hosted image-to-video models (Runway's Gen-4/Gen-4.5 guidance, followed by
the other models on Runway) take the look of the shot from the first-frame
image; the text should describe **motion**: subject action, environment
motion, camera move, pacing, in order ("X, then Y. Finally Z."). Negative
phrasing is unsupported and can produce the opposite result. The scene
director therefore composes a short, motion-first prompt ("The locked-off
camera remains perfectly still as …. Then …. By the end of the shot, ….
Continuous, seamless shot."), leaves exclusions to the reference image, and
warns about "no …/without …" wording in the storyboard. Set the clip's
prompt style to *Detailed* to use the older full-scene prompt.

Reference prompts are fitted to the image provider selected on the References page (Grok: 2,500 UTF-16 units; Stable Diffusion: 75 CLIP tokens), independent of `IMAGE_PROVIDER`. Grok's API has no negative-prompt field, so exclusions are appended to its prompt as an "Avoid: ..." sentence while they fit; each version records how its negative prompt was handled.

Spending and quality safeguards (generic, data-driven): bulk reference generation covers required references only unless optional ones are included explicitly; queued images can be cancelled before they are sent; regenerating a clip whose inputs are identical to a rejected version asks for confirmation; Generate is disabled when no backend can execute a clip. The storyboard report and the reference cards warn when a scene's start state copies the previous scene's ending although the scenes show different subjects, because generators draw that text literally into the first frame.

Each project lives in its own directory under the studio home
(`project.json`, `storyboard/`, `references/`, `clips/`, `compilations/`).
Jobs interrupted by a restart are marked *interrupted*; nothing is reported as
complete without its file.

Models: Runway is the studio's single gateway to hosted video models. The
catalog with each model's request contract is in
`app/video/providers/runway_models.py` (taken from Runway's OpenAPI schema).
`RUNWAY_MODEL` remains the default (and the CLI's model); the studio can
choose another model per clip, and concurrent jobs cannot affect each other's
model. Runway has no endpoint listing the models an account may use, so to
show only the ones you want, set for example
`RUNWAY_ENABLED_MODELS=gen4.5,grok_imagine_1_5,seedance2_fast`. Google
Veo 3.1 and Veo 3.1 Fast (through Runway; first and last keyframes; 4, 6 or
8 s) are registered but **opt-in**: they appear only when named in
`RUNWAY_ENABLED_MODELS`. The legacy CLI `VIDEO_PROVIDER=veo` path (direct
Google API) is unchanged. Models with a native soundtrack (Kling 3.0
Standard, Seedance 2.0 Fast, Veo 3.1) are requested silent, at the cheaper
no-audio price; the studio's Final video stage handles sound.

An authored video prompt can also be set in a storyboard for the CLI:
`genre_config.scene_planning.<scene_id>.video_prompt`. It replaces the
compiled prompt for that scene, is validated against the selected model's
limit, and is never shortened.

Sample storyboards for trying the studio:
`storyboards/samples/coral_reef_explainer.json` and
`storyboards/samples/wastewater_treatment_basic_ai_video.json`.

## Tests

Run the normal mocked unit suite with:

```powershell
pytest
```

The studio's browser views have Node tests (no browser needed):

```powershell
node --test app/studio/web/tests/ui.test.mjs
```

An optional live-generation test is kept under `tests/optional/` and is skipped
unless both `GEMINI_API_KEY` and `VEO_INTEGRATION_TEST=1` are set. It generates
a short clip, which may incur API cost:

```powershell
$env:VEO_INTEGRATION_TEST = "1"
pytest tests/optional/test_veo_integration.py
```

Runway model IDs, request fields, duration limits, and task lifecycle follow
the official [Runway API reference](https://docs.dev.runwayml.com/api/) and
[OpenAPI schema](https://docs.dev.runwayml.com/openapi.json).
