import test from 'node:test';
import assert from 'node:assert/strict';
import {
  esc, generateState, approveState, compileState, sequenceQueue, junctions, nextAction, progress,
  canMergeWithNext, canSplit, timelineSegments, backendLabel,
} from '../js/rules.js';
import {
  dashboardView, storyboardView, productionView, reviewView, masterView, compileView, appView, breakdownView,
  referencesView,
} from '../js/views.js';

const gen = (over = {}) => ({
  generation_id: 'gen_1', number: 1, status: 'completed', approval_status: 'pending', stale: false,
  artifact_available: true, video_url: '/v/1', thumbnail_url: '/t/1', provider_label: 'Runway gen4.5 — MOCK',
  mock: true, backend: 'runway', backend_mode: 'manual', created_at: '2026-01-01T00:00:00Z', events: [], layers: [],
  media: { width: 1280, height: 720, frame_rate: 24, duration_seconds: 4, video_codec: 'h264', audio_codec: null },
  validation: { status: 'validated', finding_count: 0 }, rejectable: true, approvable: true, ...over,
});
const clip = (id, over = {}) => ({
  clip_id: id, scene_id: `s_${id}`, name: `Clip ${id}`, kind: 'original', index: 0, start_seconds: 0, end_seconds: 4,
  duration_seconds: 4, status: 'pending', status_reason: '', flags: [], needs_review: false, generations: [],
  approved_generation_id: null, version_count: 0, modified: false, structured: false, settings: {},
  backend_selection: { mode: 'auto', backend_id: null }, reference_image: null, fingerprint: 'f',
  scene: { location_id: 'L', visual_description: 'desc', action: 'act', camera: { shot_type: 'M', angle: 'A', movement: 'S' },
    continuity: { required_start_state: 'start', ending_state: 'end' }, duration_seconds: 4 },
  original_scene: null, ...over,
});
const project = (clips, over = {}) => ({
  project_id: 'proj_0123456789', name: 'P', title: 'T', status: 'in_progress', storyboard: { aspect_ratio: '16:9', video_type: null, source_filename: 'a.json', size_bytes: 5, sha256: 'a'.repeat(64), uploaded_at: '' },
  clips, archived_clips: [], timeline_seconds: clips.length * 4, mock_mode: false, active_job: null, history: [],
  compile: { ready: false, blockers: [], compilations: [], latest: null }, ...over,
});
const state = (p, route = {}, ui = {}) => ({
  route: { page: 'project', stage: 'master', ...route }, project: p, projects: [], options: {}, upload: {},
  ui: { busy: {}, ...ui }, connected: true, storyboardDetail: null,
});
const buttonTag = (html, action) => (html.match(new RegExp(`<button[^>]*data-action="${action}"[^>]*>`)) || [''])[0];

test('esc neutralises markup so user text cannot inject HTML', () => {
  assert.equal(esc('<img src=x onerror=1>"\''), '&lt;img src=x onerror=1&gt;&quot;&#39;');
  const html = breakdownView(state(project([clip('1', { name: '<script>alert(1)</script>' })]), { stage: 'breakdown' }));
  assert.ok(!html.includes('<script>alert'));
  assert.ok(html.includes('&lt;script&gt;'));
});

test('sequential gate: later clips are disabled until earlier ones are approved', () => {
  const p = project([clip('1', { status: 'generated' }), clip('2'), clip('3')]);
  assert.equal(generateState(p, p.clips[0]).allowed, true);
  const blocked = generateState(p, p.clips[1]);
  assert.equal(blocked.allowed, false);
  assert.match(blocked.reason, /Approve Clip 1/);
  p.clips[0].status = 'approved';
  assert.equal(generateState(p, p.clips[1]).allowed, true);
  assert.equal(generateState(p, p.clips[2]).allowed, false);
});

test('a running generation blocks every other generate action', () => {
  const running = clip('1', { generations: [gen({ status: 'running' })], status: 'generating' });
  const p = project([running, clip('2')]);
  assert.match(generateState(p, p.clips[0]).reason, /already generating/);
  p.clips[0].status = 'approved';
  assert.match(generateState(p, p.clips[1]).reason, /currently generating/);
});

test('approval is only allowed for a fresh, existing, completed version', () => {
  const c = clip('1', { generations: [gen()] });
  assert.equal(approveState(c, undefined).allowed, false);
  assert.equal(approveState(c, gen()).allowed, true);
  assert.equal(approveState(c, gen({ stale: true })).allowed, false);
  assert.equal(approveState(c, gen({ artifact_available: false })).allowed, false);
  assert.equal(approveState(c, gen({ status: 'failed' })).allowed, false);
  assert.equal(approveState(c, gen({ approval_status: 'approved' })).allowed, false);
});

test('review view disables Approve for a stale version and explains why', () => {
  const g = gen({ stale: true });
  const c = clip('1', { status: 'needs_changes', generations: [g] });
  const html = reviewView(state(project([c]), { stage: 'review', clipId: '1' }));
  assert.match(buttonTag(html, 'approve'), /disabled/);
  assert.match(html, /cannot be approved/);
  assert.match(html, /MOCK OUTPUT/);
});

test('review view enables Approve for a good version and offers next-clip navigation once approved', () => {
  const c = clip('1', { status: 'generated', generations: [gen()] });
  const html = reviewView(state(project([c, clip('2')]), { stage: 'review', clipId: '1' }));
  assert.doesNotMatch(buttonTag(html, 'approve'), /disabled/);
  const done = clip('1', { status: 'approved', approved_generation_id: 'gen_1', generations: [gen({ approval_status: 'approved' })] });
  const html2 = reviewView(state(project([done, clip('2')]), { stage: 'review', clipId: '1' }));
  assert.match(html2, /Continue to Clip 2/);
});

test('compile is disabled until every clip is approved and surfaces the blocker', () => {
  const p = project([clip('1', { status: 'approved' }), clip('2', { status: 'generated' })], {
    compile: { ready: false, blockers: [{ clip_id: '2', code: 'not_approved', message: 'Clip 2 is generated; every clip must be approved.' }], compilations: [], latest: null },
  });
  assert.equal(compileState(p).allowed, false);
  const html = compileView(state(p, { stage: 'compile' }));
  assert.match(buttonTag(html, 'compile'), /disabled/);
  assert.match(html, /every clip must be approved/);
  const ready = project([clip('1', { status: 'approved' })], { compile: { ready: true, blockers: [], compilations: [], latest: null } });
  assert.equal(compileState(ready).allowed, true);
  assert.doesNotMatch(buttonTag(compileView(state(ready, { stage: 'compile' })), 'compile'), /disabled/);
  ready.active_job = { type: 'compilation' };
  assert.equal(compileState(ready).allowed, false);
});

test('compile result shows media facts, validation and flags mock inputs and stale output', () => {
  const comp = {
    compilation_id: 'comp_1', number: 1, status: 'completed', stale: true, stale_reason: 'Approved clips changed after this video was compiled.',
    artifact_available: true, video_url: '/final', output_path: 'compilations/comp_1/final_video.mp4',
    report: { mock_inputs: ['Clip 1'], timeline: { audio: 'no clip contains audio', transitions: 'hard cuts' },
      media: { duration_seconds: 8, width: 1280, height: 720, frame_rate: 24, frame_rate_text: '24/1', audio_codec: null },
      validation: { passed: true, method: 'ffprobe', checks: [{ name: 'frame_count', passed: true, detail: '192 frames' }] } },
  };
  const p = project([clip('1', { status: 'approved' })], { compile: { ready: true, blockers: [], compilations: [comp], latest: comp } });
  const html = compileView(state(p, { stage: 'compile' }));
  for (const text of ['1280×720', '24.000 fps', 'out of date', 'Includes MOCK clips', 'frame_count', 'compilations/comp_1/final_video.mp4']) {
    assert.ok(html.includes(text), text);
  }
});

test('master view lists missing clips and only queues approved videos for the sequence', () => {
  const approved = clip('1', { status: 'approved', approved_generation_id: 'gen_1', generations: [gen({ approval_status: 'approved' })] });
  const p = project([approved, clip('2', { status: 'failed', status_reason: 'boom' }), clip('3')]);
  assert.deepEqual(sequenceQueue(p).map((q) => q.clipId), ['1']);
  const html = masterView(state(p));
  assert.match(html, /2 clip\(s\) not ready for compilation/);
  assert.match(html, /boom/);
  assert.doesNotMatch(buttonTag(html, 'play-sequence'), /disabled/);
  assert.match(buttonTag(masterView(state(project([clip('1')]))), 'play-sequence'), /disabled/);
});

test('continuity junctions compare ending and required start states', () => {
  const a = clip('1'); const b = clip('2');
  b.scene.continuity.required_start_state = 'something else';
  const rows = junctions(project([a, b]));
  assert.equal(rows.length, 1);
  assert.equal(rows[0].textMatch, false);
  b.scene.continuity.required_start_state = '  END ';
  assert.equal(junctions(project([a, b]))[0].textMatch, true);
});

test('storyboard view blocks production for invalid storyboards and lists errors', () => {
  const st = state(project([], { storyboard: null }), { stage: 'storyboard' }, {});
  st.upload = { report: { valid: false, errors: [{ code: 'schema_invalid', message: 'Field required', path: 'project.title' }], warnings: [], scenes: [], summary: null }, filename: 'bad.json' };
  const html = storyboardView(st);
  assert.match(html, /Blocking validation errors/);
  assert.match(html, /project\.title/);
  assert.match(buttonTag(html, 'confirm-upload'), /disabled/);
});

test('storyboard view shows warnings, unrecognised genre and per-scene backend info for a valid file', () => {
  const st = state(project([], { storyboard: null }), { stage: 'storyboard' });
  st.upload = { filename: 'ok.json', report: { valid: true, errors: [], warnings: [{ severity: 'info', code: 'generic_genre', message: 'generic strategy is used' }],
    summary: { title: 'Rome', description: 'd', video_type: 'historical_recreation', genre_recognized: false, scene_count: 2, computed_duration_seconds: 8, declared_duration_seconds: 8, aspect_ratio: '16:9', visual_style: 's' },
    scenes: [{ id: 's1', index: 0, start_seconds: 0, duration_seconds: 4, action: 'a', visual_description: 'v', camera: { shot_type: 'M', angle: 'A', movement: 'S' }, recommended_backend: 'runway', backend_reason: 'default', structured_geometry: false, has_layers: false }] } };
  const html = storyboardView(st);
  assert.doesNotMatch(buttonTag(html, 'confirm-upload'), /disabled/);
  for (const text of ['historical_recreation', 'generic strategy', '0:08', 'prompt-driven', 'runway']) assert.ok(html.includes(text), text);
});

test('production view shows backend options, incompatibility reasons and billable confirmation', () => {
  const c = clip('1');
  const opts = { loading: false, key: 'k',
    recommendation: { backend_id: 'runway', selection: 'runway', reason: 'default backend', can_execute: true },
    selection: { mode: 'auto' }, effective_backend: 'runway',
    options: [
      { id: 'blender', label: 'Blender', detail: '', compatible: false, ready: false, incompatible_reasons: ['lacks geometry.3d'], blocking_issues: [], recommended: false, billable: false, credentials_configured: null },
      { id: 'runway', label: 'Runway gen4.5', detail: '', compatible: true, ready: true, incompatible_reasons: [], blocking_issues: [], recommended: true, billable: true, credentials_configured: true, cost_estimate: { source: 'No estimate' } },
    ],
    scene_ir: { entities: [], actions: [], layers: 0, execution_status: 'ready' }, blender_guidance: { structured: false, message: 'not enough structure' }, layers: [],
    compiled_prompt: { text: 'PROMPT', note: '' }, first_frame: { source: 'image_provider', description: 'generated', billable: false } };
  const st = state(project([c]), { stage: 'production', clipId: '1' });
  st.options = { 1: opts };
  const html = productionView(st);
  assert.match(html, /lacks geometry\.3d/);
  assert.match(html, /cannot satisfy this clip/);
  assert.match(html, /billable provider request/);
  assert.match(html, /I understand this submits a billable provider request/);
  assert.match(html, /not enough structure/);
});

test('production view shows a loading state and a disabled Generate for a gated clip', () => {
  const p = project([clip('1'), clip('2')]);
  const st = state(p, { stage: 'production', clipId: '2' });
  const html = productionView(st);
  assert.match(html, /Analysing scene requirements/);
  assert.match(buttonTag(html, 'generate'), /disabled/);
  assert.match(html, /Approve Clip 1 before generating/);
});

test('a clip with its own first frame is not gated by earlier clips', () => {
  const own = clip('2'); own.reference_image = { filename: 'k2.png', width: 1280, height: 720, sha256: 'x' };
  const p = project([clip('1'), own]);
  assert.deepEqual(generateState(p, own), { allowed: true, reason: '' });
  const gated = project([clip('1'), clip('2')]);
  assert.equal(generateState(gated, gated.clips[1]).allowed, false);
});

test('dashboard has an empty state and resume buttons', () => {
  assert.match(dashboardView({ projects: [], ui: { busy: {} } }), /No projects yet/);
  const html = dashboardView({ projects: [{ project_id: 'proj_1', name: 'A', status: 'in_progress', clip_count: 4, approved_count: 1, total_seconds: 16, updated_at: '' }], ui: { busy: {} } });
  assert.match(html, />Resume</);
  assert.match(html, /1\/4 clips approved/);
});

test('app shell shows the mock banner, connection state, errors and loading states', () => {
  const p = project([clip('1')], { mock_mode: true });
  const html = appView(state(p, { stage: 'breakdown' }));
  assert.match(html, /MOCK PROVIDER MODE/);
  assert.match(html, /live/);
  assert.match(appView({ route: { page: 'project' }, project: null, loading: true, ui: { busy: {} } }), /Loading project/);
  assert.match(appView({ route: { page: 'project' }, project: null, loadError: 'Project not found', ui: { busy: {} } }), /Project not found/);
  assert.match(appView({ ...state(p), toast: { text: 'Boom', tone: 'bad' } }), /Boom/);
});

test('helpers: progress, timeline, next action, split/merge limits, backend label', () => {
  const p = project([clip('1', { status: 'approved' }), clip('2', { duration_seconds: 8 }), clip('3')]);
  assert.deepEqual(progress(p), { approved: 1, total: 3, pct: 33 });
  assert.equal(Math.round(timelineSegments(p).reduce((s, x) => s + x.pct, 0)), 100);
  assert.equal(nextAction(p).text, 'Generate Clip 2.');
  assert.equal(nextAction(project([clip('1', { status: 'generated' })])).stage, 'review');
  assert.equal(nextAction(project([clip('1', { status: 'approved' })])).stage, 'compile');
  assert.equal(canMergeWithNext(p, p.clips[1]).allowed, false); // 8 + 4 > 10
  assert.equal(canMergeWithNext(p, p.clips[0]).allowed, false); // 4 + 8 > 10
  assert.equal(canMergeWithNext(project([clip('1'), clip('2')]), clip('1')).allowed, true);
  assert.equal(canSplit(clip('x', { duration_seconds: 1 })).allowed, false);
  assert.equal(canSplit(clip('x', { structured: true })).allowed, false);
  assert.equal(backendLabel(clip('1', { backend_selection: { mode: 'manual', backend_id: 'blender' } })), 'Blender');
  assert.equal(backendLabel(clip('1')), 'Automatic');
});


// ----------------------------------------------------------------- references

const refVersion = (over = {}) => ({
  version_id: 'rv_1', number: 1, status: 'completed', provider: 'mock', provider_label: 'MOCK image (offline test pattern)',
  mock: true, image_url: '/img/1', artifact_available: true, approved: false, width: 1280, height: 720, sha256: 'b'.repeat(64),
  created_at: '2026-01-01T00:00:00Z', prompt: 'p <b>x</b>', scene_changed_since: false, ...over,
});
const refSlot = (over = {}) => ({
  slot_id: 'ref_1', kind: 'scene', role: 'first_frame', clip_id: '1', label: 'Clip 1 — first frame', purpose: 'why',
  required: true, versions: [], approved_version_id: null, skipped: false, archived: false, busy: false, feeds_video: true,
  compiled_prompt: { text: 'compiled', negative: null, source: 'builder' }, prompt_check: { ok: true }, ...over,
});
const refsData = (slots, over = {}) => ({
  status: { state: 'in_progress', slots: slots.length, required: 1, required_done: 0, approved: 0, skipped: 0, running: 0, out_of_date: false },
  providers: [{ id: 'mock', label: 'MOCK image', available: true, billable: false, detail: '', cost: 'None.' },
    { id: 'grok', label: 'Grok Imagine Image 2 (via Runway API)', available: true, billable: true, detail: '', cost: 'Billable.' }],
  default_provider: 'mock', slots, notes: ['note'], ...over,
});
const refState = (refs, ui = {}) => ({
  ...state(project([clip('1')]), { stage: 'references' }, { refSel: {}, refEdit: {}, ...ui }), refs,
});

test('references: unplanned stage offers planning only, never generation', () => {
  const html = referencesView(refState(refsData([], { status: { state: 'not_planned', slots: 0 } })));
  assert.match(html, /Plan references/);
  assert.ok(!html.includes('data-action="ref-generate-all"'));
});

test('references: completed version can be approved; text is escaped', () => {
  const html = referencesView(refState(refsData([refSlot({ versions: [refVersion()] })])));
  assert.match(buttonTag(html, 'ref-approve'), /data-version="rv_1"/);
  assert.match(html, /MOCK/);
  assert.ok(!html.includes('<b>x</b>'));
});

test('references: failed or running versions are not approvable and busy slots cannot regenerate', () => {
  const failed = referencesView(refState(refsData([refSlot({ versions: [refVersion({ status: 'failed', image_url: null, error: 'boom' })] })])));
  assert.equal(buttonTag(failed, 'ref-approve'), '');
  assert.match(failed, /boom/);
  const running = referencesView(refState(refsData([refSlot({ busy: true, versions: [refVersion({ status: 'running', image_url: null })] })])));
  assert.match(buttonTag(running, 'ref-generate'), /disabled/);
});

test('references: billable provider shows an explicit approval checkbox', () => {
  const html = referencesView(refState(refsData([refSlot()]), { refProvider: 'grok' }));
  assert.match(html, /data-field="refConfirmPaid"/);
  const free = referencesView(refState(refsData([refSlot()])));
  assert.ok(!free.includes('refConfirmPaid'));
});

test('references: next action points to references before any clip is generated', () => {
  const p = project([clip('1')], { references: { state: 'in_progress', required: 2, required_done: 1 } });
  assert.equal(nextAction(p).stage, 'references');
  p.references.state = 'complete';
  assert.equal(nextAction(p).stage, 'production');
});

test('references: bulk button targets required slots; optional is a separate choice', () => {
  const required = refSlot({ slot_id: 'a' });
  const optional = refSlot({ slot_id: 'b', required: false, role: 'end_state', feeds_video: false });
  const html = referencesView(refState(refsData([required, optional])));
  assert.match(html, /Generate required \(1\)/);
  assert.match(html, /Include optional \(2\)/);
  const queued = referencesView(refState(refsData([refSlot({ busy: true, versions: [refVersion({ status: 'queued', image_url: null })] })])));
  assert.match(buttonTag(queued, 'ref-cancel'), /data-version="rv_1"/);
  const warned = referencesView(refState(refsData([refSlot({ warnings: ['start state <copied>'] })])));
  assert.match(warned, /start state &lt;copied&gt;/);
});

test('production: generate is disabled when no backend can execute the clip', () => {
  const c = clip('1');
  const st = state(project([c]), { stage: 'production', clipId: '1' });
  st.options = { 1: { selection: { mode: 'auto', backend_id: null }, blender_guidance: { structured: false, message: '' }, layers: [], recommendation: { backend_id: null, reason: 'none' }, options: [], first_frame: { source: 'image_provider', description: '' } } };
  const html = productionView(st);
  assert.match(buttonTag(html, 'generate'), /disabled/);
  assert.match(html, /not executable/);
});

test('six-stage navigation groups sub-pages and labels the AI-native mock mode honestly', () => {
  const p = project([clip('1')], { mock_mode: true });
  const html = appView(state(p, { stage: 'master' }));
  for (const label of ['Projects', 'Storyboard', 'Visual development', 'Production', 'Review', 'Final video']) assert.ok(html.includes(label), label);
  assert.match(html, /class="tab tab-step active"[^>]*>.*Review/);
  assert.match(html, /Whole sequence/);
  assert.doesNotMatch(html, /Blender/);
});

const plan = (over = {}) => ({
  action_beats: ['The kettle <boils>'], start_state: 'cold', end_state: 'steaming',
  camera: { sentence: 'The locked-off camera remains perfectly still', framing: 'Close', angle: '', lens: '' },
  pacing: 'default', subjects: [{ name: 'Kettle', anchor: 'red enamel' }], kept_out_of_prompt: ['people'],
  kept_out_reason: 'Exclusions are enforced by the image.', refinements: {}, warnings: [{ message: 'Action uses negative phrasing' }], ...over,
});

test('production shows the shot plan, direction controls, frames and a pre-flight checklist', () => {
  const c = clip('1');
  const st = state(project([c]), { stage: 'production', clipId: '1' });
  st.options = { 1: { recommendation: { backend_id: 'runway', selection: 'runway', reason: 'Gen-4.5 is your default', can_execute: true },
    selection: { mode: 'auto' }, options: [{ id: 'runway', label: 'Gen-4.5 (Runway, via Runway API)', detail: '', compatible: true, ready: true,
      incompatible_reasons: [], blocking_issues: [], recommended: true, billable: true, credentials_configured: true, cost_estimate: { source: '60 credits' } }],
    blender_guidance: null, layers: [], shot_plan: plan(), end_frame: { used: false, available: false, reason: 'No end-frame reference is approved.' },
    compiled_prompt: { text: 'The locked-off camera remains perfectly still.', model_limit: 1000, note: '' },
    first_frame: { source: 'reference_upload', description: 'approved' }, scene_ir: { entities: [], actions: [], layers: 0, execution_status: 'ready' } } };
  const html = productionView(st);
  assert.match(html, /Shot plan/);
  assert.match(html, /The kettle &lt;boils&gt;/);
  assert.match(html, /negative phrasing/);
  assert.match(buttonTag(html, 'direct'), /data-text="slower"/);
  assert.match(html, /Kept out of the video prompt/);
  assert.match(html, /class="preflight"/);
  assert.match(html, /Advanced/);
  assert.doesNotMatch(html, /Blender/);
});

test('review shows frame-check findings with confidence and a one-click direction', () => {
  const g = gen({ quality: { verdict: 'problems', summary: '1 problem', limits: 'Frame statistics only.', note: null, metrics: { first_frame_similarity: 0.4 },
    findings: [{ code: 'possible_cut', severity: 'problem', confidence: 'medium', message: 'A cut at 2.0 s', suggestion: 'Ask for one shot', at_seconds: 2, refinement: 'one continuous shot, slower' }] } });
  const c = clip('1', { status: 'generated', generations: [g] });
  const html = reviewView(state(project([c]), { stage: 'review', clipId: '1' }));
  assert.match(html, /problems found/);
  assert.match(html, /medium confidence/);
  assert.match(html, /matches the first frame 40%/);
  assert.match(buttonTag(html, 'direct'), /data-text="one continuous shot, slower"/);
});

test('final video offers music and voiceover with mix settings', () => {
  const p = project([clip('1')], { compile: { ready: false, blockers: [], compilations: [], latest: null,
    audio: { music: { filename: 'song.mp3', duration_seconds: 30 }, voiceover: null, settings: { keep_clip_audio: true, clip_volume_db: 0, music_volume_db: -12,
      voiceover_volume_db: 0, voiceover_offset_seconds: 0, duck_music_under_voice: true, fade_out_seconds: 1.5, normalize: true } } } });
  const html = compileView(state(p, { stage: 'compile' }));
  assert.match(html, /Background music/);
  assert.match(html, /song\.mp3/);
  assert.match(html, /data-role="voiceover"/);
  assert.match(html, /Normalise loudness/);
});

test('keyframe workflow: end keyframes edit the first frame and the next clip can chain', () => {
  const end = refSlot({ slot_id: 'e1', role: 'end_state', label: 'Clip 1 — end state', required: false, edits_first_frame: true, versions: [] });
  const waiting = refSlot({ slot_id: 'e2', role: 'end_state', label: 'Clip 2 — end state', required: false, edits_first_frame: false, versions: [] });
  const chain = refSlot({ slot_id: 'f2', role: 'first_frame', label: 'Clip 2 — first frame', can_chain: true, versions: [] });
  const html = referencesView(refState(refsData([end, waiting, chain])));
  assert.match(html, /Generate from first frame/);
  assert.match(html, /same layout, labels and style/);
  assert.match(html, /Approve this clip’s first frame first/);
  assert.match(buttonTag(html, 'ref-chain'), /data-slot="f2"/);
});
