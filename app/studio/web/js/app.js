import { api, subscribe, ApiError } from './api.js';
import { appView } from './views.js';
import { activeGeneration, newRequestId, nextAction, sequenceQueue } from './rules.js';

const MAX_STORYBOARD_BYTES = 5 * 1024 * 1024;
const state = {
  route: { page: 'dashboard' },
  projects: [],
  project: null,
  loading: false,
  loadError: null,
  options: {},
  storyboardDetail: null,
  refs: null,
  refsRevision: null,
  upload: { report: null, text: null, filename: null, busy: false, error: null },
  ui: {
    busy: {}, editClipId: null, splitClipId: null, reviewVersionId: null, compareVersionId: null,
    confirmPaid: false, ackFirst: false, decisionNote: '', sequence: null, replacing: false, requestIds: {},
    refSel: {}, refEdit: {}, refDraft: {}, refProvider: null, refConfirmPaid: false, promptDraft: {},
  },
  toast: null,
  connected: false,
};

const root = document.getElementById('app');
let renderDeferred = false;
let toastTimer = null;
let unsubscribe = null;
let refreshTimer = null;

// ------------------------------------------------------------------ render

function isEditing() {
  const el = document.activeElement;
  return Boolean(el && root.contains(el) && /^(INPUT|TEXTAREA|SELECT)$/.test(el.tagName) && el.type !== 'checkbox' && el.type !== 'file');
}
function isPlaying() {
  return Array.from(root.querySelectorAll('video')).some((v) => !v.paused && !v.ended);
}
function render(force = false) {
  if (!force && (isEditing() || isPlaying() || (state.ui.editClipId && state.route.stage === 'breakdown'))) {
    renderDeferred = true;
    return;
  }
  renderDeferred = false;
  const scroll = window.scrollY;
  root.innerHTML = appView(state);
  window.scrollTo(0, scroll);
}
function flushDeferred() {
  if (renderDeferred && !isEditing() && !isPlaying()) render(true);
}
document.addEventListener('focusout', () => setTimeout(flushDeferred, 0));
document.addEventListener('pause', () => setTimeout(flushDeferred, 0), true);
document.addEventListener('ended', (event) => {
  if (event.target && event.target.id === 'sequence-video') advanceSequence();
  else setTimeout(flushDeferred, 0);
}, true);

function toast(text, tone = 'info') {
  state.toast = { text, tone };
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => { state.toast = null; render(); }, tone === 'bad' ? 9000 : 4500);
  render(true);
}
function fail(error) {
  if (error instanceof ApiError) {
    toast(error.message, 'bad');
    return error;
  }
  console.error(error);
  toast(String(error && error.message ? error.message : error), 'bad');
  return error;
}
async function busy(key, work) {
  state.ui.busy[key] = true;
  render(true);
  try { return await work(); } catch (error) { fail(error); return undefined; } finally { state.ui.busy[key] = false; render(true); }
}

// ----------------------------------------------------------------- routing

function parseRoute() {
  const hash = location.hash.replace(/^#/, '') || '/';
  const [path, query] = hash.split('?');
  const parts = path.split('/').filter(Boolean);
  const params = new URLSearchParams(query || '');
  if (parts[0] === 'p' && parts[1]) {
    return { page: 'project', pid: parts[1], stage: parts[2] || 'storyboard', clipId: parts[3] || null, version: params.get('v') };
  }
  return { page: 'dashboard' };
}

async function onRoute() {
  const previous = state.route;
  state.route = parseRoute();
  state.ui.splitClipId = null;
  if (previous.stage !== state.route.stage || previous.clipId !== state.route.clipId) {
    state.ui.editClipId = null;
    state.ui.compareVersionId = null;
    state.ui.reviewVersionId = state.route.version || null;
    state.ui.confirmPaid = false;
    state.ui.ackFirst = false;
    state.ui.decisionNote = '';
  } else if (state.route.version) {
    state.ui.reviewVersionId = state.route.version;
  }
  if (state.route.page === 'dashboard') {
    closeProject();
    await loadProjects();
    render(true);
    return;
  }
  if (!state.project || state.project.project_id !== state.route.pid) {
    await openProject(state.route.pid);
  } else {
    ensureStageData();
    render(true);
  }
}

function closeProject() {
  if (unsubscribe) unsubscribe();
  unsubscribe = null;
  state.project = null;
  state.options = {};
  state.storyboardDetail = null;
  state.refs = null;
  state.refsRevision = null;
  state.continuity = null;
  state.upload = { report: null, text: null, filename: null, busy: false, error: null };
}

async function loadProjects() {
  try { state.projects = (await api.listProjects()).projects; } catch (error) { fail(error); }
}

async function openProject(pid) {
  closeProject();
  state.loading = true;
  state.loadError = null;
  render(true);
  try {
    state.project = await api.getProject(pid);
    state.loading = false;
    unsubscribe = subscribe(pid, () => scheduleRefresh(), (ok) => { state.connected = ok; });
    ensureStageData();
  } catch (error) {
    state.loading = false;
    state.loadError = error.message;
  }
  render(true);
}

function scheduleRefresh() {
  clearTimeout(refreshTimer);
  refreshTimer = setTimeout(refreshProject, 150);
}
async function refreshProject() {
  if (!state.project) return;
  try {
    const next = await api.getProject(state.project.project_id);
    if (!state.project || state.project.project_id !== next.project_id) return;
    const changed = next.revision !== state.project.revision;
    state.project = next;
    if (changed) { ensureStageData(); render(); }
  } catch (error) { /* transient; the next event or poll retries */ }
}
setInterval(() => { if (state.project && (state.project.active_job || !state.connected)) refreshProject(); }, 3000);

function currentClip() {
  const p = state.project;
  if (!p) return null;
  const id = state.route.clipId;
  return p.clips.find((c) => c.clip_id === id) || null;
}

function optionKey(clip, project) {
  const idx = project.clips.findIndex((c) => c.clip_id === clip.clip_id);
  const prev = project.clips[idx - 1];
  return [clip.fingerprint, prev ? prev.status : 'none', prev ? prev.approved_generation_id : '', clip.reference_image?.sha256 || ''].join('|');
}

function ensureStageData() {
  const p = state.project;
  if (!p) return;
  if (state.route.stage === 'storyboard' && p.storyboard && !state.storyboardDetail) {
    api.storyboard(p.project_id).then((d) => { state.storyboardDetail = d; render(); }).catch(fail);
  }
  const refsKey = `${p.revision}|${state.ui.refProvider || ''}`;
  if (state.route.stage === 'references' && p.storyboard && state.refsRevision !== refsKey) {
    const revision = refsKey;
    state.refsRevision = revision;
    // Prompts are previewed for the provider selected on the page.
    api.references(p.project_id, state.ui.refProvider)
      .then((data) => { if (state.project && state.refsRevision === revision) { state.refs = data; render(); } })
      .catch((error) => { state.refsRevision = null; fail(error); });
  }
  if (state.route.stage === 'production' && p.clips.length) {
    // Same fallback as productionView, so the clip shown is the clip loaded.
    const fallbackId = nextAction(p).clipId;
    const clip = currentClip() || p.clips.find((c) => c.clip_id === fallbackId) || p.clips[0];
    const key = optionKey(clip, p);
    const cached = state.options[clip.clip_id];
    if (!cached || (cached.key !== key && !cached.loading)) {
      state.options[clip.clip_id] = { ...(cached || {}), loading: !cached, key };
      api.clipOptions(p.project_id, clip.clip_id)
        .then((data) => { state.options[clip.clip_id] = { ...data, key }; render(); })
        .catch((error) => { state.options[clip.clip_id] = { error: error.message, key }; render(); });
    }
  }
}

function applyProject(response) {
  if (response && response.project) state.project = response.project;
  state.storyboardDetail = null;
  ensureStageData();
}

// The clip the production view is showing (its fallback must match the view's).
function shownClipId() {
  const p = state.project;
  return state.route.clipId || nextAction(p).clipId || p.clips[0].clip_id;
}

function applyRefs(response) {
  if (response && response.references) state.refs = response.references;
  scheduleRefresh();
}
function refGenerateBody() {
  const provider = state.ui.refProvider || (state.refs && state.refs.default_provider) || null;
  return { provider, confirm_paid: state.ui.refConfirmPaid, request_id: newRequestId() };
}

// ----------------------------------------------------------------- actions

function formPatch(form, clip) {
  const data = new FormData(form);
  const scene = clip.scene;
  const patch = {};
  const text = ['visual_description', 'action', 'dialogue', 'shot_intent', 'blocking', 'negative_prompt', 'visual_continuity'];
  for (const key of text) if (data.has(key) && (data.get(key) || '') !== (scene[key] || '')) patch[key] = data.get(key);
  if (data.get('name') !== clip.name) patch.name = data.get('name');
  const duration = parseInt(data.get('duration_seconds'), 10);
  if (!Number.isNaN(duration) && duration !== clip.duration_seconds) patch.duration_seconds = duration;
  for (const group of ['camera', 'continuity']) {
    const sub = {};
    for (const [name, value] of data.entries()) {
      if (name.startsWith(`${group}.`)) {
        const k = name.slice(group.length + 1);
        if ((value || '') !== (scene[group]?.[k] || '')) sub[k] = value;
      }
    }
    if (Object.keys(sub).length) patch[group] = sub;
  }
  return patch;
}

const actions = {
  'open-project': (d) => {
    const status = (state.projects.find((p) => p.project_id === d.pid) || {}).status;
    const stage = { new: 'storyboard', storyboard_ready: 'breakdown', in_progress: 'production', ready_to_compile: 'compile', compiling: 'compile', completed: 'compile' }[status] || 'storyboard';
    location.hash = `#/p/${d.pid}/${stage}`;
  },
  'goto-stage': (d) => { location.hash = `#/p/${state.project.project_id}/${d.stage}`; },
  'dismiss-toast': () => { state.toast = null; render(true); },

  'confirm-upload': () => busy('upload', async () => {
    const response = await api.uploadStoryboard(state.project.project_id, state.upload.text, state.upload.filename || 'storyboard.json');
    state.upload = { report: null, text: null, filename: null, busy: false, error: null };
    state.ui.replacing = false;
    applyProject(response);
    toast(`Storyboard accepted: ${response.project.clips.length} clips created.`, 'ok');
    location.hash = `#/p/${state.project.project_id}/breakdown`;
  }),
  'discard-upload': () => { state.upload = { report: null, text: null, filename: null, busy: false, error: null }; state.ui.replacing = false; render(true); },
  'replace-storyboard': () => { state.ui.replacing = true; render(true); },
  'validate-pasted': () => validateText(document.getElementById('storyboard-paste').value, 'pasted.json'),

  'edit-clip': (d) => { state.ui.editClipId = d.clip; render(true); },
  'cancel-edit': () => { state.ui.editClipId = null; render(true); },
  'edit-in-breakdown': (d) => { state.ui.editClipId = d.clip; location.hash = `#/p/${state.project.project_id}/breakdown`; },
  'save-clip': (d) => busy('save', async () => {
    const clip = state.project.clips.find((c) => c.clip_id === d.clip);
    const form = document.querySelector(`form[data-form="clip-edit"][data-clip="${d.clip}"]`);
    const patch = formPatch(form, clip);
    if (!Object.keys(patch).length) { state.ui.editClipId = null; return toast('No changes to save.', 'info'); }
    const response = await api.updateClip(state.project.project_id, d.clip, patch);
    state.ui.editClipId = null;
    applyProject(response);
    const r = response.result;
    toast(r.approval_invalidated ? 'Saved. The clip\'s approval was withdrawn.' : 'Saved.', r.approval_invalidated ? 'warn' : 'ok');
    if (r.downstream_flagged && r.downstream_flagged.length) toast(`${r.downstream_flagged.length} later clip(s) flagged for review.`, 'warn');
  }),
  'revert-clip': (d) => busy('save', async () => {
    if (!confirm('Revert this clip to its original storyboard definition?')) return;
    applyProject(await api.revertClip(state.project.project_id, d.clip));
    state.ui.editClipId = null;
    toast('Reverted to the original definition.', 'ok');
  }),
  'revert-all': () => busy('save', async () => {
    if (!confirm('Rebuild the whole breakdown from the original storyboard? Split/merged clips are archived (history kept).')) return;
    applyProject(await api.revertBreakdown(state.project.project_id));
    toast('Breakdown reverted to the original storyboard.', 'ok');
  }),
  'split-open': (d) => { state.ui.splitClipId = d.clip; render(true); },
  'cancel-split': () => { state.ui.splitClipId = null; render(true); },
  'merge-next': (d) => busy('save', async () => {
    const p = state.project;
    const index = p.clips.findIndex((c) => c.clip_id === d.clip);
    applyProject(await api.merge(p.project_id, d.clip, p.clips[index + 1].clip_id));
    toast('Clips merged. Review the combined description.', 'ok');
  }),
  'move-clip': (d) => busy('save', async () => {
    const p = state.project;
    const order = p.clips.map((c) => c.clip_id);
    const i = order.indexOf(d.clip);
    const j = i + parseInt(d.dir, 10);
    if (j < 0 || j >= order.length) return;
    [order[i], order[j]] = [order[j], order[i]];
    applyProject(await api.reorder(p.project_id, order));
  }),
  'flag-review': (d) => busy('save', async () => { applyProject(await api.updateClip(state.project.project_id, d.clip, { needs_review: true })); }),
  'dismiss-flags': (d) => busy('save', async () => { applyProject(await api.dismissFlags(state.project.project_id, d.clip)); }),

  'set-backend': (d) => busy('backend', async () => {
    const clipId = shownClipId();
    const response = await api.setBackend(state.project.project_id, clipId, d.mode, d.backend || null, d.model || null);
    applyProject(response);
    if (response.result.approval_invalidated) toast('Backend changed: the clip\'s approval was withdrawn.', 'warn');
  }),
  'save-video-prompt': (d) => busy('prompt', async () => {
    const draft = state.ui.promptDraft[d.clip];
    const el = document.querySelector(`textarea[data-prompt-clip="${d.clip}"]`);
    const text = draft ?? (el ? el.value : '');
    applyProject(await api.setVideoPrompt(state.project.project_id, d.clip, text));
    delete state.ui.promptDraft[d.clip];
    toast('Prompt saved. It will be sent exactly as written; earlier versions keep their own prompts.', 'ok');
  }),
  'restore-video-prompt': (d) => busy('prompt', async () => {
    applyProject(await api.setVideoPrompt(state.project.project_id, d.clip, null));
    delete state.ui.promptDraft[d.clip];
    toast('Restored the prompt compiled from the storyboard.', 'ok');
  }),
  'clear-reference': (d) => busy('save', async () => { applyProject(await api.clearReference(state.project.project_id, d.clip)); }),
  'save-settings': (d) => busy('save', async () => {
    const form = document.querySelector(`form[data-form="clip-settings"][data-clip="${d.clip}"]`);
    const data = new FormData(form);
    const w = parseInt(data.get('rw'), 10);
    const h = parseInt(data.get('rh'), 10);
    const fr = parseInt(data.get('frame_rate'), 10);
    const settings = {
      resolution: !Number.isNaN(w) && !Number.isNaN(h) ? [w, h] : null,
      frame_rate: Number.isNaN(fr) ? null : fr,
      visual_style: (data.get('visual_style') || '').trim() || null,
      prompt_style: data.get('prompt_style') === 'detailed' ? 'detailed' : null,
    };
    applyProject(await api.updateClip(state.project.project_id, d.clip, { settings }));
    toast('Settings saved.', 'ok');
  }),
  generate: (d) => busy('generate', async () => {
    const p = state.project;
    const clip = p.clips.find((c) => c.clip_id === d.clip);
    if (clip.status === 'approved' && !confirm('This clip is approved. Generating a new version withdraws its approval (the approved video stays in the history). Continue?')) return;
    const requestId = state.ui.requestIds[clip.clip_id] || (state.ui.requestIds[clip.clip_id] = newRequestId());
    const body = {
      request_id: requestId,
      confirm_paid: state.ui.confirmPaid,
      confirm_reopen: clip.status === 'approved',
      acknowledge_first_frame: state.ui.ackFirst,
    };
    try {
      let response;
      try {
        response = await api.generate(p.project_id, clip.clip_id, body);
      } catch (error) {
        // Same inputs as a rejected version: ask before spending again.
        if (!(error instanceof ApiError) || error.code !== 'repeat_of_rejected') throw error;
        if (!confirm(`${error.message}\n\nGenerate anyway?`)) { delete state.ui.requestIds[clip.clip_id]; return; }
        response = await api.generate(p.project_id, clip.clip_id, { ...body, confirm_repeat: true });
      }
      delete state.ui.requestIds[clip.clip_id];
      applyProject(response);
      toast('Generation started.', 'ok');
    } catch (error) {
      delete state.ui.requestIds[clip.clip_id];
      throw error;
    }
  }),
  'cancel-gen': (d) => busy('cancel', async () => { applyProject(await api.cancel(state.project.project_id, d.clip, d.gen)); toast('Cancellation requested.', 'info'); }),
  'resume-gen': (d) => busy('generate', async () => {
    applyProject(await api.resume(state.project.project_id, d.clip, d.gen, state.ui.confirmPaid));
    toast('Resuming the generation.', 'ok');
  }),

  direct: (d) => busy('direct', async () => {
    const response = await api.direct(state.project.project_id, d.clip, d.text);
    applyProject(response);
    const r = response.result || {};
    const how = r.interpreted && r.interpreted.understood ? 'Shot plan updated.' : 'Added as an action beat in the shot plan.';
    toast(r.authored_prompt_kept ? `${how} Your hand-edited prompt is still used until you restore the composed one.` : how, r.authored_prompt_kept ? 'warn' : 'ok');
  }),
  'direct-reset': (d) => busy('direct', async () => {
    applyProject(await api.direct(state.project.project_id, d.clip, null, true));
    toast('Direction reset to the storyboard.', 'ok');
  }),
  reanalyse: (d) => busy('quality', async () => {
    await api.reanalyse(state.project.project_id, d.clip, d.gen);
    await refreshProject();
    toast('Frames analysed.', 'ok');
  }),
  'check-continuity': () => busy('continuity', async () => {
    state.continuity = await api.continuity(state.project.project_id);
    render(true);
  }),
  'audio-remove': (d) => busy('audio', async () => {
    applyProject(await api.removeAudio(state.project.project_id, d.role));
    toast('Removed from the mix (the file is kept for earlier compilations).', 'ok');
  }),
  'audio-save': () => busy('audio', async () => {
    const form = document.querySelector('form[data-form="audio"]');
    const data = new FormData(form);
    const patch = {};
    for (const name of ['music_volume_db', 'voiceover_volume_db', 'voiceover_offset_seconds', 'fade_out_seconds', 'clip_volume_db']) {
      const value = parseFloat(data.get(name));
      if (!Number.isNaN(value)) patch[name] = value;
    }
    for (const name of ['keep_clip_audio', 'duck_music_under_voice', 'normalize']) patch[name] = data.get(name) === 'on';
    applyProject(await api.audioSettings(state.project.project_id, patch));
    toast('Sound settings saved. Compile again to apply them.', 'ok');
  }),
  'select-version': (d) => { state.ui.reviewVersionId = d.gen; render(true); },
  approve: (d) => busy('decide', async () => {
    const note = document.getElementById('decision-note')?.value || '';
    applyProject(await api.approve(state.project.project_id, d.clip, d.gen, note));
    state.ui.decisionNote = '';
    toast('Clip approved.', 'ok');
  }),
  reject: (d) => busy('decide', async () => {
    const note = document.getElementById('decision-note')?.value || '';
    applyProject(await api.reject(state.project.project_id, d.clip, d.gen, note));
    state.ui.decisionNote = '';
    toast('Version rejected. Edit the clip or generate another version.', 'warn');
  }),
  reopen: (d) => busy('decide', async () => {
    applyProject(await api.reopen(state.project.project_id, d.clip));
    toast('Clip reopened; its approval was withdrawn.', 'warn');
  }),
  // -- references ---------------------------------------------------------
  'ref-prepare': () => busy('refPrepare', async () => {
    const r = await api.prepareReferences(state.project.project_id);
    applyRefs(r);
    toast(`Reference plan: ${r.result.added} new, ${r.result.archived} archived. Nothing was generated.`, 'ok');
  }),
  'ref-select': (d) => { state.ui.refSel[d.slot] = d.version; render(true); },
  'ref-toggle-edit': (d) => {
    state.ui.refEdit[d.slot] = !state.ui.refEdit[d.slot];
    if (!state.ui.refEdit[d.slot]) delete state.ui.refDraft[d.slot];
    render(true);
  },
  'ref-generate-all': (d) => busy('refAll', async () => {
    const r = await api.generateReferences(state.project.project_id, { ...refGenerateBody(), include_optional: d.optional === '1' });
    applyRefs(r);
    toast(`${r.queued.length} reference image(s) queued. Queued images can be cancelled until they start.`, 'ok');
  }),
  'ref-cancel': (d) => busy(`ref-${d.slot}`, async () => {
    applyRefs(await api.cancelReference(state.project.project_id, d.slot, d.version));
    toast('Cancelled before sending; no provider request was made.', 'ok');
  }),
  'ref-generate': (d) => busy(`ref-${d.slot}`, async () => {
    const r = await api.generateReference(state.project.project_id, d.slot, refGenerateBody());
    applyRefs(r);
    toast('A new version is being generated; earlier versions are kept.', 'ok');
  }),
  'ref-save-prompt': (d) => busy(`ref-${d.slot}`, async () => {
    // Read from the draft kept in state: a re-render may have replaced the form.
    const form = document.querySelector(`form[data-form="ref-prompt"][data-slot="${d.slot}"]`);
    const data = form ? new FormData(form) : new FormData();
    const draft = state.ui.refDraft[d.slot] || {};
    const slot = state.refs.slots.find((s) => s.slot_id === d.slot);
    const compiled = slot.compiled_prompt || {};
    const prompt = String(draft.prompt ?? data.get('prompt') ?? '').trim();
    const negative = String(draft.negative ?? data.get('negative') ?? '').trim();
    const patch = {
      prompt_override: prompt && prompt !== (compiled.text || '') ? prompt : null,
      negative_prompt_override: negative && negative !== (compiled.negative || '') ? negative : null,
    };
    applyRefs(await api.updateReferenceSlot(state.project.project_id, d.slot, patch));
    state.ui.refEdit[d.slot] = false;
    delete state.ui.refDraft[d.slot];
    toast('Prompt saved. Regenerate to use it.', 'ok');
  }),
  'ref-reset-prompt': (d) => busy(`ref-${d.slot}`, async () => {
    applyRefs(await api.updateReferenceSlot(state.project.project_id, d.slot, { prompt_override: null, negative_prompt_override: null }));
    toast('Prompt reset to the compiled version.', 'ok');
  }),
  'ref-approve': (d) => busy(`ref-${d.slot}`, async () => {
    const r = await api.approveReference(state.project.project_id, d.slot, d.version);
    applyRefs(r);
    delete state.ui.refSel[d.slot];
    toast(r.result.first_frame_for_clip ? 'Approved — now the clip\'s first frame.' : 'Reference approved.', 'ok');
    if (r.result.approval_invalidated) toast('The clip\'s video approval was withdrawn because its first frame changed.', 'warn');
  }),
  'ref-chain': (d) => busy(`ref-${d.slot}`, async () => {
    applyRefs(await api.chainReference(state.project.project_id, d.slot));
    toast('Added the previous clip’s end keyframe as a new version. Approve it to make the clips join exactly.', 'ok');
  }),
  'ref-unapprove': (d) => busy(`ref-${d.slot}`, async () => {
    applyRefs(await api.unapproveReference(state.project.project_id, d.slot));
    toast('Approval withdrawn.', 'warn');
  }),
  'ref-skip': (d) => busy(`ref-${d.slot}`, async () => {
    applyRefs(await api.skipReference(state.project.project_id, d.slot, d.skip === '1'));
  }),

  'play-sequence': () => {
    const queue = sequenceQueue(state.project);
    if (!queue.length) return;
    state.ui.sequence = { queue, index: 0 };
    render(true);
  },
  'stop-sequence': () => { state.ui.sequence = null; render(true); },
  compile: () => busy('compile', async () => {
    applyProject(await api.compile(state.project.project_id, `comp_${newRequestId().slice(0, 10)}`));
    toast('Compilation started.', 'ok');
  }),
};

function advanceSequence() {
  const seq = state.ui.sequence;
  if (!seq) return;
  if (seq.index + 1 >= seq.queue.length) { state.ui.sequence = null; render(true); return; }
  seq.index += 1;
  const video = document.getElementById('sequence-video');
  video.src = seq.queue[seq.index].url;
  video.play().catch(() => {});
  const now = document.getElementById('sequence-now');
  const pos = document.getElementById('sequence-pos');
  if (now) now.textContent = seq.queue[seq.index].name;
  if (pos) pos.textContent = String(seq.index + 1);
}

async function validateText(text, filename) {
  state.upload = { report: null, text: null, filename, busy: true, error: null };
  render(true);
  try {
    if (!text || !text.trim()) throw new Error('The file is empty.');
    if (new Blob([text]).size > MAX_STORYBOARD_BYTES) throw new Error('The storyboard exceeds the 5 MB upload limit.');
    const report = await api.validateStoryboard(text);
    state.upload = { report, text, filename, busy: false, error: null };
  } catch (error) {
    state.upload = { report: null, text: null, filename, busy: false, error: error.message };
  }
  render(true);
}

// ------------------------------------------------------------------ events

document.addEventListener('click', (event) => {
  const el = event.target.closest('[data-action]');
  if (!el || el.disabled) return;
  const handler = actions[el.dataset.action];
  if (handler) {
    event.preventDefault();
    Promise.resolve(handler(el.dataset)).catch(fail);
  }
});

document.addEventListener('submit', (event) => {
  const form = event.target.closest('form[data-form]');
  if (!form) return;
  event.preventDefault();
  const kind = form.dataset.form;
  if (kind === 'create-project') {
    const name = new FormData(form).get('name');
    busy('create', async () => {
      const project = await api.createProject(String(name));
      location.hash = `#/p/${project.project_id}/storyboard`;
    });
  } else if (kind === 'split') {
    const at = parseInt(new FormData(form).get('at'), 10);
    busy('save', async () => {
      const response = await api.splitClip(state.project.project_id, form.dataset.clip, at);
      state.ui.splitClipId = null;
      applyProject(response);
      toast('Clip split into two. Review each part.', 'ok');
    });
  } else if (kind === 'ref-prompt') {
    actions['ref-save-prompt']({ slot: form.dataset.slot });
  } else if (kind === 'clip-edit') {
    actions['save-clip']({ clip: form.dataset.clip });
  } else if (kind === 'direct') {
    const text = String(new FormData(form).get('text') || '').trim();
    if (text) actions.direct({ clip: form.dataset.clip, text }).catch(fail);
  } else if (kind === 'audio') {
    actions['audio-save']().catch(fail);
  }
});

document.addEventListener('change', (event) => {
  const el = event.target;
  if (el.dataset.field === 'confirmPaid') { state.ui.confirmPaid = el.checked; return; }
  if (el.dataset.field === 'ackFirst') { state.ui.ackFirst = el.checked; return; }
  if (el.dataset.field === 'refConfirmPaid') { state.ui.refConfirmPaid = el.checked; return; }
  if (el.dataset.change === 'ref-provider') { state.ui.refProvider = el.value; state.ui.refConfirmPaid = false; ensureStageData(); render(true); return; }
  if (el.dataset.change === 'ref-upload' && el.files && el.files[0]) {
    const file = el.files[0];
    const sid = el.dataset.slot;
    busy(`ref-${sid}`, async () => {
      applyRefs(await api.uploadReferenceVersion(state.project.project_id, sid, file, file.name));
      toast('Image added as a new version. Approve it to use it.', 'ok');
    });
    return;
  }
  const kind = el.dataset.change;
  if (kind === 'pick-storyboard' && el.files && el.files[0]) {
    const file = el.files[0];
    if (file.size > MAX_STORYBOARD_BYTES) { state.upload = { report: null, text: null, filename: file.name, busy: false, error: 'The file exceeds the 5 MB upload limit.' }; render(true); return; }
    file.text().then((text) => validateText(text, file.name));
  } else if (kind === 'upload-reference' && el.files && el.files[0]) {
    const file = el.files[0];
    busy('save', async () => {
      applyProject(await api.uploadReference(state.project.project_id, el.dataset.clip, file, file.name));
      toast('Reference image saved.', 'ok');
    });
  } else if (kind === 'use-end-frame') {
    busy('save', async () => {
      applyProject(await api.updateClip(state.project.project_id, el.dataset.clip, { settings: { use_end_frame: el.checked ? null : false } }));
    });
  } else if (kind === 'audio-upload' && el.files && el.files[0]) {
    const file = el.files[0];
    busy('audio', async () => {
      applyProject(await api.uploadAudio(state.project.project_id, el.dataset.role, file, file.name));
      toast('Audio added. Compile to hear it in the final video.', 'ok');
    });
  } else if (kind === 'compare-version') {
    state.ui.compareVersionId = el.value || null;
    render(true);
  }
});

document.addEventListener('input', (event) => {
  if (event.target.id === 'decision-note') state.ui.decisionNote = event.target.value;
  if (event.target.dataset && event.target.dataset.promptClip) state.ui.promptDraft[event.target.dataset.promptClip] = event.target.value;
  const form = event.target.closest && event.target.closest('form[data-form="ref-prompt"]');
  if (form) {
    const sid = form.dataset.slot;
    state.ui.refDraft[sid] = { ...(state.ui.refDraft[sid] || {}), [event.target.name]: event.target.value };
  }
});

window.addEventListener('hashchange', onRoute);
api.health().then((h) => { state.connected = true; }).catch(() => {});
onRoute();
