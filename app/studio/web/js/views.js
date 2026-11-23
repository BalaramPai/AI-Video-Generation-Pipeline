// View functions: state in, HTML string out. No DOM access, so they can be
// unit-tested under Node. All dynamic text goes through esc().
import {
  esc, statusMeta, fmtSeconds, fmtDateTime, PROJECT_STATUS, generateState, approveState, compileState,
  progress, timelineSegments, junctions, nextAction, backendLabel, canMergeWithNext, canSplit,
  completedVersions, activeGeneration,
} from './rules.js';

export const STAGES = [
  ['storyboard', 'Storyboard'],
  ['breakdown', 'Breakdown'],
  ['references', 'References'],
  ['production', 'Production'],
  ['review', 'Clip review'],
  ['master', 'Master review'],
  ['compile', 'Compilation'],
];

const chip = (label, tone = 'muted', title = '') =>
  `<span class="chip chip-${tone}"${title ? ` title="${esc(title)}"` : ''}>${esc(label)}</span>`;
const statusChip = (status) => {
  const m = statusMeta(status);
  return chip(m.label, m.tone);
};
const projectChip = (status) => {
  const m = PROJECT_STATUS[status] || { label: status, tone: 'muted' };
  return chip(m.label, m.tone);
};
const banner = (tone, html) => `<div class="banner banner-${tone}" role="status">${html}</div>`;
const empty = (title, text, action = '') =>
  `<div class="empty"><h3>${esc(title)}</h3><p>${esc(text)}</p>${action}</div>`;
const btn = (label, action, attrs = {}, { kind = 'secondary', disabled = false, reason = '' } = {}) => {
  const data = Object.entries(attrs).map(([k, v]) => ` data-${k}="${esc(v)}"`).join('');
  return `<button class="btn btn-${kind}" type="button" data-action="${action}"${data}${disabled ? ' disabled' : ''}${
    reason ? ` title="${esc(reason)}"` : ''}>${esc(label)}</button>`;
};
const field = (label, input, hint = '') =>
  `<label class="field"><span class="field-label">${esc(label)}</span>${input}${hint ? `<span class="hint">${esc(hint)}</span>` : ''}</label>`;
const spinner = (text) => `<div class="loading"><span class="spin"></span>${esc(text)}</div>`;

// ---------------------------------------------------------------- dashboard

export function dashboardView(state) {
  const projects = state.projects || [];
  const cards = projects.map((p) => {
    const pct = p.clip_count ? Math.round((p.approved_count / p.clip_count) * 100) : 0;
    return `<article class="card project-card">
      <header><h3>${esc(p.name)}</h3>${projectChip(p.status)}</header>
      <p class="muted">${esc(p.title || 'No storyboard yet')}${p.video_type ? ` · ${esc(p.video_type)}` : ''}</p>
      <div class="progress" aria-label="Approval progress"><span style="width:${pct}%"></span></div>
      <p class="small">${p.approved_count}/${p.clip_count} clips approved · ${fmtSeconds(p.total_seconds)} total</p>
      <p class="small muted">Updated ${esc(fmtDateTime(p.updated_at))}</p>
      <footer>
        ${btn(p.status === 'new' ? 'Open' : p.status === 'completed' ? 'Open' : 'Resume', 'open-project', { pid: p.project_id }, { kind: 'primary' })}
        ${p.final_video_url ? `<a class="btn btn-secondary" href="#/p/${esc(p.project_id)}/compile">Final video</a>` : ''}
      </footer>
    </article>`;
  }).join('');
  return `<section class="page">
    <div class="page-head"><div><h1>Projects</h1><p class="muted">Each project has its own workspace, storyboard, clips and outputs.</p></div></div>
    <form class="card inline-form" data-form="create-project">
      ${field('New project name', '<input id="new-project-name" name="name" maxlength="120" placeholder="e.g. Product launch explainer" required>')}
      <button class="btn btn-primary" type="submit" ${state.ui.busy.create ? 'disabled' : ''}>Create project</button>
    </form>
    ${projects.length ? `<div class="grid cards">${cards}</div>`
      : empty('No projects yet', 'Create a project, then upload a storyboard JSON file to begin.')}
  </section>`;
}

// --------------------------------------------------------------- project shell

export function projectShell(state, inner) {
  const p = state.project;
  const prog = progress(p);
  const hint = nextAction(p);
  const stageNav = STAGES.map(([key, label]) => {
    const active = state.route.stage === key;
    return `<a class="tab${active ? ' active' : ''}" href="#/p/${esc(p.project_id)}/${key}"${active ? ' aria-current="page"' : ''}>${esc(label)}</a>`;
  }).join('');
  const mock = p.mock_mode
    ? banner('mock', '<strong>MOCK PROVIDER MODE.</strong> Runway/Veo/image generation is simulated offline; output is labelled MOCK and nothing is sent to any provider. Blender and FFmpeg work is real.')
    : '';
  return `<section class="page">
    <div class="page-head">
      <div>
        <a class="back" href="#/">← Projects</a>
        <h1>${esc(p.name)} ${projectChip(p.status)}</h1>
        <p class="muted">${esc(p.title || '')}${p.storyboard ? ` · ${esc(p.storyboard.aspect_ratio)} · ${p.clips.length} clips · ${fmtSeconds(p.timeline_seconds)}` : ''}</p>
      </div>
      <div class="next-hint"><span class="small muted">Next</span><a href="#/p/${esc(p.project_id)}/${hint.stage}${hint.clipId ? `/${esc(hint.clipId)}` : ''}">${esc(hint.text)}</a>
        ${p.clips.length ? `<div class="progress"><span style="width:${prog.pct}%"></span></div><span class="small muted">${prog.approved}/${prog.total} approved</span>` : ''}</div>
    </div>
    ${mock}
    <nav class="tabs" aria-label="Production stages">${stageNav}</nav>
    <div class="stage">${inner}</div>
  </section>`;
}

// ---------------------------------------------------------------- storyboard

function reportView(report) {
  if (!report) return '';
  const errors = (report.errors || []).map((e) =>
    `<li><strong>${esc(e.code)}</strong> ${esc(e.message)}${e.path ? ` <code>${esc(e.path)}</code>` : ''}${e.line ? ` <span class="muted">(line ${e.line}, col ${e.column})</span>` : ''}</li>`).join('');
  const warnings = (report.warnings || []).map((w) =>
    `<li>${chip(w.severity || 'warning', w.severity === 'info' ? 'info' : 'warn')} ${esc(w.message)}</li>`).join('');
  const s = report.summary;
  const summary = s ? `<dl class="facts">
      <div><dt>Title</dt><dd>${esc(s.title)}</dd></div>
      <div><dt>Genre (video_type)</dt><dd>${esc(s.video_type || 'not set')} ${s.video_type ? chip(s.genre_recognized ? 'registered strategy' : 'generic strategy', s.genre_recognized ? 'ok' : 'info') : ''}</dd></div>
      <div><dt>Scenes</dt><dd>${s.scene_count}</dd></div>
      <div><dt>Estimated duration</dt><dd>${fmtSeconds(s.computed_duration_seconds)} (${s.computed_duration_seconds}s; declared ${s.declared_duration_seconds}s)</dd></div>
      <div><dt>Aspect ratio</dt><dd>${esc(s.aspect_ratio)}</dd></div>
      <div><dt>Visual style</dt><dd>${esc(s.visual_style)}</dd></div>
      <div class="wide"><dt>Description</dt><dd>${esc(s.description)}</dd></div>
    </dl>` : '';
  const scenes = (report.scenes || []).length ? `<div class="table-wrap"><table class="table">
      <thead><tr><th>#</th><th>Scene</th><th>Time</th><th>Description &amp; action</th><th>Camera</th><th>Backend / capabilities</th></tr></thead>
      <tbody>${report.scenes.map((sc) => `<tr>
        <td>${sc.index + 1}</td><td><code>${esc(sc.id)}</code></td>
        <td>${fmtSeconds(sc.start_seconds)}–${fmtSeconds(sc.start_seconds + sc.duration_seconds)}<br><span class="muted small">${sc.duration_seconds}s</span></td>
        <td><div class="clamp">${esc(sc.visual_description)}</div><div class="small muted clamp">Action: ${esc(sc.action)}</div></td>
        <td class="small">${esc(sc.camera.shot_type)} · ${esc(sc.camera.angle)}<br>${esc(sc.camera.movement)}</td>
        <td class="small">${sc.recommended_backend ? chip(sc.recommended_backend, 'info') : chip('none available', 'bad')}
          ${sc.structured_geometry ? chip('structured geometry', 'ok') : chip('prompt-driven', 'muted', 'No structured geometry: not suitable for deterministic Blender rendering.')}
          ${sc.has_layers ? chip('hybrid layers', 'info') : ''}
          <div class="muted clamp">${esc(sc.backend_reason)}</div></td></tr>`).join('')}</tbody></table></div>` : '';
  return `${report.valid ? '' : banner('bad', `<strong>Blocking validation errors.</strong> This storyboard cannot proceed to production until they are fixed in the source file.<ul>${errors}</ul>`)}
    ${report.valid ? banner('ok', 'Storyboard passed the existing schema and continuity validation.') : ''}
    ${warnings ? `<div class="card"><h3>Warnings &amp; notes</h3><ul class="plain">${warnings}</ul></div>` : ''}
    ${summary ? `<div class="card"><h3>Storyboard</h3>${summary}</div>` : ''}
    ${scenes}`;
}

export function storyboardView(state) {
  const p = state.project;
  const up = state.upload;
  const locked = p.clips.some((c) => c.generations.length);
  let body = '';
  if (up.report) {
    body += `<div class="card"><h3>Selected file${up.filename ? `: ${esc(up.filename)}` : ''}</h3>
      <div class="row">${btn('Use this storyboard', 'confirm-upload', {}, { kind: 'primary', disabled: !up.report.valid || state.ui.busy.upload, reason: up.report.valid ? '' : 'Fix the blocking errors first.' })}
      ${btn('Discard', 'discard-upload')}</div></div>${reportView(up.report)}`;
  } else if (!p.storyboard || state.ui.replacing) {
    body += `<div class="card dropzone" id="dropzone">
      <h3>Upload a storyboard JSON file</h3>
      <p class="muted">The file is validated with the pipeline's existing storyboard rules. Your original is preserved unchanged; edits go to a separate working copy.</p>
      <input id="storyboard-file" type="file" accept=".json,application/json" data-change="pick-storyboard">
      <details><summary>…or paste JSON</summary>
        <textarea id="storyboard-paste" rows="8" spellcheck="false" placeholder="{ &quot;project&quot;: { … } }"></textarea>
        ${btn('Validate pasted JSON', 'validate-pasted')}</details>
      ${up.error ? banner('bad', esc(up.error)) : ''}
      ${up.busy ? spinner('Validating…') : ''}
    </div>`;
  } else {
    const d = state.storyboardDetail;
    const info = p.storyboard;
    body += `<div class="card"><div class="row between"><div>
        <h3>${esc(info.source_filename)}</h3>
        <p class="small muted">Uploaded ${esc(fmtDateTime(info.uploaded_at))} · ${info.size_bytes} bytes · sha256 ${esc(info.sha256.slice(0, 12))}…</p></div>
        <div class="row">
          <a class="btn btn-secondary" href="/api/projects/${esc(p.project_id)}/storyboard/original" download>Download original</a>
          <a class="btn btn-secondary" href="/api/projects/${esc(p.project_id)}/storyboard/working" download>Download working copy</a>
          ${btn('Replace storyboard', 'replace-storyboard', {}, { disabled: locked, reason: locked ? 'This project already has generated clips. Create a new project to use another storyboard.' : '' })}
        </div></div></div>`;
    body += d && d.report ? reportView(d.report) : spinner('Loading storyboard report…');
    body += `<div class="row">${btn('Continue to breakdown →', 'goto-stage', { stage: 'breakdown' }, { kind: 'primary' })}</div>`;
  }
  return body;
}

// ----------------------------------------------------------------- breakdown

function timelineBar(project, activeId) {
  return `<div class="timeline" role="list" aria-label="Clip timeline">${timelineSegments(project).map((s) =>
    `<a role="listitem" class="seg seg-${s.status}${s.clipId === activeId ? ' active' : ''}" style="flex:${s.seconds}" href="#/p/${esc(project.project_id)}/production/${esc(s.clipId)}" title="${esc(s.name)} · ${s.seconds}s · ${esc(statusMeta(s.status).label)}"><span>${esc(s.name)}</span></a>`).join('')}</div>`;
}

function flagsView(clip) {
  if (!clip.flags.length) return '';
  return `<ul class="flags">${clip.flags.map((f) => `<li>${chip('review', 'warn')} ${esc(f.message)}</li>`).join('')}</ul>`;
}

function clipEditor(project, clip) {
  const s = clip.scene;
  const o = clip.original_scene || {};
  const changed = (a, b) => JSON.stringify(a) !== JSON.stringify(b);
  const orig = (value, was) => (changed(value, was) && clip.original_scene
    ? `<span class="orig">Original: ${esc(typeof was === 'object' ? JSON.stringify(was) : was ?? '')}</span>` : '');
  const text = (name, label, rows = 3) => field(label,
    `<textarea name="${name}" rows="${rows}">${esc(s[name] ?? '')}</textarea>`, '') + orig(s[name], o[name]);
  const cam = (name, label) => field(label, `<input name="camera.${name}" value="${esc(s.camera?.[name] ?? '')}">`) + orig(s.camera?.[name], o.camera?.[name]);
  const cont = (name, label) => field(label, `<textarea name="continuity.${name}" rows="2">${esc(s.continuity?.[name] ?? '')}</textarea>`) + orig(s.continuity?.[name], o.continuity?.[name]);
  const structured = clip.structured
    ? banner('info', 'This clip has a structured scene specification/layers in the source storyboard. Text edits change prompts for AI backends; they do <strong>not</strong> change Blender geometry or layer definitions.') : '';
  return `<form class="card editor" data-form="clip-edit" data-clip="${esc(clip.clip_id)}">
    <h3>Edit ${esc(clip.name)} ${clip.modified ? chip('modified from original', 'warn') : chip('original', 'muted')}</h3>
    ${structured}
    <div class="grid two">
      ${field('Clip name', `<input name="name" value="${esc(clip.name)}" maxlength="120">`)}
      ${field('Duration (seconds, 1–10)', `<input name="duration_seconds" type="number" min="1" max="10" step="1" value="${clip.duration_seconds}">`)}
    </div>
    ${orig(s.duration_seconds, o.duration_seconds)}
    ${text('visual_description', 'Visual description', 4)}
    ${text('action', 'Action', 3)}
    ${text('dialogue', 'Dialogue (optional)', 2)}
    <h4>Generation instructions</h4>
    ${text('shot_intent', 'Shot intent', 2)}
    ${text('blocking', 'Blocking', 2)}
    ${text('negative_prompt', 'Avoid (negative prompt)', 2)}
    ${text('visual_continuity', 'Visual continuity notes', 2)}
    <h4>Camera</h4>
    <div class="grid two">${cam('shot_type', 'Shot type')}${cam('angle', 'Angle')}${cam('movement', 'Movement')}${cam('lens', 'Lens (optional)')}</div>
    <h4>Continuity</h4>
    <div class="grid two">${cont('required_start_state', 'Required start state')}${cont('ending_state', 'Ending state')}${cont('character_state', 'Character state')}${cont('environment_state', 'Environment state')}</div>
    <p class="hint">Saving changes withdraws this clip's approval if it had one, and flags later clips that may need review.</p>
    <div class="row">${btn('Save changes', 'save-clip', { clip: clip.clip_id }, { kind: 'primary' })}
      ${btn('Cancel', 'cancel-edit')}
      ${btn('Revert to original', 'revert-clip', { clip: clip.clip_id }, { disabled: !clip.modified, reason: clip.modified ? '' : 'Already matches the original.' })}</div>
  </form>`;
}

export function breakdownView(state) {
  const p = state.project;
  if (!p.storyboard) return empty('No storyboard yet', 'Upload a storyboard to create the production breakdown.', btn('Go to Storyboard', 'goto-stage', { stage: 'storyboard' }, { kind: 'primary' }));
  const editing = state.ui.editClipId;
  const splitting = state.ui.splitClipId;
  const rows = p.clips.map((clip, i) => {
    const merge = canMergeWithNext(p, clip);
    const split = canSplit(clip);
    const busy = Boolean(activeGeneration(clip));
    return `<article class="card clip-row${editing === clip.clip_id ? ' editing' : ''}" data-clip-row="${esc(clip.clip_id)}">
      <div class="clip-idx">${i + 1}</div>
      <div class="clip-main">
        <header><h3>${esc(clip.name)}</h3>${statusChip(clip.status)}
          ${chip(clip.kind, clip.kind === 'original' ? 'muted' : 'info')}
          ${clip.modified ? chip('modified', 'warn') : ''}
          ${clip.structured ? chip('structured', 'info') : ''}</header>
        <p class="small muted">id <code>${esc(clip.clip_id)}</code> · scene <code>${esc(clip.scene_id)}</code> · ${fmtSeconds(clip.start_seconds)}–${fmtSeconds(clip.end_seconds)} (${clip.duration_seconds}s)</p>
        <p class="clamp">${esc(clip.scene.visual_description)}</p>
        <p class="small muted clamp">Action: ${esc(clip.scene.action)}</p>
        ${flagsView(clip)}
        ${clip.status_reason && clip.status !== 'approved' ? `<p class="small warn-text">${esc(clip.status_reason)}</p>` : ''}
        <div class="row wrap">
          ${btn('Edit', 'edit-clip', { clip: clip.clip_id }, { disabled: busy, reason: busy ? 'Generating' : '' })}
          ${btn('Split…', 'split-open', { clip: clip.clip_id }, { disabled: !split.allowed, reason: split.reason })}
          ${btn('Merge with next', 'merge-next', { clip: clip.clip_id }, { disabled: !merge.allowed, reason: merge.reason })}
          ${btn('↑', 'move-clip', { clip: clip.clip_id, dir: -1 }, { disabled: i === 0, reason: 'Move up' })}
          ${btn('↓', 'move-clip', { clip: clip.clip_id, dir: 1 }, { disabled: i === p.clips.length - 1, reason: 'Move down' })}
          ${clip.needs_review ? btn('Mark reviewed', 'dismiss-flags', { clip: clip.clip_id }) : btn('Flag for review', 'flag-review', { clip: clip.clip_id })}
        </div>
        ${splitting === clip.clip_id ? `<form class="inline-form split-form" data-form="split" data-clip="${esc(clip.clip_id)}">
          ${field('Split after (seconds into the clip)', `<input type="number" name="at" min="1" max="${clip.duration_seconds - 1}" value="${Math.max(1, Math.floor(clip.duration_seconds / 2))}">`, 'Whole seconds. Each part keeps the scene context; edit them afterwards.')}
          <button class="btn btn-primary" type="submit">Split clip</button>${btn('Cancel', 'cancel-split')}</form>` : ''}
      </div></article>
      ${editing === clip.clip_id ? clipEditor(p, clip) : ''}`;
  }).join('');
  const archived = p.archived_clips.length
    ? `<details class="card"><summary>${p.archived_clips.length} replaced clip(s) (history kept)</summary><ul class="plain">${p.archived_clips.map((a) =>
      `<li><code>${esc(a.clip_id)}</code> ${esc(a.name)} — ${esc(a.reason)} (${a.generation_count} generation(s) preserved)</li>`).join('')}</ul></details>` : '';
  return `<div class="stack">
    <div class="card"><div class="row between wrap"><div>
      <h3>Production breakdown</h3>
      <p class="small muted">Working copy derived from your original storyboard. Each clip has a stable ID; changes persist immediately. Total ${fmtSeconds(p.timeline_seconds)} (${p.timeline_seconds}s).</p></div>
      ${btn('Revert whole breakdown to original', 'revert-all', {}, { disabled: !p.clips.some((c) => c.modified || c.kind !== 'original') && !p.archived_clips.length, reason: 'Nothing differs from the original storyboard.' })}</div>
      ${timelineBar(p)}</div>
    ${rows}${archived}
    <div class="row">${btn('Continue to production →', 'goto-stage', { stage: 'production' }, { kind: 'primary' })}</div></div>`;
}

// ---------------------------------------------------------------- production

function optionCard(clip, opt, rec, selection) {
  const selected = selection.mode === 'manual' && selection.backend_id === opt.id;
  const reasons = (opt.incompatible_reasons || []).map((r) => `<li>${esc(r)}</li>`).join('');
  const blocking = (opt.blocking_issues || []).map((r) => `<li>${esc(r)}</li>`).join('');
  let tag = '';
  if (!opt.compatible) tag = chip('cannot satisfy this clip', 'bad');
  else if (!opt.ready) tag = chip('not ready on this machine', 'warn');
  else tag = chip('ready', 'ok');
  return `<div class="option${selected ? ' selected' : ''}${opt.compatible ? '' : ' incompatible'}">
    <div class="row between wrap"><div><strong>${esc(opt.label)}</strong>
      ${opt.recommended ? chip('recommended', 'info') : ''}${opt.billable ? chip('billable', 'warn') : ''}${opt.mock ? chip('MOCK', 'mock') : ''}${tag}</div>
      ${btn(selected ? 'Selected' : 'Use this', 'set-backend', { mode: 'manual', backend: opt.id }, { kind: selected ? 'primary' : 'secondary', disabled: selected })}</div>
    <p class="small muted">${esc(opt.detail)}</p>
    ${opt.credentials_configured === false ? `<p class="small warn-text">Credentials are not configured for this provider.</p>` : ''}
    ${reasons ? `<ul class="small bad-text">${reasons}</ul>` : ''}${blocking ? `<ul class="small warn-text">${blocking}</ul>` : ''}
  </div>`;
}

function generationProgress(clip, gen) {
  return `<div class="card running"><div class="row between"><div>${spinner(`${gen.progress?.label || 'Working'} — v${gen.number}`)}
      <p class="small muted">${esc(gen.provider_label)} · started ${esc(fmtDateTime(gen.started_at || gen.created_at))}</p></div>
      ${btn('Cancel', 'cancel-gen', { clip: clip.clip_id, gen: gen.generation_id })}</div>
    <ol class="events">${(gen.events || []).map((e) => `<li>${esc(e.event)} <span class="muted small">${esc(fmtDateTime(e.at))}</span></li>`).join('')}</ol>
    <p class="hint">Progress is reported from pipeline checkpoints; the provider's own percentage is not available. Completion is decided by the real output file.</p></div>`;
}

function versionsTable(project, clip) {
  if (!clip.generations.length) return '<p class="muted">No versions yet.</p>';
  return `<div class="table-wrap"><table class="table"><thead><tr><th>Ver.</th><th>Backend</th><th>Status</th><th>Review</th><th>Created</th><th></th></tr></thead><tbody>${
    clip.generations.map((g) => `<tr>
      <td>v${g.number}${g.generation_id === clip.approved_generation_id ? ' ✓' : ''}</td>
      <td>${esc(g.provider_label)}${g.mock ? ' ' + chip('MOCK', 'mock') : ''}</td>
      <td>${chip(g.status, g.status === 'completed' ? 'ok' : g.status === 'failed' || g.status === 'interrupted' ? 'bad' : 'info')}${g.error ? `<div class="small bad-text clamp">${esc(g.error)}</div>` : ''}</td>
      <td>${chip(g.approval_status, g.approval_status === 'approved' ? 'ok' : g.approval_status === 'pending' ? 'muted' : 'warn')}${g.stale ? chip('stale', 'warn') : ''}</td>
      <td class="small">${esc(fmtDateTime(g.created_at))}</td>
      <td>${g.artifact_available ? `<a class="btn btn-secondary" href="#/p/${esc(project.project_id)}/review/${esc(clip.clip_id)}?v=${esc(g.generation_id)}">Review</a>` : ''}
        ${g.resumable ? btn('Resume', 'resume-gen', { clip: clip.clip_id, gen: g.generation_id }) : ''}</td></tr>`).join('')}</tbody></table></div>`;
}

export function productionView(state) {
  const p = state.project;
  if (!p.storyboard) return empty('No storyboard yet', 'Upload a storyboard first.', btn('Go to Storyboard', 'goto-stage', { stage: 'storyboard' }, { kind: 'primary' }));
  const clipId = state.route.clipId || nextAction(p).clipId || p.clips[0]?.clip_id;
  const clip = p.clips.find((c) => c.clip_id === clipId) || p.clips[0];
  const rail = `<aside class="rail" aria-label="Clips">${p.clips.map((c, i) =>
    `<a class="rail-item${c.clip_id === clip.clip_id ? ' active' : ''}" href="#/p/${esc(p.project_id)}/production/${esc(c.clip_id)}">
      <span class="clip-idx">${i + 1}</span><span class="rail-name">${esc(c.name)}<br><span class="small muted">${c.duration_seconds}s · ${esc(backendLabel(c))}</span></span>${statusChip(c.status)}</a>`).join('')}</aside>`;
  const opt = state.options[clip.clip_id];
  const gate = generateState(p, clip);
  const active = activeGeneration(clip);
  const idx = p.clips.findIndex((c) => c.clip_id === clip.clip_id);
  const prev = p.clips[idx - 1];
  const next = p.clips[idx + 1];
  let backend;
  if (!opt || opt.loading) backend = spinner('Analysing scene requirements and backends…');
  else if (opt.error) backend = banner('bad', esc(opt.error));
  else {
    const rec = opt.recommendation;
    const sel = opt.selection;
    backend = `
      ${banner(rec.can_execute ? 'info' : 'warn', `<strong>Recommendation:</strong> ${rec.backend_id ? esc(rec.selection === 'hybrid' ? 'Hybrid layer plan' : rec.backend_id) : 'no executable backend'} — ${esc(rec.reason)}`)}
      <div class="option ${sel.mode === 'auto' ? 'selected' : ''}"><div class="row between"><div><strong>Automatic</strong> ${chip('capability-based', 'info')}
        <p class="small muted">Uses the planner's recommendation at generation time (currently: ${esc(rec.selection || 'none')}). Switch to a manual choice to override.</p></div>
        ${btn(sel.mode === 'auto' ? 'Selected' : 'Use automatic', 'set-backend', { mode: 'auto' }, { kind: sel.mode === 'auto' ? 'primary' : 'secondary', disabled: sel.mode === 'auto' })}</div></div>
      ${opt.options.map((o) => optionCard(clip, o, rec, sel)).join('')}
      <details class="small"><summary>Blender suitability</summary>${banner(opt.blender_guidance.structured ? 'ok' : 'warn', esc(opt.blender_guidance.message))}</details>
      ${opt.layers.length ? `<details open><summary>Hybrid layers (${opt.layers.length})</summary><div class="table-wrap"><table class="table"><thead><tr><th>Layer</th><th>Role</th><th>Backend</th><th>Purpose / reason</th><th>Inputs</th></tr></thead><tbody>${
        opt.layers.map((l) => `<tr><td><code>${esc(l.layer_id)}</code></td><td>${esc(l.role)} (${esc(l.layer_type)})</td><td>${chip(l.backend_id, 'info')}</td><td class="small">${esc(l.backend_reason)}</td><td class="small">${esc((l.input_references || []).join(', ') || l.source_uri || '—')}</td></tr>`).join('')}</tbody></table></div></details>` : ''}`;
  }
  const ir = opt && opt.scene_ir;
  const scene = clip.scene;
  const info = `<div class="card"><h3>${esc(clip.name)} <small class="muted">${esc(clip.clip_id)} · ${esc(clip.scene_id)}</small></h3>
    <div class="row wrap">${statusChip(clip.status)}${chip(`${clip.duration_seconds}s`, 'muted')}${chip(`${fmtSeconds(clip.start_seconds)}–${fmtSeconds(clip.end_seconds)}`, 'muted')}${clip.modified ? chip('modified', 'warn') : ''}</div>
    ${clip.status_reason && clip.status !== 'approved' ? banner('warn', esc(clip.status_reason)) : ''}${flagsView(clip)}
    <dl class="facts"><div class="wide"><dt>Description</dt><dd>${esc(scene.visual_description)}</dd></div>
      <div class="wide"><dt>Action</dt><dd>${esc(scene.action)}</dd></div>
      <div><dt>Camera</dt><dd>${esc(scene.camera.shot_type)} · ${esc(scene.camera.angle)} · ${esc(scene.camera.movement)}</dd></div>
      <div><dt>Start → end state</dt><dd>${esc(scene.continuity.required_start_state)} → ${esc(scene.continuity.ending_state)}</dd></div>
      ${ir && !ir.error ? `<div><dt>Scene IR</dt><dd>${ir.entities.length} entities · ${ir.actions.length} actions · ${ir.layers} layers · ${esc(ir.execution_status)}</dd></div>` : ''}
      <div><dt>Previous clip</dt><dd>${prev ? `${esc(prev.name)} (${esc(statusMeta(prev.status).label)})` : '—'}</dd></div>
      <div><dt>Next clip</dt><dd>${next ? esc(next.name) : '—'}</dd></div></dl>
    <div class="row">${btn('Edit instructions', 'edit-in-breakdown', { clip: clip.clip_id })}</div></div>`;
  const prompt = opt && opt.compiled_prompt ? `<div class="card"><h3>Generation prompt</h3>
      ${opt.effective_backend === 'blender' ? banner('info', 'Blender renders from the structured Scene IR, not from this text. The prompt below is what an AI video provider would receive.') : ''}
      ${opt.compiled_prompt.text ? `<textarea readonly rows="7" class="mono">${esc(opt.compiled_prompt.text)}</textarea>
        <p class="hint">${opt.compiled_prompt.character_count ? `${opt.compiled_prompt.character_count}${opt.compiled_prompt.character_limit ? ` / ${opt.compiled_prompt.character_limit}` : ''} characters. ` : ''}${esc(opt.compiled_prompt.note || '')}</p>`
        : banner('bad', esc(opt.compiled_prompt.error || 'The prompt could not be compiled.'))}</div>` : '';
  const ref = clip.reference_image
    ? `<div class="row"><img class="thumb" alt="Reference" src="${esc(clip.reference_image.url)}?v=${esc(clip.reference_image.sha256.slice(0, 8))}"><div><strong>${esc(clip.reference_image.filename)}</strong>
       <p class="small muted">${clip.reference_image.width}×${clip.reference_image.height}</p>${btn('Remove', 'clear-reference', { clip: clip.clip_id })}</div></div>`
    : `<p class="muted small">No first-frame reference. Generate and approve one in <a href="#/p/${esc(p.project_id)}/references">References</a>, or upload one here (PNG/JPEG/WEBP, matching the project aspect ratio).</p>`;
  const settings = clip.settings || {};
  const refPanel = `<div class="card"><h3>First frame &amp; reference</h3>${ref}
    <input type="file" accept="image/png,image/jpeg,image/webp" data-change="upload-reference" data-clip="${esc(clip.clip_id)}" ${active ? 'disabled' : ''}>
    ${opt && opt.first_frame ? `<p class="small">${chip(opt.first_frame.source, 'info')} ${esc(opt.first_frame.description)}</p>` : ''}</div>
    <form class="card" data-form="clip-settings" data-clip="${esc(clip.clip_id)}"><h3>Generation settings</h3>
      <p class="hint">Applied through the existing scene-planning configuration (used by Blender and local rendering; AI providers use their configured model).</p>
      <div class="grid two">${field('Resolution width', `<input name="rw" type="number" min="64" placeholder="1280" value="${esc(settings.resolution?.[0] ?? '')}">`)}
      ${field('Resolution height', `<input name="rh" type="number" min="64" placeholder="720" value="${esc(settings.resolution?.[1] ?? '')}">`)}
      ${field('Frame rate', `<input name="frame_rate" type="number" min="1" max="120" placeholder="24" value="${esc(settings.frame_rate ?? '')}">`)}
      ${field('Visual style override', `<input name="visual_style" value="${esc(settings.visual_style ?? '')}">`)}</div>
      <div class="row">${btn('Save settings', 'save-settings', { clip: clip.clip_id }, { disabled: Boolean(active) })}</div></form>`;
  const rec = opt && opt.recommendation;
  const effective = clip.backend_selection.mode === 'manual' ? opt?.options?.find((o) => o.id === clip.backend_selection.backend_id) : null;
  const selectedOpt = effective || (opt && opt.options?.find((o) => o.id === rec?.selection));
  const paid = Boolean(selectedOpt && selectedOpt.billable) || Boolean(opt?.first_frame?.billable);
  const noRoute = Boolean(opt && !opt.loading && !opt.error && opt.recommendation && clip.backend_selection.mode === 'auto' && !opt.recommendation.backend_id);
  const costText = (selectedOpt && selectedOpt.cost_estimate && selectedOpt.cost_estimate.source) || 'No estimate available.';
  const needsAck = opt && opt.first_frame && opt.first_frame.source === 'image_provider' && /machine_animation/.test(p.storyboard.video_type || '');
  const gen = `<div class="card generate-panel"><h3>Generate</h3>
    ${opt && !opt.loading && !opt.error ? `<dl class="facts"><div><dt>Will run on</dt><dd>${esc(selectedOpt ? selectedOpt.label : (rec?.backend_id || 'no backend'))}${clip.backend_selection.mode === 'auto' ? ' (automatic)' : ' (your selection)'}</dd></div>
      <div class="wide"><dt>Cost</dt><dd>${noRoute ? chip('not executable', 'bad') : paid ? chip('billable provider request', 'warn') : chip('no provider charges', 'ok')} <span class="small muted">${esc(costText)}</span></dd></div></dl>` : ''}
    ${paid ? `<label class="check"><input type="checkbox" data-field="confirmPaid" ${state.ui.confirmPaid ? 'checked' : ''}> I understand this submits a billable provider request and approve it.</label>` : ''}
    ${needsAck ? `<label class="check"><input type="checkbox" data-field="ackFirst" ${state.ui.ackFirst ? 'checked' : ''}> Machine Animation: the generated first frame will be used; I will review it through the resulting clip.</label>` : ''}
    ${clip.status === 'approved' ? `<p class="hint warn-text">This clip is approved. Generating a new version withdraws its approval; the approved video stays in the history.</p>` : ''}
    <div class="row">${btn(clip.status === 'approved' ? 'Generate new version' : clip.generations.length ? 'Generate another version' : 'Generate clip', 'generate', { clip: clip.clip_id },
      { kind: 'primary', disabled: !gate.allowed || state.ui.busy.generate || noRoute || (opt && !opt.loading && opt.recommendation && !selectedOpt && clip.backend_selection.mode === 'manual'), reason: noRoute ? 'No backend can execute this clip; see Backend above.' : gate.reason })}
      ${noRoute ? '<span class="small warn-text">No backend can execute this clip. See the reasons under Backend.</span>' : ''}
      ${!gate.allowed ? `<span class="small warn-text">${esc(gate.reason)}</span>` : ''}</div></div>`;
  const stateNow = active ? generationProgress(clip, active) : '';
  const failed = clip.generations.length && clip.generations[clip.generations.length - 1].status === 'failed' ? (() => {
    const g = clip.generations[clip.generations.length - 1];
    return banner('bad', `<strong>v${g.number} failed:</strong> ${esc(g.error || 'unknown error')} ${g.resumable ? btn('Resume', 'resume-gen', { clip: clip.clip_id, gen: g.generation_id }) : ''} Previous versions are untouched.`);
  })() : '';
  return `<div class="workspace">${rail}<div class="work">${info}${stateNow}${failed}
    <div class="card"><h3>Backend</h3>${backend}</div>${prompt}${refPanel}${gen}
    <div class="card"><h3>Versions</h3>${versionsTable(p, clip)}</div></div></div>`;
}

// -------------------------------------------------------------------- review

function player(gen, label) {
  if (!gen) return empty('Nothing to preview', 'Generate a version of this clip first.');
  if (!gen.artifact_available) return banner('bad', 'The video file for this version is missing on disk.');
  return `<figure class="player"><video controls preload="metadata" playsinline ${gen.thumbnail_url ? `poster="${esc(gen.thumbnail_url)}"` : ''} src="${esc(gen.video_url)}"></video>
    <figcaption>${esc(label)} ${gen.mock ? chip('MOCK OUTPUT', 'mock') : chip(gen.backend === 'blender' ? 'Real Blender render' : 'Provider output', 'ok')}</figcaption></figure>`;
}

function metaFacts(gen) {
  const m = gen.media;
  return `<dl class="facts"><div><dt>Backend</dt><dd>${esc(gen.provider_label)}${gen.model ? ` <span class="muted">(${esc(gen.model)})</span>` : ''}</dd></div>
    <div><dt>Selection</dt><dd>${esc(gen.backend_mode)}</dd></div>
    <div><dt>First frame</dt><dd>${esc(gen.first_frame_source || '—')}</dd></div>
    <div><dt>Created</dt><dd>${esc(fmtDateTime(gen.created_at))}</dd></div>
    ${m ? `<div><dt>Media</dt><dd>${m.width}×${m.height} · ${m.frame_rate.toFixed(2)} fps · ${m.duration_seconds.toFixed(2)}s · ${esc(m.video_codec)}${m.audio_codec ? ` + ${esc(m.audio_codec)}` : ' · no audio'}</dd></div>` : ''}
    <div><dt>Validation</dt><dd>${gen.validation ? `${esc(gen.validation.status)} · ${gen.validation.finding_count} finding(s)${gen.validation.requires_review ? ' · needs review' : ''}` : 'not run'}</dd></div>
    <div class="wide"><dt>Prompt</dt><dd class="clamp mono small">${esc(gen.prompt || '—')}</dd></div>
    ${gen.cost ? `<div><dt>Cost</dt><dd class="small">${gen.cost.final_credits != null ? `${gen.cost.final_credits} credits` : esc(gen.cost.plan_estimate?.source || 'unavailable')}</dd></div>` : ''}</dl>
    ${gen.layers && gen.layers.length ? `<table class="table"><thead><tr><th>Layer</th><th>Backend</th><th>Status</th></tr></thead><tbody>${gen.layers.map((l) => `<tr><td>${esc(l.layer_id)}</td><td>${esc(l.backend || '')}</td><td>${esc(l.status || '')}${l.error ? ` — ${esc(l.error)}` : ''}</td></tr>`).join('')}</tbody></table>` : ''}`;
}

export function reviewView(state) {
  const p = state.project;
  if (!p.storyboard) return empty('No storyboard yet', 'Upload a storyboard first.');
  const clip = p.clips.find((c) => c.clip_id === state.route.clipId)
    || p.clips.find((c) => c.status === 'generated') || p.clips.find((c) => completedVersions(c).length) || p.clips[0];
  const versions = completedVersions(clip);
  const pickId = state.ui.reviewVersionId && versions.find((g) => g.generation_id === state.ui.reviewVersionId)
    ? state.ui.reviewVersionId : (clip.approved_generation_id || versions[versions.length - 1]?.generation_id);
  const gen = versions.find((g) => g.generation_id === pickId);
  const compare = state.ui.compareVersionId ? versions.find((g) => g.generation_id === state.ui.compareVersionId) : null;
  const rail = `<aside class="rail">${p.clips.map((c, i) =>
    `<a class="rail-item${c.clip_id === clip.clip_id ? ' active' : ''}" href="#/p/${esc(p.project_id)}/review/${esc(c.clip_id)}"><span class="clip-idx">${i + 1}</span><span class="rail-name">${esc(c.name)}</span>${statusChip(c.status)}</a>`).join('')}</aside>`;
  const approve = approveState(clip, gen);
  const idx = p.clips.findIndex((c) => c.clip_id === clip.clip_id);
  const next = p.clips[idx + 1];
  const tabs = versions.length ? `<div class="row wrap">${versions.map((g) =>
    `<button class="btn ${g.generation_id === pickId ? 'btn-primary' : 'btn-secondary'}" type="button" data-action="select-version" data-gen="${esc(g.generation_id)}">v${g.number}${g.generation_id === clip.approved_generation_id ? ' ✓' : ''}${g.approval_status === 'rejected' ? ' ✗' : ''}</button>`).join('')}
    ${versions.length > 1 ? `<select data-change="compare-version" aria-label="Compare with"><option value="">Compare with…</option>${versions.filter((g) => g.generation_id !== pickId).map((g) => `<option value="${esc(g.generation_id)}"${compare && compare.generation_id === g.generation_id ? ' selected' : ''}>v${g.number}</option>`).join('')}</select>` : ''}</div>` : '';
  const players = compare
    ? `<div class="grid two">${player(gen, `v${gen.number}`)}${player(compare, `v${compare.number} (comparison)`)}</div>`
    : player(gen, gen ? `v${gen.number}` : '');
  const active = activeGeneration(clip);
  return `<div class="workspace">${rail}<div class="work">
    <div class="card"><div class="row between wrap"><div><h3>${esc(clip.name)} ${statusChip(clip.status)}</h3>
      <p class="small muted">${clip.duration_seconds}s · ${esc(backendLabel(clip))}</p></div></div>
      ${clip.status_reason && clip.status !== 'approved' ? banner('warn', esc(clip.status_reason)) : ''}${flagsView(clip)}
      ${active ? generationProgress(clip, active) : ''}${tabs}${players}
      ${gen ? `<div class="decision">
        ${gen.generation_id === clip.approved_generation_id ? banner('ok', `Version ${gen.number} is approved.`) : ''}
        ${gen.approval_status === 'rejected' ? banner('warn', `Version ${gen.number} was rejected: ${esc(gen.approval_note)}`) : ''}
        ${gen.stale ? banner('warn', 'The clip was edited after this version was generated. It cannot be approved; generate a new version.') : ''}
        <textarea id="decision-note" rows="2" placeholder="Optional note (required context for rejections)">${esc(state.ui.decisionNote || '')}</textarea>
        <div class="row wrap">
          ${btn('Approve this version', 'approve', { clip: clip.clip_id, gen: gen.generation_id }, { kind: 'primary', disabled: !approve.allowed || state.ui.busy.decide, reason: approve.reason })}
          ${btn('Reject', 'reject', { clip: clip.clip_id, gen: gen.generation_id }, { disabled: !gen.rejectable || state.ui.busy.decide, reason: gen.rejectable ? '' : 'Already rejected.' })}
          <a class="btn btn-secondary" href="#/p/${esc(p.project_id)}/production/${esc(clip.clip_id)}">Edit &amp; regenerate…</a>
          ${clip.status === 'approved' ? btn('Reopen for changes', 'reopen', { clip: clip.clip_id }) : ''}
          ${clip.status === 'approved' && next ? `<a class="btn btn-primary" href="#/p/${esc(p.project_id)}/production/${esc(next.clip_id)}">Continue to ${esc(next.name)} →</a>` : ''}
          ${clip.status === 'approved' && !next ? `<a class="btn btn-primary" href="#/p/${esc(p.project_id)}/master">Open master review →</a>` : ''}
        </div>
        ${!approve.allowed && gen.approval_status !== 'approved' ? `<p class="small warn-text">${esc(approve.reason)}</p>` : ''}</div>
        <h4>Details</h4>${metaFacts(gen)}` : empty('No generated version', 'Generate this clip from the Production stage.', `<a class="btn btn-primary" href="#/p/${esc(p.project_id)}/production/${esc(clip.clip_id)}">Go to Production</a>`)}
    </div></div></div>`;
}

// -------------------------------------------------------------------- master

export function masterView(state) {
  const p = state.project;
  if (!p.storyboard) return empty('No storyboard yet', 'Upload a storyboard first.');
  const cs = compileState(p);
  const prog = progress(p);
  const cards = p.clips.map((clip, i) => {
    const approved = clip.generations.find((g) => g.generation_id === clip.approved_generation_id);
    const shown = approved || clip.generations.filter((g) => g.status === 'completed').slice(-1)[0];
    return `<article class="card master-card status-${clip.status}">
      <div class="thumb-wrap">${shown && shown.thumbnail_url ? `<img class="thumb-lg" alt="${esc(clip.name)} thumbnail" src="${esc(shown.thumbnail_url)}">` : '<div class="thumb-lg placeholder">No preview</div>'}
        <span class="idx">${i + 1}</span></div>
      <header><h4>${esc(clip.name)}</h4>${statusChip(clip.status)}</header>
      <p class="small muted">${clip.duration_seconds}s · ${fmtSeconds(clip.start_seconds)}–${fmtSeconds(clip.end_seconds)} · ${esc(shown ? shown.provider_label : backendLabel(clip))}${shown && shown.mock ? ' ' + chip('MOCK', 'mock') : ''}</p>
      <p class="small">${shown ? `Version ${shown.number}` : 'No version'}${clip.version_count > 1 ? ` of ${clip.version_count}` : ''}</p>
      ${clip.status !== 'approved' && clip.status_reason ? `<p class="small warn-text">${esc(clip.status_reason)}</p>` : ''}${flagsView(clip)}
      <div class="row wrap">
        <a class="btn btn-secondary" href="#/p/${esc(p.project_id)}/review/${esc(clip.clip_id)}">Review</a>
        ${clip.status === 'approved' ? btn('Reopen', 'reopen', { clip: clip.clip_id }) : ''}
        <a class="btn btn-secondary" href="#/p/${esc(p.project_id)}/production/${esc(clip.clip_id)}">${clip.status === 'approved' ? 'New version' : 'Produce'}</a>
        ${clip.needs_review ? btn('Mark reviewed', 'dismiss-flags', { clip: clip.clip_id }) : ''}
      </div></article>`;
  }).join('');
  const junc = junctions(p).map((j) => `<tr class="${j.textMatch ? '' : 'differs'}"><td>${esc(j.from)} → ${esc(j.to)}</td>
      <td class="small">${esc(j.endState)}</td><td class="small">${esc(j.startState)}</td>
      <td>${j.textMatch ? chip('states match', 'ok') : chip('states differ', 'warn', 'Text comparison is diagnostic only.')}${j.flagged ? chip('flagged', 'warn') : ''}</td></tr>`).join('');
  const missing = p.clips.filter((c) => c.status !== 'approved');
  return `<div class="stack">
    <div class="card"><div class="row between wrap"><div><h3>Master review</h3>
      <p class="small muted">${prog.approved}/${prog.total} clips approved · total ${fmtSeconds(p.timeline_seconds)} (${p.timeline_seconds}s)</p></div>
      <div class="row">${btn('▶ Play approved sequence', 'play-sequence', {}, { disabled: prog.approved === 0, reason: 'Approve at least one clip.' })}
        <a class="btn ${cs.allowed ? 'btn-primary' : 'btn-secondary'}" href="#/p/${esc(p.project_id)}/compile">Compilation →</a></div></div>
      ${timelineBar(p)}
      ${missing.length ? banner('warn', `<strong>${missing.length} clip(s) not ready for compilation:</strong> ${missing.map((c) => esc(c.name)).join(', ')}`) : banner('ok', 'Every clip is approved — ready for compilation.')}
      <div id="sequence-player" class="sequence" ${state.ui.sequence ? '' : 'hidden'}>${state.ui.sequence ? `<video id="sequence-video" controls autoplay playsinline src="${esc(state.ui.sequence.queue[state.ui.sequence.index].url)}"></video>
        <p class="small">Now playing: <strong id="sequence-now">${esc(state.ui.sequence.queue[state.ui.sequence.index].name)}</strong> (<span id="sequence-pos">${state.ui.sequence.index + 1}</span>/${state.ui.sequence.queue.length}) ${btn('Stop', 'stop-sequence')}</p>` : ''}</div></div>
    <div class="grid cards">${cards}</div>
    <div class="card"><h3>Continuity review</h3><div class="table-wrap"><table class="table"><thead><tr><th>Junction</th><th>Previous ending state</th><th>Next required start state</th><th></th></tr></thead><tbody>${junc || '<tr><td colspan="4" class="muted">Only one clip.</td></tr>'}</tbody></table></div></div></div>`;
}

// ------------------------------------------------------------------- compile

function compileResult(project, comp) {
  const r = comp.report;
  if (comp.status === 'running' || comp.status === 'queued') {
    return `<div class="card running">${spinner(`Compiling version ${comp.number}…`)}<p class="hint">Normalising each approved clip, joining them with the existing FFmpeg composer, then verifying the output.</p></div>`;
  }
  if (comp.status === 'failed' || comp.status === 'interrupted') {
    return banner('bad', `<strong>Compilation ${esc(comp.status)}:</strong> ${esc(comp.error || '')} Your approved clips are unchanged. Fix the cause and compile again.`);
  }
  if (!r) return '';
  const m = r.media;
  return `<div class="card">
    <div class="row between wrap"><h3>Final video — version ${comp.number}</h3>${comp.stale ? chip('out of date', 'warn') : chip('current', 'ok')}</div>
    ${comp.stale ? banner('warn', esc(comp.stale_reason) + ' Compile again to include the changes.') : ''}
    ${r.mock_inputs && r.mock_inputs.length ? banner('mock', `<strong>Includes MOCK clips:</strong> ${r.mock_inputs.map(esc).join(', ')}. This is not real provider output.`) : ''}
    ${comp.artifact_available ? `<figure class="player"><video controls preload="metadata" playsinline src="${esc(comp.video_url)}"></video></figure>` : banner('bad', 'The compiled file is missing on disk.')}
    <dl class="facts">
      <div><dt>Total duration</dt><dd>${m.duration_seconds.toFixed(2)}s</dd></div>
      <div><dt>Resolution</dt><dd>${m.width}×${m.height}</dd></div>
      <div><dt>Frame rate</dt><dd>${m.frame_rate.toFixed(3)} fps (${esc(m.frame_rate_text)})</dd></div>
      <div><dt>Audio</dt><dd>${m.audio_codec ? `${esc(m.audio_codec)} · ${m.audio_channels} ch · ${m.audio_sample_rate} Hz` : 'none'} <span class="muted small">${esc(r.timeline.audio)}</span></dd></div>
      <div><dt>Transitions</dt><dd>${esc(r.timeline.transitions)}</dd></div>
      <div><dt>Status</dt><dd>${chip(comp.status, 'ok')}</dd></div>
      <div class="wide"><dt>Output location</dt><dd><code>${esc(`projects/${project.project_id}/${comp.output_path || ''}`)}</code> <span class="small muted">inside the studio home directory</span></dd></div></dl>
    <h4>Validation ${chip(r.validation.passed ? 'passed' : 'failed', r.validation.passed ? 'ok' : 'bad')}</h4>
    <ul class="plain">${r.validation.checks.map((c) => `<li>${chip(c.passed ? 'pass' : 'fail', c.passed ? 'ok' : 'bad')} <strong>${esc(c.name)}</strong> ${esc(c.detail)}</li>`).join('')}</ul>
    <p class="small muted">${esc(r.validation.method)}</p></div>`;
}
export function compileView(state) {
  const p = state.project;
  if (!p.storyboard) return empty('No storyboard yet', 'Upload a storyboard first.');
  const cs = compileState(p);
  const list = p.clips.map((clip) => {
    const ok = clip.status === 'approved';
    const problem = p.compile.blockers.find((b) => b.clip_id === clip.clip_id);
    return `<li class="check-row">${chip(ok && !problem ? 'ready' : 'blocked', ok && !problem ? 'ok' : 'bad')} <strong>${esc(clip.name)}</strong>
      <span class="small muted">${ok ? `v${(clip.generations.find((g) => g.generation_id === clip.approved_generation_id) || {}).number} approved` : esc(statusMeta(clip.status).label)}</span>
      ${problem ? `<span class="small bad-text">${esc(problem.message)}</span>` : ''}</li>`;
  }).join('');
  const comps = p.compile.compilations.slice().reverse();
  const latest = comps[0];
  return `<div class="stack">
    <div class="card"><div class="row between wrap"><div><h3>Final compilation</h3>
      <p class="small muted">Approved clips are conformed to one timeline and joined by the existing FFmpeg composer. Re-compile after replacing a clip; other clips are not regenerated.</p></div>
      ${btn(latest ? 'Compile again' : 'Compile final video', 'compile', {}, { kind: 'primary', disabled: !cs.allowed || state.ui.busy.compile, reason: cs.reason })}</div>
      ${!cs.allowed ? banner('warn', esc(cs.reason)) : ''}
      <ul class="plain">${list}</ul></div>
    ${comps.length ? comps.map((c, i) => (i === 0 ? compileResult(p, c) : `<details class="card"><summary>Version ${c.number} — ${esc(c.status)}${c.stale ? ' (superseded)' : ''}</summary>${compileResult(p, c)}</details>`)).join('') : empty('Not compiled yet', 'Once every clip is approved, compile them into one video.')}
    <details class="card"><summary>Project history</summary><ol class="events">${p.history.slice().reverse().map((h) => `<li>${esc(h.event)} <span class="muted small">${esc(h.detail || '')} · ${esc(fmtDateTime(h.at))}</span></li>`).join('')}</ol></details></div>`;
}

// ---------------------------------------------------------------- references

const NEGATIVE_HANDLING = {
  native: 'sent as the provider\'s negative prompt',
  folded_into_prompt: 'added to the prompt as "Avoid: …" (provider has no negative-prompt field)',
  partially_folded: 'partly added as "Avoid: …"; the rest did not fit the provider limit',
  dropped_no_space: 'not sent: no room left within the provider limit',
};

function refStatusChips(slot) {
  const chips = [chip(slot.required ? 'required' : 'optional', slot.required ? 'info' : 'muted')];
  if (slot.archived) chips.push(chip('archived', 'muted', slot.archived_reason));
  else if (slot.approved_version_id) chips.push(chip('approved', 'ok'));
  else if (slot.skipped) chips.push(chip('skipped', 'muted', slot.skip_reason));
  else if (slot.busy) chips.push(chip(slot.versions.some((v) => v.status === 'running') ? 'generating' : 'queued', 'info'));
  else if (slot.versions.some((v) => v.status === 'completed')) chips.push(chip('awaiting review', 'warn'));
  else chips.push(chip('no image yet', 'muted'));
  if (slot.feeds_video) chips.push(chip('feeds first frame', 'info', 'An approved version becomes this clip\'s first-frame input.'));
  return chips.join('');
}

function refSlotCard(state, refs, slot) {
  const sel = state.ui.refSel[slot.slot_id];
  const done = slot.versions.filter((v) => v.status === 'completed');
  const shown = slot.versions.find((v) => v.version_id === sel)
    || slot.versions.find((v) => v.approved) || slot.versions[slot.versions.length - 1];
  const sid = slot.slot_id;
  const busy = state.ui.busy[`ref-${sid}`];
  const preview = !shown
    ? '<div class="ref-img placeholder">No image yet</div>'
    : shown.status === 'completed' && shown.image_url
      ? `<img class="ref-img" alt="${esc(slot.label)} v${shown.number}" src="${esc(shown.image_url)}?h=${esc((shown.sha256 || '').slice(0, 8))}">`
      : shown.status === 'queued' || shown.status === 'running'
        ? `<div class="ref-img placeholder">${spinner(shown.status === 'queued' ? 'Queued…' : 'Generating…')}</div>`
        : `<div class="ref-img placeholder bad-text">v${shown.number} ${esc(shown.status)}</div>`;
  const strip = slot.versions.length ? `<div class="row wrap ref-strip">${slot.versions.map((v) =>
    `<button type="button" class="btn btn-small ${shown && v.version_id === shown.version_id ? 'btn-primary' : 'btn-secondary'}" data-action="ref-select" data-slot="${esc(sid)}" data-version="${esc(v.version_id)}" title="${esc(v.provider_label)} · ${esc(v.status)}">v${v.number}${v.approved ? ' ✓' : ''}${v.status === 'failed' || v.status === 'interrupted' ? ' ⚠' : ''}${v.mock ? ' · mock' : ''}</button>`).join('')}</div>` : '';
  const meta = shown ? `<dl class="facts small">
      <div><dt>Source</dt><dd>${esc(shown.provider_label)} ${shown.mock ? chip('MOCK', 'mock') : ''}</dd></div>
      <div><dt>Created</dt><dd>${esc(fmtDateTime(shown.created_at))}</dd></div>
      ${shown.width ? `<div><dt>Size</dt><dd>${shown.width}×${shown.height}</dd></div>` : ''}
      ${shown.settings && shown.settings.negative_prompt_handling && shown.settings.negative_prompt_handling !== 'none' ? `<div><dt>Negative prompt</dt><dd>${esc(NEGATIVE_HANDLING[shown.settings.negative_prompt_handling] || shown.settings.negative_prompt_handling)}</dd></div>` : ''}
      ${shown.cost ? `<div><dt>Provider cost</dt><dd>${esc(Object.entries(shown.cost).map(([k, val]) => `${k.replace(/_/g, ' ')}: ${val ?? 'n/a'}`).join(' · '))}</dd></div>` : ''}
      ${shown.prompt ? `<div class="wide"><dt>Prompt</dt><dd class="clamp mono">${esc(shown.prompt)}</dd></div>` : ''}
    </dl>
    ${shown.error ? banner('bad', esc(shown.error)) : ''}
    ${shown.scene_changed_since ? banner('warn', 'The clip was edited after this image was made; consider regenerating.') : ''}` : '';
  const compiled = slot.compiled_prompt || {};
  const draft = (state.ui.refDraft || {})[sid] || {};
  const promptText = draft.prompt ?? slot.prompt_override ?? compiled.text ?? '';
  const check = slot.prompt_check || {};
  const editor = state.ui.refEdit[sid] ? `<form class="ref-editor" data-form="ref-prompt" data-slot="${esc(sid)}">
      ${field('Prompt', `<textarea name="prompt" rows="5" class="mono">${esc(promptText)}</textarea>`,
        `${slot.prompt_override ? 'Your edited prompt.' : esc(compiled.source || '')} ${check.limit ? `${check.length ?? '?'} / ${check.limit} ${check.unit} for ${check.provider}.` : ''}`)}
      ${field('Negative prompt', `<input name="negative" value="${esc(draft.negative ?? slot.negative_prompt_override ?? compiled.negative ?? '')}">`,
        (refs.providers.find((x) => x.id === check.provider) || {}).negative_prompt === false ? 'This provider has no negative-prompt field; these exclusions are added to the prompt as "Avoid: …".' : '')}
      <div class="row wrap">${btn('Save prompt', 'ref-save-prompt', { slot: sid }, { kind: 'primary' })}
        ${slot.prompt_override || slot.negative_prompt_override ? btn('Reset to compiled', 'ref-reset-prompt', { slot: sid }) : ''}
        ${btn('Close', 'ref-toggle-edit', { slot: sid })}</div></form>` : '';
  const approvable = shown && shown.status === 'completed' && shown.artifact_available && !shown.approved && !slot.archived;
  const actions = slot.archived ? '' : `<div class="row wrap">
      ${approvable ? btn(`Approve v${shown.number}`, 'ref-approve', { slot: sid, version: shown.version_id }, { kind: 'primary', disabled: busy }) : ''}
      ${slot.approved_version_id ? btn('Withdraw approval', 'ref-unapprove', { slot: sid }, { disabled: busy }) : ''}
      ${btn(done.length ? 'Regenerate' : 'Generate', 'ref-generate', { slot: sid }, { disabled: slot.busy || busy || !refs.default_provider, reason: slot.busy ? 'Already generating.' : '' })}
      ${btn(state.ui.refEdit[sid] ? 'Hide prompt' : 'Edit prompt', 'ref-toggle-edit', { slot: sid })}
      <label class="btn btn-secondary file-btn">Upload image<input type="file" accept="image/png,image/jpeg,image/webp" data-change="ref-upload" data-slot="${esc(sid)}" hidden></label>
      ${slot.approved_version_id ? '' : btn(slot.skipped ? 'Un-skip' : 'Skip', 'ref-skip', { slot: sid, skip: slot.skipped ? '0' : '1' })}
      ${slot.versions.filter((v) => v.status === 'queued').map((v) => btn(`Cancel queued v${v.number}`, 'ref-cancel', { slot: sid, version: v.version_id })).join('')}
    </div>`;
  return `<article class="card ref-card${slot.archived ? ' archived' : ''}">
    <header class="row between wrap"><h4 class="ref-title">${esc(slot.label)}</h4><div class="row wrap">${refStatusChips(slot)}</div></header>
    <p class="small muted">${esc(slot.purpose)}</p>
    ${(slot.warnings || []).map((w) => banner('warn', esc(w))).join('')}
    ${preview}${strip}${meta}${actions}${editor}
    ${!compiled.text && compiled.error && !slot.prompt_override ? banner('warn', `Prompt could not be compiled: ${esc(compiled.error)} Write one with “Edit prompt”.`) : ''}
  </article>`;
}

export function referencesView(state) {
  const p = state.project;
  if (!p.storyboard) return empty('No storyboard yet', 'Upload a storyboard first.');
  const refs = state.refs;
  if (!refs) return spinner('Loading references…');
  const st = refs.status;
  const provider = refs.providers.find((x) => x.id === (state.ui.refProvider || refs.default_provider)) || refs.providers[0];
  const providerSelect = `<select data-change="ref-provider" aria-label="Image provider">${refs.providers.map((x) =>
    `<option value="${esc(x.id)}"${provider && x.id === provider.id ? ' selected' : ''}${x.available ? '' : ' disabled'}>${esc(x.label)}${x.available ? '' : ' (unavailable)'}</option>`).join('')}</select>`;
  const needing = refs.slots.filter((s) => !s.archived && !s.skipped && !s.approved_version_id && !s.busy && !s.versions.some((v) => v.status === 'completed'));
  const missing = needing.filter((s) => s.required).length;
  const missingAll = needing.length;
  const head = `<div class="card"><div class="row between wrap"><div>
      <h3>Reference images ${st.state === 'complete' ? chip('stage complete', 'ok') : st.state === 'not_planned' ? chip('not planned', 'muted') : chip('in progress', 'warn')}</h3>
      <p class="small muted">Establish how each scene looks before any video is generated. Nothing is generated until you click Generate.</p>
      ${st.slots ? `<p class="small">${st.required_done}/${st.required} required references approved or skipped · ${st.approved} approved in total${st.running ? ` · ${st.running} generating` : ''}</p>` : ''}</div>
      <div class="row wrap">${btn(st.state === 'not_planned' ? 'Plan references' : 'Refresh plan', 'ref-prepare', {}, { kind: st.state === 'not_planned' || st.out_of_date ? 'primary' : 'secondary', disabled: state.ui.busy.refPrepare })}</div></div>
      ${st.out_of_date ? banner('warn', 'The breakdown changed since references were planned. Refresh the plan (existing images are kept; obsolete slots are archived).') : ''}
      ${st.slots ? `<div class="row wrap ref-controls">${field('Image provider', providerSelect, provider ? `${provider.detail} ${provider.cost}` : '')}
        ${provider && provider.billable ? `<label class="check"><input type="checkbox" data-field="refConfirmPaid" ${state.ui.refConfirmPaid ? 'checked' : ''}> I approve billable image requests to ${esc(provider.label)}.</label>` : ''}
        ${btn(`Generate required (${missing})`, 'ref-generate-all', { optional: '0' }, { kind: 'primary', disabled: !missing || !provider?.available || state.ui.busy.refAll, reason: missing ? '' : 'Every required reference has an image, is approved or skipped.' })}
        ${missingAll > missing ? btn(`Include optional (${missingAll})`, 'ref-generate-all', { optional: '1' }, { disabled: !provider?.available || state.ui.busy.refAll }): ''}</div>
        ${provider && provider.billable ? `<p class="small warn-text">Each image is a separate billable request. Optional references (end states, subjects) are review aids only.</p>` : ''}` : ''}
      <ul class="plain small muted">${refs.notes.map((n) => `<li>${esc(n)}</li>`).join('')}</ul></div>`;
  if (!st.slots) return `<div class="stack">${head}</div>`;
  const live = refs.slots.filter((s) => !s.archived);
  const groups = p.clips.map((clip) => {
    const own = live.filter((s) => s.clip_id === clip.clip_id);
    if (!own.length) return '';
    return `<section class="ref-group"><h3>${esc(clip.name)} <small class="muted">${clip.duration_seconds}s · ${esc(clip.scene.visual_description)}</small></h3>
      <div class="grid ref-grid">${own.map((s) => refSlotCard(state, refs, s)).join('')}</div></section>`;
  }).join('');
  const subjects = live.filter((s) => s.kind === 'subject');
  const archived = refs.slots.filter((s) => s.archived);
  const next = st.state === 'complete'
    ? `<div class="row">${btn('Continue to production →', 'goto-stage', { stage: 'production' }, { kind: 'primary' })}</div>` : '';
  return `<div class="stack">${head}${groups}
    ${subjects.length ? `<section class="ref-group"><h3>Continuity subjects <small class="muted">used by two or more clips</small></h3><div class="grid ref-grid">${subjects.map((s) => refSlotCard(state, refs, s)).join('')}</div></section>` : ''}
    ${archived.length ? `<details class="card"><summary>Archived references (${archived.length})</summary><div class="grid ref-grid">${archived.map((s) => refSlotCard(state, refs, s)).join('')}</div></details>` : ''}
    ${next}</div>`;
}

// ------------------------------------------------------------------- layout

export function appView(state) {
  const status = state.connected
    ? '<span class="live ok" title="Live updates connected">● live</span>'
    : '<span class="live bad" title="Live updates unavailable; refreshing periodically">● offline</span>';
  let main;
  if (state.route.page === 'dashboard') main = dashboardView(state);
  else if (state.loading || !state.project) main = state.loadError
    ? `<section class="page">${banner('bad', esc(state.loadError))}<a class="btn btn-secondary" href="#/">← Projects</a></section>`
    : `<section class="page">${spinner('Loading project…')}</section>`;
  else {
    const views = { storyboard: storyboardView, breakdown: breakdownView, references: referencesView, production: productionView, review: reviewView, master: masterView, compile: compileView };
    main = projectShell(state, (views[state.route.stage] || storyboardView)(state));
  }
  const toast = state.toast ? `<div class="toast toast-${state.toast.tone}" role="alert">${esc(state.toast.text)}<button type="button" data-action="dismiss-toast" aria-label="Dismiss">×</button></div>` : '';
  return `<header class="topbar"><a class="brand" href="#/"><span class="logo">▶</span> AI Video Studio</a>${status}</header>
    <main id="main">${main}</main>${toast}`;
}
