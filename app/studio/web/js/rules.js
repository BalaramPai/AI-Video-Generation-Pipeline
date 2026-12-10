// Pure, DOM-free rules shared by the views and the frontend tests.

export const STATUS = {
  pending: { label: 'Pending', tone: 'muted' },
  generating: { label: 'Generating', tone: 'info' },
  generated: { label: 'Awaiting review', tone: 'warn' },
  approved: { label: 'Approved', tone: 'ok' },
  needs_changes: { label: 'Needs changes', tone: 'warn' },
  failed: { label: 'Failed', tone: 'bad' },
};

export const PROJECT_STATUS = {
  new: { label: 'New', tone: 'muted' },
  storyboard_ready: { label: 'Storyboard ready', tone: 'info' },
  in_progress: { label: 'In progress', tone: 'info' },
  ready_to_compile: { label: 'Ready to compile', tone: 'ok' },
  compiling: { label: 'Compiling', tone: 'info' },
  completed: { label: 'Completed', tone: 'ok' },
};

export function esc(value) {
  return String(value ?? '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');
}

export function statusMeta(status) {
  return STATUS[status] || { label: String(status), tone: 'muted' };
}

export function fmtSeconds(value) {
  const total = Math.max(0, Math.round(Number(value) || 0));
  return `${Math.floor(total / 60)}:${String(total % 60).padStart(2, '0')}`;
}

export function fmtDateTime(iso) {
  if (!iso) return '';
  const date = new Date(iso);
  return Number.isNaN(date.getTime()) ? iso : date.toLocaleString();
}

export function completedVersions(clip) {
  return (clip.generations || []).filter((g) => g.status === 'completed');
}

export function activeGeneration(clip) {
  return (clip.generations || []).find((g) => g.status === 'queued' || g.status === 'running') || null;
}

// Mirrors the server's sequential-approval gate so the UI can disable
// actions up front; the server remains the authority.
export function generateState(project, clip) {
  if (!project.storyboard) return { allowed: false, reason: 'Upload a storyboard first.' };
  if (activeGeneration(clip)) return { allowed: false, reason: 'This clip is already generating.' };
  const busy = project.clips.find((c) => c.clip_id !== clip.clip_id && activeGeneration(c));
  if (busy) return { allowed: false, reason: `${busy.name} is currently generating.` };
  // A clip with its own approved first frame does not use an earlier clip's
  // output, so it can be generated in any order.
  if (clip.reference_image) return { allowed: true, reason: '' };
  for (const earlier of project.clips) {
    if (earlier.clip_id === clip.clip_id) break;
    if (earlier.status !== 'approved') {
      return { allowed: false, reason: `Approve ${earlier.name} before generating this clip.` };
    }
  }
  return { allowed: true, reason: '' };
}

export function approveState(clip, generation) {
  if (!generation) return { allowed: false, reason: 'Generate a version first.' };
  if (activeGeneration(clip)) return { allowed: false, reason: 'Wait for the running generation.' };
  if (generation.status !== 'completed') return { allowed: false, reason: 'Only a generated version can be approved.' };
  if (generation.stale) return { allowed: false, reason: 'The clip was edited after this version; generate a new one.' };
  if (!generation.artifact_available) return { allowed: false, reason: 'The video file is missing.' };
  if (generation.approval_status === 'approved') return { allowed: false, reason: 'Already approved.' };
  return { allowed: true, reason: '' };
}

export function compileState(project) {
  const compile = project.compile || { ready: false, blockers: [] };
  if (!project.clips || project.clips.length === 0) return { allowed: false, reason: 'There are no clips.', blockers: [] };
  if (project.active_job && project.active_job.type === 'compilation') {
    return { allowed: false, reason: 'A compilation is already running.', blockers: [] };
  }
  if (project.clips.some((c) => activeGeneration(c))) {
    return { allowed: false, reason: 'A clip is still generating.', blockers: [] };
  }
  if (!compile.ready) {
    const first = (compile.blockers || [])[0];
    return { allowed: false, reason: first ? first.message : 'Approve every clip first.', blockers: compile.blockers || [] };
  }
  return { allowed: true, reason: '', blockers: [] };
}

export function progress(project) {
  const total = (project.clips || []).length;
  const approved = (project.clips || []).filter((c) => c.status === 'approved').length;
  return { approved, total, pct: total ? Math.round((approved / total) * 100) : 0 };
}

export function timelineSegments(project) {
  const total = (project.clips || []).reduce((sum, c) => sum + c.duration_seconds, 0) || 1;
  return (project.clips || []).map((c) => ({
    clipId: c.clip_id,
    name: c.name,
    status: c.status,
    seconds: c.duration_seconds,
    pct: (c.duration_seconds / total) * 100,
  }));
}

export function sequenceQueue(project) {
  return (project.clips || [])
    .filter((c) => c.status === 'approved')
    .map((c) => {
      const g = (c.generations || []).find((x) => x.generation_id === c.approved_generation_id);
      return g && g.video_url ? { clipId: c.clip_id, name: c.name, url: g.video_url } : null;
    })
    .filter(Boolean);
}

const norm = (text) => String(text || '').trim().replace(/\s+/g, ' ').toLowerCase();

export function junctions(project) {
  const clips = project.clips || [];
  const rows = [];
  for (let i = 1; i < clips.length; i += 1) {
    const prev = clips[i - 1];
    const next = clips[i];
    const end = prev.scene?.continuity?.ending_state || '';
    const start = next.scene?.continuity?.required_start_state || '';
    rows.push({
      from: prev.name,
      to: next.name,
      fromId: prev.clip_id,
      toId: next.clip_id,
      endState: end,
      startState: start,
      textMatch: norm(end) === norm(start),
      flagged: (next.flags || []).length > 0,
    });
  }
  return rows;
}

export function nextAction(project) {
  if (!project.storyboard) return { stage: 'storyboard', text: 'Upload a storyboard to begin.' };
  const clips = project.clips || [];
  const refs = project.references;
  if (refs && refs.state !== 'complete' && !clips.some((c) => (c.generations || []).length)) {
    return {
      stage: 'references',
      text: refs.state === 'not_planned'
        ? 'Plan and generate reference images.'
        : `Review reference images (${refs.required_done}/${refs.required} required done).`,
    };
  }
  const running = clips.find((c) => activeGeneration(c));
  if (running) return { stage: 'production', clipId: running.clip_id, text: `${running.name} is generating…` };
  const waiting = clips.find((c) => c.status === 'generated');
  if (waiting) return { stage: 'review', clipId: waiting.clip_id, text: `Review ${waiting.name}.` };
  const todo = clips.find((c) => c.status !== 'approved');
  if (todo) {
    const gate = generateState(project, todo);
    return gate.allowed
      ? { stage: 'production', clipId: todo.clip_id, text: `Generate ${todo.name}.` }
      : { stage: 'production', clipId: todo.clip_id, text: gate.reason };
  }
  return { stage: 'compile', text: project.status === 'completed' ? 'Final video is compiled and up to date.' : 'All clips are approved — compile the final video.' };
}

export function backendLabel(clip) {
  const sel = clip.backend_selection || { mode: 'auto' };
  if (sel.mode !== 'manual' || !sel.backend_id) return 'Automatic';
  return { blender: 'Blender', runway: 'Runway / AI video', veo: 'Veo / AI video', ffmpeg: 'FFmpeg fallback', hybrid: 'Hybrid layers' }[sel.backend_id] || sel.backend_id;
}

export function isBillable(option) {
  return Boolean(option && option.billable);
}

export function canMergeWithNext(project, clip) {
  const index = project.clips.findIndex((c) => c.clip_id === clip.clip_id);
  const next = project.clips[index + 1];
  if (!next) return { allowed: false, reason: 'This is the last clip.' };
  if (clip.structured || next.structured) return { allowed: false, reason: 'Structured scenes cannot be merged.' };
  if (clip.scene.location_id !== next.scene.location_id) return { allowed: false, reason: 'Clips are in different locations.' };
  if (clip.duration_seconds + next.duration_seconds > 10) return { allowed: false, reason: 'Merged clip would exceed 10 seconds.' };
  if (activeGeneration(clip) || activeGeneration(next)) return { allowed: false, reason: 'A clip is generating.' };
  return { allowed: true, reason: '' };
}

export function canSplit(clip) {
  if (activeGeneration(clip)) return { allowed: false, reason: 'The clip is generating.' };
  if (clip.structured) return { allowed: false, reason: 'Structured (layered) scenes cannot be split in the UI.' };
  if (clip.duration_seconds < 2) return { allowed: false, reason: 'A 1-second clip cannot be split.' };
  return { allowed: true, reason: '' };
}

export function newRequestId() {
  const bytes = new Uint8Array(8);
  (globalThis.crypto || { getRandomValues: (a) => a.fill(7) }).getRandomValues(bytes);
  return Array.from(bytes, (b) => b.toString(16).padStart(2, '0')).join('');
}
