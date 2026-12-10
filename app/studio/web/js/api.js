// Thin fetch wrapper around the studio API. Errors keep the server's
// structured code/message so the UI can explain them.

export class ApiError extends Error {
  constructor(status, payload) {
    const err = (payload && payload.error) || {};
    super(err.message || `Request failed (${status})`);
    this.status = status;
    this.code = err.code || 'error';
    this.details = err.details || {};
  }
}

async function request(method, path, { json, raw, contentType } = {}) {
  const headers = {};
  let body;
  if (json !== undefined) {
    headers['Content-Type'] = 'application/json';
    body = JSON.stringify(json);
  } else if (raw !== undefined) {
    headers['Content-Type'] = contentType;
    body = raw;
  }
  let response;
  try {
    response = await fetch(path, { method, headers, body });
  } catch (cause) {
    throw new ApiError(0, { error: { code: 'network', message: 'Cannot reach the studio server.' } });
  }
  let payload = null;
  const text = await response.text();
  if (text) {
    try { payload = JSON.parse(text); } catch { payload = null; }
  }
  if (!response.ok) throw new ApiError(response.status, payload);
  return payload;
}

const base = (pid) => `/api/projects/${pid}`;
const clip = (pid, cid) => `${base(pid)}/clips/${cid}`;

export const api = {
  health: () => request('GET', '/api/health'),
  listProjects: () => request('GET', '/api/projects'),
  createProject: (name) => request('POST', '/api/projects', { json: { name } }),
  getProject: (pid) => request('GET', base(pid)),
  renameProject: (pid, name) => request('PATCH', base(pid), { json: { name } }),
  validateStoryboard: (text) => request('POST', '/api/storyboards/validate', { raw: text, contentType: 'application/json' }),
  uploadStoryboard: (pid, text, filename) =>
    request('POST', `${base(pid)}/storyboard?filename=${encodeURIComponent(filename)}`, { raw: text, contentType: 'application/json' }),
  storyboard: (pid) => request('GET', `${base(pid)}/storyboard`),
  revertBreakdown: (pid) => request('POST', `${base(pid)}/breakdown/revert`, { json: {} }),
  reorder: (pid, order) => request('POST', `${base(pid)}/breakdown/reorder`, { json: { order } }),
  merge: (pid, first, second) => request('POST', `${base(pid)}/breakdown/merge`, { json: { first, second } }),
  updateClip: (pid, cid, patch) => request('PATCH', clip(pid, cid), { json: patch }),
  splitClip: (pid, cid, atSeconds) => request('POST', `${clip(pid, cid)}/split`, { json: { at_seconds: atSeconds } }),
  revertClip: (pid, cid) => request('POST', `${clip(pid, cid)}/revert`, { json: {} }),
  setVideoPrompt: (pid, cid, text) => request('PUT', `${clip(pid, cid)}/video-prompt`, { json: { text } }),
  setBackend: (pid, cid, mode, backendId, modelId = null) =>
    request('POST', `${clip(pid, cid)}/backend`, { json: { mode, backend_id: backendId, model_id: modelId } }),
  clipOptions: (pid, cid) => request('GET', `${clip(pid, cid)}/options`),
  uploadReference: (pid, cid, blob, filename) =>
    request('PUT', `${clip(pid, cid)}/reference?filename=${encodeURIComponent(filename)}`, { raw: blob, contentType: blob.type }),
  clearReference: (pid, cid) => request('DELETE', `${clip(pid, cid)}/reference`),
  generate: (pid, cid, body) => request('POST', `${clip(pid, cid)}/generate`, { json: body }),
  approve: (pid, cid, gid, note) => request('POST', `${clip(pid, cid)}/generations/${gid}/approve`, { json: { note } }),
  reject: (pid, cid, gid, note) => request('POST', `${clip(pid, cid)}/generations/${gid}/reject`, { json: { note } }),
  cancel: (pid, cid, gid) => request('POST', `${clip(pid, cid)}/generations/${gid}/cancel`, { json: {} }),
  resume: (pid, cid, gid, confirmPaid) =>
    request('POST', `${clip(pid, cid)}/generations/${gid}/resume`, { json: { confirm_paid: confirmPaid } }),
  reopen: (pid, cid) => request('POST', `${clip(pid, cid)}/reopen`, { json: {} }),
  dismissFlags: (pid, cid) => request('POST', `${clip(pid, cid)}/dismiss-flags`, { json: {} }),
  references: (pid, provider) => request('GET', `${base(pid)}/references${provider ? `?provider=${encodeURIComponent(provider)}` : ''}`),
  prepareReferences: (pid) => request('POST', `${base(pid)}/references/prepare`, { json: {} }),
  generateReferences: (pid, body) => request('POST', `${base(pid)}/references/generate`, { json: body }),
  generateReference: (pid, sid, body) => request('POST', `${base(pid)}/references/${sid}/generate`, { json: body }),
  updateReferenceSlot: (pid, sid, patch) => request('PATCH', `${base(pid)}/references/${sid}`, { json: patch }),
  skipReference: (pid, sid, skipped) => request('POST', `${base(pid)}/references/${sid}/skip`, { json: { skipped } }),
  uploadReferenceVersion: (pid, sid, blob, filename) =>
    request('PUT', `${base(pid)}/references/${sid}/upload?filename=${encodeURIComponent(filename)}`, { raw: blob, contentType: blob.type }),
  approveReference: (pid, sid, vid) => request('POST', `${base(pid)}/references/${sid}/versions/${vid}/approve`, { json: {} }),
  cancelReference: (pid, sid, vid) => request('POST', `${base(pid)}/references/${sid}/versions/${vid}/cancel`, { json: {} }),
  chainReference: (pid, sid) => request('POST', `${base(pid)}/references/${sid}/use-previous-end-frame`, { json: {} }),
  unapproveReference: (pid, sid) => request('POST', `${base(pid)}/references/${sid}/unapprove`, { json: {} }),
  direct: (pid, cid, text, reset = false) => request('POST', `${clip(pid, cid)}/direction`, { json: { text, reset } }),
  reanalyse: (pid, cid, gid) => request('POST', `${clip(pid, cid)}/generations/${gid}/quality`, { json: {} }),
  continuity: (pid) => request('GET', `${base(pid)}/continuity`),
  uploadAudio: (pid, role, blob, filename) =>
    request('PUT', `${base(pid)}/audio/${role}?filename=${encodeURIComponent(filename)}`, { raw: blob, contentType: blob.type || 'application/octet-stream' }),
  removeAudio: (pid, role) => request('DELETE', `${base(pid)}/audio/${role}`),
  audioSettings: (pid, patch) => request('PATCH', `${base(pid)}/audio`, { json: patch }),
  compile: (pid, requestId) => request('POST', `${base(pid)}/compile`, { json: { request_id: requestId } }),
};

export function subscribe(projectId, onEvent, onState) {
  if (typeof EventSource === 'undefined') return () => {};
  const source = new EventSource(`/api/events${projectId ? `?project_id=${projectId}` : ''}`);
  const types = [
    'project_created', 'project_updated', 'generation_queued', 'generation_updated', 'generation_completed',
    'generation_failed', 'references_updated', 'compilation_queued', 'compilation_updated', 'compilation_progress', 'compilation_completed',
  ];
  types.forEach((type) => source.addEventListener(type, (event) => {
    try { onEvent(JSON.parse(event.data)); } catch { /* ignore malformed */ }
  }));
  source.onopen = () => onState && onState(true);
  source.onerror = () => onState && onState(false);
  return () => source.close();
}
