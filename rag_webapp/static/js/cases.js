// Case files mode: a user's own documents, uploaded into a case, read into
// text on the server (cases.py) and searchable inside the case. Only the
// text is kept there; the uploaded files are deleted once read.
import { t, escapeHtml as esc } from './util.js';
import { api, reportUnauthorized } from './api.js';
import { currentUser, onLogin } from './auth.js';
import { currentMode, onModeChange } from './mode.js';
import { showAnalysis, documentsChanged } from './case-analysis.js';

var listEl = document.getElementById('case-list');
var countEl = document.getElementById('case-count');
var emptyEl = document.getElementById('case-empty');
var detailEl = document.getElementById('case-detail');
var titleInput = document.getElementById('case-title-input');
var dropEl = document.getElementById('case-drop');
var dropHint = document.getElementById('case-drop-hint');
var fileInput = document.getElementById('case-file');
var forceOcr = document.getElementById('case-force-ocr');
var ocrOffEl = document.getElementById('case-ocr-off');
var errorEl = document.getElementById('case-error');
var docsEl = document.getElementById('case-docs');
var docCountEl = document.getElementById('case-doc-count');
var searchForm = document.getElementById('case-search-form');
var searchInput = document.getElementById('case-search-input');
var searchBtn = document.getElementById('case-search-btn');
var resultsEl = document.getElementById('case-search-results');

var EXTENSIONS = ['.pdf', '.docx', '.txt', '.png', '.jpg', '.jpeg'];
var POLL_MS = 2000;
var cases = [];
var current = null;      // the open case, with its documents
var uploading = [];      // names of files still being sent
var info = { ocr: false, max_upload_mb: 25 };
var loaded = false;
var pollTimer = null;
var lastResults = null;  // the search results on screen, redrawn on a language switch

function showError(msg) {
  errorEl.textContent = msg;
  errorEl.classList.toggle('hidden', !msg);
}

function processing(doc) { return doc.status !== 'ready' && doc.status !== 'error'; }

function formatSize(bytes) {
  return bytes >= 1024 * 1024 ? (bytes / 1024 / 1024).toFixed(1) + ' MB' : Math.max(1, Math.round(bytes / 1024)) + ' KB';
}

// ---- case list (sidebar) ----

function refreshCases() {
  return api('/api/cases').then(function (d) {
    cases = d.cases || [];
    info.ocr = !!d.ocr;
    info.max_upload_mb = d.max_upload_mb || info.max_upload_mb;
    loaded = true;
    renderList();
    renderUploadNotes();
  }).catch(function (e) { showError(t('cases.loadFailed', { e: e.message })); });
}

function renderList() {
  countEl.textContent = String(cases.length);
  listEl.innerHTML = cases.map(function (c) {
    var badge = c.processing ? ' · ' + esc(t('cases.processingShort')) : '';
    return '<div class="group flex items-center gap-1 rounded-lg hover:bg-secondary-container text-on-surface-variant" data-case-id="' + c.id + '"'
      + (current && current.id === c.id ? ' aria-current="true"' : '') + '>'
      + '<button type="button" data-case-open class="flex-1 min-w-0 text-left px-2 py-2 font-body-sm text-body-sm truncate" title="' + esc(c.title) + '">'
      + esc(c.title) + '<span class="opacity-70"> (' + c.documents + ')' + badge + '</span></button>'
      + '<button type="button" data-case-delete class="p-1 mr-1 opacity-60 group-hover:opacity-100 hover:text-status-error" aria-label="' + esc(t('cases.delete')) + '">'
      + '<span class="material-symbols-outlined" style="font-size:18px">delete</span></button>'
      + '</div>';
  }).join('');
}

listEl.addEventListener('click', function (e) {
  var row = e.target.closest('[data-case-id]');
  if (!row) return;
  var id = Number(row.getAttribute('data-case-id'));
  if (e.target.closest('[data-case-delete]')) deleteCase(id); else openCase(id);
});

// ---- one case ----

function openCase(id) {
  showError('');
  lastResults = null;
  resultsEl.innerHTML = '';
  searchInput.value = '';
  return api('/api/cases/' + id).then(function (d) {
    current = d.case;
    renderList();
    renderDetail();
    showAnalysis(current, d.analysis);
    schedulePoll();
  }).catch(function (e) { showError(t('cases.loadFailed', { e: e.message })); });
}

function newCase() {
  return api('/api/cases', { method: 'POST', body: {} }).then(function (d) {
    cases.unshift(Object.assign({ documents: 0, processing: 0 }, d.case));
    return openCase(d.case.id);
  }).then(function () {
    titleInput.focus();
    titleInput.select();
  }).catch(function (e) { showError(t('cases.createFailed', { e: e.message })); });
}

function deleteCase(id) {
  if (current && current.id === id) { current = null; renderDetail(); showAnalysis(null, null); }
  cases = cases.filter(function (c) { return c.id !== id; });
  renderList();
  api('/api/cases/' + id, { method: 'DELETE' }).catch(function (e) {
    showError(t('cases.deleteFailed', { e: e.message }));
    refreshCases();
  });
}

function renderDetail() {
  emptyEl.classList.toggle('hidden', !!current);
  detailEl.classList.toggle('hidden', !current);
  if (!current) return;
  if (document.activeElement !== titleInput) titleInput.value = current.title;
  renderDocs();
}

var STATUS_STYLE = {
  queued: 'text-on-surface-variant', extracting: 'text-primary', ocr: 'text-primary', embedding: 'text-primary',
  ready: 'text-status-success', error: 'text-status-error',
};

function docRow(d) {
  var meta = [d.kind.toUpperCase(), formatSize(d.size_bytes)];
  if (d.pages) meta.push(t('cases.pages', { n: d.pages }));
  if (d.ocr_pages) meta.push(t('cases.ocrPages', { n: d.ocr_pages }));
  if (d.chars) meta.push(t('cases.chars', { n: d.chars.toLocaleString() }));
  var status = t('cases.status.' + d.status) + (processing(d) && d.detail ? ' ' + d.detail : '');
  var note = d.error || (!processing(d) && d.detail) || '';
  return '<div class="rounded-lg border border-outline-variant bg-surface-container-lowest p-3" data-doc-id="' + d.id + '">'
    + '<div class="flex items-start gap-2">'
    + '<span class="material-symbols-outlined text-on-surface-variant">' + (d.kind === 'image' ? 'image' : 'description') + '</span>'
    + '<div class="flex-1 min-w-0">'
    + '<div class="font-body-base text-body-base text-on-surface truncate" title="' + esc(d.filename) + '">' + esc(d.filename) + '</div>'
    + '<div class="font-code-base text-code-base text-on-surface-variant">' + esc(meta.join(' · ')) + '</div>'
    + '</div>'
    + '<span class="font-label-caps text-label-caps whitespace-nowrap ' + STATUS_STYLE[d.status] + '" data-doc-status>' + esc(status) + '</span>'
    + '<button type="button" data-doc-delete class="p-1 text-on-surface-variant hover:text-status-error" aria-label="' + esc(t('cases.deleteDoc')) + '">'
    + '<span class="material-symbols-outlined" style="font-size:18px">delete</span></button>'
    + '</div>'
    + (processing(d) ? '<div class="mt-2 w-full bg-surface-variant h-1 rounded overflow-hidden"><div class="bg-primary h-full transition-all" style="width:'
      + Math.round(Math.max(0.03, d.progress) * 100) + '%"></div></div>' : '')
    + (note ? '<p class="mt-2 font-body-sm text-body-sm ' + (d.error ? 'text-status-error' : 'text-on-surface-variant') + '">' + esc(note) + '</p>' : '')
    + '</div>';
}

function renderDocs() {
  var docs = current.documents;
  docCountEl.textContent = String(docs.length);
  var pending = uploading.map(function (name) {
    return '<div class="rounded-lg border border-dashed border-outline-variant p-3 font-body-sm text-body-sm text-on-surface-variant">'
      + esc(t('cases.uploading', { name: name })) + '</div>';
  });
  docsEl.innerHTML = docs.length || pending.length
    ? docs.map(docRow).join('') + pending.join('')
    : '<p class="font-body-sm text-body-sm text-on-surface-variant">' + esc(t('cases.noDocs')) + '</p>';
  documentsChanged(current);
}

docsEl.addEventListener('click', function (e) {
  var row = e.target.closest('[data-doc-id]');
  if (!row || !e.target.closest('[data-doc-delete]') || !current) return;
  var id = Number(row.getAttribute('data-doc-id'));
  var caseId = current.id;
  current.documents = current.documents.filter(function (d) { return d.id !== id; });
  renderDocs();
  api('/api/cases/' + caseId + '/documents/' + id, { method: 'DELETE' })
    .then(refreshCases)
    .catch(function (e) { showError(t('cases.deleteFailed', { e: e.message })); });
});

// While anything is still being read, re-fetch the case every few seconds.
function schedulePoll() {
  clearTimeout(pollTimer);
  if (!current || !current.documents.some(processing)) return;
  var id = current.id;
  pollTimer = setTimeout(function () {
    if (!current || current.id !== id) return;
    api('/api/cases/' + id).then(function (d) {
      if (!current || current.id !== id) return;
      var wasProcessing = current.documents.filter(processing).length;
      current = d.case;
      renderDocs();
      if (current.documents.filter(processing).length !== wasProcessing) refreshCases();
      schedulePoll();
    }).catch(function () { schedulePoll(); });
  }, POLL_MS);
}

function saveTitle() {
  var title = titleInput.value.trim();
  if (!current || !title || title === current.title) { if (current) titleInput.value = current.title; return; }
  current.title = title;
  cases.forEach(function (c) { if (c.id === current.id) c.title = title; });
  renderList();
  api('/api/cases/' + current.id, { method: 'PATCH', body: { title: title } })
    .catch(function (e) { showError(t('cases.renameFailed', { e: e.message })); });
}
titleInput.addEventListener('change', saveTitle);
titleInput.addEventListener('keydown', function (e) {
  if (e.key === 'Enter') { e.preventDefault(); titleInput.blur(); }
  if (e.key === 'Escape') { titleInput.value = current ? current.title : ''; titleInput.blur(); }
});

// ---- upload ----

function renderUploadNotes() {
  dropHint.textContent = t('cases.dropHint', { mb: info.max_upload_mb });
  ocrOffEl.classList.toggle('hidden', info.ocr);
  forceOcr.disabled = !info.ocr;
}

function uploadOne(caseId, file) {
  var form = new FormData();
  form.append('file', file);
  form.append('force_ocr', forceOcr.checked ? 'true' : 'false');
  return fetch('/api/cases/' + caseId + '/documents', { method: 'POST', body: form }).then(function (r) {
    return r.json().catch(function () { return {}; }).then(function (d) {
      if (r.status === 401) reportUnauthorized();
      if (!r.ok) throw new Error(d.error || ('HTTP ' + r.status));
      return d.document;
    });
  });
}

function upload(files) {
  if (!current || !files.length) return;
  var caseId = current.id;
  var problems = [];
  var queue = Array.prototype.filter.call(files, function (f) {
    var ext = (f.name.match(/\.[^.]+$/) || [''])[0].toLowerCase();
    if (EXTENSIONS.indexOf(ext) === -1) { problems.push(t('cases.badType', { name: f.name })); return false; }
    if (f.size > info.max_upload_mb * 1024 * 1024) { problems.push(t('cases.tooBig', { name: f.name, mb: info.max_upload_mb })); return false; }
    return true;
  });
  showError(problems.join(' · '));
  uploading = queue.map(function (f) { return f.name; });
  renderDocs();
  // One at a time: the server reads them in the background anyway.
  return queue.reduce(function (p, file) {
    return p.then(function () {
      return uploadOne(caseId, file).then(function (doc) {
        if (current && current.id === caseId) current.documents.push(doc);
      }, function (e) {
        problems.push(file.name + ': ' + e.message);
        showError(problems.join(' · '));
      }).then(function () {
        uploading.splice(uploading.indexOf(file.name), 1);
        if (current && current.id === caseId) { renderDocs(); schedulePoll(); }
      });
    });
  }, Promise.resolve()).then(refreshCases);
}

fileInput.addEventListener('change', function () {
  upload(fileInput.files);
  fileInput.value = '';  // picking the same file again still fires `change`
});
['dragenter', 'dragover'].forEach(function (ev) {
  dropEl.addEventListener(ev, function (e) { e.preventDefault(); dropEl.classList.add('drag-over'); });
});
['dragleave', 'drop'].forEach(function (ev) {
  dropEl.addEventListener(ev, function (e) { e.preventDefault(); dropEl.classList.remove('drag-over'); });
});
dropEl.addEventListener('drop', function (e) { upload(e.dataTransfer.files); });

// ---- search inside the case ----

function renderResults() {
  if (!lastResults) { resultsEl.innerHTML = ''; return; }
  resultsEl.innerHTML = lastResults.length ? lastResults.map(function (r, i) {
    var where = esc(r.filename) + (r.page ? ' · ' + esc(t('cases.page', { n: r.page })) : '');
    return '<div class="rounded-lg border border-outline-variant bg-surface-container-lowest p-3 space-y-1">'
      + '<div class="font-code-base text-code-base text-on-surface-variant">' + (i + 1) + '. ' + where + ' — score ' + Number(r.score).toFixed(3) + '</div>'
      + '<div class="font-body-sm text-body-sm text-on-surface whitespace-pre-wrap break-words line-clamp-6" title="' + esc(r.text) + '">' + esc(r.text) + '</div>'
      + '</div>';
  }).join('') : '<p class="font-body-sm text-body-sm text-on-surface-variant">' + esc(t('cases.noResults')) + '</p>';
}

searchForm.addEventListener('submit', function (e) {
  e.preventDefault();
  var query = searchInput.value.trim();
  if (!current || !query) return;
  searchBtn.disabled = true;
  resultsEl.innerHTML = '<p class="font-body-sm text-body-sm text-on-surface-variant">' + esc(t('cases.searching')) + '</p>';
  api('/api/cases/' + current.id + '/search', { method: 'POST', body: { query: query } })
    .then(function (d) { lastResults = d.results; renderResults(); })
    .catch(function (err) {
      lastResults = null;
      resultsEl.innerHTML = '<p class="text-status-error font-code-base text-code-base">' + esc(err.message) + '</p>';
    })
    .then(function () { searchBtn.disabled = false; });
});

document.getElementById('new-case-btn').addEventListener('click', newCase);
document.getElementById('case-empty-new').addEventListener('click', newCase);
document.getElementById('case-delete').addEventListener('click', function () { if (current) deleteCase(current.id); });

I18N.onChange(function () {
  renderList();
  renderUploadNotes();
  if (current) renderDocs();
  renderResults();
});
onLogin(function () { if (currentMode() === 'cases') refreshCases(); });
onModeChange(function (mode) {
  if (mode === 'cases' && !loaded && currentUser()) refreshCases();
});
renderUploadNotes();
renderDetail();
