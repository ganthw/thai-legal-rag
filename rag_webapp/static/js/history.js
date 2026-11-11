// Comparison history (per account, server-side: /api/history) in the sidebar.
import { t, escapeHtml, formatTime } from './util.js';
import { api } from './api.js';
import { showError, clearError } from './notices.js';
import { promptBox, updateExamples } from './prompt.js';
import { cards, CARD_KEYS, setModelLabels, resetStats, setRetrieved, renderResult } from './cards.js';
import { modelSelect } from './status.js';
import { describeFilters } from './filters.js';
import { setExportRun } from './exporter.js';
import { setRatingRun } from './rating.js';

var historyNote = document.getElementById('history-note');
var LEGACY_HISTORY_KEY = 'rag_webapp.history.v1';  // where runs lived before accounts existed
var historyList = document.getElementById('history-list');
var historyClearBtn = document.getElementById('history-clear');
var historyCache = [];  // newest first; entry.ts in ms like the rest of the page
var currentEntry = null;  // the run on screen (highlighted in the sidebar list)
var initialCardHtml = {};  // card placeholders, restored by "เทียบใหม่"
CARD_KEYS.forEach(function (k) { initialCardHtml[k] = cards[k].body.innerHTML; });

function fromServerRun(r) {
  return { id: String(r.id), ts: r.ts * 1000, model: r.model, prompt: r.prompt, results: r.results, filters: r.filters,
    rating: r.rating || null };
}

// Once the run on screen is scored, its row gets the scored mark.
function rated() { renderHistoryList(); }

export function refreshHistory() {
  return api('/api/history').then(function (d) {
    historyCache = (d.runs || []).map(fromServerRun);
    if (currentEntry) {
      currentEntry = historyCache.filter(function (h) { return h.id === currentEntry.id; })[0] || null;
      setRatingRun(currentEntry, rated);
    }
    renderHistoryList();
  });
}

function loadHistory() { return historyCache; }

// Shown at once; the id becomes the server's when the save comes back.
export function addHistoryEntry(model, prompt, results, filters) {
  var entry = { id: 'pending-' + Date.now(), ts: Date.now(), model: model, prompt: prompt, results: results, filters: filters, rating: null };
  historyCache.unshift(entry);
  currentEntry = entry;
  renderHistoryList();
  setRatingRun(entry, rated);  // scoring opens once the server has the run's id
  api('/api/history', { method: 'POST', body: { model: model, prompt: prompt, results: results, filters: filters, ts: entry.ts / 1000 } })
    .then(function (d) {
      entry.id = String(d.id);
      renderHistoryList();
      if (currentEntry === entry) setRatingRun(entry, rated);
    })
    .catch(function (e) { showError(t('err.saveHistory', { e: e.message })); });
  return entry;
}

function deleteHistoryEntry(id) {
  if (currentEntry && currentEntry.id === id) newCompare();
  historyCache = historyCache.filter(function (h) { return h.id !== id; });
  renderHistoryList();
  if (id.indexOf('pending-') === 0) return;
  api('/api/history/' + encodeURIComponent(id), { method: 'DELETE' }).catch(function (e) {
    showError(t('err.deleteHistory', { e: e.message }));
    refreshHistory();
  });
}

// Runs saved in this browser before accounts existed move into the account
// that logs in first, then leave the browser.
export function migrateLocalHistory() {
  var list = null;
  try { list = JSON.parse(localStorage.getItem(LEGACY_HISTORY_KEY) || 'null'); } catch (e) {}
  if (!Array.isArray(list) || !list.length) return Promise.resolve(0);
  var runs = list.filter(function (h) { return h && h.prompt && h.results; }).map(function (h) {
    return { model: h.model || '', prompt: h.prompt, results: h.results, filters: h.filters || null, ts: (h.ts || Date.now()) / 1000 };
  });
  return api('/api/history/import', { method: 'POST', body: { runs: runs } }).then(function (d) {
    try { localStorage.removeItem(LEGACY_HISTORY_KEY); } catch (e) {}
    return d.imported;
  }).catch(function (e) {
    showError(t('err.migrate', { e: e.message }));
    return 0;
  });
}


export function renderHistoryList() {
  var list = loadHistory();
  historyClearBtn.classList.toggle('hidden', !list.length);
  document.getElementById('history-count').textContent = String(list.length);
  // Same row style as the chat list; time and model are in the tooltip.
  historyList.innerHTML = list.map(function (h) {
    var tip = h.prompt + '\n' + formatTime(h.ts) + ' · ' + h.model;
    return '<div class="group flex items-center gap-1 rounded-lg hover:bg-secondary-container text-on-surface-variant" data-history-id="' + escapeHtml(h.id) + '"'
      + (h === currentEntry ? ' aria-current="true"' : '') + '>'
      + '<button type="button" data-history-open class="flex-1 min-w-0 text-left px-2 py-2 font-body-sm text-body-sm truncate" title="' + escapeHtml(tip) + '">' + escapeHtml(h.prompt) + '</button>'
      + (h.rating ? '<span class="material-symbols-outlined text-status-success flex-shrink-0" style="font-size:16px" title="' + escapeHtml(t('history.rated')) + '" aria-label="' + escapeHtml(t('history.rated')) + '">task_alt</span>' : '')
      + '<button type="button" data-history-delete class="p-1 mr-1 opacity-60 group-hover:opacity-100 hover:text-status-error" aria-label="' + escapeHtml(t('history.deleteItem')) + '">'
      + '<span class="material-symbols-outlined" style="font-size:18px">delete</span></button>'
      + '</div>';
  }).join('');
}

// Back to an empty comparison: blank prompt, cards showing their descriptions.
export function newCompare() {
  currentEntry = null;
  promptBox.value = '';
  updateExamples();
  CARD_KEYS.forEach(function (k) {
    cards[k].body.innerHTML = initialCardHtml[k];
    I18N.apply(cards[k].body);  // captured in whatever language the page loaded in
    resetStats(cards[k]);
    setRetrieved(cards[k], null);
  });
  clearError();
  historyNote.classList.add('hidden');
  setExportRun(null);
  setRatingRun(null);
  renderHistoryList();
  promptBox.focus();
}

export function restoreHistory(entry) {
  currentEntry = entry;
  renderHistoryList();
  promptBox.value = entry.prompt;
  updateExamples();
  var hasModel = Array.prototype.some.call(modelSelect.options, function (o) { return o.value === entry.model; });
  if (hasModel) modelSelect.value = entry.model;
  setModelLabels(entry.model);
  CARD_KEYS.forEach(function (k) { renderResult(cards[k], entry.results ? entry.results[k] : null); });
  clearError();
  historyNote.textContent = historyNoteText(entry);
  historyNote.classList.remove('hidden');
  setExportRun(entry);
  setRatingRun(entry, rated);
}

export function historyNoteText(entry) {
  var used = describeFilters(entry.filters);
  return t('history.note', { time: formatTime(entry.ts) }) + (used ? t('history.noteFilters', { f: used }) : '') + t('history.noteRerun');
}

// A new comparison is starting: nothing in the list is on screen any more.
export function forgetCurrentRun() {
  currentEntry = null;
  setRatingRun(null);
  renderHistoryList();
}

export function hideHistoryNote() { historyNote.classList.add('hidden'); }

// After a language switch: re-word the note above a restored run, if it shows.
export function relabelHistoryNote(entry) {
  if (!historyNote.classList.contains('hidden')) historyNote.textContent = historyNoteText(entry);
}

// The sidebar's buttons; `busy` says (and shows) that a comparison is still
// running -- switching what's on screen mid-run would mix the live streams into it.
export function wireHistoryControls(busy) {
  document.getElementById('new-compare-btn').addEventListener('click', function () {
    if (!busy()) newCompare();
  });
  historyClearBtn.addEventListener('click', function () {
    if (busy()) return;
    if (currentEntry) newCompare();
    historyCache = [];
    renderHistoryList();
    api('/api/history', { method: 'DELETE' }).catch(function (e) {
      showError(t('err.deleteHistory', { e: e.message }));
      refreshHistory();
    });
  });
  historyList.addEventListener('click', function (e) {
    var row = e.target.closest('[data-history-id]');
    if (!row || busy()) return;
    var id = row.getAttribute('data-history-id');
    if (e.target.closest('[data-history-delete]')) {
      deleteHistoryEntry(id);
      return;
    }
    var entry = loadHistory().filter(function (h) { return h.id === id; })[0];
    if (entry) restoreHistory(entry);
  });
}

I18N.onChange(renderHistoryList);
