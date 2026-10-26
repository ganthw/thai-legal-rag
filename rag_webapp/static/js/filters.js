// Filters (year range + top-k for the RAG cards and the chat), edited in one popover.
import { t, escapeHtml } from './util.js';

// Comparison and chat keep separate filters; the popover edits the current mode's.
// Compare's are saved per browser; chat's belong to the open chat and chat.js saves them.
var COMPARE_FILTERS_KEY = 'rag_webapp.filters';
var FILTER_NOTES = { compare: 'filters.noteCompare', chat: 'filters.noteChat' };
var filterScope = 'compare';
var scopeValues = { compare: {}, chat: {} };  // raw input values per scope
var chatFiltersListener = null;
var YEAR_MIN = 2463, YEAR_MAX = 2569;  // span of the case corpus (B.E.)
var MAX_TOP_K = 10;                    // server.MAX_FILTER_TOP_K
var filtersPanel = document.getElementById('filters-panel');
var yearFromInput = document.getElementById('filter-year-from');
var yearToInput = document.getElementById('filter-year-to');
var topKSelect = document.getElementById('filter-top-k');
var filtersError = document.getElementById('filters-error');

function fillTopK() {
  var keep = topKSelect.value;
  topKSelect.querySelectorAll('option[value]:not([value=""])').forEach(function (o) { o.remove(); });
  for (var tk = 1; tk <= MAX_TOP_K; tk++) {
    topKSelect.insertAdjacentHTML('beforeend', '<option value="' + tk + '">' + escapeHtml(t('filters.topkOption', { n: tk })) + '</option>');
  }
  topKSelect.value = keep;
}
fillTopK();
[yearFromInput, yearToInput].forEach(function (el) { el.min = YEAR_MIN; el.max = YEAR_MAX; });

// { filters: {top_k, year_from, year_to} (ints or null), error: message or null }
export function readFilters() {
  var f = { top_k: topKSelect.value ? Number(topKSelect.value) : null, year_from: null, year_to: null };
  var fields = [['year_from', yearFromInput, t('filters.startLabel')], ['year_to', yearToInput, t('filters.endLabel')]];
  for (var i = 0; i < fields.length; i++) {
    var input = fields[i][1], label = fields[i][2];
    if (input.validity && input.validity.badInput) return { filters: f, error: t('filters.errNumber', { label: label }) };
    var raw = input.value.trim();
    if (!raw) continue;
    if (!/^\d+$/.test(raw)) return { filters: f, error: t('filters.errInteger', { label: label }) };
    var y = Number(raw);
    if (y < YEAR_MIN || y > YEAR_MAX) return { filters: f, error: t('filters.errRange', { label: label, min: YEAR_MIN, max: YEAR_MAX }) };
    f[fields[i][0]] = y;
  }
  if (f.year_from != null && f.year_to != null && f.year_from > f.year_to) {
    return { filters: f, error: t('filters.errOrder') };
  }
  return { filters: f, error: null };
}

export function describeFilters(f) {
  if (!f) return '';
  var parts = [];
  if (f.year_from != null && f.year_to != null) {
    parts.push(f.year_from === f.year_to ? t('filters.year', { a: f.year_from }) : t('filters.range', { a: f.year_from, b: f.year_to }));
  } else if (f.year_from != null) {
    parts.push(t('filters.from', { a: f.year_from }));
  } else if (f.year_to != null) {
    parts.push(t('filters.to', { a: f.year_to }));
  }
  if (f.top_k != null) parts.push('top-k ' + f.top_k);
  return parts.join(' · ');
}

// The chip in the prompt box / composer shows the active filters.
var CHIP_ACTIVE = ['border-primary', 'text-primary'];
function updateFiltersUi() {
  var r = readFilters();
  filtersError.textContent = r.error || '';
  filtersError.classList.toggle('hidden', !r.error);
  var text = r.error ? t('filters.invalid') : describeFilters(r.filters);
  var chip = document.querySelector('[data-filters-toggle="' + filterScope + '"]');
  chip.querySelector('[data-filters-label]').textContent = text || t('filters.chip');
  CHIP_ACTIVE.forEach(function (cls) { chip.classList.toggle(cls, !!text); });
  chip.classList.toggle('text-status-error', !!r.error);
}

function rawInputs() {
  return { year_from: yearFromInput.value, year_to: yearToInput.value, top_k: topKSelect.value };
}

// Raw input values are stored, so a half-typed year survives a reload too.
function saveFilters() {
  scopeValues[filterScope] = rawInputs();
  if (filterScope === 'compare') {
    try { localStorage.setItem(COMPARE_FILTERS_KEY, JSON.stringify(scopeValues.compare)); } catch (e) {}
  } else if (chatFiltersListener) {
    chatFiltersListener(readFilters());
  }
}

function loadFilters() {
  var saved = scopeValues[filterScope] || {};
  var str = function (v) { return v == null ? '' : String(v); };
  yearFromInput.value = str(saved.year_from);
  yearToInput.value = str(saved.year_to);
  topKSelect.value = str(saved.top_k);
  if (topKSelect.value !== str(saved.top_k)) topKSelect.value = '';  // value no longer offered
  updateFiltersUi();
}

try { scopeValues.compare = JSON.parse(localStorage.getItem(COMPARE_FILTERS_KEY) || 'null') || {}; } catch (e) {}

export function setFilterScope(scope) {
  filterScope = scope === 'chat' ? 'chat' : 'compare';
  document.getElementById('filters-scope-note').textContent = t(FILTER_NOTES[filterScope]);
  loadFilters();
}

// chat.js: the open chat's saved filters ({top_k, year_from, year_to} or null for a new chat).
export function setChatFilters(f) {
  scopeValues.chat = f || {};
  if (filterScope === 'chat') loadFilters();
}

function onFiltersChanged() { saveFilters(); updateFiltersUi(); }
[yearFromInput, yearToInput].forEach(function (el) { el.addEventListener('input', onFiltersChanged); });
topKSelect.addEventListener('change', onFiltersChanged);
// data-year-preset: "" = all years, "N" = last N years, "-Y" = before year Y
filtersPanel.querySelectorAll('[data-year-preset]').forEach(function (btn) {
  btn.addEventListener('click', function () {
    var p = btn.getAttribute('data-year-preset');
    if (!p) { yearFromInput.value = ''; yearToInput.value = ''; }
    else if (p.charAt(0) === '-') { yearFromInput.value = ''; yearToInput.value = String(Number(p.slice(1)) - 1); }
    else { yearFromInput.value = String(YEAR_MAX - Number(p) + 1); yearToInput.value = String(YEAR_MAX); }
    onFiltersChanged();
  });
});
document.getElementById('filters-reset').addEventListener('click', function () {
  yearFromInput.value = ''; yearToInput.value = ''; topKSelect.value = '';
  onFiltersChanged();
});

// Compare's chip sits near the top of the page, so its popover opens downward and
// left-aligned; the chat composer is at the bottom, so that one opens upward.
var POPOVER_POS = {
  compare: ['top-full', 'mt-2', 'left-0'],
  chat: ['bottom-full', 'mb-2', 'left-0'],
};
export function openFilters() {
  var anchor = document.querySelector('[data-filters-anchor="' + filterScope + '"]');
  anchor.appendChild(filtersPanel);
  Object.keys(POPOVER_POS).forEach(function (s) {
    POPOVER_POS[s].forEach(function (cls) { filtersPanel.classList.toggle(cls, s === filterScope); });
  });
  filtersPanel.classList.remove('hidden');
  filtersPanel.classList.add('flex');
  document.querySelectorAll('[data-filters-toggle]').forEach(function (b) {
    b.setAttribute('aria-expanded', b.getAttribute('data-filters-toggle') === filterScope ? 'true' : 'false');
  });
}
export function closeFilters() {
  filtersPanel.classList.add('hidden');
  filtersPanel.classList.remove('flex');
  document.querySelectorAll('[data-filters-toggle]').forEach(function (b) { b.setAttribute('aria-expanded', 'false'); });
}
document.querySelectorAll('[data-filters-toggle]').forEach(function (b) {
  b.addEventListener('click', function () {
    if (filtersPanel.classList.contains('hidden')) { openFilters(); } else { closeFilters(); }
  });
});
// Clicking anywhere outside the popover (and its chip) closes it.
document.addEventListener('mousedown', function (e) {
  if (filtersPanel.classList.contains('hidden')) return;
  if (filtersPanel.contains(e.target) || e.target.closest('[data-filters-toggle]')) return;
  closeFilters();
});
document.getElementById('filters-close').addEventListener('click', closeFilters);
document.getElementById('filters-done').addEventListener('click', closeFilters);
loadFilters();

export function filtersOpen() { return !filtersPanel.classList.contains('hidden'); }
export function onChatFiltersChange(fn) { chatFiltersListener = fn; }

I18N.onChange(function () {
  fillTopK();
  // Relabel both filter chips: load the hidden mode's values, then the current one's.
  var scopeNow = filterScope;
  setFilterScope(scopeNow === 'compare' ? 'chat' : 'compare');
  setFilterScope(scopeNow);
});
