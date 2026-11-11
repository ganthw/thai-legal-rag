// Research scoring of the comparison on screen: 0-5 per card in the card
// headers (where the LIVE badge used to be). The fourth score saves all four
// at once (POST /api/history/<run id>/rating) and locks them -- a rating is
// permanent. An account agrees to the research notice once, before its
// first score; the scoring guide is a pop-up from the bar above the cards.
import { t, escapeHtml, formatTime } from './util.js';
import { api } from './api.js';
import { cards, CARD_KEYS } from './cards.js';
import { currentUser } from './auth.js';

var SCORES = [0, 1, 2, 3, 4, 5];
var bar = document.getElementById('rating-bar');
var statusLine = document.getElementById('rating-status');
var rubricOverlay = document.getElementById('rubric-overlay');
var consentOverlay = document.getElementById('consent-overlay');
var consentError = document.getElementById('consent-error');
var consentAccept = document.getElementById('consent-accept');
var slots = {};
CARD_KEYS.forEach(function (k) { slots[k] = document.querySelector('[data-score-card="' + k + '"]'); });

var run = null;        // the history entry on screen, or null
var onSaved = null;    // called with the entry once its rating is saved
var picked = {};       // card key -> score, before the fourth one saves them
var saving = false;
var saveError = '';
var afterConsent = null;  // the click that opened the consent dialog

// Same rule as db.ratable: every card answered, none stopped or failed.
export function ratable(results) {
  if (!results) return false;
  return CARD_KEYS.every(function (k) {
    var r = results[k];
    return r && !r.error && String(r.response || '').trim();
  });
}

function pendingId(entry) { return !entry || String(entry.id).indexOf('pending-') === 0; }

// The run on screen changed (null: none, or a comparison is running).
// `saved` is called with the entry after its rating is stored.
export function setRatingRun(entry, saved) {
  if (entry !== run) { picked = {}; saveError = ''; saving = false; }
  run = entry;
  onSaved = saved || null;
  render();
}

function render() {
  var state = !run ? 'none' : run.rating ? 'locked' : !ratable(run.results) ? 'blocked'
    : pendingId(run) ? 'pending' : saving ? 'saving' : 'open';
  bar.classList.toggle('hidden', state === 'none');
  bar.classList.toggle('flex', state !== 'none');
  CARD_KEYS.forEach(function (k) { renderSlot(k, state); });
  var n = Object.keys(picked).length;
  var text = {
    none: '',
    locked: run && run.rating ? t('rating.done', { time: formatTime(run.rating.created_at * 1000) }) : '',
    blocked: t('rating.notRatable'),
    pending: t('rating.pending'),
    saving: t('rating.saving'),
    open: t('rating.open', { n: n }),
  }[state];
  statusLine.textContent = text;
  if (saveError && state === 'open') {
    statusLine.innerHTML = escapeHtml(text) + '<br><span class="text-status-error">' + escapeHtml(saveError) + '</span>';
  }
}

function renderSlot(k, state) {
  var slot = slots[k];
  if (!slot) return;
  if (state === 'none' || state === 'blocked') { slot.innerHTML = ''; return; }
  if (state === 'locked') {
    var v = run.rating.scores[k];
    slot.innerHTML = '<span class="flex items-center gap-1 px-2 py-1 rounded bg-status-success/15 text-status-success font-label-caps text-label-caps" title="'
      + escapeHtml(t('rating.locked', { n: v })) + '">'
      + '<span class="material-symbols-outlined" style="font-size:14px">lock</span>' + v + '/5</span>';
    return;
  }
  var disabled = state !== 'open';
  slot.setAttribute('role', 'group');
  slot.setAttribute('aria-label', t('rating.label', { card: cards[k].title }));
  slot.innerHTML = SCORES.map(function (s) {
    var on = picked[k] === s;
    return '<button type="button" data-score="' + s + '" aria-pressed="' + on + '"' + (disabled ? ' disabled' : '')
      + ' title="' + escapeHtml(t('rating.give', { n: s }) + ' — ' + t('rating.r' + s)) + '"'
      + ' class="w-7 h-7 rounded border font-code-base text-code-base transition-colors disabled:opacity-40 '
      + (on ? 'bg-primary text-on-primary border-primary' : 'bg-surface text-on-surface-variant border-outline-variant hover:border-primary hover:text-primary')
      + '">' + s + '</button>';
  }).join('');
}

CARD_KEYS.forEach(function (k) {
  if (!slots[k]) return;
  slots[k].addEventListener('click', function (e) {
    var btn = e.target.closest('[data-score]');
    if (!btn || btn.disabled) return;
    pick(k, Number(btn.getAttribute('data-score')));
  });
});

function pick(k, score) {
  if (!run || run.rating || saving || pendingId(run) || !ratable(run.results)) return;
  var user = currentUser();
  if (user && !user.research_consent) {
    afterConsent = function () { pick(k, score); };
    openConsent();
    return;
  }
  picked[k] = score;
  saveError = '';
  if (Object.keys(picked).length === CARD_KEYS.length) save();
  else render();
}

function save() {
  var entry = run;
  saving = true;
  render();
  api('/api/history/' + encodeURIComponent(entry.id) + '/rating', { method: 'POST', body: { scores: picked } })
    .then(function (d) {
      entry.rating = d.rating;
      if (run === entry) { saving = false; picked = {}; render(); }
      if (onSaved) onSaved(entry);
    })
    .catch(function (err) {
      if (run !== entry) return;
      saving = false;
      if (err.data && err.data.consent_required) {
        var user = currentUser();
        if (user) user.research_consent = false;
        afterConsent = function () { save(); };
        openConsent();
      } else {
        saveError = t('rating.saveFailed', { e: err.message });
      }
      render();
    });
}

// ---- the dialogs ----

function show(el, on) {
  el.classList.toggle('hidden', !on);
  el.classList.toggle('flex', on);
}

function openConsent() {
  consentError.classList.add('hidden');
  consentAccept.disabled = false;
  show(consentOverlay, true);
  consentAccept.focus();
}

function closeConsent() {
  afterConsent = null;
  show(consentOverlay, false);
}

consentAccept.addEventListener('click', function () {
  consentAccept.disabled = true;
  api('/api/research/consent', { method: 'POST', body: { version: (currentUser() || {}).research_notice_version } })
    .then(function (d) {
      var user = currentUser();
      if (user) user.research_consent = !!d.user.research_consent;
      var next = afterConsent;
      closeConsent();
      if (next) next();
    })
    .catch(function (err) {
      consentAccept.disabled = false;
      consentError.textContent = t('consent.failed', { e: err.message });
      consentError.classList.remove('hidden');
    });
});
document.getElementById('consent-decline').addEventListener('click', closeConsent);

function renderRubric() {
  document.getElementById('rubric-list').innerHTML = SCORES.map(function (s) {
    return '<li class="flex gap-3"><span class="flex-shrink-0 w-7 h-7 rounded bg-primary text-on-primary flex items-center justify-center font-code-base text-code-base">'
      + s + '</span><span class="pt-0.5">' + escapeHtml(t('rating.r' + s)) + '</span></li>';
  }).join('');
}

function openRubric() {
  renderRubric();
  show(rubricOverlay, true);
  document.getElementById('rubric-close').focus();
}

export function closeRatingDialog() {
  if (!consentOverlay.classList.contains('hidden')) { closeConsent(); return true; }
  if (!rubricOverlay.classList.contains('hidden')) { show(rubricOverlay, false); return true; }
  return false;
}

document.getElementById('rating-rubric-btn').addEventListener('click', openRubric);
document.getElementById('rubric-close').addEventListener('click', function () { show(rubricOverlay, false); });
rubricOverlay.addEventListener('click', function (e) { if (e.target === rubricOverlay) show(rubricOverlay, false); });

I18N.onChange(function () { render(); renderRubric(); });
