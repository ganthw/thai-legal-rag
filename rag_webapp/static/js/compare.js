// The comparison's SUBMIT / STOP button: one question to all four cards at once.
import { t } from './util.js';
import { showError, clearError, errorShown } from './notices.js';
import { promptBox } from './prompt.js';
import { cards, CARD_KEYS, setModelLabels, renderResult, runCard } from './cards.js';
import { status, checkStatus, modelSelect, statusWarningReplaced } from './status.js';
import { readFilters, openFilters } from './filters.js';
import { addHistoryEntry, forgetCurrentRun, hideHistoryNote, relabelHistoryNote, wireHistoryControls } from './history.js';
import { setExportRun, currentExportRun } from './exporter.js';

var submitBtn = document.getElementById('submit-btn');

promptBox.addEventListener('keydown', function (e) {
  if (e.key === 'Enter' && !e.shiftKey && !e.isComposing) {
    e.preventDefault();
    if (submitMode === 'submit') submitBtn.click();  // never turns Enter into STOP
  }
});

// ---- Submit ----

// While a comparison runs the button turns into STOP; aborting the fetches
// closes the connections, and server.py then closes its Ollama streams so
// generation stops too. (A card still in retrieval only notices once
// retrieval finishes -- that step can't be interrupted.)
var activeControllers = null;
var submitMode = 'submit';

export function setSubmitMode(mode) {
  submitMode = mode;
  var stop = mode === 'stop';
  submitBtn.textContent = t('submit.' + mode);
  submitBtn.disabled = mode === 'checking' || mode === 'stopping';
  submitBtn.classList.toggle('bg-primary', !stop);
  submitBtn.classList.toggle('bg-status-error', stop);
}

submitBtn.addEventListener('click', function () {
  if (activeControllers) {
    activeControllers.forEach(function (ctrl) { ctrl.abort(); });
    setSubmitMode('stopping');
    return;
  }
  var prompt = promptBox.value.trim();
  clearError();
  statusWarningReplaced();
  hideHistoryNote();
  if (!prompt) { showError(t('err.noPrompt')); return; }
  var filterCheck = readFilters();
  if (filterCheck.error) { showError(t('err.badFilters', { e: filterCheck.error })); openFilters(); return; }
  var filters = filterCheck.filters;

  setSubmitMode('checking');

  checkStatus().then(function () {
    if (status.backend !== 'online') {
      if (!errorShown()) showError(t('err.backendNoResp'));
      return;
    }
    if (status.ollama !== 'online') {
      if (!errorShown()) showError(t('err.ollamaNoResp'));
      return;
    }
    var model = modelSelect.value;
    if (!model) { showError(t('err.pickModel')); return; }

    setModelLabels(model);
    setExportRun(null);
    forgetCurrentRun();
    activeControllers = CARD_KEYS.map(function () { return new AbortController(); });
    setSubmitMode('stop');
    return Promise.all(CARD_KEYS.map(function (k, i) { return runCard(cards[k], model, prompt, activeControllers[i].signal, filters); }))
      .then(function (resultsList) {
        var results = {};
        CARD_KEYS.forEach(function (k, i) { results[k] = resultsList[i]; });
        setExportRun(addHistoryEntry(model, prompt, results, filters));
      });
  }).catch(function (e) {
    showError(t('err.page', { e: e }));
  }).then(function () {
    activeControllers = null;
    setSubmitMode('submit');
  });
});

// Switching what's on screen mid-run would mix the live streams into it.
function busyComparing() {
  if (!activeControllers) return false;
  showError(t('history.busy'));
  return true;
}

wireHistoryControls(busyComparing);

// Static text is re-translated by I18N.apply; this redoes what scripts built.
I18N.onChange(function () {
  setSubmitMode(submitMode);
  var run = currentExportRun();
  if (!activeControllers && run) {
    CARD_KEYS.forEach(function (k) { renderResult(cards[k], run.results ? run.results[k] : null); });
    relabelHistoryNote(run);
  }
});
