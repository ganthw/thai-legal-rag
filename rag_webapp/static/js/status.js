// Backend / LLM status lights, the model pickers, and the warning shown when either is down.
import { t, escapeHtml } from './util.js';
import { showError, clearError } from './notices.js';
import { setModelLabels } from './cards.js';

export var modelSelect = document.getElementById('model-select');

// /api/models answers 200 when Ollama is up, 502 + {error} when the backend
// is up but Ollama is not, and fails outright when the backend itself is down
// (or the page was opened as a file:// URL).

export var status = { backend: 'unknown', ollama: 'unknown' };
var modelsLoaded = false;
var statusErrorShown = false;
var statusInFlight = null;

// textKey: status.online / offline / unknown / noresponse (re-labelled on a language switch)
function setStatus(key, state, textKey) {
  status[key] = state;
  document.querySelectorAll('[data-status="' + key + '"]').forEach(function (el) { el.setAttribute('data-state', state); });
  document.querySelectorAll('[data-status-text="' + key + '"]').forEach(function (el) { el.setAttribute('data-i18n', textKey); el.textContent = t(textKey); });
}

export var chatModelSelect = document.getElementById('chat-model-select');
var CHAT_MODEL_KEY = 'rag_webapp.chat_model';

function populateModels(models) {
  if (!models.length) {
    modelSelect.innerHTML = chatModelSelect.innerHTML = '<option value="" data-i18n="models.none">' + escapeHtml(t('models.none')) + '</option>';
    return;
  }
  modelSelect.innerHTML = models.map(function (m, i) {
    return '<option value="' + escapeHtml(m.name) + '"' + (i === 0 ? ' selected' : '') + '>' + escapeHtml(m.name) + '</option>';
  }).join('');
  chatModelSelect.innerHTML = modelSelect.innerHTML;
  var savedChatModel = null;
  try { savedChatModel = localStorage.getItem(CHAT_MODEL_KEY); } catch (e) {}
  if (savedChatModel) chatModelSelect.value = savedChatModel;
  if (!chatModelSelect.value) chatModelSelect.value = modelSelect.value;  // saved model no longer pulled
  modelsLoaded = true;
  setModelLabels(modelSelect.value);
}
chatModelSelect.addEventListener('change', function () {
  try { localStorage.setItem(CHAT_MODEL_KEY, chatModelSelect.value); } catch (e) {}
});

// Server / AI-model warnings show under both the compare prompt and the chat
// composer. The key is kept so a language switch can re-word them.
var chatErrorBox = document.getElementById('chat-error');
var statusErrorKey = null;
function reportStatusError(key) {
  statusErrorKey = key;
  showError(t(key));
  chatErrorBox.textContent = t(key);
  chatErrorBox.classList.remove('hidden');
  statusErrorShown = true;
}
function clearStatusError() {
  // Leave the chat box alone if it has since been used for another error.
  if (statusErrorKey && chatErrorBox.textContent === t(statusErrorKey)) {
    chatErrorBox.classList.add('hidden');
    chatErrorBox.textContent = '';
  }
  // Same for the compare box: a SUBMIT may have replaced the warning already.
  if (statusErrorShown) clearError();
  statusErrorShown = false;
  statusErrorKey = null;
}
function setModelOptions(key) {
  modelSelect.innerHTML = chatModelSelect.innerHTML = '<option value="" data-i18n="' + key + '">' + escapeHtml(t(key)) + '</option>';
}

export function checkStatus() {
  if (statusInFlight) return statusInFlight;
  var ctrl = window.AbortController ? new AbortController() : null;
  var timer = ctrl ? setTimeout(function () { ctrl.abort(); }, 8000) : null;
  statusInFlight = fetch('/api/models', ctrl ? { signal: ctrl.signal } : {})
    .then(function (r) { return r.json(); })
    .then(function (data) {
      setStatus('backend', 'online', 'status.online');
      if (data.error) {
        setStatus('ollama', 'offline', 'status.offline');
        if (!modelsLoaded) setModelOptions('models.offline');
        reportStatusError('err.ollamaDown');
        return;
      }
      setStatus('ollama', 'online', 'status.online');
      if (!modelsLoaded) populateModels(data.models || []);
      if (statusErrorKey) clearStatusError();
    })
    .catch(function (e) {
      if (e && e.name === 'AbortError') {
        setStatus('backend', 'unknown', 'status.noresponse');
        setStatus('ollama', 'unknown', 'status.unknown');
        return;
      }
      setStatus('backend', 'offline', 'status.offline');
      setStatus('ollama', 'unknown', 'status.unknown');
      if (!modelsLoaded) setModelOptions('models.unreachable');
      reportStatusError('err.backendDown');
    })
    .then(function () {
      if (timer) clearTimeout(timer);
      statusInFlight = null;
      return status;
    });
  return statusInFlight;
}


modelSelect.addEventListener('change', function () {
  setModelLabels(modelSelect.value);
});

// The comparison's own SUBMIT has replaced the warning in the shared error line.
export function statusWarningReplaced() { statusErrorShown = false; }

I18N.onChange(function () { if (statusErrorKey) reportStatusError(statusErrorKey); });

// Footer: this year + the release the server runs (/api/auth/config "version";
// "dev" in a git checkout).
var footerVersion = document.getElementById('footer-version');
if (footerVersion) {
  var footerText = '© ' + new Date().getFullYear() + ' CBR-Chatbot';
  footerVersion.textContent = footerText;
  fetch('/api/auth/config')
    .then(function (r) { return r.json(); })
    .then(function (data) { if (data && data.version) footerVersion.textContent = footerText + ' · ' + data.version; })
    .catch(function () {});
}
