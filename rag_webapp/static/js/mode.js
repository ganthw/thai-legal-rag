// Mode: comparison dashboard / chat (body[data-mode], URL #compare / #chat).
import { closeFilters, setFilterScope } from './filters.js';

var modeListeners = [];
var modeTabs = document.querySelectorAll('[data-mode-tab="compare"], [data-mode-tab="chat"]');

export function currentMode() { return document.body.getAttribute('data-mode'); }

export function setMode(mode) {
  if (mode !== 'compare') mode = 'chat';
  var changed = currentMode() !== mode;
  document.body.setAttribute('data-mode', mode);
  modeTabs.forEach(function (t) { t.setAttribute('aria-selected', t.getAttribute('data-mode-tab') === mode ? 'true' : 'false'); });
  closeFilters();
  setFilterScope(mode);
  if (location.hash !== '#' + mode) history.replaceState(null, '', '#' + mode);
  if (changed) modeListeners.forEach(function (fn) { fn(mode); });
}
modeTabs.forEach(function (t) {
  t.addEventListener('click', function () { setMode(t.getAttribute('data-mode-tab')); });
});
window.addEventListener('hashchange', function () { setMode(location.hash.slice(1)); });

export function onModeChange(fn) { modeListeners.push(fn); }
