// Mode: chat / comparison dashboard / case files (body[data-mode], URL #chat / #compare / #cases).
import { closeFilters, setFilterScope } from './filters.js';

var MODES = ['chat', 'compare', 'cases'];  // the first is the landing mode
var modeListeners = [];
var modeTabs = document.querySelectorAll(MODES.map(function (m) { return '[data-mode-tab="' + m + '"]'; }).join(', '));

export function currentMode() { return document.body.getAttribute('data-mode'); }

export function setMode(mode) {
  if (MODES.indexOf(mode) === -1) mode = MODES[0];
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
