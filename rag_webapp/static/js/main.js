// Entry point of the page (index.html loads only this module): pulls in every
// part of the page, then starts it up in the order the old single script did.
import { api } from './api.js';
import { closeCase, caseViewerOpen } from './case-viewer.js';
import { checkStatus } from './status.js';
import { closeFilters, filtersOpen } from './filters.js';
import { setSettingsOpen, settingsMenuOpen, setNav } from './settings.js';
import { currentUser, startAuth } from './auth.js';
import { setMode } from './mode.js';
import { setSubmitMode } from './compare.js';
import { closeRatingDialog } from './rating.js';
import './chat.js';
import './cases.js';

document.addEventListener('keydown', function (e) {
  if (e.key !== 'Escape') return;
  // Close the topmost layer only: the case viewer sits above everything else.
  if (closeRatingDialog()) return;
  if (caseViewerOpen()) { closeCase(); return; }
  if (filtersOpen()) { closeFilters(); return; }
  if (settingsMenuOpen()) { setSettingsOpen(false); return; }
  if (document.body.classList.contains('nav-open')) setNav(false);
});

// ---- Keep the GPU worker warm while someone is actually here ----
// Every 5 minutes, but only while the tab is visible and the user did
// something in the last 30 minutes -- a tab left open overnight must not
// keep a billed GPU running. The server ignores pings when models are local.
var WARMUP_EVERY_MS = 5 * 60 * 1000;
var ACTIVE_WINDOW_MS = 30 * 60 * 1000;
var lastActivity = Date.now();
['pointerdown', 'keydown', 'wheel', 'touchstart'].forEach(function (ev) {
  window.addEventListener(ev, function () { lastActivity = Date.now(); }, { passive: true });
});
setInterval(function () {
  if (!currentUser() || document.visibilityState !== 'visible') return;
  if (Date.now() - lastActivity > ACTIVE_WINDOW_MS) return;
  api('/api/warmup', { method: 'POST', body: {}, allow401: true }).catch(function () {});
}, WARMUP_EVERY_MS);

checkStatus();
setInterval(checkStatus, 15000);
// Chat is the landing mode; #compare (e.g. after a refresh there) keeps the dashboard.
setMode(location.hash.slice(1));
setSubmitMode('submit');
startAuth();
