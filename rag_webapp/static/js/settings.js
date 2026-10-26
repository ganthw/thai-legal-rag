// Light / dark theme, the settings menu (gear next to the account name),
// language, and the phone nav drawer.
import './util.js';  // translated page first

// ---- Light / dark theme (initial class is set in <head>) ----

var THEME_KEY = 'rag_webapp.theme';
function savedTheme() {
  try { return localStorage.getItem(THEME_KEY); } catch (e) { return null; }
}
function markTheme() {
  var dark = document.documentElement.classList.contains('dark');
  document.querySelectorAll('[data-theme-choice]').forEach(function (b) {
    b.setAttribute('aria-pressed', (b.getAttribute('data-theme-choice') === 'dark') === dark ? 'true' : 'false');
  });
}
document.querySelectorAll('[data-theme-choice]').forEach(function (btn) {
  btn.addEventListener('click', function () {
    var theme = btn.getAttribute('data-theme-choice');
    document.documentElement.classList.toggle('dark', theme === 'dark');
    try { localStorage.setItem(THEME_KEY, theme); } catch (e) {}
    markTheme();
  });
});
markTheme();
// Follow OS changes until the user picks a theme themselves.
if (window.matchMedia) {
  var themeMq = window.matchMedia('(prefers-color-scheme: dark)');
  var onOsTheme = function (e) { if (!savedTheme()) { document.documentElement.classList.toggle('dark', e.matches); markTheme(); } };
  if (themeMq.addEventListener) themeMq.addEventListener('change', onOsTheme); else if (themeMq.addListener) themeMq.addListener(onOsTheme);
}

// ---- Settings menu (gear next to the account name) ----

var settingsBtn = document.getElementById('settings-btn');
var settingsMenu = document.getElementById('settings-menu');
export function setSettingsOpen(open) {
  settingsMenu.classList.toggle('hidden', !open);
  settingsMenu.classList.toggle('flex', open);
  settingsBtn.setAttribute('aria-expanded', open ? 'true' : 'false');
}
settingsBtn.addEventListener('click', function () { setSettingsOpen(settingsMenu.classList.contains('hidden')); });
document.addEventListener('mousedown', function (e) {
  if (settingsMenu.classList.contains('hidden')) return;
  if (settingsMenu.contains(e.target) || settingsBtn.contains(e.target)) return;
  setSettingsOpen(false);
});

function markLang() {
  document.querySelectorAll('[data-lang-choice]').forEach(function (b) {
    b.setAttribute('aria-pressed', b.getAttribute('data-lang-choice') === I18N.lang() ? 'true' : 'false');
  });
}
document.querySelectorAll('[data-lang-choice]').forEach(function (btn) {
  btn.addEventListener('click', function () { I18N.setLang(btn.getAttribute('data-lang-choice')); });
});
markLang();

// ---- Mobile nav drawer (the sidebar is always visible from md up) ----

var navOpenBtn = document.getElementById('nav-open');
export function setNav(open) {
  document.body.classList.toggle('nav-open', open);
  navOpenBtn.setAttribute('aria-expanded', open ? 'true' : 'false');
}
navOpenBtn.addEventListener('click', function () { setNav(true); });
document.getElementById('nav-close').addEventListener('click', function () { setNav(false); });
document.getElementById('nav-overlay').addEventListener('click', function () { setNav(false); });
// Picking anything in the menu (e.g. History) closes the drawer first --
// except inside the settings menu, which stays usable in the drawer.
document.getElementById('sidenav').addEventListener('click', function (e) {
  if (e.target.closest('#settings-btn, #settings-menu') && !e.target.closest('#logout-btn')) return;
  if (e.target.closest('a, button')) setNav(false);
});

export function settingsMenuOpen() { return !settingsMenu.classList.contains('hidden'); }

I18N.onChange(markLang);
