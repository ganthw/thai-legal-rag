// Accounts: the login screen (HttpOnly session cookie; every /api route but
// auth, models and health needs it), logout, and who is logged in.
import { t } from './util.js';
import { api, onUnauthorized } from './api.js';
import { showError } from './notices.js';
import { migrateLocalHistory, refreshHistory } from './history.js';

var user = null;
var loginListeners = [];
var authScreen = document.getElementById('auth-screen');
var authForm = document.getElementById('auth-form');
var authFields = document.getElementById('auth-fields');
var authChecking = document.getElementById('auth-checking');
var authUsername = document.getElementById('auth-username');
var authPassword = document.getElementById('auth-password');
var authError = document.getElementById('auth-error');
var authSubmit = document.getElementById('auth-submit');
var authHint = document.getElementById('auth-hint');
var authMode = 'login';

export function setAuthMode(mode) {
  authMode = mode;
  authForm.querySelectorAll('[data-auth-tab]').forEach(function (b) {
    b.setAttribute('aria-selected', b.getAttribute('data-auth-tab') === mode ? 'true' : 'false');
  });
  authSubmit.textContent = t(mode === 'register' ? 'auth.registerSubmit' : 'auth.login');
  authPassword.setAttribute('autocomplete', mode === 'register' ? 'new-password' : 'current-password');
  authHint.classList.toggle('hidden', mode !== 'register');
  authError.classList.add('hidden');
}

export function showAuth(message) {
  user = null;
  authChecking.classList.add('hidden');
  authFields.classList.remove('hidden');
  authError.textContent = message || '';
  authError.classList.toggle('hidden', !message);
  authScreen.classList.remove('hidden');
  authScreen.classList.add('flex');
  setTimeout(function () { authUsername.focus(); }, 0);
}

function loggedIn(u) {
  user = u;
  document.getElementById('user-name').textContent = u.username;
  var adminLink = document.getElementById('admin-link');
  adminLink.classList.toggle('hidden', !u.is_admin);
  adminLink.classList.toggle('flex', !!u.is_admin);
  authScreen.classList.add('hidden');
  authScreen.classList.remove('flex');
  authPassword.value = '';
  migrateLocalHistory().then(refreshHistory).catch(function (e) { showError(t('err.loadHistory', { e: e.message })); });
  loginListeners.forEach(function (fn) { fn(u); });
}

authForm.querySelectorAll('[data-auth-tab]').forEach(function (b) {
  b.addEventListener('click', function () { setAuthMode(b.getAttribute('data-auth-tab')); });
});
authForm.addEventListener('submit', function (e) {
  e.preventDefault();
  authSubmit.disabled = true;
  authError.classList.add('hidden');
  api('/api/auth/' + authMode, { method: 'POST', allow401: true,
    body: { username: authUsername.value, password: authPassword.value } })
    .then(function (d) { loggedIn(d.user); })
    .catch(function (err) { showAuth(err.message); })
    .then(function () { authSubmit.disabled = false; });
});
document.getElementById('logout-btn').addEventListener('click', function () {
  // A reload clears every view and cache that belonged to this account.
  api('/api/auth/logout', { method: 'POST', body: {}, allow401: true })
    .catch(function () {})
    .then(function () { location.reload(); });
});

export function currentUser() { return user; }
export function onLogin(fn) { loginListeners.push(fn); if (currentUser()) fn(currentUser()); }

// Page load: greys out sign-up when the server has closed it, then shows the
// app or the login screen depending on whether the session cookie is still good.
export function startAuth() {
  setAuthMode('login');
  // Sign-up can be closed on the server (accounts made by the admin instead):
  // the tab stays visible but greyed out.
  api('/api/auth/config', { allow401: true }).then(function (cfg) {
    if (cfg.registration_open !== false) return;
    var tab = document.getElementById('auth-register-tab');
    tab.disabled = true;
    tab.setAttribute('data-i18n-title', 'auth.registerClosed');
    tab.title = t('auth.registerClosed');
  }).catch(function () {});
  // Who is logged in decides between the login screen and the app.
  api('/api/auth/me', { allow401: true })
    .then(function (d) { loggedIn(d.user); })
    .catch(function (err) {
      showAuth(err.status === 401 ? '' : t('err.backendDown'));
    });
}

onUnauthorized(function () { showAuth(t('auth.expired')); });
I18N.onChange(function () { setAuthMode(authMode); });
