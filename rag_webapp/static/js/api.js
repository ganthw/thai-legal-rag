// Talking to server.py. A 401 means the session is gone: auth.js registers
// what to do about it (show the login screen) through onUnauthorized().
var unauthorized = function () {};

export function onUnauthorized(fn) { unauthorized = fn; }
export function reportUnauthorized() { unauthorized(); }

// fetch + JSON with one place for errors: a non-2xx answer rejects with the
// server's message, and 401 (session gone) brings back the login screen.
export function api(path, opts) {
  opts = opts || {};
  var init = { method: opts.method || 'GET', headers: {}, signal: opts.signal };
  if (opts.body !== undefined) {
    init.headers['Content-Type'] = 'application/json';
    init.body = JSON.stringify(opts.body);
  }
  return fetch(path, init).then(function (r) {
    return r.json().catch(function () { return {}; }).then(function (data) {
      if (r.status === 401 && !opts.allow401) unauthorized();
      if (!r.ok) {
        var err = new Error(data.error || ('HTTP ' + r.status));
        err.status = r.status;
        err.data = data;
        throw err;
      }
      return data;
    });
  });
}
