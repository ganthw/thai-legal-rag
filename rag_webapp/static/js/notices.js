// The error line under the comparison prompt (status.js reuses it for
// server / AI-model warnings).
var errorBox = document.getElementById('submit-error');

export function showError(msg) {
  errorBox.textContent = msg;
  errorBox.classList.remove('hidden');
}
export function clearError() {
  errorBox.classList.add('hidden');
  errorBox.textContent = '';
}

export function errorShown() { return !errorBox.classList.contains('hidden'); }
