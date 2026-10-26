// The comparison prompt box and its example questions (visible only while the prompt is empty).
import './util.js';  // translated page first

export var promptBox = document.getElementById('global-prompt');
var examplesBox = document.getElementById('examples');
export function updateExamples() {
  examplesBox.classList.toggle('hidden', promptBox.value.trim() !== '');
  // An empty box stays one row (rows=1); measuring before layout settles over-grows it.
  promptBox.style.height = 'auto';
  if (promptBox.value) promptBox.style.height = Math.min(promptBox.scrollHeight, 160) + 'px';
}
promptBox.addEventListener('input', updateExamples);
examplesBox.querySelectorAll('[data-example]').forEach(function (btn) {
  btn.addEventListener('click', function () {
    promptBox.value = btn.textContent;
    updateExamples();
    promptBox.focus();
  });
});
updateExamples();
