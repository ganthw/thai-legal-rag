// The case viewer: a judgment's full record from /api/case/<docid>, opened from a source.
import { t, escapeHtml } from './util.js';

var caseOverlay = document.getElementById('case-overlay');
var caseTitle = document.getElementById('case-title');
var caseSubtitle = document.getElementById('case-subtitle');
var caseBody = document.getElementById('case-body');
var caseCache = {};  // docid -> Promise of the /api/case response
var caseRequestSeq = 0;

function fetchCase(docid) {
  if (!caseCache[docid]) {
    caseCache[docid] = fetch('/api/case/' + encodeURIComponent(docid))
      .then(function (r) { return r.json(); })
      .then(function (data) {
        if (data.error) throw new Error(data.error);
        return data;
      })
      .catch(function (e) {
        delete caseCache[docid];  // let a retry hit the backend again
        throw e;
      });
  }
  return caseCache[docid];
}

function caseSection(heading, text, extraClass) {
  if (!text) return '';
  return '<section><h3 class="font-label-caps text-label-caps text-on-surface-variant mb-2">' + escapeHtml(heading) + '</h3>'
    + '<div class="whitespace-pre-wrap break-words ' + (extraClass || '') + '">' + escapeHtml(text) + '</div></section>';
}

export function openCase(r) {
  var seq = ++caseRequestSeq;
  caseTitle.textContent = r.case_number;
  caseSubtitle.textContent = t('case.subtitle', { year: r.year, docid: r.docid, score: Number(r.score).toFixed(3) });
  // The matched chunk is already in hand -- show it right away while the full record loads.
  var matched = caseSection(t('case.matched'), r.text,
    'bg-secondary-container/40 border-l-4 border-primary p-3 rounded font-body-sm text-body-sm');
  caseBody.innerHTML = matched + '<p class="text-on-surface-variant">' + escapeHtml(t('case.loading')) + '</p>';
  caseOverlay.classList.remove('hidden');
  caseOverlay.classList.add('flex');

  fetchCase(r.docid).then(function (c) {
    if (seq !== caseRequestSeq) return;  // user already opened another case
    caseBody.innerHTML = matched
      + caseSection(t('case.law'), c.law)
      + caseSection(t('case.short'), c.short_text)
      + (c.long_text
        ? '<details class="group"><summary class="cursor-pointer font-label-caps text-label-caps text-primary select-none">' + escapeHtml(t('case.full', { n: c.long_text.length.toLocaleString() })) + '</summary>'
          + '<div class="mt-2 whitespace-pre-wrap break-words">' + escapeHtml(c.long_text) + '</div></details>'
        : '')
      + caseSection(t('case.judge'), c.judge, 'font-body-sm text-body-sm text-on-surface-variant')
      + caseSection(t('case.source'), c.source, 'font-body-sm text-body-sm text-on-surface-variant');
  }, function (e) {
    if (seq !== caseRequestSeq) return;
    caseBody.innerHTML = matched + '<p class="text-status-error">' + escapeHtml(t('case.loadFailed', { e: e.message || e })) + '</p>';
  });
}

export function closeCase() {
  caseRequestSeq++;
  caseOverlay.classList.add('hidden');
  caseOverlay.classList.remove('flex');
}

document.getElementById('case-close').addEventListener('click', closeCase);
caseOverlay.addEventListener('click', function (e) {
  if (e.target === caseOverlay) closeCase();
});

export function caseViewerOpen() { return !caseOverlay.classList.contains('hidden'); }
