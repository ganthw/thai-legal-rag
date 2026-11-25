// Export of the run on screen, as Markdown or JSON.
import { t, formatTime, sourceNumber } from './util.js';
import { cards, CARD_KEYS, sourceKey } from './cards.js';
import { describeFilters } from './filters.js';

var exportBar = document.getElementById('export-bar');
var exportRun = null;  // history-shaped entry: { ts, model, prompt, results }

export function setExportRun(entry) {
  exportRun = entry;
  exportBar.classList.toggle('hidden', !entry);
  exportBar.classList.toggle('flex', !!entry);
}

function pad2(n) { return (n < 10 ? '0' : '') + n; }
function fileStamp(ts) {
  var d = new Date(ts);
  return d.getFullYear() + pad2(d.getMonth() + 1) + pad2(d.getDate()) + '-' + pad2(d.getHours()) + pad2(d.getMinutes()) + pad2(d.getSeconds());
}

function downloadFile(name, text, type) {
  var url = URL.createObjectURL(new Blob([text], { type: type + ';charset=utf-8' }));
  var a = document.createElement('a');
  a.href = url;
  a.download = name;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  setTimeout(function () { URL.revokeObjectURL(url); }, 1000);
}

function mdCell(s) {
  return String(s == null ? '' : s).replace(/\|/g, '\\|').replace(/\r?\n/g, ' ');
}

function toMarkdown(run) {
  var res = run.results || {};
  // Same wording as the footer, so an exported file carries the warning too.
  var out = ['# ' + t('md.title'), '',
    '> **' + t('disclaimer.title') + '** — ' + t('disclaimer.long'), '',
    '- **' + t('md.question') + ':** ' + run.prompt,
    '- **' + t('md.model') + ':** ' + run.model,
    '- **' + t('md.filters') + ':** ' + (describeFilters(run.filters) || t('md.noFilters')),
    '- **' + t('md.time') + ':** ' + formatTime(run.ts), ''];

  out.push('## ' + t('md.summary'), '', '| ' + t('md.colCard') + ' | ' + t('md.colCases') + ' | Retrieval (s) | Latency (s) | Speed (T/s) | ' + t('md.colState') + ' |', '|---|---|---|---|---|---|');
  CARD_KEYS.forEach(function (k) {
    var d = res[k] || {};
    var state = !res[k] ? t('md.stNone') : d.stopped ? t('md.stStopped') : d.error ? 'error' : 'ok';
    out.push('| ' + [cards[k].title,
      cards[k].rag ? (d.retrieved ? d.retrieved.length : '—') : '—',
      d.retrieval_elapsed_sec != null ? d.retrieval_elapsed_sec : '—',
      d.elapsed_sec != null ? d.elapsed_sec : '—',
      d.tokens_per_sec != null ? d.tokens_per_sec : '—',
      state].map(mdCell).join(' | ') + ' |');
  });
  out.push('');

  // Which RAG cards retrieved each case, most-shared first.
  var ragKeys = CARD_KEYS.filter(function (k) { return cards[k].rag; });
  var cases = {}, order = [];
  ragKeys.forEach(function (k) {
    ((res[k] || {}).retrieved || []).forEach(function (r) {
      var key = sourceKey(r);
      if (!cases[key]) { cases[key] = { r: r, by: {} }; order.push(key); }
      cases[key].by[k] = true;
    });
  });
  if (order.length) {
    order.sort(function (a, b) { return Object.keys(cases[b].by).length - Object.keys(cases[a].by).length; });
    out.push('## ' + t('md.casesHeading'), '',
      '| ' + t('md.colCase') + ' | ' + t('md.colYear') + ' | docid | ' + ragKeys.map(function (k) { return cards[k].short; }).join(' | ') + ' |',
      '|---|---|---|' + ragKeys.map(function () { return ':-:'; }).join('|') + '|');
    order.forEach(function (key) {
      var c = cases[key];
      out.push('| ' + [c.r.case_number, c.r.year, c.r.docid || '—'].map(mdCell).join(' | ') + ' | '
        + ragKeys.map(function (k) { return c.by[k] ? '✓' : ''; }).join(' | ') + ' |');
    });
    out.push('');
  }

  CARD_KEYS.forEach(function (k) {
    var d = res[k];
    out.push('## ' + cards[k].title, '');
    if (!d) { out.push('_' + t('md.noResult') + '_', ''); return; }
    if (d.sub_queries && d.sub_queries.length) {
      out.push('**' + t('md.subq') + '**', '');
      d.sub_queries.forEach(function (q, i) { out.push((i + 1) + '. ' + q); });
      out.push('');
    }
    if (d.retrieved) {
      out.push('**' + t('md.sources', { n: d.retrieved.length }) + '**', '');
      d.retrieved.forEach(function (r) {
        out.push('- ' + sourceNumber(r) + r.case_number + ' (' + r.year + ')' + (r.docid ? ' · docid ' + r.docid : '') + ' — score ' + Number(r.score).toFixed(3));
      });
      out.push('');
    }
    out.push('**' + t('md.answer') + '**', '', d.response || '_' + t('md.noAnswer') + '_', '');
    if (d.error) out.push('> ' + d.error, '');
    else if (d.cut_off) out.push('> ' + t('result.cutOff'), '');
  });
  return out.join('\n');
}

document.getElementById('export-md').addEventListener('click', function () {
  if (exportRun) downloadFile('rag-compare-' + fileStamp(exportRun.ts) + '.md', toMarkdown(exportRun), 'text/markdown');
});
document.getElementById('export-json').addEventListener('click', function () {
  if (!exportRun) return;
  var data = { ts: exportRun.ts, time: new Date(exportRun.ts).toISOString(), model: exportRun.model, prompt: exportRun.prompt,
    filters: exportRun.filters || null, results: exportRun.results };
  downloadFile('rag-compare-' + fileStamp(exportRun.ts) + '.json', JSON.stringify(data, null, 2), 'application/json');
});

export function currentExportRun() { return exportRun; }
