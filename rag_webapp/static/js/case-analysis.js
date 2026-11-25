// A case file compared with Supreme Court judgments (POST /api/cases/<id>/analyze):
// the server summarizes the case map-reduce style, searches the judgments with
// its issues, and streams the comparison. The latest analysis is saved per case
// and shown again when the case is opened.
import { t, escapeHtml as esc, renderMarkdown, linkCitations } from './util.js';
import { reportUnauthorized } from './api.js';
import { chatModelSelect } from './status.js';
import { openCase as openJudgment } from './case-viewer.js';

var btn = document.getElementById('case-analyze-btn');
var btnIcon = btn.querySelector('[data-analyze-icon]');
var btnLabel = btn.querySelector('[data-analyze-label]');
var staleEl = document.getElementById('case-analysis-stale');
var outEl = document.getElementById('case-analysis');

var current = null;    // the open case (with its documents)
var shown = null;      // the analysis on screen: {content, meta, created_at} -- saved or live
var running = null;    // {ctrl, caseId, live, stage} while an analysis streams

function readyDocIds(c) {
  return c.documents.filter(function (d) { return d.status === 'ready'; }).map(function (d) { return d.id; }).sort();
}

function canAnalyze() {
  return !!current && readyDocIds(current).length > 0
    && !current.documents.some(function (d) { return d.status !== 'ready' && d.status !== 'error'; });
}

function renderButton() {
  var isRunning = !!running && !!current && running.caseId === current.id;
  btnIcon.textContent = isRunning ? 'stop' : 'balance';
  btnLabel.textContent = t(isRunning ? 'cases.analyzeStop' : shown ? 'cases.reanalyze' : 'cases.analyze');
  btn.disabled = !isRunning && (!canAnalyze() || !!running);
  btn.title = !isRunning && !canAnalyze() ? t('cases.analyzeNeedsDocs') : '';
}

function renderStale() {
  var docs = shown && shown.meta && shown.meta.documents;
  var stale = !!docs && !!current && !running && JSON.stringify(docs.slice().sort()) !== JSON.stringify(readyDocIds(current));
  staleEl.classList.toggle('hidden', !stale);
}

function stageText(ev) {
  if (ev.stage === 'summarize') {
    return ev.total > 1 ? t('cases.stSummarizingParts', { done: ev.done, total: ev.total }) : t('cases.stSummarizing');
  }
  return t(ev.stage === 'search' ? 'cases.stSearching' : 'cases.stComparing');
}

function summaryHtml(s, truncated) {
  if (!s) return '';
  function row(label, html) {
    return html ? '<div><div class="font-label-caps text-label-caps text-on-surface-variant">' + esc(label) + '</div><div class="mt-0.5">' + html + '</div></div>' : '';
  }
  var issues = (s.issues || []).length
    ? '<ol class="list-decimal pl-5 space-y-1">' + s.issues.map(function (q) { return '<li>' + esc(q) + '</li>'; }).join('') + '</ol>' : '';
  return '<details open class="rounded-lg border border-outline-variant bg-surface-container-lowest p-3">'
    + '<summary class="cursor-pointer select-none font-label-caps text-label-caps text-primary">' + esc(t('cases.summaryHeading')) + '</summary>'
    + '<div class="mt-2 space-y-2 font-body-sm text-body-sm text-on-surface">'
    + row(t('cases.caseType'), esc(s.case_type))
    + row(t('cases.facts'), esc(s.facts))
    + row(t('cases.issues'), issues)
    + row(t('cases.laws'), esc((s.laws || []).join(', ')))
    + (truncated ? '<p class="text-tertiary">' + esc(t('cases.truncated')) + '</p>' : '')
    + '</div></details>';
}

function precedentsHtml(list) {
  if (!list || !list.length) return '';
  return '<div class="space-y-1"><div class="font-label-caps text-label-caps text-on-surface-variant">' + esc(t('cases.precedents', { n: list.length })) + '</div>'
    + '<ol class="space-y-1 font-body-sm text-body-sm">' + list.map(function (r, i) {
      var label = '[' + (i + 1) + '] ' + esc(r.case_number) + ' (' + esc(r.year) + ')';
      return '<li class="flex flex-wrap items-baseline gap-x-2">'
        + (r.docid ? '<button type="button" data-precedent="' + i + '" class="text-primary underline underline-offset-2 hover:opacity-80">' + label + '</button>' : '<span>' + label + '</span>')
        + (r.query ? '<span class="text-on-surface-variant truncate max-w-full" title="' + esc(r.query) + '">' + esc(t('cases.foundBy', { q: r.query })) + '</span>' : '')
        + '</li>';
    }).join('') + '</ol></div>';
}

function liveHere() { return !!running && !!current && running.caseId === current.id; }

function render() {
  renderButton();
  renderStale();
  var stage = liveHere() ? running.stage : null;
  if (!shown && !stage) { outEl.innerHTML = ''; return; }
  var meta = (shown && shown.meta) || {};
  var html = '';
  if (stage) {
    html += '<div class="flex items-center gap-2 font-code-base text-code-base text-on-surface-variant">'
      + '<span class="material-symbols-outlined animate-spin" style="font-size:18px">progress_activity</span><span>' + esc(stage) + '</span></div>';
  }
  html += summaryHtml(meta.summary, meta.truncated) + precedentsHtml(meta.retrieved);
  if (shown && shown.content) {
    html += '<div data-analysis-answer class="md-body font-body-base text-body-base text-on-surface break-words">' + renderMarkdown(shown.content) + '</div>';
  }
  if (meta.cut_off) {
    html += '<p class="font-body-sm text-body-sm text-tertiary">' + esc(t('cases.cutOff')) + '</p>';
  }
  if (meta.error) {
    html += '<p class="font-code-base text-code-base ' + (meta.stopped ? 'text-on-surface-variant' : 'text-status-error') + '">' + esc(meta.error) + '</p>';
  }
  if (shown && !stage && (shown.content || meta.summary)) {
    var bits = [];
    if (shown.created_at) bits.push(esc(t('cases.analyzedAt', { when: new Date(shown.created_at * 1000).toLocaleString() })));
    if (meta.model) bits.push(esc(meta.model));
    if (meta.total_elapsed_sec) bits.push(meta.total_elapsed_sec + 's');
    html += '<div class="font-label-caps text-label-caps text-on-surface-variant">' + bits.join(' · ') + '</div>'
      + '<p class="font-body-sm text-body-sm text-on-surface-variant">' + esc(t('cases.disclaimer')) + '</p>';
  }
  outEl.innerHTML = html;
  var answer = outEl.querySelector('[data-analysis-answer]');
  if (answer) linkAnswer(answer, meta);
}

// An analysis never repeats a case number, so the position is the number
// also in the ones saved before sources carried `n`.
function linkAnswer(el, meta) {
  var numbered = (meta.retrieved || []).map(function (r, i) { return Object.assign({}, r, { n: i + 1 }); });
  linkCitations(el, numbered, openJudgment);
}

outEl.addEventListener('click', function (e) {
  var b = e.target.closest('[data-precedent]');
  var list = shown && shown.meta && shown.meta.retrieved;
  if (b && list) openJudgment(list[Number(b.getAttribute('data-precedent'))]);
});

// Answer tokens repaint only the answer, once per frame.
var paintPending = false;
function paintAnswer() {
  paintPending = false;
  var el = outEl.querySelector('[data-analysis-answer]');
  if (!el || !shown) { render(); return; }
  el.innerHTML = renderMarkdown(shown.content);
  linkAnswer(el, shown.meta || {});
}

function analyze() {
  if (!current || running || !canAnalyze()) return;
  var caseId = current.id;
  var ctrl = new AbortController();
  running = { ctrl: ctrl, caseId: caseId };
  var live = { content: '', meta: { model: chatModelSelect.value, documents: readyDocIds(current) }, created_at: null };
  var final = null;
  running.live = live;
  running.stage = t('cases.stSummarizing');
  shown = live;
  render();

  function onScreen() { return current && current.id === caseId; }
  function handle(line) {
    if (!line.trim()) return;
    var ev = JSON.parse(line);
    if (ev.type === 'stage') {
      running.stage = stageText(ev);
      if (ev.truncated) live.meta.truncated = true;
    } else if (ev.type === 'summary') {
      live.meta.summary = ev.summary;
    } else if (ev.type === 'retrieval') {
      live.meta.retrieved = ev.retrieved;
      live.meta.queries = ev.queries;
    } else if (ev.type === 'token') {
      live.content += ev.text;
      if (onScreen() && !paintPending && outEl.querySelector('[data-analysis-answer]')) {
        paintPending = true;
        requestAnimationFrame(paintAnswer);
        return;
      }
    } else if (ev.type === 'done' || ev.type === 'error') {
      final = ev.analysis || { content: live.content, meta: Object.assign({}, live.meta, { error: ev.error }), created_at: null };
      if (!ev.analysis && ev.type === 'error') final.meta.error = t('cases.analysisFailed', { e: ev.error });
    }
    if (onScreen()) render();
  }

  fetch('/api/cases/' + caseId + '/analyze', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ model: chatModelSelect.value, filters: {} }),
    signal: ctrl.signal,
  }).then(function (r) {
    if ((r.headers.get('Content-Type') || '').indexOf('ndjson') === -1 || !r.body) {
      return r.json().catch(function () { return {}; }).then(function (d) {
        if (r.status === 401) reportUnauthorized();
        throw new Error(d.error || ('HTTP ' + r.status));
      });
    }
    var reader = r.body.getReader();
    var decoder = new TextDecoder();
    var buf = '';
    function pump() {
      return reader.read().then(function (res) {
        if (res.done) { handle(buf + decoder.decode()); return; }
        buf += decoder.decode(res.value, { stream: true });
        var lines = buf.split('\n');
        buf = lines.pop();
        lines.forEach(handle);
        return pump();
      });
    }
    return pump();
  }).catch(function (e) {
    // Stop: the server notices the closed stream and saves what was written (once it had a summary).
    var stopped = e && e.name === 'AbortError';
    final = { content: live.content, created_at: null, meta: Object.assign({}, live.meta, {
      stopped: stopped, error: stopped ? t('result.stopped') : t('cases.analysisFailed', { e: e.message || e }) }) };
  }).then(function () {
    running = null;
    if (!final) final = live;
    // A failure before there was any summary saved nothing: show the error, keep nothing else.
    if (onScreen()) { shown = final; render(); }
  });
}

btn.addEventListener('click', function () {
  if (running && current && running.caseId === current.id) running.ctrl.abort(); else analyze();
});

// cases.js calls these: a case was opened (with its saved analysis, or null)...
export function showAnalysis(caseObj, analysis) {
  current = caseObj;
  shown = liveHere() ? running.live : analysis || null;
  render();
}

// ...or its documents changed (uploads finished, a document deleted).
export function documentsChanged(caseObj) {
  if (current && caseObj && current.id === caseObj.id) current = caseObj;
  renderButton();
  renderStale();
}

I18N.onChange(render);
render();
