// The four comparison cards: streaming one answer each, sources with the
// cross-card overlap, and rendering finished / history results.
import { t, escapeHtml, renderMarkdown, linkCitations, sourceNumber, copyText } from './util.js';
import { reportUnauthorized } from './api.js';
import { openCase } from './case-viewer.js';

// One entry per comparison card. `metric` is Latency on the Non-RAG card and
// Retrieval time on the RAG cards.
export var cards = {
  nonrag: { prefix: 'card-nonrag', endpoint: '/api/generate', rag: false, metricKey: 'elapsed_sec', title: 'Non RAG' },
  naive: { prefix: 'card-naiverag', endpoint: '/api/generate_naive', rag: true, metricKey: 'retrieval_elapsed_sec',
    noteKey: 'card.naive.note', short: 'Naive', title: 'Naive RAG' },
  adv: { prefix: 'card-advrag', endpoint: '/api/generate_advanced', rag: true, metricKey: 'retrieval_elapsed_sec',
    noteKey: 'card.adv.note', short: 'Adv', title: 'Advanced RAG' },
  mod: { prefix: 'card-modrag', endpoint: '/api/generate_modular', rag: true, metricKey: 'retrieval_elapsed_sec',
    noteKey: 'card.mod.note', short: 'Adv+D', title: 'Advanced RAG + Decomposition' },
};
export var CARD_KEYS = Object.keys(cards);
CARD_KEYS.forEach(function (k) {
  var c = cards[k];
  c.body = document.getElementById(c.prefix + '-body');
  c.model = document.getElementById(c.prefix + '-model');
  c.speed = document.getElementById(c.prefix + '-speed');
  c.metric = document.getElementById(c.prefix + (c.rag ? '-retrieval' : '-latency'));
  c.bar = document.getElementById(c.prefix + '-bar');
});

var modelLabel = '';  // what the card headers show; kept so a language switch can relabel them
export function setModelLabels(name) {
  modelLabel = name || '';
  CARD_KEYS.forEach(function (k) { cards[k].model.textContent = modelLabel || t('card.noModel'); });
}
setModelLabels('');

export function resetStats(c) {
  c.speed.textContent = '—';
  c.metric.textContent = '—';
  c.bar.style.width = '0%';
}

function renderLoading(c, model) {
  var msg = c.rag
    ? t('card.loadingRag', { model: model, note: t(c.noteKey) })
    : t('card.loadingPlain', { model: model });
  c.body.innerHTML = '<p class="text-on-surface-variant">' + escapeHtml(msg) + '</p>';
  resetStats(c);
  setRetrieved(c, null);
}

// ---- Cross-card overlap of retrieved cases ----

// Docid identifies a case (case numbers repeat); old History entries lack it.
export function sourceKey(r) {
  return String(r.docid || r.case_number);
}

export function setRetrieved(c, list) {
  c.retrievedKeys = {};
  (list || []).forEach(function (r) { c.retrievedKeys[sourceKey(r)] = true; });
  updateOverlap();
}

// Tags every source row with the other RAG cards that also retrieved it, and
// shades rows shared by 2+ cards. Runs whenever any card's sources change.
function updateOverlap() {
  CARD_KEYS.forEach(function (k) {
    var c = cards[k];
    if (!c.rag) return;
    var shared = 0;
    c.body.querySelectorAll('[data-src-key]').forEach(function (row) {
      var key = row.getAttribute('data-src-key');
      var others = CARD_KEYS.filter(function (o) {
        return o !== k && cards[o].retrievedKeys && cards[o].retrievedKeys[key];
      });
      row.classList.toggle('src-shared', others.length > 0);
      if (others.length) shared++;
      row.querySelector('[data-overlap]').innerHTML = others.map(function (o) {
        return '<span class="src-chip" data-card="' + o + '" title="' + escapeHtml(t('overlap.title', { card: cards[o].title })) + '">'
          + escapeHtml(cards[o].short) + '</span>';
      }).join('');
    });
    var count = c.body.querySelector('[data-shared-count]');
    if (count) count.textContent = shared ? t('overlap.count', { n: shared }) : '';
  });
}

// Hovering a source outlines the same case in every card.
function setHover(key, on) {
  document.querySelectorAll('[data-src-key]').forEach(function (row) {
    if (row.getAttribute('data-src-key') === key) row.classList.toggle('src-hover', on);
  });
}
document.addEventListener('mouseover', function (e) {
  var row = e.target.closest && e.target.closest('[data-src-key]');
  if (row && !row.contains(e.relatedTarget)) setHover(row.getAttribute('data-src-key'), true);
});
document.addEventListener('mouseout', function (e) {
  var row = e.target.closest && e.target.closest('[data-src-key]');
  if (row && !row.contains(e.relatedTarget)) setHover(row.getAttribute('data-src-key'), false);
});

// Sub-queries + sources + copy row + answer container. Used both while a
// stream is in progress (copy hidden, answer filled token by token) and for
// finished / history results.
function renderShell(c, data, streaming) {
  var html = '';
  if (data.sub_queries && data.sub_queries.length) {
    html += '<div class="mb-3 pb-3 border-b border-outline-variant text-code-base font-code-base text-on-surface-variant">'
      + '<div class="mb-1">' + escapeHtml(t('result.subq', { n: data.sub_queries.length })) + '</div>'
      + data.sub_queries.map(function (q, i) { return '<div>' + (i + 1) + '. ' + escapeHtml(q) + '</div>'; }).join('')
      + '</div>';
  }
  if (data.retrieved) {
    html += '<div class="mb-3 pb-3 border-b border-outline-variant text-code-base font-code-base text-on-surface-variant">'
      + '<div class="mb-1">' + escapeHtml(t('result.sources', { n: data.retrieved.length })) + '<span data-shared-count></span>:</div>'
      + data.retrieved.map(function (r, i) {
          var label = sourceNumber(r) + escapeHtml(r.case_number) + ' (' + escapeHtml(r.year) + ')';
          // History entries saved before docid existed stay plain text.
          if (r.docid) {
            label = '<button type="button" data-case-idx="' + i + '" class="text-primary underline underline-offset-2 hover:opacity-80 text-left">' + label + '</button>';
          }
          return '<div data-src-key="' + escapeHtml(sourceKey(r)) + '">' + (r.n ? '' : '&bull; ') + label + ' — score ' + Number(r.score).toFixed(3)
            + '<span data-overlap></span></div>';
        }).join('')
      + '</div>';
  }
  if (!streaming && data.response) {
    html += '<div class="flex justify-end mb-2"><button type="button" data-copy class="flex items-center gap-1 px-2 py-1 rounded border border-outline-variant font-label-caps text-label-caps text-on-surface-variant hover:text-on-surface hover:border-primary transition-colors">'
      + '<span class="material-symbols-outlined" style="font-size:16px">content_copy</span><span data-copy-label>' + escapeHtml(t('copy.copy')) + '</span></button></div>';
  }
  html += '<div class="md-body"></div><p data-notice class="hidden mt-3 font-code-base text-code-base"></p>';
  c.body.innerHTML = html;
  setRetrieved(c, data.retrieved);

  c.body.querySelectorAll('[data-case-idx]').forEach(function (el) {
    el.addEventListener('click', function () {
      openCase(data.retrieved[Number(el.getAttribute('data-case-idx'))]);
    });
  });

  var btn = c.body.querySelector('[data-copy]');
  if (btn) {
    var label = btn.querySelector('[data-copy-label]');
    btn.addEventListener('click', function () {
      copyText(data.response || '').then(function () {
        label.textContent = t('copy.copied');
      }, function () {
        label.textContent = t('copy.failed');
      }).then(function () {
        setTimeout(function () { label.textContent = t('copy.copy'); }, 1500);
      });
    });
  }
  return { md: c.body.querySelector('.md-body'), notice: c.body.querySelector('[data-notice]') };
}

// Final render. `data.error` together with a partial `response` means the
// run was stopped or broke mid-stream: keep what arrived and say why below it.
export function renderResult(c, data) {
  if (!data || (data.error && !data.response && !data.retrieved)) {
    c.body.innerHTML = '<p class="' + (data && data.stopped ? 'text-on-surface-variant' : 'text-status-error') + '">'
      + escapeHtml(data ? data.error : t('result.noResult')) + '</p>';
    resetStats(c);
    setRetrieved(c, null);
    return;
  }
  var shell = renderShell(c, data, false);
  shell.md.innerHTML = renderMarkdown(data.response);
  linkCitations(shell.md, data.retrieved, openCase);
  if (data.error) {
    shell.notice.textContent = data.error;
    shell.notice.classList.remove('hidden');
    shell.notice.classList.add(data.stopped ? 'text-on-surface-variant' : 'text-status-error');
  } else if (data.cut_off) {
    shell.notice.textContent = t('result.cutOff');
    shell.notice.classList.remove('hidden');
    shell.notice.classList.add('text-tertiary');
  }
  c.speed.textContent = (data.tokens_per_sec != null ? data.tokens_per_sec + ' T/s' : 'n/a');
  c.metric.textContent = data[c.metricKey] != null ? data[c.metricKey] + ' s' : '—';
  c.bar.style.width = Math.max(4, Math.min(100, Math.round(data.tokens_per_sec || 0))) + '%';
}

// Streams one card: NDJSON events meta -> token... -> done (or error) from
// server.py. Resolves with the same shape as a one-shot response (plus
// `error`/`stopped` when cut short), which is what History stores.
export function runCard(c, model, prompt, signal, filters) {
  renderLoading(c, model);
  var meta = null;
  var text = '';
  var shell = null;
  var paintPending = false;

  function partial(extra) {
    var d = { response: text };
    if (meta) Object.keys(meta).forEach(function (k) { d[k] = meta[k]; });
    Object.keys(extra).forEach(function (k) { d[k] = extra[k]; });
    return d;
  }

  // Re-render the markdown at most once per frame, and keep following the
  // bottom of the answer unless the user has scrolled up to read.
  function paint() {
    paintPending = false;
    if (!shell) return;
    var followBottom = c.body.scrollHeight - c.body.scrollTop - c.body.clientHeight < 40;
    shell.md.innerHTML = renderMarkdown(text);
    linkCitations(shell.md, meta && meta.retrieved, openCase);
    if (followBottom) c.body.scrollTop = c.body.scrollHeight;
  }

  function handleEvent(line) {
    if (!line.trim()) return null;
    var ev = JSON.parse(line);
    if (ev.type === 'meta') {
      delete ev.type;
      meta = ev;
      shell = renderShell(c, meta, true);
      shell.md.innerHTML = '<p class="text-on-surface-variant">' + escapeHtml(t('result.generating')) + '</p>';
      if (meta[c.metricKey] != null) c.metric.textContent = meta[c.metricKey] + ' s';
    } else if (ev.type === 'token') {
      if (!shell) shell = renderShell(c, meta || {}, true);
      text += ev.text;
      if (!paintPending) { paintPending = true; requestAnimationFrame(paint); }
    } else if (ev.type === 'done') {
      delete ev.type;
      return ev;
    } else if (ev.type === 'error') {
      return partial({ error: ev.error });
    }
    return null;
  }

  return fetch(c.endpoint, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(c.rag ? { model: model, prompt: prompt, stream: true, filters: filters }
                               : { model: model, prompt: prompt, stream: true }),
    signal: signal,
  })
    .then(function (r) {
      if (r.status === 401) reportUnauthorized();
      // Validation / retrieval / Ollama-unreachable errors arrive as plain JSON before any streaming.
      if ((r.headers.get('Content-Type') || '').indexOf('ndjson') === -1 || !r.body) return r.json();
      var reader = r.body.getReader();
      var decoder = new TextDecoder();
      var buf = '';
      var final = null;
      function pump() {
        return reader.read().then(function (res) {
          if (res.done) {
            buf += decoder.decode();
            final = handleEvent(buf) || final;
            return final || partial({ error: t('result.connLost') });
          }
          buf += decoder.decode(res.value, { stream: true });
          var lines = buf.split('\n');
          buf = lines.pop();
          lines.forEach(function (line) { final = handleEvent(line) || final; });
          return pump();
        });
      }
      return pump();
    })
    .catch(function (e) {
      if (e && e.name === 'AbortError') return partial({ error: t('result.stopped'), stopped: true });
      return partial({ error: t('result.backendFailed', { e: e }) });
    })
    .then(function (data) {
      renderResult(c, data);
      return data;
    });
}

I18N.onChange(function () { setModelLabels(modelLabel); });
