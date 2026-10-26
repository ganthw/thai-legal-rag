// The page's main script (was inline in index.html): comparison dashboard,
// history, filters, settings, login and the mode switch; chat.js builds on window.RagApp.
(function () {
  var modelSelect = document.getElementById('model-select');
  var promptBox = document.getElementById('global-prompt');
  var submitBtn = document.getElementById('submit-btn');
  var errorBox = document.getElementById('submit-error');
  var historyNote = document.getElementById('history-note');
  var t = I18N.t;
  I18N.apply(document);

  // ---- Example questions (visible only while the prompt is empty) ----

  var examplesBox = document.getElementById('examples');
  function updateExamples() {
    examplesBox.classList.toggle('hidden', promptBox.value.trim() !== '');
    // An empty box stays one row (rows=1); measuring before layout settles over-grows it.
    promptBox.style.height = 'auto';
    if (promptBox.value) promptBox.style.height = Math.min(promptBox.scrollHeight, 160) + 'px';
  }
  promptBox.addEventListener('input', updateExamples);
  promptBox.addEventListener('keydown', function (e) {
    if (e.key === 'Enter' && !e.shiftKey && !e.isComposing) {
      e.preventDefault();
      if (submitMode === 'submit') submitBtn.click();  // never turns Enter into STOP
    }
  });
  examplesBox.querySelectorAll('[data-example]').forEach(function (btn) {
    btn.addEventListener('click', function () {
      promptBox.value = btn.textContent;
      updateExamples();
      promptBox.focus();
    });
  });
  updateExamples();

  // One entry per comparison card. `metric` is Latency on the Non-RAG card and
  // Retrieval time on the RAG cards.
  var cards = {
    nonrag: { prefix: 'card-nonrag', endpoint: '/api/generate', rag: false, metricKey: 'elapsed_sec', title: 'Non RAG' },
    naive: { prefix: 'card-naiverag', endpoint: '/api/generate_naive', rag: true, metricKey: 'retrieval_elapsed_sec',
      noteKey: 'card.naive.note', short: 'Naive', title: 'Naive RAG' },
    adv: { prefix: 'card-advrag', endpoint: '/api/generate_advanced', rag: true, metricKey: 'retrieval_elapsed_sec',
      noteKey: 'card.adv.note', short: 'Adv', title: 'Advanced RAG' },
    mod: { prefix: 'card-modrag', endpoint: '/api/generate_modular', rag: true, metricKey: 'retrieval_elapsed_sec',
      noteKey: 'card.mod.note', short: 'Mod', title: 'Modular RAG' },
  };
  var CARD_KEYS = Object.keys(cards);
  CARD_KEYS.forEach(function (k) {
    var c = cards[k];
    c.body = document.getElementById(c.prefix + '-body');
    c.model = document.getElementById(c.prefix + '-model');
    c.speed = document.getElementById(c.prefix + '-speed');
    c.metric = document.getElementById(c.prefix + (c.rag ? '-retrieval' : '-latency'));
    c.bar = document.getElementById(c.prefix + '-bar');
  });

  function escapeHtml(s) {
    return String(s == null ? '' : s).replace(/[&<>"']/g, function (ch) {
      return { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[ch];
    });
  }

  function showError(msg) {
    errorBox.textContent = msg;
    errorBox.classList.remove('hidden');
  }
  function clearError() {
    errorBox.classList.add('hidden');
    errorBox.textContent = '';
  }

  var modelLabel = '';  // what the card headers show; kept so a language switch can relabel them
  function setModelLabels(name) {
    modelLabel = name || '';
    CARD_KEYS.forEach(function (k) { cards[k].model.textContent = modelLabel || t('card.noModel'); });
  }
  setModelLabels('');

  // ---- Answer rendering (markdown + copy) ----

  function renderMarkdown(text) {
    if (window.marked && window.DOMPurify) {
      return DOMPurify.sanitize(marked.parse(text || ''));
    }
    // CDN unreachable: fall back to plain text.
    return '<div class="whitespace-pre-wrap">' + escapeHtml(text) + '</div>';
  }

  function copyText(text) {
    if (navigator.clipboard && window.isSecureContext) {
      return navigator.clipboard.writeText(text);
    }
    return new Promise(function (resolve, reject) {
      var ta = document.createElement('textarea');
      ta.value = text;
      ta.style.position = 'fixed';
      ta.style.opacity = '0';
      document.body.appendChild(ta);
      ta.select();
      try {
        if (document.execCommand('copy')) { resolve(); } else { reject(new Error('copy failed')); }
      } catch (e) {
        reject(e);
      } finally {
        document.body.removeChild(ta);
      }
    });
  }

  function resetStats(c) {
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
  function sourceKey(r) {
    return String(r.docid || r.case_number);
  }

  function setRetrieved(c, list) {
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
            var label = escapeHtml(r.case_number) + ' (' + escapeHtml(r.year) + ')';
            // History entries saved before docid existed stay plain text.
            if (r.docid) {
              label = '<button type="button" data-case-idx="' + i + '" class="text-primary underline underline-offset-2 hover:opacity-80 text-left">' + label + '</button>';
            }
            return '<div data-src-key="' + escapeHtml(sourceKey(r)) + '">&bull; ' + label + ' — score ' + Number(r.score).toFixed(3)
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
  function renderResult(c, data) {
    if (!data || (data.error && !data.response && !data.retrieved)) {
      c.body.innerHTML = '<p class="' + (data && data.stopped ? 'text-on-surface-variant' : 'text-status-error') + '">'
        + escapeHtml(data ? data.error : t('result.noResult')) + '</p>';
      resetStats(c);
      setRetrieved(c, null);
      return;
    }
    var shell = renderShell(c, data, false);
    shell.md.innerHTML = renderMarkdown(data.response);
    if (data.error) {
      shell.notice.textContent = data.error;
      shell.notice.classList.remove('hidden');
      shell.notice.classList.add(data.stopped ? 'text-on-surface-variant' : 'text-status-error');
    }
    c.speed.textContent = (data.tokens_per_sec != null ? data.tokens_per_sec + ' T/s' : 'n/a');
    c.metric.textContent = data[c.metricKey] != null ? data[c.metricKey] + ' s' : '—';
    c.bar.style.width = Math.max(4, Math.min(100, Math.round(data.tokens_per_sec || 0))) + '%';
  }

  // Streams one card: NDJSON events meta -> token... -> done (or error) from
  // server.py. Resolves with the same shape as a one-shot response (plus
  // `error`/`stopped` when cut short), which is what History stores.
  function runCard(c, model, prompt, signal, filters) {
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
        if (r.status === 401) showAuth(t('auth.expired'));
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

  // ---- Case viewer ----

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

  function openCase(r) {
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

  function closeCase() {
    caseRequestSeq++;
    caseOverlay.classList.add('hidden');
    caseOverlay.classList.remove('flex');
  }

  document.getElementById('case-close').addEventListener('click', closeCase);
  caseOverlay.addEventListener('click', function (e) {
    if (e.target === caseOverlay) closeCase();
  });

  // ---- Backend / Ollama status ----
  // /api/models answers 200 when Ollama is up, 502 + {error} when the backend
  // is up but Ollama is not, and fails outright when the backend itself is down
  // (or the page was opened as a file:// URL).

  var status = { backend: 'unknown', ollama: 'unknown' };
  var modelsLoaded = false;
  var statusErrorShown = false;
  var statusInFlight = null;

  // textKey: status.online / offline / unknown / noresponse (re-labelled on a language switch)
  function setStatus(key, state, textKey) {
    status[key] = state;
    document.querySelectorAll('[data-status="' + key + '"]').forEach(function (el) { el.setAttribute('data-state', state); });
    document.querySelectorAll('[data-status-text="' + key + '"]').forEach(function (el) { el.setAttribute('data-i18n', textKey); el.textContent = t(textKey); });
  }

  var chatModelSelect = document.getElementById('chat-model-select');
  var CHAT_MODEL_KEY = 'rag_webapp.chat_model';

  function populateModels(models) {
    if (!models.length) {
      modelSelect.innerHTML = chatModelSelect.innerHTML = '<option value="" data-i18n="models.none">' + escapeHtml(t('models.none')) + '</option>';
      return;
    }
    modelSelect.innerHTML = models.map(function (m, i) {
      return '<option value="' + escapeHtml(m.name) + '"' + (i === 0 ? ' selected' : '') + '>' + escapeHtml(m.name) + '</option>';
    }).join('');
    chatModelSelect.innerHTML = modelSelect.innerHTML;
    var savedChatModel = null;
    try { savedChatModel = localStorage.getItem(CHAT_MODEL_KEY); } catch (e) {}
    if (savedChatModel) chatModelSelect.value = savedChatModel;
    if (!chatModelSelect.value) chatModelSelect.value = modelSelect.value;  // saved model no longer pulled
    modelsLoaded = true;
    setModelLabels(modelSelect.value);
  }
  chatModelSelect.addEventListener('change', function () {
    try { localStorage.setItem(CHAT_MODEL_KEY, chatModelSelect.value); } catch (e) {}
  });

  // Server / AI-model warnings show under both the compare prompt and the chat
  // composer. The key is kept so a language switch can re-word them.
  var chatErrorBox = document.getElementById('chat-error');
  var statusErrorKey = null;
  function reportStatusError(key) {
    statusErrorKey = key;
    showError(t(key));
    chatErrorBox.textContent = t(key);
    chatErrorBox.classList.remove('hidden');
    statusErrorShown = true;
  }
  function clearStatusError() {
    // Leave the chat box alone if it has since been used for another error.
    if (statusErrorKey && chatErrorBox.textContent === t(statusErrorKey)) {
      chatErrorBox.classList.add('hidden');
      chatErrorBox.textContent = '';
    }
    // Same for the compare box: a SUBMIT may have replaced the warning already.
    if (statusErrorShown) clearError();
    statusErrorShown = false;
    statusErrorKey = null;
  }
  function setModelOptions(key) {
    modelSelect.innerHTML = chatModelSelect.innerHTML = '<option value="" data-i18n="' + key + '">' + escapeHtml(t(key)) + '</option>';
  }

  function checkStatus() {
    if (statusInFlight) return statusInFlight;
    var ctrl = window.AbortController ? new AbortController() : null;
    var timer = ctrl ? setTimeout(function () { ctrl.abort(); }, 8000) : null;
    statusInFlight = fetch('/api/models', ctrl ? { signal: ctrl.signal } : {})
      .then(function (r) { return r.json(); })
      .then(function (data) {
        setStatus('backend', 'online', 'status.online');
        if (data.error) {
          setStatus('ollama', 'offline', 'status.offline');
          if (!modelsLoaded) setModelOptions('models.offline');
          reportStatusError('err.ollamaDown');
          return;
        }
        setStatus('ollama', 'online', 'status.online');
        if (!modelsLoaded) populateModels(data.models || []);
        if (statusErrorKey) clearStatusError();
      })
      .catch(function (e) {
        if (e && e.name === 'AbortError') {
          setStatus('backend', 'unknown', 'status.noresponse');
          setStatus('ollama', 'unknown', 'status.unknown');
          return;
        }
        setStatus('backend', 'offline', 'status.offline');
        setStatus('ollama', 'unknown', 'status.unknown');
        if (!modelsLoaded) setModelOptions('models.unreachable');
        reportStatusError('err.backendDown');
      })
      .then(function () {
        if (timer) clearTimeout(timer);
        statusInFlight = null;
      });
    return statusInFlight;
  }

  checkStatus();
  setInterval(checkStatus, 15000);

  modelSelect.addEventListener('change', function () {
    setModelLabels(modelSelect.value);
  });

  // ---- History (per account, server-side: /api/history) ----

  var LEGACY_HISTORY_KEY = 'rag_webapp.history.v1';  // where runs lived before accounts existed
  var historyList = document.getElementById('history-list');
  var historyClearBtn = document.getElementById('history-clear');
  var historyCache = [];  // newest first; entry.ts in ms like the rest of the page
  var currentEntry = null;  // the run on screen (highlighted in the sidebar list)
  var initialCardHtml = {};  // card placeholders, restored by "เทียบใหม่"
  CARD_KEYS.forEach(function (k) { initialCardHtml[k] = cards[k].body.innerHTML; });

  function fromServerRun(r) {
    return { id: String(r.id), ts: r.ts * 1000, model: r.model, prompt: r.prompt, results: r.results, filters: r.filters };
  }

  function refreshHistory() {
    return api('/api/history').then(function (d) {
      historyCache = (d.runs || []).map(fromServerRun);
      if (currentEntry) {
        currentEntry = historyCache.filter(function (h) { return h.id === currentEntry.id; })[0] || null;
      }
      renderHistoryList();
    });
  }

  function loadHistory() { return historyCache; }

  // Shown at once; the id becomes the server's when the save comes back.
  function addHistoryEntry(model, prompt, results, filters) {
    var entry = { id: 'pending-' + Date.now(), ts: Date.now(), model: model, prompt: prompt, results: results, filters: filters };
    historyCache.unshift(entry);
    currentEntry = entry;
    renderHistoryList();
    api('/api/history', { method: 'POST', body: { model: model, prompt: prompt, results: results, filters: filters, ts: entry.ts / 1000 } })
      .then(function (d) { entry.id = String(d.id); renderHistoryList(); })
      .catch(function (e) { showError(t('err.saveHistory', { e: e.message })); });
    return entry;
  }

  function deleteHistoryEntry(id) {
    if (currentEntry && currentEntry.id === id) newCompare();
    historyCache = historyCache.filter(function (h) { return h.id !== id; });
    renderHistoryList();
    if (id.indexOf('pending-') === 0) return;
    api('/api/history/' + encodeURIComponent(id), { method: 'DELETE' }).catch(function (e) {
      showError(t('err.deleteHistory', { e: e.message }));
      refreshHistory();
    });
  }

  // Runs saved in this browser before accounts existed move into the account
  // that logs in first, then leave the browser.
  function migrateLocalHistory() {
    var list = null;
    try { list = JSON.parse(localStorage.getItem(LEGACY_HISTORY_KEY) || 'null'); } catch (e) {}
    if (!Array.isArray(list) || !list.length) return Promise.resolve(0);
    var runs = list.filter(function (h) { return h && h.prompt && h.results; }).map(function (h) {
      return { model: h.model || '', prompt: h.prompt, results: h.results, filters: h.filters || null, ts: (h.ts || Date.now()) / 1000 };
    });
    return api('/api/history/import', { method: 'POST', body: { runs: runs } }).then(function (d) {
      try { localStorage.removeItem(LEGACY_HISTORY_KEY); } catch (e) {}
      return d.imported;
    }).catch(function (e) {
      showError(t('err.migrate', { e: e.message }));
      return 0;
    });
  }

  function formatTime(ts) {
    try { return new Date(ts).toLocaleString(I18N.locale()); } catch (e) { return String(ts); }
  }

  function renderHistoryList() {
    var list = loadHistory();
    historyClearBtn.classList.toggle('hidden', !list.length);
    document.getElementById('history-count').textContent = String(list.length);
    // Same row style as the chat list; time and model are in the tooltip.
    historyList.innerHTML = list.map(function (h) {
      var tip = h.prompt + '\n' + formatTime(h.ts) + ' · ' + h.model;
      return '<div class="group flex items-center gap-1 rounded-lg hover:bg-secondary-container text-on-surface-variant" data-history-id="' + escapeHtml(h.id) + '"'
        + (h === currentEntry ? ' aria-current="true"' : '') + '>'
        + '<button type="button" data-history-open class="flex-1 min-w-0 text-left px-2 py-2 font-body-sm text-body-sm truncate" title="' + escapeHtml(tip) + '">' + escapeHtml(h.prompt) + '</button>'
        + '<button type="button" data-history-delete class="p-1 mr-1 opacity-60 group-hover:opacity-100 hover:text-status-error" aria-label="' + escapeHtml(t('history.deleteItem')) + '">'
        + '<span class="material-symbols-outlined" style="font-size:18px">delete</span></button>'
        + '</div>';
    }).join('');
  }

  // Back to an empty comparison: blank prompt, cards showing their descriptions.
  function newCompare() {
    currentEntry = null;
    promptBox.value = '';
    updateExamples();
    CARD_KEYS.forEach(function (k) {
      cards[k].body.innerHTML = initialCardHtml[k];
      I18N.apply(cards[k].body);  // captured in whatever language the page loaded in
      resetStats(cards[k]);
      setRetrieved(cards[k], null);
    });
    clearError();
    historyNote.classList.add('hidden');
    setExportRun(null);
    renderHistoryList();
    promptBox.focus();
  }

  function restoreHistory(entry) {
    currentEntry = entry;
    renderHistoryList();
    promptBox.value = entry.prompt;
    updateExamples();
    var hasModel = Array.prototype.some.call(modelSelect.options, function (o) { return o.value === entry.model; });
    if (hasModel) modelSelect.value = entry.model;
    setModelLabels(entry.model);
    CARD_KEYS.forEach(function (k) { renderResult(cards[k], entry.results ? entry.results[k] : null); });
    clearError();
    historyNote.textContent = historyNoteText(entry);
    historyNote.classList.remove('hidden');
    setExportRun(entry);
  }

  function historyNoteText(entry) {
    var used = describeFilters(entry.filters);
    return t('history.note', { time: formatTime(entry.ts) }) + (used ? t('history.noteFilters', { f: used }) : '') + t('history.noteRerun');
  }

  // ---- Export (the run on screen, as Markdown or JSON) ----

  var exportBar = document.getElementById('export-bar');
  var exportRun = null;  // history-shaped entry: { ts, model, prompt, results }

  function setExportRun(entry) {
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
          out.push('- ' + r.case_number + ' (' + r.year + ')' + (r.docid ? ' · docid ' + r.docid : '') + ' — score ' + Number(r.score).toFixed(3));
        });
        out.push('');
      }
      out.push('**' + t('md.answer') + '**', '', d.response || '_' + t('md.noAnswer') + '_', '');
      if (d.error) out.push('> ' + d.error, '');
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

  // ---- Filters (year range + top-k for the RAG cards) ----

  // Comparison and chat keep separate filters; the popover edits the current mode's.
  // Compare's are saved per browser; chat's belong to the open chat and chat.js saves them.
  var COMPARE_FILTERS_KEY = 'rag_webapp.filters';
  var FILTER_NOTES = { compare: 'filters.noteCompare', chat: 'filters.noteChat' };
  var filterScope = 'compare';
  var scopeValues = { compare: {}, chat: {} };  // raw input values per scope
  var chatFiltersListener = null;
  var YEAR_MIN = 2463, YEAR_MAX = 2569;  // span of the case corpus (B.E.)
  var MAX_TOP_K = 10;                    // server.MAX_FILTER_TOP_K
  var filtersPanel = document.getElementById('filters-panel');
  var yearFromInput = document.getElementById('filter-year-from');
  var yearToInput = document.getElementById('filter-year-to');
  var topKSelect = document.getElementById('filter-top-k');
  var filtersError = document.getElementById('filters-error');

  function fillTopK() {
    var keep = topKSelect.value;
    topKSelect.querySelectorAll('option[value]:not([value=""])').forEach(function (o) { o.remove(); });
    for (var tk = 1; tk <= MAX_TOP_K; tk++) {
      topKSelect.insertAdjacentHTML('beforeend', '<option value="' + tk + '">' + escapeHtml(t('filters.topkOption', { n: tk })) + '</option>');
    }
    topKSelect.value = keep;
  }
  fillTopK();
  [yearFromInput, yearToInput].forEach(function (el) { el.min = YEAR_MIN; el.max = YEAR_MAX; });

  // { filters: {top_k, year_from, year_to} (ints or null), error: message or null }
  function readFilters() {
    var f = { top_k: topKSelect.value ? Number(topKSelect.value) : null, year_from: null, year_to: null };
    var fields = [['year_from', yearFromInput, t('filters.startLabel')], ['year_to', yearToInput, t('filters.endLabel')]];
    for (var i = 0; i < fields.length; i++) {
      var input = fields[i][1], label = fields[i][2];
      if (input.validity && input.validity.badInput) return { filters: f, error: t('filters.errNumber', { label: label }) };
      var raw = input.value.trim();
      if (!raw) continue;
      if (!/^\d+$/.test(raw)) return { filters: f, error: t('filters.errInteger', { label: label }) };
      var y = Number(raw);
      if (y < YEAR_MIN || y > YEAR_MAX) return { filters: f, error: t('filters.errRange', { label: label, min: YEAR_MIN, max: YEAR_MAX }) };
      f[fields[i][0]] = y;
    }
    if (f.year_from != null && f.year_to != null && f.year_from > f.year_to) {
      return { filters: f, error: t('filters.errOrder') };
    }
    return { filters: f, error: null };
  }

  function describeFilters(f) {
    if (!f) return '';
    var parts = [];
    if (f.year_from != null && f.year_to != null) {
      parts.push(f.year_from === f.year_to ? t('filters.year', { a: f.year_from }) : t('filters.range', { a: f.year_from, b: f.year_to }));
    } else if (f.year_from != null) {
      parts.push(t('filters.from', { a: f.year_from }));
    } else if (f.year_to != null) {
      parts.push(t('filters.to', { a: f.year_to }));
    }
    if (f.top_k != null) parts.push('top-k ' + f.top_k);
    return parts.join(' · ');
  }

  // The chip in the prompt box / composer shows the active filters.
  var CHIP_ACTIVE = ['border-primary', 'text-primary'];
  function updateFiltersUi() {
    var r = readFilters();
    filtersError.textContent = r.error || '';
    filtersError.classList.toggle('hidden', !r.error);
    var text = r.error ? t('filters.invalid') : describeFilters(r.filters);
    var chip = document.querySelector('[data-filters-toggle="' + filterScope + '"]');
    chip.querySelector('[data-filters-label]').textContent = text || t('filters.chip');
    CHIP_ACTIVE.forEach(function (cls) { chip.classList.toggle(cls, !!text); });
    chip.classList.toggle('text-status-error', !!r.error);
  }

  function rawInputs() {
    return { year_from: yearFromInput.value, year_to: yearToInput.value, top_k: topKSelect.value };
  }

  // Raw input values are stored, so a half-typed year survives a reload too.
  function saveFilters() {
    scopeValues[filterScope] = rawInputs();
    if (filterScope === 'compare') {
      try { localStorage.setItem(COMPARE_FILTERS_KEY, JSON.stringify(scopeValues.compare)); } catch (e) {}
    } else if (chatFiltersListener) {
      chatFiltersListener(readFilters());
    }
  }

  function loadFilters() {
    var saved = scopeValues[filterScope] || {};
    var str = function (v) { return v == null ? '' : String(v); };
    yearFromInput.value = str(saved.year_from);
    yearToInput.value = str(saved.year_to);
    topKSelect.value = str(saved.top_k);
    if (topKSelect.value !== str(saved.top_k)) topKSelect.value = '';  // value no longer offered
    updateFiltersUi();
  }

  try { scopeValues.compare = JSON.parse(localStorage.getItem(COMPARE_FILTERS_KEY) || 'null') || {}; } catch (e) {}

  function setFilterScope(scope) {
    filterScope = scope === 'chat' ? 'chat' : 'compare';
    document.getElementById('filters-scope-note').textContent = t(FILTER_NOTES[filterScope]);
    loadFilters();
  }

  // chat.js: the open chat's saved filters ({top_k, year_from, year_to} or null for a new chat).
  function setChatFilters(f) {
    scopeValues.chat = f || {};
    if (filterScope === 'chat') loadFilters();
  }

  function onFiltersChanged() { saveFilters(); updateFiltersUi(); }
  [yearFromInput, yearToInput].forEach(function (el) { el.addEventListener('input', onFiltersChanged); });
  topKSelect.addEventListener('change', onFiltersChanged);
  // data-year-preset: "" = all years, "N" = last N years, "-Y" = before year Y
  filtersPanel.querySelectorAll('[data-year-preset]').forEach(function (btn) {
    btn.addEventListener('click', function () {
      var p = btn.getAttribute('data-year-preset');
      if (!p) { yearFromInput.value = ''; yearToInput.value = ''; }
      else if (p.charAt(0) === '-') { yearFromInput.value = ''; yearToInput.value = String(Number(p.slice(1)) - 1); }
      else { yearFromInput.value = String(YEAR_MAX - Number(p) + 1); yearToInput.value = String(YEAR_MAX); }
      onFiltersChanged();
    });
  });
  document.getElementById('filters-reset').addEventListener('click', function () {
    yearFromInput.value = ''; yearToInput.value = ''; topKSelect.value = '';
    onFiltersChanged();
  });

  // Compare's chip sits near the top of the page, so its popover opens downward and
  // left-aligned; the chat composer is at the bottom, so that one opens upward.
  var POPOVER_POS = {
    compare: ['top-full', 'mt-2', 'left-0'],
    chat: ['bottom-full', 'mb-2', 'left-0'],
  };
  function openFilters() {
    var anchor = document.querySelector('[data-filters-anchor="' + filterScope + '"]');
    anchor.appendChild(filtersPanel);
    Object.keys(POPOVER_POS).forEach(function (s) {
      POPOVER_POS[s].forEach(function (cls) { filtersPanel.classList.toggle(cls, s === filterScope); });
    });
    filtersPanel.classList.remove('hidden');
    filtersPanel.classList.add('flex');
    document.querySelectorAll('[data-filters-toggle]').forEach(function (b) {
      b.setAttribute('aria-expanded', b.getAttribute('data-filters-toggle') === filterScope ? 'true' : 'false');
    });
  }
  function closeFilters() {
    filtersPanel.classList.add('hidden');
    filtersPanel.classList.remove('flex');
    document.querySelectorAll('[data-filters-toggle]').forEach(function (b) { b.setAttribute('aria-expanded', 'false'); });
  }
  document.querySelectorAll('[data-filters-toggle]').forEach(function (b) {
    b.addEventListener('click', function () {
      if (filtersPanel.classList.contains('hidden')) { openFilters(); } else { closeFilters(); }
    });
  });
  // Clicking anywhere outside the popover (and its chip) closes it.
  document.addEventListener('mousedown', function (e) {
    if (filtersPanel.classList.contains('hidden')) return;
    if (filtersPanel.contains(e.target) || e.target.closest('[data-filters-toggle]')) return;
    closeFilters();
  });
  document.getElementById('filters-close').addEventListener('click', closeFilters);
  document.getElementById('filters-done').addEventListener('click', closeFilters);
  loadFilters();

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
  function setSettingsOpen(open) {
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

  // Static text is re-translated by I18N.apply; this redoes what scripts built.
  I18N.onChange(function () {
    markLang();
    setSubmitMode(submitMode);
    setAuthMode(authMode);
    fillTopK();
    // Relabel both filter chips: load the hidden mode's values, then the current one's.
    var scopeNow = filterScope;
    setFilterScope(scopeNow === 'compare' ? 'chat' : 'compare');
    setFilterScope(scopeNow);
    renderHistoryList();
    setModelLabels(modelLabel);
    if (statusErrorKey) reportStatusError(statusErrorKey);
    if (!activeControllers) {
      if (exportRun) {
        CARD_KEYS.forEach(function (k) { renderResult(cards[k], exportRun.results ? exportRun.results[k] : null); });
        if (!historyNote.classList.contains('hidden')) historyNote.textContent = historyNoteText(exportRun);
      }
    }
  });

  // ---- Mobile nav drawer (the sidebar is always visible from md up) ----

  var navOpenBtn = document.getElementById('nav-open');
  function setNav(open) {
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

  document.addEventListener('keydown', function (e) {
    if (e.key !== 'Escape') return;
    // Close the topmost layer only: the case viewer sits above everything else.
    if (!caseOverlay.classList.contains('hidden')) { closeCase(); return; }
    if (!filtersPanel.classList.contains('hidden')) { closeFilters(); return; }
    if (!settingsMenu.classList.contains('hidden')) { setSettingsOpen(false); return; }
    if (document.body.classList.contains('nav-open')) setNav(false);
  });

  // Switching what's on screen mid-run would mix the live streams into it.
  function busyComparing() {
    if (!activeControllers) return false;
    showError(t('history.busy'));
    return true;
  }
  document.getElementById('new-compare-btn').addEventListener('click', function () {
    if (!busyComparing()) newCompare();
  });
  historyClearBtn.addEventListener('click', function () {
    if (busyComparing()) return;
    if (currentEntry) newCompare();
    historyCache = [];
    renderHistoryList();
    api('/api/history', { method: 'DELETE' }).catch(function (e) {
      showError(t('err.deleteHistory', { e: e.message }));
      refreshHistory();
    });
  });
  historyList.addEventListener('click', function (e) {
    var row = e.target.closest('[data-history-id]');
    if (!row || busyComparing()) return;
    var id = row.getAttribute('data-history-id');
    if (e.target.closest('[data-history-delete]')) {
      deleteHistoryEntry(id);
      return;
    }
    var entry = loadHistory().filter(function (h) { return h.id === id; })[0];
    if (entry) restoreHistory(entry);
  });

  // ---- Accounts (HttpOnly session cookie; every /api route but auth + models needs it) ----

  var currentUser = null;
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

  // fetch + JSON with one place for errors: a non-2xx answer rejects with the
  // server's message, and 401 (session gone) brings back the login screen.
  function api(path, opts) {
    opts = opts || {};
    var init = { method: opts.method || 'GET', headers: {}, signal: opts.signal };
    if (opts.body !== undefined) {
      init.headers['Content-Type'] = 'application/json';
      init.body = JSON.stringify(opts.body);
    }
    return fetch(path, init).then(function (r) {
      return r.json().catch(function () { return {}; }).then(function (data) {
        if (r.status === 401 && !opts.allow401) showAuth(t('auth.expired'));
        if (!r.ok) {
          var err = new Error(data.error || ('HTTP ' + r.status));
          err.status = r.status;
          throw err;
        }
        return data;
      });
    });
  }

  function setAuthMode(mode) {
    authMode = mode;
    authForm.querySelectorAll('[data-auth-tab]').forEach(function (b) {
      b.setAttribute('aria-selected', b.getAttribute('data-auth-tab') === mode ? 'true' : 'false');
    });
    authSubmit.textContent = t(mode === 'register' ? 'auth.registerSubmit' : 'auth.login');
    authPassword.setAttribute('autocomplete', mode === 'register' ? 'new-password' : 'current-password');
    authHint.classList.toggle('hidden', mode !== 'register');
    authError.classList.add('hidden');
  }

  function showAuth(message) {
    currentUser = null;
    authChecking.classList.add('hidden');
    authFields.classList.remove('hidden');
    authError.textContent = message || '';
    authError.classList.toggle('hidden', !message);
    authScreen.classList.remove('hidden');
    authScreen.classList.add('flex');
    setTimeout(function () { authUsername.focus(); }, 0);
  }

  function onLogin(user) {
    currentUser = user;
    document.getElementById('user-name').textContent = user.username;
    authScreen.classList.add('hidden');
    authScreen.classList.remove('flex');
    authPassword.value = '';
    migrateLocalHistory().then(refreshHistory).catch(function (e) { showError(t('err.loadHistory', { e: e.message })); });
    loginListeners.forEach(function (fn) { fn(user); });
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
      .then(function (d) { onLogin(d.user); })
      .catch(function (err) { showAuth(err.message); })
      .then(function () { authSubmit.disabled = false; });
  });
  document.getElementById('logout-btn').addEventListener('click', function () {
    // A reload clears every view and cache that belonged to this account.
    api('/api/auth/logout', { method: 'POST', body: {}, allow401: true })
      .catch(function () {})
      .then(function () { location.reload(); });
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
    if (!currentUser || document.visibilityState !== 'visible') return;
    if (Date.now() - lastActivity > ACTIVE_WINDOW_MS) return;
    api('/api/warmup', { method: 'POST', body: {}, allow401: true }).catch(function () {});
  }, WARMUP_EVERY_MS);

  // ---- Mode: comparison dashboard / chat (body[data-mode], URL #compare / #chat) ----

  var modeListeners = [];
  var modeTabs = document.querySelectorAll('[data-mode-tab="compare"], [data-mode-tab="chat"]');

  function currentMode() { return document.body.getAttribute('data-mode'); }

  function setMode(mode) {
    if (mode !== 'compare') mode = 'chat';
    var changed = currentMode() !== mode;
    document.body.setAttribute('data-mode', mode);
    modeTabs.forEach(function (t) { t.setAttribute('aria-selected', t.getAttribute('data-mode-tab') === mode ? 'true' : 'false'); });
    closeFilters();
    setFilterScope(mode);
    if (location.hash !== '#' + mode) history.replaceState(null, '', '#' + mode);
    if (changed) modeListeners.forEach(function (fn) { fn(mode); });
  }
  modeTabs.forEach(function (t) {
    t.addEventListener('click', function () { setMode(t.getAttribute('data-mode-tab')); });
  });
  window.addEventListener('hashchange', function () { setMode(location.hash.slice(1)); });

  // ---- Shared with chat.js ----

  window.RagApp = {
    api: api,
    escapeHtml: escapeHtml,
    renderMarkdown: renderMarkdown,
    copyText: copyText,
    openCase: openCase,
    formatTime: formatTime,
    readFilters: readFilters,
    describeFilters: describeFilters,
    openFilters: openFilters,
    setChatFilters: setChatFilters,
    onChatFiltersChange: function (fn) { chatFiltersListener = fn; },
    checkStatus: function () { return checkStatus().then(function () { return status; }); },
    chatModelSelect: chatModelSelect,
    currentMode: currentMode,
    currentUser: function () { return currentUser; },
    onLogin: function (fn) { loginListeners.push(fn); if (currentUser) fn(currentUser); },
    onModeChange: function (fn) { modeListeners.push(fn); },
  };

  // Chat is the landing mode; #compare (e.g. after a refresh there) keeps the dashboard.
  setMode(location.hash.slice(1));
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
  setSubmitMode('submit');
  // Who is logged in decides between the login screen and the app.
  api('/api/auth/me', { allow401: true })
    .then(function (d) { onLogin(d.user); })
    .catch(function (err) {
      showAuth(err.status === 401 ? '' : t('err.backendDown'));
    });

  // ---- Submit ----

  // While a comparison runs the button turns into STOP; aborting the fetches
  // closes the connections, and server.py then closes its Ollama streams so
  // generation stops too. (A card still in retrieval only notices once
  // retrieval finishes -- that step can't be interrupted.)
  var activeControllers = null;
  var submitMode = 'submit';

  function setSubmitMode(mode) {
    submitMode = mode;
    var stop = mode === 'stop';
    submitBtn.textContent = t('submit.' + mode);
    submitBtn.disabled = mode === 'checking' || mode === 'stopping';
    submitBtn.classList.toggle('bg-primary', !stop);
    submitBtn.classList.toggle('bg-status-error', stop);
  }

  submitBtn.addEventListener('click', function () {
    if (activeControllers) {
      activeControllers.forEach(function (ctrl) { ctrl.abort(); });
      setSubmitMode('stopping');
      return;
    }
    var prompt = promptBox.value.trim();
    clearError();
    statusErrorShown = false;
    historyNote.classList.add('hidden');
    if (!prompt) { showError(t('err.noPrompt')); return; }
    var filterCheck = readFilters();
    if (filterCheck.error) { showError(t('err.badFilters', { e: filterCheck.error })); openFilters(); return; }
    var filters = filterCheck.filters;

    setSubmitMode('checking');

    checkStatus().then(function () {
      if (status.backend !== 'online') {
        if (errorBox.classList.contains('hidden')) showError(t('err.backendNoResp'));
        return;
      }
      if (status.ollama !== 'online') {
        if (errorBox.classList.contains('hidden')) showError(t('err.ollamaNoResp'));
        return;
      }
      var model = modelSelect.value;
      if (!model) { showError(t('err.pickModel')); return; }

      setModelLabels(model);
      setExportRun(null);
      currentEntry = null;
      renderHistoryList();
      activeControllers =CARD_KEYS.map(function () { return new AbortController(); });
      setSubmitMode('stop');
      return Promise.all(CARD_KEYS.map(function (k, i) { return runCard(cards[k], model, prompt, activeControllers[i].signal, filters); }))
        .then(function (resultsList) {
          var results = {};
          CARD_KEYS.forEach(function (k, i) { results[k] = resultsList[i]; });
          setExportRun(addHistoryEntry(model, prompt, results, filters));
        });
    }).catch(function (e) {
      showError(t('err.page', { e: e }));
    }).then(function () {
      activeControllers = null;
      setSubmitMode('submit');
    });
  });
})();
