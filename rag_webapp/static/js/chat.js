// Chat page: one conversation at a time with the modular RAG in chat.py.
// Shared helpers (api, markdown, case viewer, filters, status) come from
// index.html's window.RagApp; chats and messages live in the account's
// database behind /api/chats.
(function () {
  var App = window.RagApp;
  if (!App) return;
  var esc = App.escapeHtml;
  var t = I18N.t;

  var listEl = document.getElementById('chat-list');
  var msgsEl = document.getElementById('chat-messages');
  var scrollEl = document.getElementById('chat-scroll');
  var input = document.getElementById('chat-input');
  var sendBtn = document.getElementById('chat-send');
  var errorEl = document.getElementById('chat-error');
  var modelSel = App.chatModelSelect;

  var MODULES_KEY = 'rag_webapp.chat_modules';
  var DEFAULT_MODULES = { router: true, decompose: true, hybrid: true, rerank: true };
  // RAG levels set the retrieval switches; the router is its own choice.
  var PRESETS = {
    naive: { decompose: false, hybrid: false, rerank: false },
    advanced: { decompose: false, hybrid: true, rerank: true },
    modular: { decompose: true, hybrid: true, rerank: true },
  };
  var PRESET_NAMES = { naive: 'Naive', advanced: 'Advanced', modular: 'Modular' };
  var EXAMPLES = [
    'สวัสดีครับ คุณช่วยอะไรได้บ้าง',
    'ครอบครองที่ดินของคนอื่นนานเท่าไรจึงจะได้กรรมสิทธิ์',
    'นายจ้างเลิกจ้างลูกจ้างโดยไม่เป็นธรรม ลูกจ้างเรียกอะไรได้บ้าง',
    'ผู้ค้ำประกันต้องรับผิดเมื่อลูกหนี้ผิดนัดเมื่อใด',
  ];

  var modules = loadModules();
  var chats = [];
  var currentChat = null;     // { id, title, messages } -- null = a new chat not created yet
  var streaming = null;       // AbortController of the reply being generated
  var openSeq = 0;            // ignores a slow chat load that a newer click replaced
  var chatsLoaded = false;

  // ---- module switches ----

  function loadModules() {
    var m = {};
    Object.keys(DEFAULT_MODULES).forEach(function (k) { m[k] = DEFAULT_MODULES[k]; });
    try {
      var saved = JSON.parse(localStorage.getItem(MODULES_KEY) || 'null');
      if (saved) Object.keys(m).forEach(function (k) { if (typeof saved[k] === 'boolean') m[k] = saved[k]; });
    } catch (e) {}
    return m;
  }

  function setModules(next) {
    Object.keys(DEFAULT_MODULES).forEach(function (k) { if (typeof next[k] === 'boolean') modules[k] = next[k]; });
    try { localStorage.setItem(MODULES_KEY, JSON.stringify(modules)); } catch (e) {}
    renderModuleButtons();
  }

  function presetOf(m) {
    var names = Object.keys(PRESETS);
    for (var i = 0; i < names.length; i++) {
      var p = PRESETS[names[i]];
      if (p.decompose === m.decompose && p.hybrid === m.hybrid && p.rerank === m.rerank) return names[i];
    }
    return null;
  }

  function levelLabel(m) {
    if (!m) return '';
    var p = presetOf(m);
    return (p ? PRESET_NAMES[p] : t('chat.custom')) + (m.router ? '' : t('chat.searchAll'));
  }

  function renderModuleButtons() {
    document.querySelectorAll('[data-module]').forEach(function (b) {
      b.setAttribute('aria-pressed', modules[b.getAttribute('data-module')] ? 'true' : 'false');
    });
    var p = presetOf(modules);
    document.querySelectorAll('[data-preset]').forEach(function (b) {
      b.setAttribute('aria-pressed', b.getAttribute('data-preset') === p ? 'true' : 'false');
    });
  }

  document.querySelectorAll('[data-module]').forEach(function (b) {
    b.addEventListener('click', function () {
      var k = b.getAttribute('data-module');
      var next = {};
      next[k] = !modules[k];
      setModules(next);
    });
  });
  document.querySelectorAll('[data-preset]').forEach(function (b) {
    b.addEventListener('click', function () { setModules(PRESETS[b.getAttribute('data-preset')]); });
  });

  // ---- chat list (sidebar) ----

  function refreshChats() {
    return App.api('/api/chats').then(function (d) {
      chats = d.chats || [];
      chatsLoaded = true;
      renderList();
    }).catch(function (e) { showError(t('chat.loadListFailed', { e: e.message })); });
  }

  function renderList() {
    document.getElementById('chat-count').textContent = String(chats.length);
    listEl.innerHTML = chats.map(function (c) {
      var current = currentChat && currentChat.id === c.id;
      return '<div class="group flex items-center gap-1 rounded-lg hover:bg-secondary-container text-on-surface-variant" data-chat-id="' + c.id + '"'
        + (current ? ' aria-current="true"' : '') + '>'
        + '<button type="button" data-chat-open class="flex-1 min-w-0 text-left px-2 py-2 font-body-sm text-body-sm truncate" title="' + esc(c.title) + '">' + esc(c.title) + '</button>'
        + '<button type="button" data-chat-delete class="p-1 mr-1 opacity-60 group-hover:opacity-100 hover:text-status-error" aria-label="' + esc(t('chat.deleteItem')) + '">'
        + '<span class="material-symbols-outlined" style="font-size:18px">delete</span></button>'
        + '</div>';
    }).join('');
  }

  listEl.addEventListener('click', function (e) {
    var row = e.target.closest('[data-chat-id]');
    if (!row) return;
    var id = Number(row.getAttribute('data-chat-id'));
    if (e.target.closest('[data-chat-delete]')) {
      deleteChat(id);
    } else {
      openChat(id);
    }
  });

  function deleteChat(id) {
    if (currentChat && currentChat.id === id) {
      if (streaming) streaming.abort();
      newChat();
    }
    chats = chats.filter(function (c) { return c.id !== id; });
    renderList();
    App.api('/api/chats/' + id, { method: 'DELETE' }).catch(function (e) {
      showError(t('chat.deleteFailed', { e: e.message }));
      refreshChats();
    });
  }

  function moveToTop(id, title) {
    var found = null;
    chats = chats.filter(function (c) {
      if (c.id === id) { found = c; return false; }
      return true;
    });
    found = found || { id: id, title: title };
    if (title) found.title = title;
    chats.unshift(found);
    renderList();
  }

  // ---- open / new ----

  function newChat() {
    if (streaming) streaming.abort();
    openSeq++;
    currentChat = null;
    App.setChatFilters(null);
    clearError();
    renderMessages();
    renderList();
    input.focus();
  }

  function openChat(id) {
    if (streaming) streaming.abort();
    var seq = ++openSeq;
    clearError();
    msgsEl.innerHTML = '<p class="text-on-surface-variant font-body-sm text-body-sm">' + esc(t('chat.loading')) + '</p>';
    App.api('/api/chats/' + id).then(function (d) {
      if (seq !== openSeq) return;
      currentChat = d.chat;
      // Reopening a chat brings back the RAG switches it last ran with.
      if (d.chat.settings && d.chat.settings.modules) setModules(d.chat.settings.modules);
      // ...and its own filters (each chat keeps its year range / top-k).
      App.setChatFilters(d.chat.settings && d.chat.settings.filters);
      renderMessages();
      renderList();
      scrollEl.scrollTop = scrollEl.scrollHeight;
    }).catch(function (e) {
      if (seq !== openSeq) return;
      msgsEl.innerHTML = '';
      showError(t('chat.openFailed', { e: e.message }));
    });
  }

  document.getElementById('new-chat-btn').addEventListener('click', newChat);

  // Filter edits are saved to the open chat (a new chat sends them when it is created).
  var filtersSaveTimer = null;
  App.onChatFiltersChange(function (r) {
    if (r.error || !currentChat) return;
    var chat = currentChat;
    chat.settings = Object.assign({}, chat.settings || {}, { filters: r.filters });
    clearTimeout(filtersSaveTimer);
    filtersSaveTimer = setTimeout(function () {
      App.api('/api/chats/' + chat.id, { method: 'PATCH', body: { settings: chat.settings } })
        .catch(function (e) { showError(t('chat.filtersSaveFailed', { e: e.message })); });
    }, 400);
  });

  // ---- rendering ----

  function renderMessages() {
    if (!currentChat || !currentChat.messages.length) {
      msgsEl.innerHTML = emptyStateHtml();
      return;
    }
    msgsEl.innerHTML = '';
    var lastUser = '';
    currentChat.messages.forEach(function (m) {
      if (m.role === 'user') {
        lastUser = m.content;
        msgsEl.appendChild(userBubble(m.content));
      } else {
        var block = assistantBlock();
        msgsEl.appendChild(block.el);
        renderAssistant(block, m, lastUser);
      }
    });
  }

  function emptyStateHtml() {
    return '<div class="py-8 space-y-4 text-on-surface-variant">'
      + '<h2 class="font-headline-md text-headline-md text-on-surface">' + esc(t('chat.emptyHeading')) + '</h2>'
      + '<p class="font-body-sm text-body-sm">' + esc(t('chat.emptyText')) + '</p>'
      + '<div class="flex flex-wrap gap-2">'
      + EXAMPLES.map(function (q) {
          return '<button type="button" data-chat-example class="px-3 py-1.5 rounded-full border border-outline-variant bg-surface text-on-surface-variant font-body-sm text-body-sm text-left hover:border-primary hover:text-primary transition-colors">' + esc(q) + '</button>';
        }).join('')
      + '</div></div>';
  }

  msgsEl.addEventListener('click', function (e) {
    var ex = e.target.closest('[data-chat-example]');
    if (ex) {
      input.value = ex.textContent;
      autoResize();
      input.focus();
    }
  });

  function userBubble(text) {
    var el = document.createElement('div');
    el.className = 'flex justify-end';
    el.innerHTML = '<div class="max-w-[85%] rounded-2xl rounded-br-sm bg-primary text-on-primary px-4 py-2 font-body-base text-body-base whitespace-pre-wrap break-words">'
      + esc(text) + '</div>';
    return el;
  }

  // One assistant turn: route decision, sub-issues, sources, answer, footer.
  function assistantBlock() {
    var el = document.createElement('div');
    el.className = 'space-y-3';
    el.innerHTML = '<div data-steps class="space-y-2 font-code-base text-code-base text-on-surface-variant"></div>'
      + '<div data-answer class="md-body font-body-base text-body-base text-on-surface break-words"></div>'
      + '<p data-notice class="hidden font-code-base text-code-base"></p>'
      + '<div data-footer class="hidden flex flex-wrap items-center gap-x-3 gap-y-1 font-label-caps text-label-caps text-on-surface-variant"></div>';
    return {
      el: el,
      steps: el.querySelector('[data-steps]'),
      answer: el.querySelector('[data-answer]'),
      notice: el.querySelector('[data-notice]'),
      footer: el.querySelector('[data-footer]'),
    };
  }

  function stepHtml(icon, html) {
    return '<div class="flex items-start gap-2"><span class="material-symbols-outlined flex-shrink-0" style="font-size:18px">' + icon + '</span><div class="min-w-0">' + html + '</div></div>';
  }

  function routeHtml(route, userText, reused) {
    if (!route) return '';
    if (route.need_retrieval) {
      var q = route.query && route.query !== userText
        ? esc(t('chat.routeQuery', { q: '\u0000' })).replace('\u0000', '<span class="text-on-surface">' + esc(route.query) + '</span>') : '';
      var why = route.by === 'llm' ? (route.reason ? ' — ' + esc(route.reason) : '') : ' — ' + esc(route.reason || '');
      return stepHtml('travel_explore', esc(t('chat.routeSearch')) + q + '<span class="opacity-80">' + why + '</span>');
    }
    var extra = reused && reused.length ? esc(t('chat.reused', { n: reused.length })) : '';
    return stepHtml('forum', esc(t('chat.routeNoSearch')) + (route.reason ? ' — ' + esc(route.reason) : '') + extra);
  }

  function subQueriesHtml(list) {
    if (!list || !list.length) return '';
    return stepHtml('account_tree', esc(t('chat.subq', { n: list.length }))
      + list.map(function (q, i) { return (i + 1) + '. ' + esc(q); }).join(' · '));
  }

  function sourcesHtml(list) {
    if (!list) return '';
    if (!list.length) return stepHtml('search_off', esc(t('chat.noCases')));
    return stepHtml('gavel', esc(t('chat.cases', { n: list.length })) + list.map(function (r, i) {
      var label = esc(r.case_number) + ' (' + esc(r.year) + ')';
      return r.docid
        ? '<button type="button" data-src-idx="' + i + '" class="text-primary underline underline-offset-2 hover:opacity-80">' + label + '</button>'
        : label;
    }).join(', '));
  }

  function bindSources(block, list) {
    block.steps.querySelectorAll('[data-src-idx]').forEach(function (b) {
      b.addEventListener('click', function () { App.openCase(list[Number(b.getAttribute('data-src-idx'))]); });
    });
  }

  function renderAssistant(block, msg, userText) {
    var meta = msg.meta || {};
    var sources = meta.retrieved || meta.reused_sources || null;
    block.steps.innerHTML = routeHtml(meta.route, userText, meta.reused_sources)
      + subQueriesHtml(meta.sub_queries)
      + (meta.retrieved ? sourcesHtml(meta.retrieved) : '');
    if (sources) bindSources(block, sources);
    block.answer.innerHTML = msg.content ? App.renderMarkdown(msg.content) : '';
    if (meta.error) {
      block.notice.textContent = meta.error;
      block.notice.classList.remove('hidden');
      block.notice.classList.toggle('text-status-error', !meta.stopped);
      block.notice.classList.toggle('text-on-surface-variant', !!meta.stopped);
    }
    var bits = [];
    if (meta.model) bits.push(esc(meta.model));
    if (meta.modules) bits.push(esc(levelLabel(meta.modules)));
    var f = App.describeFilters(meta.filters);
    if (f) bits.push(esc(f));
    if (meta.tokens_per_sec != null) bits.push(meta.tokens_per_sec + ' T/s');
    if (meta.total_elapsed_sec != null) bits.push(meta.total_elapsed_sec + ' s');
    if (msg.content) {
      bits.push('<button type="button" data-copy class="inline-flex items-center gap-1 hover:text-on-surface"><span class="material-symbols-outlined" style="font-size:16px">content_copy</span><span data-copy-label>' + esc(t('copy.copy')) + '</span></button>');
    }
    block.footer.innerHTML = bits.join('<span class="opacity-50">·</span>');
    block.footer.classList.toggle('hidden', !bits.length);
    var copy = block.footer.querySelector('[data-copy]');
    if (copy) {
      copy.addEventListener('click', function () {
        var label = copy.querySelector('[data-copy-label]');
        App.copyText(msg.content).then(function () { label.textContent = t('copy.copied'); }, function () { label.textContent = t('copy.failed'); })
          .then(function () { setTimeout(function () { label.textContent = t('copy.copy'); }, 1500); });
      });
    }
  }

  // ---- sending ----

  function showError(msg) {
    errorEl.textContent = msg;
    errorEl.classList.remove('hidden');
  }
  function clearError() {
    errorEl.classList.add('hidden');
    errorEl.textContent = '';
  }

  function setSending(on) {
    sendBtn.textContent = t(on ? 'chat.stop' : 'chat.send');
    sendBtn.classList.toggle('bg-primary', !on);
    sendBtn.classList.toggle('bg-status-error', on);
  }

  function autoResize() {
    input.style.height = 'auto';
    input.style.height = Math.min(input.scrollHeight, 160) + 'px';
  }
  input.addEventListener('input', autoResize);
  input.addEventListener('keydown', function (e) {
    if (e.key === 'Enter' && !e.shiftKey && !e.isComposing) {
      e.preventDefault();
      send();
    }
  });
  sendBtn.addEventListener('click', send);

  function nearBottom() {
    return scrollEl.scrollHeight - scrollEl.scrollTop - scrollEl.clientHeight < 60;
  }

  function ensureChat() {
    if (currentChat) return Promise.resolve(currentChat);
    var settings = { modules: modules, filters: App.readFilters().filters };
    return App.api('/api/chats', { method: 'POST', body: { settings: settings } }).then(function (d) {
      currentChat = { id: d.chat.id, title: d.chat.title, messages: [], settings: settings };
      moveToTop(d.chat.id, d.chat.title);
      return currentChat;
    });
  }

  function send() {
    if (streaming) {
      streaming.abort();
      return;
    }
    var text = input.value.trim();
    if (!text) return;
    clearError();
    var model = modelSel.value;
    if (!model) { showError(t('err.pickModel')); return; }
    var fc = App.readFilters();
    if (fc.error) { showError(t('err.badFilters', { e: fc.error })); App.openFilters(); return; }
    var mods = {};
    Object.keys(modules).forEach(function (k) { mods[k] = modules[k]; });

    sendBtn.disabled = true;
    App.checkStatus().then(function (st) {
      if (st.ollama !== 'online') throw new Error(t('err.ollamaNoResp'));
      return ensureChat();
    }).then(function (chat) {
      sendBtn.disabled = false;
      // The server saves these as the chat's settings with the message.
      chat.settings = { model: model, modules: mods, filters: fc.filters };
      return streamReply(chat, text, model, mods, fc.filters);
    }).catch(function (e) {
      sendBtn.disabled = false;
      showError(e.message || String(e));
    });
  }

  function streamReply(chat, text, model, mods, filters) {
    input.value = '';
    autoResize();
    if (!chat.messages.length) msgsEl.innerHTML = '';
    msgsEl.appendChild(userBubble(text));
    var block = assistantBlock();
    msgsEl.appendChild(block.el);
    var status = document.createElement('div');
    status.className = 'flex items-center gap-2 font-code-base text-code-base text-on-surface-variant';
    block.el.insertBefore(status, block.answer);
    function setStatus(msg) {
      status.innerHTML = msg ? '<span class="material-symbols-outlined animate-spin" style="font-size:18px">progress_activity</span><span>' + esc(msg) + '</span>' : '';
    }
    setStatus(t(mods.router ? 'chat.stDeciding' : 'chat.stSearching'));
    scrollEl.scrollTop = scrollEl.scrollHeight;

    var ctrl = new AbortController();
    streaming = ctrl;
    setSending(true);
    var answer = '';
    var live = { route: null, retrieved: null, sub_queries: null };
    var paintPending = false;
    var final = null;

    function paint() {
      paintPending = false;
      var follow = nearBottom();
      block.answer.innerHTML = App.renderMarkdown(answer);
      if (follow) scrollEl.scrollTop = scrollEl.scrollHeight;
    }

    function handle(line) {
      if (!line.trim()) return;
      var ev = JSON.parse(line);
      if (ev.type === 'user_message') {
        if (ev.title) {
          chat.title = ev.title;
          moveToTop(chat.id, ev.title);
        } else {
          moveToTop(chat.id);
        }
      } else if (ev.type === 'route') {
        live.route = ev;
        block.steps.innerHTML = routeHtml(ev, text, null);
        setStatus(ev.need_retrieval
          ? t(mods.rerank ? 'chat.stReranking' : 'chat.stSearching')
          : t('chat.stWriting'));
      } else if (ev.type === 'retrieval') {
        live.retrieved = ev.retrieved;
        live.sub_queries = ev.sub_queries;
        block.steps.innerHTML = routeHtml(live.route, text, null) + subQueriesHtml(ev.sub_queries) + sourcesHtml(ev.retrieved);
        bindSources(block, ev.retrieved);
        setStatus(t('chat.stWriting'));
      } else if (ev.type === 'token') {
        if (!answer) setStatus('');
        answer += ev.text;
        if (!paintPending) { paintPending = true; requestAnimationFrame(paint); }
      } else if (ev.type === 'done' || ev.type === 'error') {
        final = ev.message || { role: 'assistant', content: answer, meta: { error: ev.error } };
      }
    }

    return fetch('/api/chats/' + chat.id + '/messages', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ content: text, model: model, modules: mods, filters: filters }),
      signal: ctrl.signal,
    }).then(function (r) {
      if ((r.headers.get('Content-Type') || '').indexOf('ndjson') === -1 || !r.body) {
        // Rejected before streaming (validation, missing chat, expired session): nothing was saved.
        return r.json().catch(function () { return {}; }).then(function (d) {
          if (r.status === 401) location.reload();
          final = { role: 'assistant', content: '', meta: { error: d.error || ('HTTP ' + r.status) } };
          return 'rejected';
        });
      }
      var reader = r.body.getReader();
      var decoder = new TextDecoder();
      var buf = '';
      function pump() {
        return reader.read().then(function (res) {
          if (res.done) {
            buf += decoder.decode();
            handle(buf);
            return;
          }
          buf += decoder.decode(res.value, { stream: true });
          var lines = buf.split('\n');
          buf = lines.pop();
          lines.forEach(handle);
          return pump();
        });
      }
      return pump();
    }).catch(function (e) {
      // Stop: the server notices the closed connection and saves what was written as "stopped".
      var stopped = e && e.name === 'AbortError';
      final = { role: 'assistant', content: answer, meta: {
        route: live.route, retrieved: live.retrieved, sub_queries: live.sub_queries,
        model: model, modules: mods, filters: filters, stopped: stopped,
        error: stopped ? t('result.stopped') : t('chat.connLost', { e: e }) } };
    }).then(function (outcome) {
      if (!final) final = { role: 'assistant', content: answer, meta: { error: t('chat.connLostEarly') } };
      status.remove();
      renderAssistant(block, final, text);
      if (outcome !== 'rejected' && streaming === ctrl) {
        chat.messages.push({ role: 'user', content: text, meta: null }, final);
      }
      if (streaming === ctrl) {
        streaming = null;
        setSending(false);
      }
      if (nearBottom()) scrollEl.scrollTop = scrollEl.scrollHeight;
    });
  }

  // ---- wiring ----

  renderModuleButtons();
  renderMessages();
  setSending(false);
  // A language switch redraws the list and the conversation (a reply that is
  // still streaming keeps its labels until it finishes).
  I18N.onChange(function () {
    renderList();
    setSending(!!streaming);
    if (!streaming) renderMessages();
  });
  App.onLogin(function () { refreshChats(); });
  App.onModeChange(function (mode) {
    if (mode !== 'chat') return;
    if (!chatsLoaded && App.currentUser()) refreshChats();
    setTimeout(function () { input.focus(); }, 0);
  });
})();
