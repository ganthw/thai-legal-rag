// Helpers every part of the page uses. i18n.js (window.I18N), marked and
// DOMPurify are classic scripts that load before these modules.
export var t = I18N.t;
// Static text is translated before any module reads or keeps a copy of it
// (history.js keeps the card placeholders for "new comparison").
I18N.apply(document);

export function escapeHtml(s) {
  return String(s == null ? '' : s).replace(/[&<>"']/g, function (ch) {
    return { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[ch];
  });
}

// ---- Answer rendering (markdown + copy) ----

export function renderMarkdown(text) {
  if (window.marked && window.DOMPurify) {
    return DOMPurify.sanitize(marked.parse(text || ''));
  }
  // Libraries failed to load: fall back to plain text.
  return '<div class="whitespace-pre-wrap">' + escapeHtml(text) + '</div>';
}

// "[n] " in front of a source: the number the answer cites it by. Results
// saved before sources carried it get none.
export function sourceNumber(r) {
  return r.n ? '[' + r.n + '] ' : '';
}

// Turns the [n] of a rendered answer ("[1]", "[1][3]", "[1, 3]") into buttons
// that open source n. A number no source has stays plain text.
var CITATION_RE = /\[\s*\d{1,2}(?:\s*[,–-]\s*\d{1,2})*\s*\]/g;
export function linkCitations(el, sources, open) {
  var byNumber = {};
  (sources || []).forEach(function (r) { if (r.n && r.docid) byNumber[r.n] = r; });
  if (!Object.keys(byNumber).length) return;
  var walker = document.createTreeWalker(el, NodeFilter.SHOW_TEXT);
  var nodes = [];
  while (walker.nextNode()) {
    if (!walker.currentNode.parentElement.closest('a, button, code, pre')) nodes.push(walker.currentNode);
  }
  nodes.forEach(function (node) {
    var text = node.nodeValue;
    var out = document.createDocumentFragment();
    var last = 0;
    function plainUpTo(end) {
      if (end > last) out.appendChild(document.createTextNode(text.slice(last, end)));
      last = end;
    }
    text.replace(CITATION_RE, function (cite, offset) {
      cite.replace(/\d+/g, function (digits, at) {
        var r = byNumber[Number(digits)];
        if (!r) return;
        plainUpTo(offset + at);
        var b = document.createElement('button');
        b.type = 'button';
        b.className = 'text-primary underline underline-offset-2 hover:opacity-80';
        b.setAttribute('data-cite', digits);
        b.title = r.case_number + ' (' + r.year + ')';
        b.textContent = digits;
        b.addEventListener('click', function () { open(r); });
        out.appendChild(b);
        last = offset + at + digits.length;
      });
    });
    if (!out.childNodes.length) return;
    plainUpTo(text.length);
    node.parentNode.replaceChild(out, node);
  });
}

export function copyText(text) {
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

export function formatTime(ts) {
  try { return new Date(ts).toLocaleString(I18N.locale()); } catch (e) { return String(ts); }
}
