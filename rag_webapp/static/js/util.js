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
