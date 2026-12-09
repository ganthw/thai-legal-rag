// The research report (admin.html, admins only): the 0-5 scores given to the
// comparison cards -- per-method statistics, the score distribution, the
// Friedman test and pairwise counts, every rating with its saved answers,
// CSV/JSON export, and LLM usage. Data: /api/admin/*. Thai only.
import { escapeHtml, renderMarkdown } from './util.js';
import { api } from './api.js';

var NAMES = { nonrag: 'Non RAG', naive: 'Naive RAG', adv: 'Advanced RAG', mod: 'Advanced RAG + Decomposition' };
var SCORES = [0, 1, 2, 3, 4, 5];
// sequential blue, light -> dark (dataviz reference ramp); dark mode reads it the other way
var RAMP = ['#cde2fb', '#9ec5f4', '#6da7ec', '#3987e5', '#256abf', '#184f95', '#0d366b'];

var $ = function (id) { return document.getElementById(id); };
var data = null;

function fmt(x, d) { return x == null ? '—' : Number(x).toFixed(d == null ? 2 : d); }
function pct(n, total) { return total ? Math.round(100 * n / total) + '%' : '—'; }
function dateTime(ts) {
  try { return new Date(ts * 1000).toLocaleString('th-TH', { dateStyle: 'medium', timeStyle: 'short' }); } catch (e) { return String(ts); }
}
function dark() { return document.documentElement.classList.contains('dark'); }
function th(cells, cls) {
  return '<thead><tr class="text-left text-on-surface-variant border-b border-outline-variant">' + cells.map(function (c, i) {
    return '<th class="py-2 px-2 font-label-caps text-label-caps ' + (cls && cls[i] || '') + '">' + c + '</th>';
  }).join('') + '</tr></thead>';
}
function td(v, cls) { return '<td class="py-2 px-2 ' + (cls || '') + '">' + v + '</td>'; }

function message(text) {
  $('admin-message').innerHTML = text;
  $('admin-message').classList.remove('hidden');
  $('admin-content').classList.add('hidden');
}

// ---- filters ----
function query() {
  var q = [];
  if ($('f-from').value) q.push('from=' + encodeURIComponent($('f-from').value));
  if ($('f-to').value) q.push('to=' + encodeURIComponent($('f-to').value));
  if ($('f-model').value) q.push('model=' + encodeURIComponent($('f-model').value));
  return q.join('&');
}

function load() {
  var q = query();
  $('export-csv').href = '/api/admin/export?format=csv' + (q ? '&' + q : '');
  $('export-json').href = '/api/admin/export?format=json' + (q ? '&' + q : '');
  return api('/api/admin/ratings' + (q ? '?' + q : '')).then(function (d) {
    data = d;
    var sel = $('f-model'), keep = sel.value;
    sel.innerHTML = '<option value="">ทั้งหมด</option>' + d.models.map(function (m) {
      return '<option value="' + escapeHtml(m) + '">' + escapeHtml(m) + '</option>';
    }).join('');
    sel.value = keep;
    render();
  }).catch(function (e) { message('โหลดข้อมูลไม่สำเร็จ: ' + escapeHtml(e.message)); });
}

$('filter-form').addEventListener('submit', function (e) { e.preventDefault(); load(); });
$('f-reset').addEventListener('click', function () { $('f-from').value = ''; $('f-to').value = ''; $('f-model').value = ''; load(); });

// ---- rendering ----
function render() {
  var s = data.summary, keys = data.keys;
  $('admin-content').classList.remove('hidden');
  renderTiles(s, keys);
  renderMeanChart(s, keys);
  renderStatsTable(s, keys);
  renderDistribution(s, keys);
  renderTests(s);
  renderRatings(data.ratings, keys);
}

function tile(label, value, note) {
  return '<div class="bg-surface-container-lowest rounded-xl border border-outline-variant p-4">'
    + '<div class="font-label-caps text-label-caps text-on-surface-variant">' + label + '</div>'
    + '<div class="mt-1 text-2xl font-bold text-on-surface">' + value + '</div>'
    + (note ? '<div class="font-body-sm text-body-sm text-on-surface-variant">' + note + '</div>' : '') + '</div>';
}

function renderTiles(s, keys) {
  var best = null;
  keys.forEach(function (k) {
    var m = s.per_card[k].mean;
    if (m != null && (!best || m > s.per_card[best].mean)) best = k;
  });
  var f = s.friedman;
  $('tiles').innerHTML = tile('ผลเทียบที่ให้คะแนน', s.n, 'คำถาม × 4 การ์ด')
    + tile('ผู้ให้คะแนน', data.raters.length, escapeHtml(data.raters.join(', ')) || '—')
    + tile('เฉลี่ยสูงสุด', best ? escapeHtml(NAMES[best]) : '—', best ? fmt(s.per_card[best].mean) + ' / 5' : '')
    + tile('Friedman p', f ? (f.p < 0.001 ? '< 0.001' : fmt(f.p, 3)) : '—',
           f ? (f.p < 0.05 ? 'ต่างกันอย่างมีนัยสำคัญ (α = 0.05)' : 'ยังไม่พบความต่างที่มีนัยสำคัญ') : 'ต้องมีอย่างน้อย 2 ผล');
}

// Horizontal bars on a 0-5 scale with 95% CI whiskers; one series, so one color.
function renderMeanChart(s, keys) {
  var box = $('mean-chart');
  if (!s.n) { box.innerHTML = '<p class="text-on-surface-variant font-body-sm text-body-sm">ยังไม่มีคะแนน</p>'; return; }
  var W = Math.max(260, box.clientWidth), labelW = W < 480 ? 100 : 120, right = 48, rowH = 44, top = 8, axisH = 24;
  var plotW = W - labelW - right, H = top + keys.length * rowH + axisH;
  var x = function (v) { return labelW + plotW * v / 5; };
  var svg = '<svg width="' + W + '" height="' + H + '" role="img" aria-label="คะแนนเฉลี่ยรายวิธี" class="block">';
  SCORES.forEach(function (v) {  // recessive grid
    svg += '<line x1="' + x(v) + '" x2="' + x(v) + '" y1="' + top + '" y2="' + (H - axisH) + '" stroke="rgb(var(--c-outline-variant))" stroke-width="1"/>'
      + '<text x="' + x(v) + '" y="' + (H - 6) + '" text-anchor="middle" font-size="12" fill="rgb(var(--c-on-surface-variant))">' + v + '</text>';
  });
  keys.forEach(function (k, i) {
    var c = s.per_card[k], cy = top + i * rowH + rowH / 2, bh = 18;
    // "Advanced RAG + Decomposition" is too wide for the label column: two lines, broken after the "+"
    var parts = NAMES[k].split(/(?<=\+) /), lx = labelW - 10;
    svg += '<text x="' + lx + '" y="' + (cy + 4 - (parts.length - 1) * 8) + '" text-anchor="end" font-size="13" fill="rgb(var(--c-on-surface))">'
      + parts.map(function (p, j) { return '<tspan x="' + lx + '"' + (j ? ' dy="16"' : '') + '>' + escapeHtml(p) + '</tspan>'; }).join('')
      + '</text>';
    if (c.mean == null) return;
    var w = Math.max(0, x(c.mean) - labelW), r = Math.min(4, w / 2);
    // rounded at the data end only, square on the baseline
    svg += '<path d="M' + labelW + ',' + (cy - bh / 2) + ' h' + (w - r) + ' a' + r + ',' + r + ' 0 0 1 ' + r + ',' + r
      + ' v' + (bh - 2 * r) + ' a' + r + ',' + r + ' 0 0 1 -' + r + ',' + r + ' h-' + (w - r) + ' z" fill="var(--viz-bar)"/>';
    var end = x(c.mean);
    if (c.ci95) {
      var lo = x(Math.max(0, c.ci95[0])), hi = x(Math.min(5, c.ci95[1]));
      end = hi;
      svg += '<g stroke="var(--viz-whisker)" stroke-width="2"><line x1="' + lo + '" x2="' + hi + '" y1="' + cy + '" y2="' + cy + '"/>'
        + '<line x1="' + lo + '" x2="' + lo + '" y1="' + (cy - 6) + '" y2="' + (cy + 6) + '"/>'
        + '<line x1="' + hi + '" x2="' + hi + '" y1="' + (cy - 6) + '" y2="' + (cy + 6) + '"/></g>';
    }
    svg += '<text x="' + (end + 8) + '" y="' + (cy + 4) + '" font-size="13" font-weight="600" fill="rgb(var(--c-on-surface))">' + fmt(c.mean) + '</text>';
    // hit target: the whole row
    svg += '<rect data-tip="' + k + '" x="0" y="' + (cy - rowH / 2) + '" width="' + W + '" height="' + rowH + '" fill="transparent"/>';
  });
  svg += '</svg><div id="mean-tip" class="viz-tip hidden absolute z-10 px-3 py-2 rounded-lg border border-outline-variant bg-surface-container-lowest shadow-lg font-body-sm text-body-sm text-on-surface"></div>';
  box.innerHTML = svg;
  var tip = $('mean-tip');
  box.querySelectorAll('[data-tip]').forEach(function (el) {
    el.addEventListener('mousemove', function (e) {
      var k = el.getAttribute('data-tip'), c = s.per_card[k], rect = box.getBoundingClientRect();
      tip.innerHTML = '<div class="font-semibold">' + escapeHtml(NAMES[k]) + '</div>'
        + 'เฉลี่ย ' + fmt(c.mean) + ' · SD ' + fmt(c.sd) + '<br>มัธยฐาน ' + fmt(c.median, 1) + ' · n = ' + c.n
        + (c.ci95 ? '<br>95% CI ' + fmt(c.ci95[0]) + '–' + fmt(c.ci95[1]) : '');
      tip.classList.remove('hidden');
      var left = Math.min(e.clientX - rect.left + 12, rect.width - tip.offsetWidth - 4);
      tip.style.left = Math.max(0, left) + 'px';
      tip.style.top = (e.clientY - rect.top + 12) + 'px';
    });
    el.addEventListener('mouseleave', function () { tip.classList.add('hidden'); });
  });
}

function renderStatsTable(s, keys) {
  var right = 'text-right tabular-nums';
  $('stats-table').innerHTML = th(['วิธี', 'n', 'เฉลี่ย', 'SD', 'มัธยฐาน', '95% CI', 'ได้สูงสุด (รวมเสมอ)', 'สูงสุดคนเดียว'],
                                  ['', right, right, right, right, right, right, right])
    + '<tbody>' + keys.map(function (k) {
      var c = s.per_card[k], b = s.best[k];
      return '<tr class="border-b border-outline-variant last:border-0">' + td(escapeHtml(NAMES[k]), 'font-semibold')
        + td(c.n, right) + td(fmt(c.mean), right) + td(fmt(c.sd), right) + td(fmt(c.median, 1), right)
        + td(c.ci95 ? fmt(c.ci95[0]) + '–' + fmt(c.ci95[1]) : '—', right)
        + td(b.top + ' (' + pct(b.top, s.n) + ')', right) + td(b.top_alone + ' (' + pct(b.top_alone, s.n) + ')', right) + '</tr>';
    }).join('') + '</tbody>';
}

function luminance(hex) {
  var c = [1, 3, 5].map(function (i) {
    var v = parseInt(hex.substr(i, 2), 16) / 255;
    return v <= 0.03928 ? v / 12.92 : Math.pow((v + 0.055) / 1.055, 2.4);
  });
  return 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];
}

function renderDistribution(s, keys) {
  var ramp = dark() ? RAMP.slice().reverse() : RAMP;
  var center = 'text-center tabular-nums';
  $('dist-table').innerHTML = th(['วิธี'].concat(SCORES.map(function (v) { return 'คะแนน ' + v; })),
                                 [''].concat(SCORES.map(function () { return 'text-center'; })))
    + '<tbody>' + keys.map(function (k) {
      var dist = s.per_card[k].distribution, n = s.per_card[k].n;
      return '<tr>' + td(escapeHtml(NAMES[k]), 'font-semibold') + SCORES.map(function (v) {
        var count = dist[String(v)] || 0, share = n ? count / n : 0;
        if (!count) return td('<span class="text-on-surface-variant">0</span>', center);
        var bg = ramp[Math.min(ramp.length - 1, Math.floor(share * ramp.length))];
        var ink = luminance(bg) > 0.35 ? '#0b0b0b' : '#ffffff';
        return '<td class="p-0.5"><div class="rounded py-2 px-2 ' + center + '" style="background:' + bg + ';color:' + ink + '" title="'
          + escapeHtml(NAMES[k]) + ' ได้ ' + v + ' คะแนน ' + count + ' ครั้ง (' + pct(count, n) + ')">'
          + count + ' <span class="opacity-80">(' + pct(count, n) + ')</span></div></td>';
      }).join('') + '</tr>';
    }).join('') + '</tbody>';
}

function renderTests(s) {
  var f = s.friedman;
  if (!f) {
    $('friedman').innerHTML = '<p class="text-on-surface-variant">Friedman test ต้องมีอย่างน้อย 2 ผลเทียบ และคะแนนต้องไม่เท่ากันหมดทุกการ์ด</p>';
  } else {
    var ranks = Object.keys(f.mean_ranks).map(function (k) { return escapeHtml(NAMES[k]) + ' ' + fmt(f.mean_ranks[k]); }).join(' · ');
    $('friedman').innerHTML = '<p><span class="font-semibold">Friedman test:</span> χ²(' + f.df + ') = ' + fmt(f.statistic) + ', p '
      + (f.p < 0.001 ? '&lt; 0.001' : '= ' + fmt(f.p, 3)) + ', n = ' + f.n + '</p>'
      + '<p class="font-body-sm text-body-sm text-on-surface-variant">อันดับเฉลี่ย (1 = ต่ำสุด, 4 = สูงสุด): ' + ranks + '</p>'
      + '<p class="font-body-sm text-body-sm text-on-surface-variant">p &lt; 0.05 แปลว่าอย่างน้อยหนึ่งวิธีได้คะแนนต่างจากวิธีอื่น ถ้าจะบอกว่าคู่ไหนต่างกัน ควรทดสอบรายคู่ต่อ'
      + ' (เช่น Wilcoxon signed-rank + Bonferroni) จากไฟล์ CSV · ใช้ mid-rank เมื่อคะแนนเสมอ พร้อม tie correction</p>';
  }
  var right = 'text-right tabular-nums';
  $('pairs-table').innerHTML = th(['คู่ที่เทียบ (A − B)', 'ผลต่างเฉลี่ย', 'A สูงกว่า', 'เท่ากัน', 'B สูงกว่า'], ['', right, right, right, right])
    + '<tbody>' + s.pairs.map(function (p) {
      var d = p.mean_diff;
      return '<tr class="border-b border-outline-variant last:border-0">'
        + td(escapeHtml(NAMES[p.a]) + ' − ' + escapeHtml(NAMES[p.b]))
        + td(d == null ? '—' : (d > 0 ? '+' : '') + fmt(d), right)
        + td(p.a_higher, right) + td(p.same, right) + td(p.b_higher, right) + '</tr>';
    }).join('') + '</tbody>';
}

function renderRatings(list, keys) {
  if (!list.length) { $('ratings-table').innerHTML = '<tbody><tr><td class="py-2 text-on-surface-variant">ยังไม่มีคะแนนในช่วงนี้</td></tr></tbody>'; return; }
  var center = 'text-center tabular-nums';
  $('ratings-table').innerHTML = th(['เวลา', 'ผู้ให้คะแนน', 'โมเดล', 'คำถาม'].concat(keys.map(function (k) { return escapeHtml(NAMES[k]); })),
                                    ['whitespace-nowrap', '', '', ''].concat(keys.map(function () { return 'text-center whitespace-nowrap'; })))
    + '<tbody>' + list.slice().reverse().map(function (r) {
      return '<tr data-rating-id="' + r.id + '" class="border-b border-outline-variant last:border-0 cursor-pointer hover:bg-secondary-container">'
        + td(escapeHtml(dateTime(r.created_at)), 'whitespace-nowrap') + td(escapeHtml(r.username || '—'))
        + td(escapeHtml(r.model), 'font-code-base text-code-base') + td('<div class="max-w-md truncate" title="' + escapeHtml(r.prompt) + '">' + escapeHtml(r.prompt) + '</div>')
        + keys.map(function (k) { return td(r.scores[k], center + ' font-semibold'); }).join('') + '</tr>';
    }).join('') + '</tbody>';
}

$('ratings-table').addEventListener('click', function (e) {
  var row = e.target.closest('[data-rating-id]');
  if (row) openDetail(Number(row.getAttribute('data-rating-id')));
});

// ---- one rating's saved answers ----
function openDetail(id) {
  api('/api/admin/ratings/' + id).then(function (d) {
    var r = d.rating;
    $('detail-title').textContent = r.prompt;
    $('detail-subtitle').textContent = dateTime(r.created_at) + ' · ' + (r.username || '—') + ' · ' + r.model + ' · เกณฑ์ v' + r.rubric_version;
    $('detail-body').innerHTML = data.keys.map(function (k) {
      var res = (r.results || {})[k] || {};
      var sources = (res.retrieved || []).map(function (x) { return (x.n ? '[' + x.n + '] ' : '') + escapeHtml(x.case_number) + ' (' + escapeHtml(x.year) + ')'; }).join(', ');
      return '<div class="rounded-xl border border-outline-variant flex flex-col min-h-0">'
        + '<div class="px-3 py-2 border-b border-outline-variant flex items-center justify-between gap-2">'
        + '<span class="font-semibold text-on-surface">' + escapeHtml(NAMES[k]) + '</span>'
        + '<span class="px-2 py-0.5 rounded bg-primary text-on-primary font-code-base text-code-base">' + r.scores[k] + '/5</span></div>'
        + (sources ? '<div class="px-3 py-2 border-b border-outline-variant font-code-base text-code-base text-on-surface-variant">แหล่งอ้างอิง: ' + sources + '</div>' : '')
        + '<div class="md-body p-3 overflow-y-auto max-h-[50vh] font-body-base text-body-base text-on-surface">' + renderMarkdown(res.response || '')
        + (res.cut_off ? '<p class="mt-3 font-code-base text-code-base text-tertiary">คำตอบนี้ยาวเกินเพดานของโมเดล ส่วนท้ายจึงถูกตัด</p>' : '') + '</div></div>';
    }).join('');
    $('detail-overlay').classList.remove('hidden');
    $('detail-overlay').classList.add('flex');
  }).catch(function (e) { alertInline(e.message); });
}

function alertInline(msg) { message('เปิดรายการไม่สำเร็จ: ' + escapeHtml(msg)); }
function closeDetail() { $('detail-overlay').classList.add('hidden'); $('detail-overlay').classList.remove('flex'); }
$('detail-close').addEventListener('click', closeDetail);
$('detail-overlay').addEventListener('click', function (e) { if (e.target === $('detail-overlay')) closeDetail(); });
document.addEventListener('keydown', function (e) { if (e.key === 'Escape') closeDetail(); });

// ---- LLM usage ----
function loadUsage() {
  api('/api/admin/usage?days=30').then(function (d) {
    var u = d.usage, n = function (v) { return Number(v || 0).toLocaleString('th-TH'); };
    var right = 'text-right tabular-nums';
    $('usage').innerHTML = '<div class="grid grid-cols-2 md:grid-cols-4 gap-3">'
      + tile('LLM calls', n(u.calls)) + tile('บัญชีที่ใช้งาน', n(u.active_users), 'จาก ' + n(u.users) + ' บัญชี')
      + tile('Prompt tokens', n(u.prompt_tokens)) + tile('Completion tokens', n(u.completion_tokens)) + '</div>'
      + '<div class="overflow-x-auto"><table class="w-full font-body-sm text-body-sm">'
      + th(['ส่วนที่เรียก (source)', 'calls', 'prompt tokens', 'completion tokens'], ['', right, right, right]) + '<tbody>'
      + (Object.keys(u.by_source).length ? '' : '<tr><td colspan="4" class="py-2 px-2 text-on-surface-variant">ยังไม่มีการเรียก LLM ในช่วงนี้</td></tr>')
      + Object.keys(u.by_source).map(function (src) {
        var b = u.by_source[src];
        return '<tr class="border-b border-outline-variant last:border-0">' + td(escapeHtml(src), 'font-code-base text-code-base')
          + td(n(b.calls), right) + td(n(b.prompt_tokens), right) + td(n(b.completion_tokens), right) + '</tr>';
      }).join('') + '</tbody></table></div>';
  }).catch(function (e) { $('usage').textContent = 'โหลดไม่สำเร็จ: ' + e.message; });
}

var resizeTimer = null;
window.addEventListener('resize', function () {
  clearTimeout(resizeTimer);
  resizeTimer = setTimeout(function () { if (data) renderMeanChart(data.summary, data.keys); }, 150);
});

// ---- start: admins only ----
api('/api/auth/me', { allow401: true }).then(function (d) {
  $('admin-user').textContent = d.user.username;
  if (!d.user.is_admin) {
    message('หน้านี้สำหรับผู้ดูแลระบบเท่านั้น — <a class="text-primary underline" href="/">กลับหน้าหลัก</a>');
    return;
  }
  load();
  loadUsage();
}).catch(function (e) {
  message(e.status === 401 ? 'กรุณา <a class="text-primary underline" href="/">เข้าสู่ระบบที่หน้าหลัก</a> ด้วยบัญชีผู้ดูแลระบบก่อน'
                           : 'โหลดไม่สำเร็จ: ' + escapeHtml(e.message));
});
