'use strict';

const $ = (id) => document.getElementById(id);
const errBox = $('err');

// ---------------------------------------------------------------- helpers

function fmtBytes(n) {
  if (n == null || Number.isNaN(Number(n))) return '—';
  n = Number(n);
  const u = ['B', 'KB', 'MB', 'GB', 'TB'];
  let i = 0;
  while (n >= 1024 && i < u.length - 1) { n /= 1024; i++; }
  return `${n.toFixed(i ? 1 : 0)} ${u[i]}`;
}

function fmtParams(n) {
  if (!n) return '—';
  if (n >= 1e12) return `${(n / 1e12).toFixed(2)}T`;
  if (n >= 1e9) return `${(n / 1e9).toFixed(2)}B`;
  if (n >= 1e6) return `${(n / 1e6).toFixed(1)}M`;
  if (n >= 1e3) return `${(n / 1e3).toFixed(1)}K`;
  return String(n);
}

const KIND_VI = { model: 'Model/Checkpoint', lora: 'LoRA', vae: 'VAE', 'text-encoder': 'Text Encoder' };
const BACKBONE_VI = { unet: 'UNet', dit: 'DiT / Transformer' };
const DTYPE_COLORS = {
  F32: '#4da3ff', F16: '#7ee2a8', BF16: '#c792ea', F64: '#2f6fb3',
  F8_E4M3: '#e8b339', F8_E5M2: '#f07178', F8_E8M0: '#b58d3c',
  I8: '#8b98a9', U8: '#8b98a9', I16: '#6d7b8d', I32: '#5b6b8d', I64: '#4d5c6d',
  BOOL: '#55606d', F4: '#d98b4a',
};
const DTYPE_FALLBACK = ['#7f8c8d', '#a1887f', '#90a4ae', '#bcaaa4', '#80cbc4'];

function dtypeColor(d, i = 0) {
  return DTYPE_COLORS[d] || DTYPE_FALLBACK[i % DTYPE_FALLBACK.length];
}

function esc(s) {
  return String(s ?? '').replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
}

function setErr(msg) { errBox.textContent = msg || ''; }

function busy(btn, on, label = 'Đang phân tích…') {
  if (on) { btn.dataset.orig = btn.textContent; btn.disabled = true; btn.innerHTML = `<span class="spinner"></span>${esc(label)}`; }
  else { btn.disabled = false; btn.textContent = btn.dataset.orig || btn.textContent; }
}

function copyBtn(text, label = 'Copy') {
  return `<button type="button" class="copy-btn" data-copy="${esc(text)}">${esc(label)}</button>`;
}

async function parseJsonResponse(r) {
  const text = await r.text();
  let j;
  try { j = text ? JSON.parse(text) : {}; } catch (e) { throw new Error(`Phản hồi không hợp lệ (HTTP ${r.status})`); }
  if (!j.ok) throw new Error(j.error || `HTTP ${r.status}`);
  return j;
}

async function api(url) {
  return parseJsonResponse(await fetch(url));
}

async function apiPost(url, body) {
  const r = await fetch(url, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });
  return parseJsonResponse(r);
}

// ---------------------------------------------------------------- global event wiring

let metaFull = new Map();
let metaSeq = 0;
const rawStore = new Map();
let rawSeq = 0;

function jsonDetails(label, obj) {
  const id = 'raw-' + (++rawSeq);
  rawStore.set(id, obj);
  return `<details class="lazy-json" data-raw="${id}"><summary>${esc(label)}</summary><pre class="json"></pre></details>`;
}

async function copyToClipboard(btn) {
  const text = btn.dataset.copy || '';
  let ok = false;
  try { await navigator.clipboard.writeText(text); ok = true; }
  catch (e) {
    try {
      const ta = document.createElement('textarea');
      ta.value = text; ta.style.position = 'fixed'; ta.style.opacity = '0';
      document.body.appendChild(ta); ta.select();
      ok = document.execCommand('copy');
      ta.remove();
    } catch (e2) { ok = false; }
  }
  if (!btn.dataset.label) btn.dataset.label = btn.textContent;
  btn.textContent = ok ? '✓ Đã copy' : '✗ Lỗi copy';
  clearTimeout(btn._t);
  btn._t = setTimeout(() => { btn.textContent = btn.dataset.label; }, 1400);
}

document.addEventListener('click', (e) => {
  const copyEl = e.target.closest('[data-copy]');
  if (copyEl) { copyToClipboard(copyEl); return; }
  const td = e.target.closest('td.meta-val.long');
  if (td) {
    if (td.classList.contains('open')) {
      td.classList.remove('open');
      if (td.dataset.short != null) td.textContent = td.dataset.short;
    } else {
      td.dataset.short = td.textContent;
      td.classList.add('open');
      const full = metaFull.get(Number(td.dataset.meta));
      if (full != null) td.textContent = full;
    }
  }
});

document.addEventListener('input', (e) => {
  const t = e.target;
  if (!t || t.id !== 'meta-filter') return;
  const table = $('meta-table');
  if (!table) return;
  const q = t.value.trim().toLowerCase();
  let shown = 0;
  table.querySelectorAll('tbody tr').forEach((tr) => {
    const hit = !q || (tr.dataset.search || '').includes(q);
    tr.style.display = hit ? '' : 'none';
    if (hit) shown++;
  });
  const c = $('meta-count');
  if (c) c.textContent = String(shown);
});

// `toggle` không bubble nhưng vẫn đi qua capture phase
document.addEventListener('toggle', (e) => {
  const d = e.target;
  if (!d || !d.classList || !d.classList.contains('lazy-json') || !d.open || d.dataset.loaded) return;
  const pre = d.querySelector('pre.json');
  const obj = rawStore.get(d.dataset.raw);
  if (!pre || obj === undefined) return;
  const text = JSON.stringify(obj, null, 2);
  pre.textContent = text;
  const btn = document.createElement('button');
  btn.type = 'button'; btn.className = 'copy-btn'; btn.textContent = 'Copy JSON'; btn.dataset.copy = text;
  d.insertBefore(btn, pre);
  d.dataset.loaded = '1';
}, true);

// ---------------------------------------------------------------- tabs

const TAB_PANES = [['tab-local', 'pane-local'], ['tab-remote', 'pane-remote'], ['tab-compare', 'pane-compare']];

function switchTab(tabId) { $(tabId).click(); }

for (const [tabId, paneId] of TAB_PANES) {
  $(tabId).addEventListener('click', () => {
    document.querySelectorAll('.tab').forEach((t) => { t.classList.remove('active'); t.setAttribute('aria-selected', 'false'); });
    $(tabId).classList.add('active');
    $(tabId).setAttribute('aria-selected', 'true');
    for (const [, pid] of TAB_PANES) $(pid).style.display = pid === paneId ? '' : 'none';
    if (tabId !== 'tab-local' && pickerTarget) cancelPick();
    setErr('');
  });
}

// ---------------------------------------------------------------- local browse

let currentDir = '';
let dirData = null;
let fileQuery = '';

function joinPath(base, name) {
  if (!base) return name;
  const sep = base.includes('/') && !base.includes('\\') ? '/' : '\\';
  return /[\\/]$/.test(base) ? base + name : base + sep + name;
}

function renderFileList() {
  const list = $('file-list');
  list.innerHTML = '';
  if (!dirData) return;
  if (dirData.parent) {
    const up = document.createElement('div');
    up.className = 'item dir';
    up.textContent = '⬆ ..';
    up.onclick = () => browse(dirData.parent);
    list.appendChild(up);
  }
  for (const d of dirData.dirs || []) {
    const el = document.createElement('div');
    el.className = 'item dir';
    el.textContent = `📁 ${d}`;
    el.onclick = () => browse(joinPath(dirData.dir, d));
    list.appendChild(el);
  }
  const sort = $('file-sort').value;
  let files = (dirData.files || []).slice();
  const q = fileQuery.trim().toLowerCase();
  if (q) files = files.filter((f) => f.name.toLowerCase().includes(q));
  if (sort === 'size') files.sort((a, b) => b.size - a.size);
  else if (sort === 'mtime') files.sort((a, b) => (b.mtime || 0) - (a.mtime || 0));
  for (const f of files) {
    const el = document.createElement('div');
    el.className = 'item';
    el.innerHTML = `<span>📄 ${esc(f.name)}</span><span class="sz">${fmtBytes(f.size)}</span>`;
    el.onclick = () => {
      if (pickerTarget) {
        $('cmp-' + pickerTarget.toLowerCase()).value = f.path;
        cancelPick();
        switchTab('tab-compare');
        return;
      }
      analyzeLocal(f.path, el);
    };
    list.appendChild(el);
  }
  if (!(dirData.dirs || []).length && !files.length) {
    const hint = document.createElement('div');
    hint.className = 'hint';
    hint.textContent = q ? 'Không có file nào khớp bộ lọc.' : 'Thư mục không có file .safetensors nào.';
    list.appendChild(hint);
  }
}

async function browse(dir) {
  try {
    const j = await api(`/api/browse?dir=${encodeURIComponent(dir || '')}`);
    dirData = j;
    currentDir = j.dir;
    $('browse-dir').value = j.dir;
    renderCrumbs(j.dir);
    if (fileQuery) { fileQuery = ''; $('file-filter').value = ''; }
    renderFileList();
  } catch (e) { setErr(e.message); }
}

function renderCrumbs(dir) {
  const c = $('crumbs');
  c.innerHTML = '';
  if (!dir) return;
  if (/^[A-Za-z]:/.test(dir)) {
    const parts = dir.split('\\').filter((p) => p !== '');
    let acc = '';
    parts.forEach((p, i) => {
      if (i) c.appendChild(document.createTextNode('\\'));
      acc = i === 0 ? `${p}\\` : acc.replace(/\\$/, '') + '\\' + p;
      const a = document.createElement('a');
      a.textContent = p;
      const target = acc;
      a.onclick = () => browse(target);
      c.appendChild(a);
    });
  } else {
    const root = document.createElement('a');
    root.textContent = '/';
    root.onclick = () => browse('/');
    c.appendChild(root);
    let acc = '';
    for (const p of dir.split('/').filter(Boolean)) {
      acc += '/' + p;
      const sep = document.createElement('span');
      sep.textContent = '/';
      c.appendChild(sep);
      const a = document.createElement('a');
      a.textContent = p;
      const target = acc;
      a.onclick = () => browse(target);
      c.appendChild(a);
    }
  }
}

$('btn-browse').onclick = () => browse($('browse-dir').value.trim() || currentDir);
$('browse-dir').addEventListener('keydown', (e) => { if (e.key === 'Enter') browse($('browse-dir').value.trim()); });
$('file-filter').addEventListener('input', (e) => { fileQuery = e.target.value; renderFileList(); });
$('file-sort').addEventListener('change', renderFileList);

// ---------------------------------------------------------------- analyze

let reqSeq = 0; // tăng mỗi lần phân tích — bỏ qua response cũ về muộn

function maybeScrollResult() {
  if (window.matchMedia && window.matchMedia('(max-width: 900px)').matches) {
    const el = $('result');
    if (el && el.scrollIntoView) el.scrollIntoView({ behavior: 'smooth', block: 'start' });
  }
}

async function fetchHash(path, seq) {
  const box = $('sha-box');
  if (!box) return;
  box.innerHTML = '<span class="spinner"></span><span class="hint" style="margin:0">đang tính SHA256 (đọc toàn bộ file)…</span>';
  try {
    const j = await api(`/api/hash?path=${encodeURIComponent(path)}`);
    if (seq !== reqSeq) return;
    const b = $('sha-box');
    if (b) b.innerHTML = `<code class="sha">${esc(j.sha256)}</code>${copyBtn(j.sha256)}${j.cached ? ' <span class="badge">cache</span>' : ''}`;
  } catch (e) {
    if (seq !== reqSeq) return;
    const b = $('sha-box');
    if (b) b.innerHTML = `<span class="hint" style="margin:0">Không tính được SHA256: ${esc(e.message)}</span>`;
  }
}

async function analyzeLocal(path, el, withHash = false) {
  document.querySelectorAll('.item.active').forEach((x) => x.classList.remove('active'));
  if (el) el.classList.add('active');
  setErr('');
  const my = ++reqSeq;
  showLoading(`Đang đọc header của <b>${esc(path.split(/[\\/]/).pop())}</b>…`);
  try {
    const j = await api(`/api/analyze?path=${encodeURIComponent(path)}&hash=${withHash ? 1 : 0}`);
    if (my !== reqSeq) return;
    renderResult(j, my);
  } catch (e) {
    if (my !== reqSeq) return;
    setErr(e.message); showEmpty();
  }
}

$('btn-analyze-path').onclick = () => {
  const p = $('local-path').value.trim();
  if (p) analyzeLocal(p);
};
$('local-path').addEventListener('keydown', (e) => { if (e.key === 'Enter') $('btn-analyze-path').click(); });

// ---------------------------------------------------------------- civitai

function civToken() {
  const t = $('civ-token').value.trim();
  try { localStorage.setItem('civ-token', t); } catch (e) { /* private mode */ }
  return t;
}

$('btn-resolve').onclick = resolveUrl;
$('civ-url').addEventListener('keydown', (e) => { if (e.key === 'Enter') resolveUrl(); });

function resolveApiUrl(url, token) {
  return `/api/resolve?url=${encodeURIComponent(url)}${token ? `&token=${encodeURIComponent(token)}` : ''}`;
}

async function resolveUrl() {
  const url = $('civ-url').value.trim();
  if (!url) return;
  setErr('');
  const out = $('resolve-out');
  out.innerHTML = '<div class="hint"><span class="spinner"></span>Đang truy vấn CivitAI…</div>';
  const btn = $('btn-resolve');
  busy(btn, true, 'Đang xem…');
  try {
    const j = await api(resolveApiUrl(url, civToken()));
    if (j.type === 'file') {
      out.innerHTML = '';
      probeRemote(j.url, j.name);
    } else {
      renderModelPicker(j);
    }
  } catch (e) { out.innerHTML = ''; setErr(e.message); }
  finally { busy(btn, false); }
}

function isSafetensorsFile(f) {
  return (f.name || '').toLowerCase().endsWith('.safetensors');
}

function renderModelPicker(model) {
  const out = $('resolve-out');
  out.innerHTML = `<div class="hint" style="margin-top:10px"><b>${esc(model.name)}</b> — chọn file để probe header:</div>`;
  const vers = model.versions || [];
  if (!vers.length) { out.innerHTML += '<div class="error">Model không có version/file nào.</div>'; return; }
  for (const v of vers) {
    const box = document.createElement('div');
    box.className = 'version';
    const head = document.createElement('div');
    head.className = 'vhead';
    head.innerHTML = `<span>${esc(v.name || `version ${v.id}`)}</span><span class="bm">${esc(v.baseModel || '')}</span>`;
    box.appendChild(head);
    const fl = document.createElement('div');
    fl.className = 'filepick';
    for (const f of v.files || []) {
      const el = document.createElement('div');
      el.className = 'item';
      const isSt = isSafetensorsFile(f);
      const typeBadge = f.type && f.type !== 'Model' ? ` <span class="badge">${esc(f.type)}</span>` : '';
      el.innerHTML = `<span><span class="fname">${esc(f.name || `file #${f.id}`)}</span>${f.primary ? ' ⭐' : ''}${typeBadge}${isSt ? '' : ' <span class="badge warn">không phải .safetensors</span>'}</span><span class="sz">${fmtBytes((f.sizeKB || 0) * 1024)}</span>`;
      el.onclick = () => probeRemote(f.downloadUrl, f.name);
      fl.appendChild(el);
    }
    box.appendChild(fl);
    out.appendChild(box);
  }
  // preselect theo modelVersionId trong URL nếu có
  if (model.preselected_version) {
    const v = vers.find((x) => x.id === model.preselected_version);
    const files = (v && v.files) || [];
    const f = files.find((x) => isSt(x) && x.primary) || files.find(isSt);
    if (f && f.downloadUrl) probeRemote(f.downloadUrl, f.name);
  }
}

async function probeRemote(url, name) {
  if (!url) return;
  setErr('');
  const my = ++reqSeq;
  showLoading(`Đang đọc header từ xa: <b>${esc(name || url)}</b><br><span style="font-size:12px">chỉ vài chục KB đầu, không tải file</span>`);
  try {
    const j = await apiPost('/api/analyze-remote', { url, token: civToken() });
    if (my !== reqSeq) return;
    j.name = name || j.name;
    renderResult(j, my);
  } catch (e) {
    if (my !== reqSeq) return;
    setErr(e.message); showEmpty();
  }
}

// ---------------------------------------------------------------- compare

let pickerTarget = null; // 'A' | 'B' | null — ô đang chờ chọn file từ danh sách duyệt

function startPick(slot) {
  pickerTarget = slot;
  $('picker-slot').textContent = slot;
  $('picker-banner').style.display = '';
  switchTab('tab-local');
}

function cancelPick() {
  pickerTarget = null;
  $('picker-banner').style.display = 'none';
}

$('btn-cmp-a').onclick = () => startPick('A');
$('btn-cmp-b').onclick = () => startPick('B');
$('picker-cancel').onclick = cancelPick;
$('btn-swap').onclick = () => {
  const a = $('cmp-a').value;
  $('cmp-a').value = $('cmp-b').value;
  $('cmp-b').value = a;
};
$('btn-compare').onclick = runCompare;
for (const id of ['cmp-a', 'cmp-b']) {
  $(id).addEventListener('keydown', (e) => { if (e.key === 'Enter') runCompare(); });
}

/** Nạp một ô so sánh: nhận đường dẫn local hoặc URL CivitAI (trang model → tự chọn file chính). */
async function loadSlot(value) {
  value = value.trim();
  if (!value) throw new Error('Ô so sánh để trống');
  if (!/^https?:\/\//i.test(value)) {
    return api(`/api/analyze?path=${encodeURIComponent(value)}&hash=0`);
  }
  const j = await api(resolveApiUrl(value, civToken()));
  let url = j.url;
  let name = j.name;
  if (j.type === 'model') {
    const vers = j.versions || [];
    const v = vers.find((x) => x.id === j.preselected_version) || vers[0];
    const files = (v && v.files) || [];
    const f = files.find((x) => isSafetensorsFile(x) && x.primary) || files.find(isSafetensorsFile) || files[0];
    if (!f || !f.downloadUrl) throw new Error(`Model "${j.name}" không có file nào để phân tích`);
    url = f.downloadUrl;
    name = `${j.name} — ${f.name}`;
  }
  const r = await apiPost('/api/analyze-remote', { url, token: civToken() });
  r.name = name;
  return r;
}

async function runCompare() {
  const va = $('cmp-a').value.trim();
  const vb = $('cmp-b').value.trim();
  if (!va || !vb) { setErr('Cần điền cả Model A và Model B (đường dẫn local hoặc URL CivitAI).'); return; }
  setErr('');
  const btn = $('btn-compare');
  const my = ++reqSeq;
  busy(btn, true, 'Đang phân tích…');
  showLoading('Đang phân tích cả hai model…');
  try {
    const [a, b] = await Promise.all([loadSlot(va), loadSlot(vb)]);
    if (my !== reqSeq) return;
    renderCompare(a, b);
  } catch (e) {
    if (my !== reqSeq) return;
    setErr(e.message); showEmpty();
  }
  finally { busy(btn, false); }
}

function renderCompare(a, b) {
  $('result-empty').style.display = 'none';
  const box = $('result-body');
  box.style.display = '';
  if (!a.ok || !b.ok) {
    const who = !a.ok ? 'A' : 'B';
    const r = !a.ok ? a : b;
    box.innerHTML = `<div class="error">Model ${who} phân tích thất bại: ${esc(r.error)}</div>`;
    return;
  }
  const pick = (r, ...keys) => {
    const m = r.metadata || {};
    for (const k of keys) {
      const v = m[k];
      if (v != null && v !== '') return String(v);
    }
    return '—';
  };
  const rows = [
    ['Nguồn', (r) => (r.source === 'remote' ? '🌐 CivitAI' : '💾 Local')],
    ['Kích thước', (r) => fmtBytes(r.size)],
    ['Loại', (r) => KIND_VI[(r.arch || {}).kind] || '—'],
    ['Kiến trúc', (r) => {
      const ar = r.arch || {};
      return ar.family && ar.family !== 'unknown' ? `${ar.display} (${Math.round((ar.confidence || 0) * 100)}%)` : 'Unknown';
    }],
    ['Backbone', (r) => (r.backbone ? (BACKBONE_VI[r.backbone] || r.backbone) : '—')],
    ['Thành phần', (r) => compBrief(r)],
    ['Variant', (r) => (r.arch || {}).variant || '—'],
    ['Dtype chính', (r) => r.dominant_dtype || '—'],
    ['Phân bố dtype', (r) => Object.entries(r.dtypes || {}).sort((x, y) => y[1] - x[1]).map(([d, n]) => `${d}×${n}`).join(', ') || '—'],
    ['Tensors', (r) => (r.tensors || 0).toLocaleString('vi')],
    ['Tham số', (r) => fmtParams(r.params)],
    ['Quant', (r) => {
      const q = r.quant || {};
      return q.scheme ? `${q.scheme}${q.format ? ' · ' + q.format : ''}` : 'không';
    }],
    ['Base model (meta)', (r) => pick(r, 'ss_base_model_version', 'modelspec.architecture')],
    ['Title (meta)', (r) => pick(r, 'modelspec.title', 'ss_output_name')],
    ['Resolution', (r) => pick(r, 'modelspec.resolution', 'ss_resolution')],
    ['Prediction type', (r) => pick(r, 'modelspec.prediction_type')],
    ['Train steps', (r) => pick(r, 'ss_max_train_steps', 'ss_training_steps')],
    ['Network dim (LoRA)', (r) => pick(r, 'ss_network_dim')],
    ['Metadata', (r) => (r.metadata_present ? `${Object.keys(r.metadata || {}).length} khóa` : 'không')],
    ['Cờ', (r) => (r.flags || []).join(', ') || '—'],
  ];
  let diffCount = 0;
  let html = '<div class="cmp-wrap"><table class="cmp"><thead><tr><th></th><th>A</th><th>B</th></tr></thead><tbody>';
  for (const [label, fn] of rows) {
    let va2, vb2;
    try { va2 = String(fn(a)); } catch { va2 = '?'; }
    try { vb2 = String(fn(b)); } catch { vb2 = '?'; }
    const diff = va2 !== vb2;
    if (diff) diffCount++;
    html += `<tr><td>${esc(label)}</td><td class="${diff ? 'diff' : ''}">${esc(va2)}</td><td class="${diff ? 'diff' : ''}">${esc(vb2)}</td></tr>`;
  }
  html += '</tbody></table></div>';
  rawStore.clear();
  box.innerHTML = `
    <h2 style="margin:0 0 4px;font-size:16px">⚖️ So sánh model</h2>
    <div style="color:var(--muted);font-size:12px;word-break:break-all">
      A: ${esc(a.name || '')} — ${esc(a.path || '')}<br>B: ${esc(b.name || '')} — ${esc(b.path || '')}
    </div>
    <div style="margin-top:8px"><span class="badge ${diffCount ? 'warn' : 'arch'}">${diffCount
      ? `${diffCount} dòng khác biệt (tô vàng)`
      : '✓ Hai model giống hệt nhau trên mọi tiêu chí'}</span></div>
    ${html}
    <div class="section">
      ${jsonDetails('JSON thô A', a)}
      ${jsonDetails('JSON thô B', b)}
    </div>`;
  maybeScrollResult();
}

// ---------------------------------------------------------------- render result

function showLoading(html) {
  $('result-empty').style.display = 'none';
  const b = $('result-body');
  b.style.display = '';
  b.innerHTML = `<div style="padding:40px 0;text-align:center;color:var(--muted)"><span class="spinner"></span>${html}</div>`;
}

function showEmpty() {
  $('result-body').style.display = 'none';
  $('result-empty').style.display = '';
}

const COMP_ROLE_VI = { diffusion: 'Diffusion', 'text-encoder': 'Text Encoder', vae: 'VAE', other: 'Khác' };

function compRoleLabel(c) {
  const id = c.id || '';
  if (c.component === 'text-encoder') {
    const m = /^te(\d+)$/.exec(id);
    return m ? `Text Encoder ${m[1]}` : 'Text Encoder';
  }
  if (id === 'audio-vae') return 'Audio VAE';
  return COMP_ROLE_VI[c.component] || c.component || '';
}

function compBrief(r) {
  return (r.components || []).map((c) => `${c.name}: ${fmtParams(c.params)}`).join(' · ') || '—';
}

function renderComponents(comps) {
  const total = comps.reduce((s, c) => s + (c.params || 0), 0) || 1;
  const maxP = Math.max(...comps.map((c) => c.params || 0)) || 1;
  const cards = comps.map((c) => {
    const dts = Object.entries(c.dtypes || {}).sort((x, y) => y[1] - x[1]);
    const dtHtml = dts.length
      ? `<span class="comp-dtypes">${dts.map(([d, n]) => `<span class="tag">${esc(d)}${dts.length > 1 ? ` ×${n}` : ''}</span>`).join('')}</span>`
      : '';
    const parts = c.parts || [];
    const maxPart = Math.max(...parts.map((p) => p.params || 0)) || 1;
    const cp = c.params || 1;
    const partsHtml = parts.length ? `<div class="comp-parts"><div class="comp-parts-h">Module con (${parts.length})</div>` +
      parts.map((p) => `
        <div class="part-row" title="${esc(p.name)} — ${fmtParams(p.params)} (${(p.params / cp * 100).toFixed(1)}% của thành phần)">
          <span class="part-name">${esc(p.name)}${p.count && p.count > 1 ? `<b class="part-count">×${p.count}</b>` : ''}</span>
          <span class="part-bar"><span style="width:${(p.params / maxPart * 100).toFixed(1)}%"></span></span>
          <span class="part-stat">${(p.tensors || 0).toLocaleString('vi')} t · ${fmtParams(p.params)}</span>
        </div>`).join('') + `</div>` : '';
    return `<div class="comp-card">
        <div class="comp-head">
          <span class="comp-role">${esc(compRoleLabel(c))}</span>
          <span class="comp-name">${esc(c.name || c.id || '')}</span>
          <span class="comp-stat">${(c.tensors || 0).toLocaleString('vi')} tensor · ${fmtParams(c.params)} · ${(c.params / total * 100).toFixed(1)}%</span>
        </div>
        <div class="comp-bar" title="${esc(c.name)}: ${fmtParams(c.params)}"><span style="width:${(c.params / maxP * 100).toFixed(1)}%"></span></div>
        ${(c.detail || dtHtml) ? `<div class="comp-meta">${c.detail ? `<span>${esc(c.detail)}</span>` : ''}${dtHtml}</div>` : ''}
        ${partsHtml}
      </div>`;
  }).join('');
  return `<div class="section"><h3>Thành phần trong file (${comps.length})</h3>${cards}</div>`;
}

function renderMetaTable(meta) {
  const entries = Object.entries(meta).filter(([k]) => k !== '__title__');
  if (!entries.length) return '<div class="hint">Không có metadata.</div>';
  metaFull = new Map();
  metaSeq = 0;
  const rows = entries.map(([k, v]) => {
    const raw = typeof v === 'string' ? v : JSON.stringify(v);
    const str = raw == null ? '' : String(raw);
    const long = str.length > 300;
    let attrs = ' class="meta-val"';
    let shown = str;
    if (long) {
      const id = ++metaSeq;
      metaFull.set(id, str);
      shown = str.slice(0, 300) + '…';
      attrs = ` class="meta-val long" data-meta="${id}" title="Nhấp để mở rộng / thu gọn"`;
    }
    return `<tr data-search="${esc((k + ' ' + str.slice(0, 4000)).toLowerCase())}"><td>${esc(k)}</td><td${attrs}>${esc(shown)}</td></tr>`;
  }).join('');
  return `<input type="text" id="meta-filter" class="meta-filter" placeholder="Lọc metadata (${entries.length} khóa)…" spellcheck="false" autocomplete="off">
    <div class="hint" style="margin:0 0 6px">Hiển thị <span id="meta-count">${entries.length}</span>/${entries.length} khóa · nhấp giá trị dài để mở rộng</div>
    <table class="meta" id="meta-table"><tbody>${rows}</tbody></table>`;
}

function renderResult(r, seq) {
  $('result-empty').style.display = 'none';
  const b = $('result-body');
  b.style.display = '';
  if (!r.ok) {
    b.innerHTML = `<div class="error">Phân tích thất bại: ${esc(r.error)}</div>`;
    return;
  }

  const arch = r.arch || {};
  const quant = r.quant || {};
  const meta = r.metadata || {};

  // badges
  const badges = [];
  badges.push(`<span class="badge kind">${esc(KIND_VI[arch.kind] || arch.kind || '?')}</span>`);
  if (arch.family && arch.family !== 'unknown') {
    badges.push(`<span class="badge arch">🧬 ${esc(arch.display)} · tin cậy ${Math.round((arch.confidence || 0) * 100)}%</span>`);
  }
  if (r.backbone) badges.push(`<span class="badge arch">🦴 ${esc(BACKBONE_VI[r.backbone] || r.backbone)}</span>`);
  if (arch.variant) badges.push(`<span class="badge">${esc(arch.variant)}</span>`);
  if (r.dominant_dtype) badges.push(`<span class="badge">${esc(r.dominant_dtype)}</span>`);
  if (quant.scheme) badges.push(`<span class="badge warn">quant: ${esc(quant.format || quant.scheme)}</span>`);
  if (r.cached) badges.push('<span class="badge">cache</span>');
  badges.push(`<span class="badge">${r.source === 'remote' ? '🌐 remote peek' : '💾 local'}</span>`);

  // dtype bar
  const dt = Object.entries(r.dtypes || {}).sort((x, y) => y[1] - x[1]);
  const totalT = dt.reduce((s, [, n]) => s + n, 0) || 1;
  let bar = '<div class="dtype-bar">';
  dt.forEach(([d, n], i) => {
    bar += `<div style="width:${(n / totalT * 100).toFixed(2)}%;background:${dtypeColor(d, i)}" title="${esc(d)}: ${n}"></div>`;
  });
  bar += '</div><div class="legend">';
  dt.forEach(([d, n], i) => {
    bar += `<span><i style="background:${dtypeColor(d, i)}"></i>${esc(d)} × ${n}</span>`;
  });
  bar += '</div>';

  // top tags từ ss_tag_frequency (dạng {"dir/file.txt": {"tag": count}})
  let tagsHtml = '';
  const tgf = meta.ss_tag_frequency;
  if (tgf && typeof tgf === 'object') {
    const counter = {};
    for (const perFile of Object.values(tgf)) {
      if (perFile && typeof perFile === 'object') {
        for (const [tag, n] of Object.entries(perFile)) counter[tag] = (counter[tag] || 0) + (Number(n) || 0);
      }
    }
    const top = Object.entries(counter).sort((x, y) => y[1] - x[1]).slice(0, 40);
    if (top.length) {
      tagsHtml = `<div class="section"><h3>Tag phổ biến (ss_tag_frequency)</h3><div class="tags">` +
        top.map(([t, n]) => `<span class="tag">${esc(t)} · ${n}</span>`).join('') + '</div></div>';
    }
  }

  const flags = (r.flags || []).map((f) => `<span class="badge warn">⚑ ${esc(f)}</span>`).join(' ');

  // thành phần (components): diffusion / text-encoder / vae — tên kiến trúc + module con
  const comps = r.components || [];
  const compHtml = comps.length ? renderComponents(comps) : '';

  const metaHtml = r.metadata_present
    ? `<div class="section"><h3>Metadata (${esc(r.container || 'safetensors')})</h3>${renderMetaTable(meta)}</div>` : '';

  let shaHtml = '';
  if (r.source === 'local' || r.sha256) {
    const inner = r.sha256
      ? `<code class="sha">${esc(r.sha256)}</code>${copyBtn(r.sha256)}`
      : '<span class="spinner"></span><span class="hint" style="margin:0">đang tính SHA256 (đọc toàn bộ file)…</span>';
    shaHtml = `<div class="section" id="sha-section"><h3>SHA256</h3><div id="sha-box">${inner}</div></div>`;
  }

  rawStore.clear();
  b.innerHTML = `
    <h2 style="margin:0 0 4px;font-size:17px;word-break:break-word">${esc(r.name || 'model')}</h2>
    <div style="color:var(--muted);font-size:12px;word-break:break-all">${esc(r.path || '')}${r.path ? copyBtn(r.path, 'Copy path') : ''}</div>
    <div style="margin-top:10px">${badges.join('')} ${flags}</div>

    <div class="cards">
      <div class="card"><div class="k">Kích thước</div><div class="v">${fmtBytes(r.size)}</div></div>
      <div class="card"><div class="k">Tensors</div><div class="v">${(r.tensors || 0).toLocaleString('vi')}</div></div>
      <div class="card"><div class="k">Tham số</div><div class="v">${fmtParams(r.params)}</div></div>
      <div class="card"><div class="k">Dtype chính</div><div class="v">${esc(r.dominant_dtype || '—')}</div></div>
      <div class="card"><div class="k">Kiến trúc</div><div class="v" style="font-size:14px">${esc(arch.display || 'Unknown')}</div></div>
      <div class="card"><div class="k">Metadata</div><div class="v">${r.metadata_present ? 'có' : 'không'}</div></div>
    </div>

    ${compHtml}

    <div class="section"><h3>Phân bố dtype</h3>${bar}</div>

    ${arch.matched_markers && arch.matched_markers.length
      ? `<div class="section"><h3>Marker khớp</h3><div class="tags">${arch.matched_markers.map((m) => `<span class="tag">${esc(m)}</span>`).join('')}</div></div>` : ''}

    ${metaHtml}

    ${tagsHtml}

    ${shaHtml}

    <div class="section">
      ${jsonDetails('JSON thô (probe result)', r)}
    </div>`;

  if (r.source === 'local' && !r.sha256 && r.path) fetchHash(r.path, seq);
  maybeScrollResult();
}

// ---------------------------------------------------------------- init
// Hỗ trợ mở thẳng từ Windows context menu: http://127.0.0.1:8777/?path=... hoặc ?url=...
(async function init() {
  try { $('civ-token').value = localStorage.getItem('civ-token') || ''; } catch (e) { /* ignore */ }
  try {
    const cfg = await api('/api/config');
    if (cfg.version) $('app-version').textContent = `v${cfg.version}`;
    if (cfg.default_dir) $('browse-dir').placeholder = `Mặc định: ${cfg.default_dir}`;
  } catch (e) { /* server cũ không có /api/config — bỏ qua */ }
  const qs = new URLSearchParams(location.search);
  const p = qs.get('path');
  const u = qs.get('url');
  if (p) {
    switchTab('tab-local');
    $('local-path').value = p;
    let parent = p.replace(/[\\/][^\\/]*$/, '');
    if (/^[A-Za-z]:$/.test(parent)) parent += '\\';
    if (parent && parent !== p) browse(parent);
    analyzeLocal(p, null, false); // SHA256 tự tính nền sau khi kết quả hiện ra
  } else if (u) {
    switchTab('tab-remote');
    $('civ-url').value = u;
    resolveUrl();
  } else {
    browse('');
  }
})();
