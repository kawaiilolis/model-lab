'use strict';

const $ = (id) => document.getElementById(id);
const errBox = $('err');

// ---------------------------------------------------------------- helpers

function fmtBytes(n) {
  if (n == null) return '—';
  const u = ['B', 'KB', 'MB', 'GB'];
  let i = 0;
  while (n >= 1024 && i < u.length - 1) { n /= 1024; i++; }
  return `${n.toFixed(i ? 1 : 0)} ${u[i]}`;
}

function fmtParams(n) {
  if (!n) return '—';
  if (n >= 1e9) return `${(n / 1e9).toFixed(2)}B`;
  if (n >= 1e6) return `${(n / 1e6).toFixed(1)}M`;
  if (n >= 1e3) return `${(n / 1e3).toFixed(1)}K`;
  return String(n);
}

const KIND_VI = { model: 'Model/Checkpoint', lora: 'LoRA', vae: 'VAE', 'text-encoder': 'Text Encoder' };
const BACKBONE_VI = { unet: 'UNet', dit: 'DiT / Transformer' };
const DTYPE_COLORS = { F32: '#4da3ff', F16: '#7ee2a8', BF16: '#c792ea', F8_E4M3: '#e8b339', F8_E5M2: '#f07178', I8: '#8b98a9', U8: '#8b98a9' };

function esc(s) {
  return String(s ?? '').replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
}

function setErr(msg) { errBox.textContent = msg || ''; }

function busy(btn, on, label = 'Đang phân tích…') {
  if (on) { btn.dataset.orig = btn.textContent; btn.disabled = true; btn.innerHTML = `<span class="spinner"></span>${label}`; }
  else { btn.disabled = false; btn.textContent = btn.dataset.orig || btn.textContent; }
}

async function api(url) {
  const r = await fetch(url);
  const j = await r.json();
  if (!j.ok) throw new Error(j.error || `HTTP ${r.status}`);
  return j;
}

async function apiPost(url, body) {
  const r = await fetch(url, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });
  const j = await r.json();
  if (!j.ok) throw new Error(j.error || `HTTP ${r.status}`);
  return j;
}

// ---------------------------------------------------------------- tabs

const TAB_PANES = [['tab-local', 'pane-local'], ['tab-remote', 'pane-remote'], ['tab-compare', 'pane-compare']];

function switchTab(tabId) { $(tabId).click(); }

for (const [tabId, paneId] of TAB_PANES) {
  $(tabId).addEventListener('click', () => {
    document.querySelectorAll('.tab').forEach((t) => t.classList.remove('active'));
    $(tabId).classList.add('active');
    for (const [, pid] of TAB_PANES) $(pid).style.display = pid === paneId ? '' : 'none';
    setErr('');
  });
}

// ---------------------------------------------------------------- local browse

let currentDir = '';

async function browse(dir) {
  try {
    const j = await api(`/api/browse?dir=${encodeURIComponent(dir)}`);
    currentDir = j.dir;
    $('browse-dir').value = j.dir;
    renderCrumbs(j.dir, j.parent);
    const list = $('file-list');
    list.innerHTML = '';
    if (j.parent) {
      const up = document.createElement('div');
      up.className = 'item dir';
      up.textContent = '⬆ ..';
      up.onclick = () => browse(j.parent);
      list.appendChild(up);
    }
    for (const d of j.dirs) {
      const el = document.createElement('div');
      el.className = 'item dir';
      el.textContent = `📁 ${d}`;
      el.onclick = () => browse(`${j.dir}\\${d}`);
      list.appendChild(el);
    }
    for (const f of j.files) {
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
    if (!j.dirs.length && !j.files.length) list.innerHTML = '<div class="hint">Thư mục không có file .safetensors nào.</div>';
    setErr('');
  } catch (e) { setErr(e.message); }
}

function renderCrumbs(dir, parent) {
  const parts = dir.split('\\');
  const c = $('crumbs');
  c.innerHTML = '';
  parts.forEach((p, i) => {
    if (i) c.appendChild(document.createTextNode('\\'));
    const a = document.createElement('a');
    a.textContent = p;
    a.onclick = () => browse(parts.slice(0, i + 1).join('\\'));
    c.appendChild(a);
  });
}

$('btn-browse').onclick = () => browse($('browse-dir').value.trim() || currentDir);
$('browse-dir').addEventListener('keydown', (e) => { if (e.key === 'Enter') browse($('browse-dir').value.trim()); });

// ---------------------------------------------------------------- analyze

async function analyzeLocal(path, el, withHash = true) {
  document.querySelectorAll('.item.active').forEach((x) => x.classList.remove('active'));
  if (el) el.classList.add('active');
  setErr('');
  showLoading(`Đang đọc header của <b>${esc(path.split('\\').pop())}</b>…`);
  try {
    const j = await api(`/api/analyze?path=${encodeURIComponent(path)}&hash=${withHash ? 1 : 0}`);
    renderResult(j);
  } catch (e) { setErr(e.message); showEmpty(); }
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

async function resolveUrl() {
  const url = $('civ-url').value.trim();
  if (!url) return;
  setErr('');
  const out = $('resolve-out');
  out.innerHTML = '<div class="hint"><span class="spinner"></span>Đang truy vấn CivitAI…</div>';
  try {
    const j = await api(`/api/resolve?url=${encodeURIComponent(url)}`);
    if (j.type === 'file') {
      out.innerHTML = '';
      probeRemote(j.url, j.name);
    } else {
      renderModelPicker(j);
    }
  } catch (e) { out.innerHTML = ''; setErr(e.message); }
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
      const isSt = (f.name || '').toLowerCase().endsWith('.safetensors');
      el.innerHTML = `<span><span class="fname">${esc(f.name || `file #${f.id}`)}</span>${f.primary ? ' ⭐' : ''}${isSt ? '' : ' <span class="badge warn">không phải .safetensors</span>'}</span><span class="sz">${fmtBytes((f.sizeKB || 0) * 1024)}</span>`;
      el.onclick = () => probeRemote(f.downloadUrl, f.name);
      fl.appendChild(el);
    }
    box.appendChild(fl);
    out.appendChild(box);
  }
  // preselect theo modelVersionId trong URL nếu có
  if (model.preselected_version) {
    const idx = vers.findIndex((v) => v.id === model.preselected_version);
    if (idx >= 0) {
      const first = vers[idx].files && vers[idx].files[0];
      if (first && first.downloadUrl) probeRemote(first.downloadUrl, first.name);
    }
  }
}

async function probeRemote(url, name) {
  if (!url) return;
  setErr('');
  showLoading(`Đang đọc header từ xa: <b>${esc(name || url)}</b><br><span style="font-size:12px">chỉ vài chục KB đầu, không tải file</span>`);
  try {
    const j = await apiPost('/api/analyze-remote', { url, token: civToken() });
    j.name = name || j.name;
    renderResult(j);
  } catch (e) { setErr(e.message); showEmpty(); }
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
  const j = await api(`/api/resolve?url=${encodeURIComponent(value)}`);
  let url = j.url;
  let name = j.name;
  if (j.type === 'model') {
    const vers = j.versions || [];
    const v = vers.find((x) => x.id === j.preselected_version) || vers[0];
    const files = (v && v.files) || [];
    const isSt = (f) => (f.name || '').toLowerCase().endsWith('.safetensors');
    const f = files.find((x) => isSt(x) && x.primary) || files.find(isSt) || files[0];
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
  busy(btn, true, 'Đang phân tích…');
  showLoading('Đang phân tích cả hai model…');
  try {
    const [a, b] = await Promise.all([loadSlot(va), loadSlot(vb)]);
    renderCompare(a, b);
  } catch (e) { setErr(e.message); showEmpty(); }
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
    ['Thành phần', (r) => (r.components || []).map((c) => `${c.name}: ${fmtParams(c.params)}`).join(' · ') || '—'],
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
  let html = '<table class="cmp"><thead><tr><th></th><th>A</th><th>B</th></tr></thead><tbody>';
  for (const [label, fn] of rows) {
    let va2, vb2;
    try { va2 = String(fn(a)); } catch { va2 = '?'; }
    try { vb2 = String(fn(b)); } catch { vb2 = '?'; }
    const diff = va2 !== vb2;
    if (diff) diffCount++;
    html += `<tr><td>${esc(label)}</td><td class="${diff ? 'diff' : ''}">${esc(va2)}</td><td class="${diff ? 'diff' : ''}">${esc(vb2)}</td></tr>`;
  }
  html += '</tbody></table>';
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
      <details><summary>JSON thô A</summary><pre class="json">${esc(JSON.stringify(a, null, 2))}</pre></details>
      <details><summary>JSON thô B</summary><pre class="json">${esc(JSON.stringify(b, null, 2))}</pre></details>
    </div>`;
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

function renderResult(r) {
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
  const dt = Object.entries(r.dtypes || {}).sort((a, b) => b[1] - a[1]);
  const totalT = dt.reduce((s, [, n]) => s + n, 0) || 1;
  let bar = '<div class="dtype-bar">';
  for (const [d, n] of dt) {
    bar += `<div style="width:${(n / totalT * 100).toFixed(2)}%;background:${DTYPE_COLORS[d] || '#556'}" title="${esc(d)}: ${n}"></div>`;
  }
  bar += '</div><div class="legend">';
  for (const [d, n] of dt) {
    bar += `<span><i style="background:${DTYPE_COLORS[d] || '#556'}"></i>${esc(d)} × ${n}</span>`;
  }
  bar += '</div>';

  // metadata bảng (bỏ qua key dài dòng như ss_tag_frequency, ss_network_dims…)
  const metaRows = Object.entries(meta)
    .filter(([k]) => k !== '__title__')
    .map(([k, v]) => {
      let val = v;
      if (typeof v === 'string' && v.length > 300) val = v.slice(0, 300) + '…';
      return `<tr><td>${esc(k)}</td><td>${esc(typeof val === 'object' ? JSON.stringify(val) : val)}</td></tr>`;
    }).join('');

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
    const top = Object.entries(counter).sort((a, b) => b[1] - a[1]).slice(0, 40);
    if (top.length) {
      tagsHtml = `<div class="section"><h3>Tag phổ biến (ss_tag_frequency)</h3><div class="tags">` +
        top.map(([t, n]) => `<span class="tag">${esc(t)} · ${n}</span>`).join('') + '</div></div>';
    }
  }

  const flags = (r.flags || []).map((f) => `<span class="badge warn">⚑ ${esc(f)}</span>`).join(' ');

  // thành phần (components): diffusion / text-encoder / vae — kèm số tensor & tham số
  const comps = r.components || [];
  let compHtml = '';
  if (comps.length) {
    const maxP = Math.max(...comps.map((c) => c.params)) || 1;
    compHtml = `<div class="section"><h3>Thành phần trong file</h3>` + comps.map((c) => `
      <div class="comp-row">
        <span class="comp-name">${esc(c.name)}</span>
        <span class="comp-bar"><span style="width:${(c.params / maxP * 100).toFixed(1)}%"></span></span>
        <span class="comp-stat">${(c.tensors || 0).toLocaleString('vi')} tensor · ${fmtParams(c.params)}</span>
      </div>`).join('') + `</div>`;
  }

  b.innerHTML = `
    <h2 style="margin:0 0 4px;font-size:17px;word-break:break-all">${esc(r.name || 'model')}</h2>
    <div style="color:var(--muted);font-size:12px;word-break:break-all">${esc(r.path || '')}</div>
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

    ${metaRows ? `<div class="section"><h3>Metadata (${r.container})</h3><table class="meta">${metaRows}</table></div>` : ''}

    ${tagsHtml}

    ${r.sha256 ? `<div class="section"><h3>SHA256</h3><code style="font-size:12px;word-break:break-all">${esc(r.sha256)}</code></div>` : ''}

    <div class="section">
      <details><summary>JSON thô (probe result)</summary><pre class="json">${esc(JSON.stringify(r, null, 2))}</pre></details>
    </div>`;
}

// ---------------------------------------------------------------- init
// Hỗ trợ mở thẳng từ Windows context menu: http://127.0.0.1:8777/?path=... hoặc ?url=...
(function init() {
  try { $('civ-token').value = localStorage.getItem('civ-token') || ''; } catch (e) { /* ignore */ }
  const qs = new URLSearchParams(location.search);
  const p = qs.get('path');
  const u = qs.get('url');
  if (p) {
    switchTab('tab-local');
    $('local-path').value = p;
    const parent = p.replace(/[\\/][^\\/]*$/, '');
    if (parent && /[\\/]/.test(parent)) browse(parent);
    analyzeLocal(p, null, false); // không tính SHA256 — file lớn sẽ rất lâu
  } else if (u) {
    switchTab('tab-remote');
    $('civ-url').value = u;
    resolveUrl();
  } else {
    browse($('browse-dir').value.trim());
  }
})();
