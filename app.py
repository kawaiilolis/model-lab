"""Model Lab — mini app phân tích model .safetensors (local + CivitAI URL).

Cảm hứng từ sd.next: chỉ đọc HEADER của file (8-byte length + JSON),
không tải/đọc dữ liệu tensor. Với CivitAI dùng HTTP Range request.

Chạy:  python app.py  →  mở http://127.0.0.1:8777
"""
import hashlib
import json
import os
import re
import struct
import sys
import threading
import urllib.error
import urllib.parse
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import model_probe

ROOT = os.path.dirname(os.path.abspath(__file__))
PORT = 8777
UA = 'Mozilla/5.0 (ModelLab; header-probe only)'
SUPPORTED_EXT = ('.safetensors',)
# thư mục đề nghị khi mở tab local
DEFAULT_DIRS = [
    r'C:\Users\User\Desktop\sdnext\models',
    r'C:\Users\User\Documents',
    os.path.expanduser('~'),
]

hash_lock = threading.Lock()
hash_cache = {}  # path -> (mtime, size, sha256)

probe_cache = {}  # url -> (response, timestamp) — nội dung file bất biến, cache trong phiên


# ---------------------------------------------------------------- HTTP helpers

def http_get(url, headers=None, timeout=60):
    """Trả về response object còn mở — caller tự đóng (dùng `with`)."""
    req = urllib.request.Request(url, headers={'User-Agent': UA, **(headers or {})})
    return urllib.request.urlopen(req, timeout=timeout)


def range_read(url, start, end):
    """Đọc bytes [start..end] của file từ xa. Server không hỗ trợ Range (200)
    thì đọc từ byte 0 và cắt. Trả về (bytes, tổng_kích_thước_hoặc_None)."""
    r = http_get(url, {'Range': f'bytes={start}-{end}'})
    with r:
        status = r.status
        total = None
        cr = r.headers.get('Content-Range')  # 'bytes 0-7/6775430592'
        if cr and '/' in cr:
            try:
                total = int(cr.rsplit('/', 1)[1])
            except ValueError:
                total = None
        want = end - start + 1
        need = end + 1 if status == 200 else want
        buf = r.read(need)
    return (buf[start:start + want] if status == 200 else buf[:want]), total


# ------------------------------------------------------------- safetensors peek

def peek_header_remote(url):
    """Đọc JSON header của safetensors từ xa bằng ranged requests.
    Trả về (header, tổng_kích_thước_file_hoặc_None)."""
    prefix, total = range_read(url, 0, 7)
    if len(prefix) < 8:
        raise ValueError('đọc quá ngắn — URL có phải file model không?')
    header_len = struct.unpack('<Q', prefix)[0]
    if header_len <= 0 or header_len > model_probe.MAX_HEADER_BYTES:
        raise ValueError(f'header length bất thường: {header_len} (file không phải safetensors?)')
    body, _ = range_read(url, 8, 7 + header_len)
    return json.loads(body.decode('utf-8')), total


# ------------------------------------------------------------------ CivitAI API

def resolve_civitai(url):
    """Chuẩn hoá URL civitai:
    - link trang model  /models/<id>/<slug>       → lấy danh sách version + file qua API
    - link tải           /api/download/models/<id> → probe trực tiếp
    """
    url = url.strip()
    m = re.search(r'/api/download/models/(\d+)', url)
    if m:
        return {'type': 'file', 'file_id': int(m.group(1)), 'name': f'file #{m.group(1)}',
                'url': f'https://civitai.com/api/download/models/{m.group(1)}'}
    m = re.search(r'civitai\.com/models/(\d+)', url)
    if m:
        model_id = int(m.group(1))
        version_id = None
        qs = urllib.parse.urlparse(url).query
        if 'modelVersionId=' in qs:
            try:
                version_id = int(dict(urllib.parse.parse_qsl(qs))['modelVersionId'])
            except ValueError:
                pass
        with http_get(f'https://civitai.com/api/v1/models/{model_id}') as r:
            data = json.loads(r.read().decode('utf-8'))
        versions = []
        for v in data.get('modelVersions', []):
            files = [{
                'id': f.get('id'),
                'name': f.get('name'),
                'sizeKB': f.get('sizeKB'),
                'downloadUrl': f.get('downloadUrl'),
                'sha256': (f.get('hashes') or {}).get('sha256'),
                'primary': bool(f.get('primary')),
            } for f in v.get('files', [])]
            versions.append({'id': v.get('id'), 'name': v.get('name'),
                             'baseModel': v.get('baseModel'), 'files': files})
        return {'type': 'model', 'id': model_id, 'name': data.get('name'),
                'nsfw': data.get('nsfw'), 'preselected_version': version_id, 'versions': versions}
    if url.startswith('https://') and ('civitai.com' in url or 'civitai.red' in url):
        return {'type': 'file', 'file_id': 0, 'name': url.rsplit('/', 1)[-1] or url, 'url': url}
    raise ValueError('URL không nhận dạng được — dán link trang model hoặc link tải trên CivitAI')


# ---------------------------------------------------------------- local helpers

def list_dir(path):
    path = os.path.abspath(path)
    if not os.path.isdir(path):
        raise ValueError(f'không phải thư mục: {path}')
    dirs, files = [], []
    for entry in os.scandir(path):
        try:
            if entry.is_dir():
                dirs.append(entry.name)
            elif entry.name.lower().endswith(SUPPORTED_EXT):
                files.append({'name': entry.name, 'size': entry.stat().st_size,
                              'path': entry.path})
        except OSError:
            continue
    dirs.sort(key=str.lower)
    files.sort(key=lambda f: f['name'].lower())
    return {'dir': path, 'parent': os.path.dirname(path) or None,
            'dirs': dirs, 'files': files}


def analyze_local(path, want_hash=False):
    path = os.path.abspath(path)
    if not os.path.isfile(path):
        raise ValueError(f'không tìm thấy file: {path}')
    if not path.lower().endswith(SUPPORTED_EXT):
        raise ValueError(f'đui file không hỗ trợ (chỉ .safetensors): {path}')
    stat = os.stat(path)
    result = model_probe.probe_safetensors_file(path)
    out = {**result, 'name': os.path.basename(path), 'path': path, 'size': stat.st_size, 'source': 'local'}
    if want_hash:
        key = (path, stat.st_mtime_ns, stat.st_size)
        with hash_lock:
            cached = hash_cache.get(path)
            if cached and cached[0] == key[1] and cached[1] == key[2]:
                out['sha256'] = cached[2]
            else:
                h = hashlib.sha256()
                with open(path, 'rb') as f:
                    for chunk in iter(lambda: f.read(1 << 20), b''):
                        h.update(chunk)
                out['sha256'] = h.hexdigest()
                hash_cache[path] = (key[1], key[2], out['sha256'])
    return out


def analyze_remote(url):
    url = url.strip()
    cached = probe_cache.get(url)
    if cached:
        return {**cached[1], 'source': 'remote', 'cached': True}
    header, total = peek_header_remote(url)
    result = model_probe.analyze_header(header)
    result.update({'name': url.rsplit('/', 1)[-1].split('?')[0] or url, 'path': url,
                   'size': total, 'source': 'remote'})
    probe_cache[url] = (result, result)
    return result


# ------------------------------------------------------------------- HTTP server

class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass  # im lặng, in log riêng

    def _send(self, code, body, ctype='application/json; charset=utf-8'):
        data = body if isinstance(body, bytes) else json.dumps(body, ensure_ascii=False).encode('utf-8')
        self.send_response(code)
        self.send_header('Content-Type', ctype)
        self.send_header('Content-Length', str(len(data)))
        self.send_header('Cache-Control', 'no-store')
        self.end_headers()
        self.wfile.write(data)

    def _json(self, obj, code=200):
        self._send(code, obj)

    def _error(self, msg, code=400):
        self._json({'ok': False, 'error': msg}, code)

    def do_GET(self):
        parsed = urllib.parse.urlparse(self.path)
        qs = urllib.parse.parse_qs(parsed.query)
        try:
            if parsed.path in ('/', '/index.html'):
                with open(os.path.join(ROOT, 'index.html'), 'rb') as f:
                    self._send(200, f.read(), 'text/html; charset=utf-8')
            elif parsed.path == '/app.js':
                with open(os.path.join(ROOT, 'app.js'), 'rb') as f:
                    self._send(200, f.read(), 'text/javascript; charset=utf-8')
            elif parsed.path == '/api/health':
                self._json({'ok': True, 'service': 'model-lab'})
            elif parsed.path == '/api/browse':
                d = qs.get('dir', [DEFAULT_DIRS[0] if os.path.isdir(DEFAULT_DIRS[0]) else os.path.expanduser('~')])[0]
                self._json({'ok': True, **list_dir(d)})
            elif parsed.path == '/api/analyze':
                path = qs.get('path', [''])[0]
                if not path:
                    return self._error('thiếu tham số path')
                want_hash = qs.get('hash', ['0'])[0] == '1'
                self._json({'ok': True, **analyze_local(path, want_hash)})
            elif parsed.path == '/api/resolve':
                url = qs.get('url', [''])[0]
                if not url:
                    return self._error('thiếu tham số url')
                self._json({'ok': True, **resolve_civitai(url)})
            else:
                self._error('not found', 404)
        except ValueError as e:
            self._error(str(e))
        except urllib.error.HTTPError as e:
            self._error(f'CivitAI trả về HTTP {e.code} — kiểm tra link hoặc model có thể bị giới hạn', 502)
        except Exception as e:
            self._error(f'{type(e).__name__}: {e}', 500)

    def do_POST(self):
        parsed = urllib.parse.urlparse(self.path)
        try:
            length = int(self.headers.get('Content-Length', 0))
            body = json.loads(self.rfile.read(length).decode('utf-8')) if length else {}
            if parsed.path == '/api/analyze-remote':
                url = body.get('url', '')
                if not url:
                    return self._error('thiếu url')
                self._json({'ok': True, **analyze_remote(url)})
            else:
                self._error('not found', 404)
        except ValueError as e:
            self._error(str(e))
        except urllib.error.HTTPError as e:
            hint = {401: 'cần đăng nhập/API key', 403: 'bị từ chối (cdn chặn range?)',
                    404: 'không tìm thấy file'}.get(e.code, '')
            self._error(f'HTTP {e.code} {hint}'.strip(), 502)
        except Exception as e:
            self._error(f'{type(e).__name__}: {e}', 500)


def main():
    # console Windows (cp1252) không in được tiếng Việt
    try:
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
        sys.stderr.reconfigure(encoding='utf-8', errors='replace')
    except Exception:
        pass
    server = ThreadingHTTPServer(('127.0.0.1', PORT), Handler)
    try:  # chạy dưới pythonw (không console) thì stdout là None
        print(f'Model Lab chạy tại http://127.0.0.1:{PORT}  (Ctrl+C để dừng)')
    except Exception:
        pass
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == '__main__':
    main()
