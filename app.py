"""Model Lab — mini app phân tích model .safetensors (local + CivitAI URL).

Cảm hứng từ sd.next: chỉ đọc HEADER của file (8-byte length + JSON),
không tải/đọc dữ liệu tensor. Với CivitAI dùng HTTP Range request.

Chạy:  python app.py  →  mở http://127.0.0.1:8777
"""
import argparse
import hashlib
import json
import os
import re
import socket
import struct
import sys
import threading
import urllib.error
import urllib.parse
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import model_probe

APP_NAME = 'model-lab'
APP_VERSION = '1.1.0'
ROOT = os.path.dirname(os.path.abspath(__file__))
DEFAULT_PORT = 8777
UA = 'Mozilla/5.0 (ModelLab; header-probe only)'
SUPPORTED_EXT = ('.safetensors',)
MAX_BODY_BYTES = 1 << 20  # 1 MB — body JSON chỉ chứa url + token
LOCAL_HOSTS = ('127.0.0.1', 'localhost', '::1')


def default_dirs():
    """Thư mục đề nghị khi mở tab local (ưu tiên MODEL_LAB_DIR nếu có)."""
    home = os.path.expanduser('~')
    cands = []
    env_dir = os.environ.get('MODEL_LAB_DIR', '').strip()
    if env_dir:
        cands.append(env_dir)
    cands += [
        os.path.join(home, 'Desktop', 'sdnext', 'models'),
        os.path.join(home, 'sdnext', 'models'),
        os.path.join(home, 'Documents', 'sdnext', 'models'),
        os.path.join(home, 'Documents'),
        home,
    ]
    seen, out = set(), []
    for p in cands:
        key = os.path.normcase(os.path.abspath(p))
        if key not in seen:
            seen.add(key)
            out.append(p)
    return out


DEFAULT_DIRS = default_dirs()


def default_dir():
    for d in DEFAULT_DIRS:
        if os.path.isdir(d):
            return d
    return os.path.expanduser('~')


hash_lock = threading.Lock()
hash_cache = {}  # path -> (mtime_ns, size, sha256)

cache_lock = threading.Lock()
probe_cache = {}  # url -> result — nội dung file bất biến, cache trong phiên


# ---------------------------------------------------------------- HTTP helpers

class StripAuthOnRedirect(urllib.request.HTTPRedirectHandler):
    """urllib forward Authorization qua MỌI redirect kể cả đổi host. CDN R2/S3
    của CivitAI đã có chữ ký AWS trong query (X-Amz-Algorithm); nhận thêm header
    'Bearer ...' nữa → 400 'Only one auth mechanism allowed'. Strip auth khi
    redirect sang host khác — giống cách thư viện requests (sd.next dùng) tự làm."""
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        new_req = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new_req is None:
            return None
        old_host = urllib.parse.urlsplit(req.full_url).netloc
        new_host = urllib.parse.urlsplit(newurl).netloc
        if old_host != new_host:
            for k in [k for k in new_req.headers if k.lower() in ('authorization', 'cookie')]:
                del new_req.headers[k]
        return new_req


def http_get(url, headers=None, timeout=60):
    """Trả về response object còn mở — caller tự đóng (dùng `with`)."""
    req = urllib.request.Request(url, headers={'User-Agent': UA, **(headers or {})})
    opener = urllib.request.build_opener(StripAuthOnRedirect)
    return opener.open(req, timeout=timeout)


def check_remote_url(url):
    if not re.match(r'^https?://', url or '', re.I):
        raise ValueError('chỉ hỗ trợ URL http/https')
    return url


def range_read(url, start, end, token=None):
    """Đọc bytes [start..end] của file từ xa. Server không hỗ trợ Range (200)
    thì đọc từ byte 0 và cắt. Trả về (bytes, tổng_kích_thước|None, url_sau_redirect)."""
    check_remote_url(url)
    headers = {'Range': f'bytes={start}-{end}'}
    if token:
        headers['Authorization'] = f'Bearer {token}'
    r = http_get(url, headers)
    with r:
        status = r.status
        final_url = r.geturl()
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
        if status == 200 and total is None:
            cl = r.headers.get('Content-Length')
            if cl and cl.isdigit():
                total = int(cl)
    return (buf[start:start + want] if status == 200 else buf[:want]), total, final_url


# ------------------------------------------------------------- safetensors peek

def _looks_like_html(b):
    head = b[:64].lstrip().lower()
    return head.startswith((b'<!', b'<ht', b'<bo', b'<?xml'))


def peek_header_remote(url, token=None):
    """Đọc JSON header của safetensors từ xa bằng ranged requests.
    Trả về (header, tổng_kích_thước_file_hoặc_None)."""
    prefix, total, final_url = range_read(url, 0, 7, token)
    if len(prefix) < 8:
        raise ValueError('đọc quá ngắn — URL có phải file model không?')
    header_len = struct.unpack('<Q', prefix)[0]
    if header_len <= 0 or header_len > model_probe.MAX_HEADER_BYTES:
        if _looks_like_html(prefix):
            raise ValueError('server trả về trang HTML thay vì file — model có thể bị giới hạn '
                             'tuổi/yêu cầu đăng nhập (thử điền CivitAI API key ở tab CivitAI), '
                             f'hoặc file không còn tồn tại. Sau redirect: {final_url[:110]}')
        raise ValueError(f'header length bất thường: {header_len} '
                         f'(8 byte đầu: {prefix[:8]!r} — file có phải safetensors?)')
    body, _, _ = range_read(url, 8, 7 + header_len, token)
    if len(body) < header_len:
        raise ValueError(f'đọc header thiếu ({len(body)}/{header_len} byte) — file cụt hoặc server giới hạn range')
    if _looks_like_html(body):
        raise ValueError('server trả về trang HTML thay vì safetensors header — có thể bị giới hạn '
                         'tuổi/đăng nhập (thử điền CivitAI API key ở tab CivitAI)')
    try:
        header = json.loads(body.decode('utf-8'))
    except (UnicodeDecodeError, json.JSONDecodeError) as e:
        raise ValueError(f'header JSON không hợp lệ: {e}')
    if not isinstance(header, dict):
        raise ValueError('header safetensors không hợp lệ (JSON không phải object)')
    return header, total


# ------------------------------------------------------------------ CivitAI API

def normalize_url(url):
    """civitai.red là mirror phục vụ cùng một dịch vụ tải nhưng CDN chặn
    range request (403); chuẩn hoá về civitai.com (giống sd.next peek_civitai)."""
    url = (url or '').strip()
    url = re.sub(r'^https?://(www\.)?civitai\.red/', 'https://civitai.com/', url, count=1, flags=re.I)
    url = re.sub(r'^http://(www\.)?civitai\.com/', 'https://civitai.com/', url, count=1, flags=re.I)
    url = re.sub(r'^https://www\.civitai\.com/', 'https://civitai.com/', url, count=1, flags=re.I)
    return url


def _is_civitai_host(netloc):
    host = (netloc or '').lower().split('@')[-1].split(':')[0]
    return host == 'civitai.com' or host == 'civitai.red' or host.endswith('.civitai.com') or host.endswith('.civitai.red')


def resolve_civitai(url, token=None):
    """Chuẩn hoá URL civitai:
    - link trang model  /models/<id>/<slug>       → lấy danh sách version + file qua API
    - link tải           /api/download/models/<id> → probe trực tiếp
    """
    url = normalize_url(url)
    parsed = urllib.parse.urlsplit(url)
    m = re.search(r'/api/download/models/(\d+)', parsed.path)
    if m:
        q = f'?{parsed.query}' if parsed.query else ''
        return {'type': 'file', 'file_id': int(m.group(1)), 'name': f'file #{m.group(1)}',
                'url': f'https://civitai.com/api/download/models/{m.group(1)}{q}'}
    m = re.search(r'/models/(\d+)', parsed.path) if _is_civitai_host(parsed.netloc) else None
    if m:
        model_id = int(m.group(1))
        version_id = None
        qsl = urllib.parse.parse_qs(parsed.query)
        for key in ('modelVersionId', 'modelVersionID', 'version'):
            try:
                version_id = int(qsl[key][0])
                break
            except (KeyError, IndexError, ValueError):
                continue
        headers = {'Authorization': f'Bearer {token}'} if token else None
        with http_get(f'https://civitai.com/api/v1/models/{model_id}', headers) as r:
            data = json.loads(r.read().decode('utf-8'))
        versions = []
        for v in data.get('modelVersions', []) or []:
            files = [{
                'id': f.get('id'),
                'name': f.get('name'),
                'sizeKB': f.get('sizeKB'),
                'type': f.get('type'),
                'downloadUrl': f.get('downloadUrl'),
                'sha256': (f.get('hashes') or {}).get('sha256'),
                'primary': bool(f.get('primary')),
            } for f in (v.get('files') or [])]
            versions.append({'id': v.get('id'), 'name': v.get('name'),
                             'baseModel': v.get('baseModel'), 'files': files})
        return {'type': 'model', 'id': model_id, 'name': data.get('name'),
                'nsfw': data.get('nsfw'), 'preselected_version': version_id, 'versions': versions}
    if parsed.scheme in ('http', 'https') and _is_civitai_host(parsed.netloc):
        return {'type': 'file', 'file_id': 0, 'name': parsed.path.rsplit('/', 1)[-1] or url, 'url': url}
    raise ValueError('URL không nhận dạng được — dán link trang model hoặc link tải trên CivitAI')


# ---------------------------------------------------------------- local helpers

def list_dir(path):
    path = os.path.abspath(path)
    if not os.path.isdir(path):
        raise ValueError(f'không phải thư mục: {path}')
    dirs, files = [], []
    try:
        entries = list(os.scandir(path))
    except PermissionError:
        raise ValueError(f'không có quyền đọc thư mục: {path}')
    for entry in entries:
        try:
            if entry.is_dir():
                dirs.append(entry.name)
            elif entry.name.lower().endswith(SUPPORTED_EXT):
                st = entry.stat()
                files.append({'name': entry.name, 'size': st.st_size,
                              'mtime': int(st.st_mtime), 'path': entry.path})
        except OSError:
            continue
    dirs.sort(key=str.lower)
    files.sort(key=lambda f: f['name'].lower())
    parent = os.path.dirname(path)
    if parent == path:  # root ổ đĩa (C:\ hoặc /) — không có ".."
        parent = None
    return {'dir': path, 'parent': parent, 'dirs': dirs, 'files': files}


def _check_local_file(path):
    path = os.path.abspath(path)
    if not os.path.isfile(path):
        raise ValueError(f'không tìm thấy file: {path}')
    if not path.lower().endswith(SUPPORTED_EXT):
        raise ValueError(f'đuôi file không hỗ trợ (chỉ .safetensors): {path}')
    return path


def compute_sha256(path, stat=None):
    """SHA256 toàn file, cache theo (mtime, size). Trả về (hexdigest, cached)."""
    stat = stat or os.stat(path)
    with hash_lock:
        cached = hash_cache.get(path)
        if cached and cached[0] == stat.st_mtime_ns and cached[1] == stat.st_size:
            return cached[2], True
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    digest = h.hexdigest()
    with hash_lock:
        if len(hash_cache) > 256:
            hash_cache.clear()
        hash_cache[path] = (stat.st_mtime_ns, stat.st_size, digest)
    return digest, False


def hash_local(path):
    path = _check_local_file(path)
    stat = os.stat(path)
    digest, cached = compute_sha256(path, stat)
    return {'sha256': digest, 'cached': cached, 'size': stat.st_size,
            'name': os.path.basename(path), 'path': path}


def analyze_local(path, want_hash=False):
    path = _check_local_file(path)
    stat = os.stat(path)
    result = model_probe.probe_safetensors_file(path)
    out = {**result, 'name': os.path.basename(path), 'path': path, 'size': stat.st_size,
           'mtime': int(stat.st_mtime), 'source': 'local'}
    if want_hash:
        out['sha256'], _ = compute_sha256(path, stat)
    return out


def analyze_remote(url, token=''):
    url = normalize_url(check_remote_url((url or '').strip()))
    with cache_lock:
        cached = probe_cache.get(url)
    if cached:
        return {**cached, 'source': 'remote', 'cached': True}
    header, total = peek_header_remote(url, token or None)
    result = model_probe.analyze_header(header)
    fname = urllib.parse.unquote(urllib.parse.urlsplit(url).path.rsplit('/', 1)[-1]) or url
    result.update({'name': fname, 'path': url, 'size': total, 'source': 'remote'})
    with cache_lock:
        if len(probe_cache) > 256:
            probe_cache.clear()
        probe_cache[url] = dict(result)
    return result


# ------------------------------------------------------------------- HTTP server

def _hostname_of(host_or_url):
    try:
        if '://' in host_or_url:
            return (urllib.parse.urlsplit(host_or_url).hostname or '').lower()
        return (urllib.parse.urlsplit('//' + host_or_url).hostname or '').lower()
    except ValueError:
        return ''


class Handler(BaseHTTPRequestHandler):
    server_version = f'ModelLab/{APP_VERSION}'

    def log_message(self, fmt, *args):
        pass  # im lặng, in log riêng

    def _send(self, code, body, ctype='application/json; charset=utf-8'):
        data = body if isinstance(body, bytes) else json.dumps(body, ensure_ascii=False).encode('utf-8')
        try:
            self.send_response(code)
            self.send_header('Content-Type', ctype)
            self.send_header('Content-Length', str(len(data)))
            self.send_header('Cache-Control', 'no-store')
            self.send_header('X-Content-Type-Options', 'nosniff')
            self.send_header('Referrer-Policy', 'no-referrer')
            if ctype.startswith('text/html'):
                self.send_header('Content-Security-Policy',
                                 "default-src 'self'; style-src 'self' 'unsafe-inline'; "
                                 "img-src 'self' data:; connect-src 'self'; base-uri 'none'; "
                                 "form-action 'none'")
            self.end_headers()
            self.wfile.write(data)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass

    def _json(self, obj, code=200):
        self._send(code, obj)

    def _error(self, msg, code=400):
        self._json({'ok': False, 'error': msg}, code)

    def _request_allowed(self):
        """Chỉ nhận request cho localhost (chống DNS rebinding) và không nhận
        Origin lạ (chống trang web khác gọi lén server local)."""
        host = self.headers.get('Host')
        if host and _hostname_of(host) not in LOCAL_HOSTS:
            return False
        origin = self.headers.get('Origin')
        if origin and _hostname_of(origin) not in LOCAL_HOSTS:
            return False
        return True

    def _run(self, fn):
        try:
            if not self._request_allowed():
                return self._error('Host/Origin không được phép (chỉ localhost)', 403)
            fn()
        except ValueError as e:
            self._error(str(e))
        except urllib.error.HTTPError as e:
            hint = {400: 'yêu cầu không hợp lệ', 401: '— cần đăng nhập/API key (thử điền CivitAI API key)',
                    403: '— bị từ chối (CDN chặn range hoặc cần API key)', 404: '— không tìm thấy model/file',
                    429: '— bị rate-limit, thử lại sau'}.get(e.code, '')
            self._error(f'server đích trả về HTTP {e.code} {hint}'.strip(), 502)
        except urllib.error.URLError as e:
            self._error(f'không kết nối được tới server đích: {getattr(e, "reason", e)}', 502)
        except (TimeoutError, socket.timeout):
            self._error('server đích phản hồi quá lâu (timeout)', 504)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass
        except Exception as e:
            self._error(f'{type(e).__name__}: {e}', 500)

    def do_GET(self):
        self._run(self._route_get)

    def do_POST(self):
        self._run(self._route_post)

    def _route_get(self):
        parsed = urllib.parse.urlparse(self.path)
        qs = urllib.parse.parse_qs(parsed.query)
        path = parsed.path
        if path in ('/', '/index.html'):
            with open(os.path.join(ROOT, 'index.html'), 'rb') as f:
                self._send(200, f.read(), 'text/html; charset=utf-8')
        elif path == '/app.js':
            with open(os.path.join(ROOT, 'app.js'), 'rb') as f:
                self._send(200, f.read(), 'text/javascript; charset=utf-8')
        elif path == '/api/health':
            self._json({'ok': True, 'service': APP_NAME, 'version': APP_VERSION})
        elif path == '/api/config':
            self._json({'ok': True, 'version': APP_VERSION, 'default_dir': default_dir(),
                        'supported_ext': list(SUPPORTED_EXT)})
        elif path == '/api/browse':
            d = qs.get('dir', [''])[0].strip() or default_dir()
            self._json({'ok': True, **list_dir(d)})
        elif path == '/api/analyze':
            p = qs.get('path', [''])[0]
            if not p:
                raise ValueError('thiếu tham số path')
            want_hash = qs.get('hash', ['0'])[0] == '1'
            self._json({'ok': True, **analyze_local(p, want_hash)})
        elif path == '/api/hash':
            p = qs.get('path', [''])[0]
            if not p:
                raise ValueError('thiếu tham số path')
            self._json({'ok': True, **hash_local(p)})
        elif path == '/api/resolve':
            url = qs.get('url', [''])[0].strip()
            if not url:
                raise ValueError('thiếu tham số url')
            token = (qs.get('token', [''])[0] or '').strip() or None
            self._json({'ok': True, **resolve_civitai(url, token)})
        else:
            self._error('not found', 404)

    def _route_post(self):
        parsed = urllib.parse.urlparse(self.path)
        try:
            length = int(self.headers.get('Content-Length') or 0)
        except ValueError:
            raise ValueError('Content-Length không hợp lệ')
        if length < 0 or length > MAX_BODY_BYTES:
            raise ValueError('request body quá lớn')
        raw = self.rfile.read(length) if length else b'{}'
        try:
            body = json.loads(raw.decode('utf-8'))
        except (UnicodeDecodeError, json.JSONDecodeError):
            raise ValueError('body phải là JSON hợp lệ')
        if not isinstance(body, dict):
            raise ValueError('body JSON phải là object')
        if parsed.path == '/api/analyze-remote':
            url = str(body.get('url') or '').strip()
            token = str(body.get('token') or '').strip()
            if not url:
                raise ValueError('thiếu url')
            self._json({'ok': True, **analyze_remote(url, token)})
        else:
            self._error('not found', 404)


class LabServer(ThreadingHTTPServer):
    # Windows: mặc định SO_REUSEADDR cho phép 2 process cùng bind 1 port và
    # request chia đều nhau (rất gây nhiễu). Tắt để instance thứ hai báo lỗi
    # ngay thay vì chạy âm thầm với code cũ.
    allow_reuse_address = False
    daemon_threads = True


def main(argv=None):
    # console Windows (cp1252) không in được tiếng Việt
    try:
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
        sys.stderr.reconfigure(encoding='utf-8', errors='replace')
    except Exception:
        pass
    default_port = DEFAULT_PORT
    try:
        default_port = int(os.environ.get('MODEL_LAB_PORT', DEFAULT_PORT))
    except ValueError:
        pass
    parser = argparse.ArgumentParser(description='Model Lab — phân tích model .safetensors bằng header')
    parser.add_argument('--port', type=int, default=default_port,
                        help=f'cổng HTTP (mặc định {default_port}; env MODEL_LAB_PORT)')
    parser.add_argument('--version', action='store_true', help='in phiên bản rồi thoát')
    args = parser.parse_args(argv)
    if args.version:
        try:
            print(f'Model Lab {APP_VERSION}')
        except Exception:
            pass
        return
    port = args.port
    try:
        server = LabServer(('127.0.0.1', port), Handler)
    except OSError:
        msg = f'Port {port} đang được dùng — Model Lab có vẻ đã chạy rồi (mở http://127.0.0.1:{port}).'
        try:
            print(msg)
        except Exception:
            pass
        sys.exit(1)
    try:  # chạy dưới pythonw (không console) thì stdout là None
        print(f'Model Lab {APP_VERSION} chạy tại http://127.0.0.1:{port}  (Ctrl+C để dừng)')
    except Exception:
        pass
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == '__main__':
    main()
