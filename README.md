# 🧪 Model Lab

Mini app phân tích model `.safetensors` (file cục bộ hoặc link CivitAI) — cảm hứng từ tính năng
peek/analyze của [sd.next](https://github.com/vladmandic/sdnext) (`modules/model_probe.py` +
`modules/civitai/peek_civitai.py`).

**Ý tưởng cốt lõi:** file safetensors mở đầu bằng 8 byte (độ dài header, little-endian) rồi đến
JSON header mô tả từng tensor (tên, shape, dtype). Chỉ cần đọc ~vài chục KB đầu là biết model gì —
**không cần tải hay đọc dữ liệu tensor**. Với file trên CivitAI, app dùng HTTP Range request để
lấy đúng phần header đó.

## Chạy

Yêu cầu: Python 3.9+ (chỉ dùng standard library, không cần `pip install` gì).

```bash
python app.py
```

Mở http://127.0.0.1:8777 (server chỉ bind localhost).

Tuỳ chọn:

| Cách | Ý nghĩa |
|---|---|
| `python app.py --port 9000` | đổi cổng (mặc định `8777`) |
| `MODEL_LAB_PORT=9000 python app.py` | đổi cổng bằng biến môi trường |
| `MODEL_LAB_DIR=D:\models python app.py` | thư mục mở mặc định ở tab Cục bộ |
| `python app.py --version` | in phiên bản |

## Tính năng

### 📁 Model cục bộ
- Duyệt thư mục (mặc định tìm `~\Desktop\sdnext\models`, `~\sdnext\models`, `~\Documents\sdnext\models`,
  `~\Documents`, `~` — cái đầu tiên tồn tại), nhấp file để phân tích, hoặc dán đường dẫn đầy đủ.
- Lọc file theo tên, sắp xếp theo tên / kích thước / ngày sửa; breadcrumb bấm để nhảy nhanh.
- Phân tích: kind (checkpoint / LoRA / VAE / text-encoder), kiến trúc + độ tin cậy
  (SD1.x/2.x, SDXL, SD3, FLUX.1/2, Chroma, Qwen-Image/2.1, Krea 2, Wan, Wan 2.2 Animate, Anima,
  MOSS-Image, Ernie Image, Z-Image, LTX Video, Ideogram 4…), dtype, số tensor/tham số, quant
  (`comfy_quant` / `scaled_fp8`), metadata (`modelspec.*`, `ss_*`), tag phổ biến từ
  `ss_tag_frequency`, SHA256 (tính nền + cache theo mtime/size).
- **Backbone**: nhận diện lõi diffusion là **UNet** (SD1.x/SDXL) hay **DiT/Transformer**
  (SD3/FLUX/Qwen/Wan/Anima…) — từ family đã detect hoặc từ cấu trúc key.
- **Thành phần trong file (chi tiết)**: tách từng thành phần thật trong file kèm tên kiến trúc,
  dtype, số tensor/tham số và % tổng:
  - Checkpoint ghép: `conditioner.embedders.0/.1` → **CLIP-L (ViT-L/14)** + **CLIP-G (ViT-bigG/14)**
    (SDXL/SD3); `text_encoders.<tên>` (ComfyUI) → CLIP-L/G, T5-XXL, UMT5, Qwen3…; `first_stage_model`
    → **VAE (SDXL, latent 4)**; `audio_vae` tách riêng.
  - LoRA: tách **te1/te2/te3** (`lora_te1_*`, `lora_text_encoder_2_*`…) khỏi diffusion target, suy ra
    CLIP-L/CLIP-G/T5-XXL theo family (SDXL, SD3, FLUX, Chroma) hoặc LLM (Qwen3, Mistral 3…).
  - File 1 thành phần (Anima, MOSS-Image, Qwen…) vẫn breakdown **module con**: `blocks ×28`,
    `llm_adapter.blocks ×6`, `layers ×42`, `input_blocks ×9`, `encoder/decoder/mid_block`… kèm
    tensor, tham số, thanh tỉ lệ và mô tả (vd `hidden 768 · 12 layers · vocab 49408`, `latent 16 ch · 3D conv`).
  - Hiển thị dạng card trong UI, bảng so sánh có dòng "Thành phần" đầy đủ tên + tham số.
- Kết quả hiện ngay sau khi đọc header; SHA256 được tính ở request riêng sau đó nên không chặn UI
  với file vài GB (có nút Copy path / SHA256 / JSON).

### 🔗 CivitAI URL
- Dán **link trang model** (`civitai.com/models/<id>/…`) → app gọi API
  `civitai.com/api/v1/models/<id>` liệt kê version + file để chọn (kèm base model, loại file,
  dung lượng). Có `?modelVersionId=<id>` trong link thì tự chọn version đó.
- Dán **link tải** (`civitai.com/api/download/models/<id>`) → probe thẳng.
- Probe = 2 Range request (byte 0–7 rồi header), file 6 GB cũng chỉ tốn vài chục KB.
- Kết quả probe được cache trong phiên (nội dung file bất biến).
- Kích thước file thật lấy từ header `Content-Range` — không cần request thêm.
- **CivitAI API key** (tuỳ chọn): dán ở tab CivitAI để xem/probe model giới hạn tuổi hoặc cần đăng
  nhập. Key chỉ lưu trong `localStorage` của trình duyệt, gửi kèm request tới CivitAI qua
  `Authorization: Bearer …`, không ghi ra đĩa.

### ⚖️ So sánh 2 model
- Tab **So sánh**: ô A/B nhận cả đường dẫn local lẫn URL CivitAI
  (link trang model → tự chọn file `.safetensors` chính; nút 📁 mở trình duyệt file).
- Bảng đối chiếu 20 tiêu chí (nguồn, kích thước, kind, kiến trúc, backbone, thành phần, variant,
  dtype, quant, tensors, tham số, metadata training…), ô khác biệt được tô vàng + đếm số dòng lệch.
- Có thể so local ↔ local, local ↔ CivitAI, hoặc CivitAI ↔ CivitAI.

### 🖱️ Menu chuột phải Windows (Explorer)
Cài một lần (không cần admin, chỉ ghi HKCU):

```
powershell -ExecutionPolicy Bypass -File install_context_menu.ps1
```

Sau đó chuột phải bất kỳ file `.safetensors` → **"Analyze with Model Lab"**:
server tự khởi động ẩn (pythonw, không hiện console) nếu chưa chạy,
rồi mở browser tới trang phân tích file đó (đường dẫn có dấu tiếng Việt được encode UTF-8 chuẩn).
Gỡ bằng cùng script với `-Uninstall`.

## HTTP API

| Method | Endpoint | Mô tả |
|---|---|---|
| GET | `/api/health` | `{ok, service, version}` — dùng để kiểm tra server đang chạy |
| GET | `/api/config` | phiên bản + thư mục mặc định |
| GET | `/api/browse?dir=…` | liệt kê thư mục con + file `.safetensors` |
| GET | `/api/analyze?path=…&hash=0\|1` | phân tích file local (đọc header; `hash=1` tính luôn SHA256) |
| GET | `/api/hash?path=…` | tính SHA256 toàn file (cache theo mtime + size) |
| GET | `/api/resolve?url=…[&token=…]` | chuẩn hoá link CivitAI → danh sách version/file hoặc link tải |
| POST | `/api/analyze-remote` | body `{url, token?}` — range-peek header file từ xa |

## Files

| File | Vai trò |
|---|---|
| `app.py` | HTTP server (stdlib `http.server`): browse, analyze local, hash, resolve + range-peek CivitAI |
| `model_probe.py` | Port gọn từ sd.next: đọc header, fingerprint kiến trúc, dtype/quant, metadata, components + parts breakdown (schema v7) |
| `index.html` + `app.js` | UI (tiếng Việt, dark theme, không framework) |
| `send_to_lab.vbs` | Launcher cho context menu: tự bật server ẩn + mở browser tới `?path=…` |
| `install_context_menu.ps1` | Cài/gỡ mục "Analyze with Model Lab" trong menu chuột phải (HKCU) |
| `smoke_test.py` | Test offline (stdlib `unittest`): probe synthetic, HTTP server, range-peek qua fake CDN |

## Kiểm thử

```bash
python smoke_test.py
```

Chạy offline, không cần mạng — dùng safetensors tổng hợp + HTTP server giả lập Range request.

## Bảo mật & riêng tư

- Server chỉ bind `127.0.0.1`, kiểm tra header `Host`/`Origin` (chặn DNS rebinding và trang web
  khác gọi lén), chỉ nhận URL `http/https` cho phần remote.
- App **không upload file** đi đâu cả; remote chỉ đọc vài chục KB header bằng Range request.
- SHA256 chỉ đọc file local khi bạn bấm phân tích model; UI tính nền sau khi kết quả hiện ra,
  tab So sánh thì không tính hash.
- API key CivitAI (nếu dùng) nằm trong `localStorage` của trình duyệt, không lưu phía server.

## Giới hạn

- Chỉ `.safetensors` — file GGUF/zip-PyTorch sẽ được báo lỗi rõ ràng thay vì parse sai.
- SHA256 local phải đọc trọn file — chạy nền trên UI, chậm với file rất lớn; cache theo mtime/size.
- Chưa hỗ trợ link Hugging Face; `civitai.red` được chuẩn hoá về `civitai.com`.
- Model bị CivitAI giới hạn tuổi/đăng nhập cần điền API key.

## Ghi công

- Ý tưởng & logic fingerprint dựa trên [sd.next](https://github.com/vladmandic/sdnext) của Vladimir Mandic (MIT License).
- Định dạng header theo [safetensors](https://github.com/huggingface/safetensors).
