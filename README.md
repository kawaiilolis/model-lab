# 🧪 Model Lab

Mini app phân tích model `.safetensors` — cảm hứng từ tính năng peek/analyze của
[sd.next](https://github.com/vladmandic/sdnext) (`modules/model_probe.py` + `modules/civitai/peek_civitai.py`).

**Ý tưởng cốt lõi:** file safetensors mở đầu bằng 8 byte (độ dài, little-endian)
rồi đến JSON header mô tả từng tensor (tên, shape, dtype). Chỉ cần đọc ~vài chục KB
đầu là biết model gì — **không cần tải hay đọc dữ liệu tensor**. Với file trên
CivitAI, dùng HTTP Range request để lấy đúng phần header đó.

## Chạy

```
python app.py
```

Mở http://127.0.0.1:8777 (chỉ bind localhost; dùng Python standard library thuần, không cần cài gì thêm).

## Tính năng

### 📁 Model cục bộ
- Duyệt thư mục (mặc định trỏ vào `sdnext\models`), nhấp file để phân tích, hoặc dán đường dẫn đầy đủ.
- Phân tích: kind (checkpoint / LoRA / VAE / text-encoder), kiến trúc + độ tin cậy
  (SD1.x/2.x, SDXL, SD3, FLUX.1/2, Chroma, Qwen-Image, Wan, Anima, Z-Image…), dtype,
  số tensor/tham số, quant (comfy_quant / fp8), metadata (`modelspec.*`, `ss_*`),
  tag phổ biến từ `ss_tag_frequency`, SHA256 (tính on-the-fly, có cache).
- **Backbone**: nhận diện lõi diffusion là **UNet** (SD1.x/SDXL) hay **DiT/Transformer**
  (SD3/FLUX/Qwen/Wan/Anima…) — từ family đã detect hoặc từ cấu trúc key.
- **Thành phần trong file**: breakdown các nhóm có trong file kèm số tensor/tham số —
  Diffusion (UNet/DiT), Text Encoder, VAE. Full checkpoint hiện cả 3; LoRA hiện
  phần target vào UNet vs Text Encoder; file diffusion-only chỉ có 1 nhóm.

### 🔗 CivitAI URL
- Dán **link trang model** (`civitai.com/models/<id>/…`) → app gọi API
  `civitai.com/api/v1/models/<id>` liệt kê version + file để bạn chọn.
- Dán **link tải** (`civitai.com/api/download/models/<id>`) → probe thẳng.
- Probe = 2 Range request (byte 0–7 rồi header), file 6GB cũng chỉ tốn vài chục KB.
- Kết quả probe được cache trong phiên (nội dung file bất biến).
- Kích thước file thật lấy từ header `Content-Range` — không cần request thêm.

### ⚖️ So sánh 2 model
- Tab **So sánh**: ô A/B nhận cả đường dẫn local lẫn URL CivitAI
  (link trang model → tự chọn file `.safetensors` chính; nút 📁 mở trình duyệt file).
- Bảng đối chiếu 18 tiêu chí (kind, kiến trúc, dtype, tham số, quant, metadata training…),
  ô khác biệt được tô vàng + đếm số dòng lệch.
- Có thể so local ↔ local, local ↔ CivitAI, hoặc CivitAI ↔ CivitAI.

### 🖱️ Menu chuột phải Windows (Explorer)
Cài một lần (không cần admin, chỉ ghi HKCU):

```
powershell -ExecutionPolicy Bypass -File install_context_menu.ps1
```

Sau đó chuột phải bất kỳ file `.safetensors` → **"Analyze with Model Lab"**:
server tự khởi động ẩn (pythonw, không hiện console) nếu chưa chạy,
rồi mở browser tới trang phân tích file đó. Gỡ bằng cùng script với `-Uninstall`.

## Files

| File | Vai trò |
|---|---|
| `app.py` | HTTP server (stdlib `http.server`): browse, analyze local, resolve + range-peek CivitAI, `/api/health` |
| `model_probe.py` | Port gọn từ sd.next: đọc header, fingerprint kiến trúc, dtype/quant, metadata |
| `index.html` + `app.js` | UI (tiếng Việt, dark theme, không framework) |
| `send_to_lab.vbs` | Launcher cho context menu: tự bật server ẩn + mở browser tới `?path=…` |
| `install_context_menu.ps1` | Cài/gỡ mục "Analyze with Model Lab" trong menu chuột phải (HKCU) |

## Giới hạn

- Chỉ `.safetensors` (file GGUF sẽ được báo rõ ràng thay vì parse sai).
- SHA256 local phải đọc trọn file — chỉ tính khi bấm phân tích, chậm với file lớn.
- civitai.red không được hỗ trợ riêng (sd.next có normalize sang civitai.com).
