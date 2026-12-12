# Demo 3 Thực nghiệm Mở rộng DoRA (`demos/extensions`)

Ứng dụng Gradio cho phép **xem/đối chiếu kết quả đã chạy** và **chạy Live Inference bằng GPU trên Google Colab** (mở link `.gradio.live` trên trình duyệt máy cá nhân):

1. **TN1 — SDXL DreamBooth (`LoRA` vs `DoRA`):** So sánh ảnh theo từng bộ (`3d_icon`, `lego`) và từng `seed`, hoặc gõ prompt mới giữ token `TOK` để sinh cặp ảnh đối chứng trên GPU.
2. **TN2 — QDoRA Orca-Math (`Zero-shot`, `Five-shot`, `QLoRA`, `QDoRA`):** Lọc câu theo nhóm đúng/sai (`Chỉ QDoRA đúng`, `Chỉ QLoRA đúng`, ...), xem lời giải từng bước hoặc nhập bài toán mới để giải trực tiếp.
3. **TN3 — DVoRA MT-Bench (`LoRA`, `DoRA`, `VeRA`, `DVoRA`):** Duyệt câu hỏi MT-Bench theo cỡ mẫu (`1k`, `10k`) kèm điểm Judge, hoặc gửi câu hỏi mới để so sánh trực tiếp câu trả lời giữa các phương pháp.

## Chạy trên Google Colab (Khuyên dùng — có link web mở trên máy Local + dùng GPU Colab)

1. Mở [Demo_Extensions_Colab.ipynb](Demo_Extensions_Colab.ipynb) trên Google Colab (chọn **GPU L4** hoặc **A100** nếu muốn Live Inference).
2. Mount Google Drive chứa 3 thư mục kết quả:
   - `/content/drive/MyDrive/DoRA_sdxl_te` (TN1)
   - `/content/drive/MyDrive/DoRA_orcamath_opt` (TN2)
   - `/content/drive/MyDrive/DoRA_extensions_v2` (TN3)
3. Chạy hết các cell → bấm vào link `https://...gradio.live` in ra ở cell cuối trên trình duyệt máy bạn.

> Lưu ý: Để vừa với VRAM `24GB` trên GPU đơn (`L4`), app tự xả model cũ khỏi GPU trước khi nạp model của tab mới.

## Kiểm thử cục bộ (không cần GPU/Gradio)

```bash
python3 -m unittest demos/extensions/test_demo.py
```
