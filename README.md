# DoRA · Tái lập thực nghiệm của bài báo

| Thông tin | Nội dung |
| --- | --- |
| Tên học phần | Cần bổ sung |
| Lớp học phần | Cần bổ sung |
| Tên đề tài | DoRA: Weight-Decomposed Low-Rank Adaptation |
| Thành viên và GitHub ID | Cần bổ sung |

Nhóm sẽ tự triển khai DoRA và tái lập các nhóm thực nghiệm trong bài v6. Mỗi thành viên phụ trách dữ liệu, mô hình, huấn luyện, đánh giá và báo cáo của một nhánh. [Bài báo DoRA](https://arxiv.org/abs/2402.09353v6)

## Các nhánh thực nghiệm

- `team/01-commonsense` · Suy luận ngôn ngữ, quét rank và lựa chọn mô-đun.
- `team/02-multimodal` · VL-BART, LLaVA và phân tích độ lớn, hướng trọng số.
- `team/03-extensions` · DVoRA/MT-Bench, QDoRA/Orca-Math và SDXL DreamBooth.

Xem [hướng dẫn phân công](huong-dan-phan-cong.html) để biết ma trận bảng, hình và phần bàn giao của từng nhánh. Hướng dẫn cài đặt và lệnh chạy sẽ được bổ sung cùng mã triển khai.

## Adapter dùng chung

`src/dora.py` cung cấp `DoRALinear` cho lớp `torch.nn.Linear`, gồm chế độ detach norm, chỉ học độ lớn (rank 0) và gộp trọng số để suy luận. Các nhánh dùng module này khi lớp nền là Linear PyTorch chuẩn. Phần lượng tử hóa, VeRA hoặc lớp tích chập thuộc pipeline riêng của nhánh tương ứng.

```python
from src.dora import DoRALinear

attention.q_proj = DoRALinear(attention.q_proj, rank=32, alpha=64, dropout=0.05)
```

Chạy kiểm tra chung từ thư mục gốc bằng `python -m unittest discover -s tests` trong môi trường có PyTorch.
