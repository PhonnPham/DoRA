# DoRA · Tái lập thực nghiệm của bài báo

| Thông tin | Nội dung |
| --- | --- |
| Tên học phần | Hệ thống thông minh |
| Lớp học phần | 22Nh10 |
| Tên đề tài | DoRA: Weight-Decomposed Low-Rank Adaptation |

| Thành viên | Mã sinh viên | GitHub ID | Phần phụ trách |
| --- | --- | --- | --- |
| Phạm Văn Phôn | 102220161 | [`PhonnPham`](https://github.com/PhonnPham) | Commonsense |
| Nguyễn Thành Nam | 102220157 | [`thanhnam1307`](https://github.com/thanhnam1307) | Đa phương thức |
| Phạm Quốc Đức | 102220057 | [`phamquocduc`](https://github.com/phamquocduc) | Thực nghiệm mở rộng |

Nhóm triển khai bộ đánh giá commonsense với adapter công bố và tự tinh chỉnh adapter trên các cấu hình điều chỉnh cho đa phương thức, toán lời văn, học chỉ dẫn và sinh ảnh. [Bài báo DoRA v6](https://arxiv.org/abs/2402.09353v6)

## Báo cáo cuối kỳ

- [Báo cáo PDF](Bao-cao-cuoi-ky-DoRA/Bao-cao-DoRA-Chinh-thuc.pdf)
- [Bản Word để chỉnh sửa](Bao-cao-cuoi-ky-DoRA/Bao-cao-DoRA-Chinh-thuc.docx)
- [Slide trình bày](Bao-cao-cuoi-ky-DoRA/Trinh-bay-DoRA-Chinh-thuc.pptx)

## Mã nguồn, dữ liệu và kết quả

| Nhánh | Hướng dẫn chạy và chuẩn bị dữ liệu | Kết quả |
| --- | --- | --- |
| `team/01-commonsense` | [Thiết lập và lệnh chạy](experiments/commonsense/README.md), [dữ liệu và revision đã ghim](experiments/commonsense/inputs.json), [notebook Kaggle](notebooks/commonsense/README.md) | [CSV đối chiếu sáu benchmark](experiments/commonsense/results/dora-paper-comparison.csv) |
| `team/02-multimodal` | [Chuẩn bị đặc trưng ảnh, Colab và cấu hình VL-BART/LLaVA](experiments/multimodal/README.md) | [Bảng điểm và thiết lập thực tế](experiments/multimodal/results/RESULTS_SUMMARY.md) |
| `team/03-extensions` | [Thiết lập Colab, cleaned Alpaca, Orca-Math và SDXL](experiments/extensions/README.md) | [Notebook tổng hợp](experiments/extensions/Visualize_Report_Colab.ipynb), [log Orca-Math rank 8](experiments/extensions/QDoRA_OrcaMath_Colab.ipynb) |

Xem [hướng dẫn phân công](huong-dan-phan-cong.html) để biết các bảng và hình tương ứng trong bài báo.

## Adapter dùng chung

`src/dora.py` cung cấp `DoRALinear` cho lớp `torch.nn.Linear`, gồm chế độ detach norm, chỉ học độ lớn (rank 0) và gộp trọng số để suy luận. Các nhánh dùng module này khi lớp nền là Linear PyTorch chuẩn. Phần lượng tử hóa, VeRA hoặc lớp tích chập thuộc pipeline riêng của nhánh tương ứng.

```python
from src.dora import DoRALinear

attention.q_proj = DoRALinear(attention.q_proj, rank=32, alpha=64, dropout=0.05)
```

Chạy kiểm tra chung từ thư mục gốc bằng `python -m unittest discover -s tests` trong môi trường có PyTorch.
