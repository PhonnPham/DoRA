# Notebook tái lập DoRA Commonsense

Đọc [cham_dora.py](cham_dora.py) từ trên xuống để xem bốn bước chọn cấu hình, chuẩn bị dữ liệu, chấm và đọc kết quả. Notebook là một script Python có các đoạn `# %%`, có thể mở trực tiếp trong trình soạn thảo hoặc chạy bằng terminal.

| Dòng trong Bảng 1 | Rank | Alpha | Ý nghĩa |
| --- | ---: | ---: | --- |
| DoRA† | 16 | 32 | Giảm một nửa rank của thành phần cập nhật hướng |
| DoRA | 32 | 64 | Giữ rank 32 như LoRA đối chứng |

Cả hai tách trọng số thành độ lớn và hướng, học độ lớn và cập nhật hướng bằng hai ma trận hạng thấp. Rank 16 dùng ít tham số adapter hơn. Tỉ số α/r bằng 2 ở cả hai cấu hình. Ký hiệu † là dấu tác giả đặt cho cấu hình giảm rank. Các mốc trong báo cáo ghép theo từng model và rank. [Bảng 1 và Bảng 8](https://arxiv.org/html/2402.09353v6#S5.T1) · [Checkpoint chính thức](https://github.com/NVlabs/DoRA/tree/main/commonsense_reasoning#finetuning-and-evaluating-llama2-7b--llama3-8b)

## Chạy lại

Trên máy có hai GPU CUDA, cài các thư viện bằng `python -m pip install -r experiments/commonsense/requirements-study.txt`. Ví dụ sau chạy thử 20 câu PIQA trên LLaMA3-8B DoRA rank 32.

```bash
python notebooks/commonsense/cham_dora.py --model llama3-8b --rank 32 --tasks piqa --smoke --verified-mirror
```

Bỏ `--smoke` để chấm đủ split. Các nhóm chấm dùng cùng bộ kiểm thử, beam search 4, tối đa 32 token sinh và batch chấm 4. Đổi `--tasks` để chấm thêm tập khác bằng cùng thư mục output. Script kiểm tra các đoạn dự đoán đã lưu trước khi tiếp tục.

## Bản tải từ Kaggle

Thư mục [kaggle](kaggle) lưu mã Python và metadata của các phiên API. Bản tải chính xác của hai phiên đầu có một dòng dài chứa snapshot Git nén ở đầu. Phần dưới dòng đó là mã thực thi. Bản mẫu ở đầu trang trình bày lại cùng luồng đọc mã trong repo.

| Phiên đầu | Bộ kiểm thử | Mã tải về |
| --- | --- | --- |
| LLaMA2-7B DoRA† | BoolQ, PIQA, ARC-c | [Python](kaggle/llama2-7b-r16-phase1/dora-study-reproduction-llama2-7b-reprodu-3e7a34f3.py) |
| LLaMA3-8B DoRA† | BoolQ, PIQA, ARC-c | [Python](kaggle/llama3-8b-r16-phase1/dora-study-reproduction-llama3-8b-reprodu-3679992a.py) |
| LLaMA2-7B DoRA†, phiên tiếp theo | HellaSwag | [Python](kaggle/llama2-7b-r16-phase2/dora-study-reproduction-llama2-7b-reprodu-6a19e014.py) |
| LLaMA3-8B DoRA†, phiên tiếp theo | HellaSwag | [Python](kaggle/llama3-8b-r16-phase2/dora-study-reproduction-llama3-8b-reprodu-88eaa9e7.py) |
| LLaMA2-7B DoRA | Chạy thử 20 câu mỗi bộ | [Python](kaggle/llama2-7b-r32-smoke/dora-study-reproduction-llama2-7b-r32-smo-c12ea12e.py) |
| LLaMA3-8B DoRA | Chạy thử 20 câu mỗi bộ | [Python](kaggle/llama3-8b-r32-smoke/dora-study-reproduction-llama3-8b-r32-smo-78cc03ca.py) |
| LLaMA2-7B DoRA | BoolQ, PIQA, ARC-c | [Python](kaggle/llama2-7b-r32-phase1/dora-study-reproduction-llama2-7b-r32-rep-57f1346b.py) |
| LLaMA2-7B DoRA, phiên tiếp theo | HellaSwag | [Python](kaggle/llama2-7b-r32-phase2/dora-study-reproduction-llama2-7b-r32-rep-dbb49f97.py) |
| LLaMA3-8B DoRA | BoolQ, PIQA, ARC-c | [Python](kaggle/llama3-8b-r32-phase1/dora-study-reproduction-llama3-8b-r32-rep-e4e709a3.py) |
| LLaMA3-8B DoRA, phiên tiếp theo | HellaSwag | [Python](kaggle/llama3-8b-r32-phase2/dora-study-reproduction-llama3-8b-r32-rep-d5ce8ae8.py) |

Điểm và bằng chứng của các split đã chấm nằm ở [kết quả Commonsense](../../experiments/commonsense/results).
