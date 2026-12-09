# Commonsense · Khóa đầu vào

Lượt đầu theo workflow dùng LLaMA2-7B, DoRA rank 32 và tám bộ chấm của Bảng 1. `inputs.json` ghi revision checkpoint/tokenizer, SHA-256 và số mẫu của dữ liệu, cấu hình Bảng 8 và các tham số bổ sung từ script LLaMA2-7B. Với LLaMA-7B rank 32, manifest ưu tiên LR 1e−4 của Bảng 8. Script tham chiếu của LLaMA-7B đặt LR 2e−4. [Bảng 8](https://arxiv.org/html/2402.09353v6#A1.SS3) · [Script LLaMA2-7B](https://raw.githubusercontent.com/NVlabs/DoRA/7e2f10abbe8efe212c8fca1d983ae1d04ef13a18/commonsense_reasoning/llama2_7B_DoRA.sh) · [Script LLaMA-7B](https://raw.githubusercontent.com/NVlabs/DoRA/7e2f10abbe8efe212c8fca1d983ae1d04ef13a18/commonsense_reasoning/llama_7B_Dora.sh)

## Kiểm tra checkpoint

| Checkpoint | Kết quả kiểm tra tệp ở revision ghim | Dung lượng trọng số |
| --- | --- | --- |
| `yahma/llama-7b-hf` | Metadata của tokenizer và shard đầu trả về ở revision đã ghim. Đây là repo trong script tác giả. | 12,55 GiB |
| `huggyllama/llama-13b` | Metadata của tokenizer và shard đầu trả về. Đây là checkpoint ứng viên vì các script tham chiếu đã kiểm tra chưa xác định repo 13B. Cần xác nhận nguồn trước lượt tái lập 13B chính thức. | 24,24 GiB |
| `meta-llama/Llama-2-7b-hf` | Metadata repo có revision. Tokenizer và shard đầu trả HTTP 401 khi truy cập ẩn danh. | 12,55 GiB |
| `meta-llama/Meta-Llama-3-8B` | Metadata repo có revision. Tokenizer và shard đầu trả HTTP 401 khi truy cập ẩn danh. | 14,96 GiB |

Máy kiểm tra dùng macOS Intel, RAM 16 GiB, AMD Radeon R9 M370X 2 GiB VRAM và còn khoảng 4,1 GiB đĩa trống khi kiểm tra. Python 3.11.6 và PyTorch 2.2.2, MPS được PyTorch nhận diện, CUDA không khả dụng và Transformers chưa cài. Với cặp PyTorch 2.2.2 và NumPy 2.4.6 hiện tại, PyTorch báo cảnh báo tương thích NumPy. Kích thước trong bảng là trọng số trên đĩa. Lượt huấn luyện cần quyền tải checkpoint và đo peak VRAM trên máy CUDA.

## Chuẩn bị và kiểm tra dữ liệu

Dùng Python 3.11+ với NumPy. Chạy từ thư mục gốc repo.

```sh
python3 experiments/commonsense/prepare_data.py
python3 experiments/commonsense/prepare_data.py --offline
```

Lệnh đầu tải các tệp còn thiếu hoặc sai checksum từ revision đã ghim, kiểm tra SHA-256, số mẫu và schema. Lệnh thứ hai xác minh cache. Dữ liệu nằm trong `runs/commonsense/data/original/`, theo đường dẫn ở manifest. Nếu Python cài từ python.org trên macOS báo lỗi chứng chỉ, dùng bộ CA của Python hoặc chạy với `SSL_CERT_FILE` trỏ tới CA bundle đã cài.

`runs/commonsense/data/splits.json` lưu chỉ số theo thứ tự gốc, bắt đầu từ 0. ID ổn định ghép tên tập nguồn và chỉ số dòng. Train và dev trỏ đến cùng một tệp nguồn nên dùng cùng tiền tố ID. Tách 120 dev bằng permutation với seed 42 theo thiết lập tham chiếu, còn 170.300 train. Tám tập test giữ nguyên thứ tự với tổng 22.419 mẫu. Hai lượt chạy tạo cùng SHA-256 cho `splits.json`.

Kiểm tra trùng dựa trên `instruction` và `input` sau khi chuẩn hóa chữ hoa/thường và khoảng trắng. Có 29 dòng dev trùng prompt với train, 1 dòng PIQA test và 2 dòng ARC-e test trùng prompt với train. BoolQ có 3.270 mẫu và không phát hiện trùng theo tiêu chí này. Dữ liệu và cách chia được giữ theo thiết lập tham chiếu để các lượt so sánh dùng cùng đầu vào.
