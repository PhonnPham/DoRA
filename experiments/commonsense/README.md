# Commonsense · Tái lập DoRA

Lượt đầu theo workflow dùng LLaMA2-7B, DoRA rank 32 và tám bộ chấm của Bảng 1. `inputs.json` ghi revision checkpoint/tokenizer, SHA-256 và số mẫu của dữ liệu, cấu hình Bảng 8 và các tham số bổ sung từ script LLaMA2-7B. Với LLaMA-7B rank 32, manifest ưu tiên LR 1e−4 của Bảng 8. Script tham chiếu của LLaMA-7B đặt LR 2e−4. [Bảng 8](https://arxiv.org/html/2402.09353v6#A1.SS3) · [Script LLaMA2-7B](https://raw.githubusercontent.com/NVlabs/DoRA/7e2f10abbe8efe212c8fca1d983ae1d04ef13a18/commonsense_reasoning/llama2_7B_DoRA.sh) · [Script LLaMA-7B](https://raw.githubusercontent.com/NVlabs/DoRA/7e2f10abbe8efe212c8fca1d983ae1d04ef13a18/commonsense_reasoning/llama_7B_Dora.sh)

## Kiểm tra checkpoint

| Checkpoint | Kết quả kiểm tra tệp ở revision ghim | Dung lượng trọng số |
| --- | --- | --- |
| `yahma/llama-7b-hf` | Metadata của tokenizer và shard đầu trả về ở revision đã ghim. Đây là repo trong script tác giả. | 12,55 GiB |
| `huggyllama/llama-13b` | Metadata của tokenizer và shard đầu trả về. Đây là checkpoint ứng viên vì các script tham chiếu đã kiểm tra chưa xác định repo 13B. Cần xác nhận nguồn trước lượt tái lập 13B chính thức. | 24,24 GiB |
| `meta-llama/Llama-2-7b-hf` | Tokenizer và hai shard có phản hồi cho phép tải bằng token đọc tại revision ghim, kiểm tra lại ngày 11/12/2026. | 12,55 GiB |
| `meta-llama/Meta-Llama-3-8B` | Tokenizer và bốn shard có phản hồi cho phép tải bằng token đọc tại revision ghim, kiểm tra lại ngày 11/12/2026. | 14,96 GiB |

Yêu cầu quyền từ trang model bằng tài khoản Hugging Face sẽ chạy thí nghiệm. Sau khi quyền được duyệt, dùng token đọc của tài khoản đó làm secret `HF_TOKEN` trong notebook riêng tư. [LLaMA2-7B](https://huggingface.co/meta-llama/Llama-2-7b-hf) · [LLaMA3-8B](https://huggingface.co/meta-llama/Meta-Llama-3-8B) · [Quyền truy cập model](https://huggingface.co/docs/hub/models-gated)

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

## Chạy pipeline

Tạo môi trường Python 3.11, cài PyTorch phù hợp với máy, rồi cài phụ thuộc của nhánh. Cần PyTorch từ 2.6 để nạp trọng số `.bin` ghim cho LLaMA-7B. Lượt pilot dùng SafeTensors và đã chạy với PyTorch 2.2.2. Với checkpoint Meta giới hạn truy cập, đăng nhập Hugging Face bằng tài khoản đã được cấp quyền cho model. Sử dụng quyền đọc qua Hugging Face Hub. [Các checkpoint và cách chạy của tác giả](https://github.com/NVlabs/DoRA/tree/7e2f10abbe8efe212c8fca1d983ae1d04ef13a18/commonsense_reasoning)

```sh
python -m pip install -r experiments/commonsense/requirements.txt
python -m unittest discover -s tests -v
python -m experiments.commonsense.matrix
```

### Lượt paper đầu tiên

```sh
python -m experiments.commonsense.train --case table1-llama2-7b-dora-r32 --device cuda
python -m experiments.commonsense.evaluate \
  --run-dir runs/commonsense/table1-llama2-7b-dora-r32 --device cuda --measure-weights
```

Train dùng AdamW, batch hiệu dụng 16, lịch tuyến tính và dev loss để chọn adapter tốt nhất. Bộ chấm nạp lại adapter, gộp trọng số và dùng beam search 4 nhánh, tối đa 32 token mới. Accuracy tính trên toàn bộ mẫu, kể cả phản hồi sai định dạng. Tám parser giữ quy tắc khớp đầu tiên của mã tham chiếu. Mỗi lượt lưu cấu hình, revision, commit, log loss, số tham số học, thời gian, peak CUDA memory khi có CUDA, adapter và dự đoán theo ID dưới `runs/commonsense/<case>/`. [Mã chấm tham chiếu](https://raw.githubusercontent.com/NVlabs/DoRA/7e2f10abbe8efe212c8fca1d983ae1d04ef13a18/commonsense_reasoning/commonsense_evaluate.py)

Nếu phải điều chỉnh micro-batch, dùng `--micro-batch-size` và giữ batch hiệu dụng 16. Lượt khác cấu hình gốc được đánh dấu `adjusted`. Dùng `--run-dir` riêng cho lượt thử để giữ provenance các lần chạy. Nếu train hoặc đánh giá bị gián đoạn, log và adapter đã lưu vẫn nằm trong thư mục cũ. Bắt đầu lượt mới trong thư mục khác để giữ lại dữ liệu chẩn đoán.

### Chạy từng bảng và dựng hình

```sh
python -m experiments.commonsense.matrix --table 1 --execute
python -m experiments.commonsense.matrix --table 6 7 15 --execute
python -m experiments.commonsense.report --output runs/commonsense/report --html
```

`--html` xuất `report.html` tự chứa theo cấu trúc IMRaD cùng các bảng CSV và hình. Báo cáo ghi tiến độ theo tập test đầy đủ và chỉ tính chênh lệch trực tiếp ở lượt đúng cấu hình.

- **Bảng 1:** DoRA và DoRA† trên bốn backbone, cùng các lượt LoRA. Các baseline từ Hu và cộng sự ở LLaMA-7B/13B giữ nguyên nguồn. Lượt LoRA của nhóm trên hai backbone này được xếp vào `baseline-comparison`. Với LLaMA-13B, checkpoint ứng viên và thông tin nguồn nằm trong mục kiểm tra ở trên.
- **Bảng 6:** DoRA chuẩn trên Q/K/V/Up/Down và bản chỉ cập nhật hướng ở Q/K/V, học thêm độ lớn trên O/Gate/Up/Down. Lượt QKV LLaMA-7B lấy LR 2e−4 từ script ablation. Lượt 13B dùng checkpoint ứng viên. [Script QKV](https://raw.githubusercontent.com/NVlabs/DoRA/7e2f10abbe8efe212c8fca1d983ae1d04ef13a18/commonsense_reasoning/llama_7B_Dora_qkv.sh)
- **Bảng 7:** Hai cấu hình LLaMA-7B đối chứng có cùng tham số. Mình diễn giải batch 16 là batch hiệu dụng với micro-batch 4 và tích lũy 4 bước. Mức đo cục bộ là peak allocation/reservation của PyTorch.
- **Bảng 15 và Hình 5:** So LoRA và DoRA tại năm rank 4/8/16/32/64. `paper_reference.json` lấy số từ PDF v6. Một số baseline trong README của tác giả được chạy theo cấu hình khác và có số khác so với bảng. Các cột gốc và cột tự đo trong report luôn được ghi riêng.
- **Hình 3 và 8:** Dùng `--measure-weights` với lượt DoRA và LoRA LLaMA2-7B rank 32 để xuất ΔM và ΔD theo từng tầng Q/K/V từ trọng số đã gộp so với backbone. Report dựng SVG theo số liệu tự đo, còn các ô chưa chạy trong CSV giữ trạng thái `not_run`. [DoRA v6](https://arxiv.org/html/2402.09353v6)

### Pilot CPU

Dùng checkpoint công khai SmolLM2-135M có kiến trúc LLaMA để kiểm tra train, lưu/nạp, bộ chấm và đầu ra. Chạy từng biến thể với cùng tập con và cấu hình trước khi so sánh bất kỳ chỉ số nào. [Checkpoint pilot](https://huggingface.co/HuggingFaceTB/SmolLM2-135M/tree/93efa2f097d58c2a74874c7e644dbc9b0cee75a2)

```sh
python -m experiments.commonsense.train --case pilot-dora --device cpu --threads 4
python -m experiments.commonsense.evaluate --run-dir runs/commonsense/pilot-dora \
  --device cpu --threads 4 --limit 4 --beams 1 --max-new-tokens 16 \
  --batch-size 2 --measure-weights
```

Đổi case thành `pilot-lora`, `pilot-dora-full` hoặc `pilot-dora-qkv` để kiểm tra các biến thể. Pilot có backbone, rank và ngân sách khác bài gốc. Báo cáo giữ số pilot riêng với các bảng DoRA v6.

## Kaggle GPU

`kaggle_bundle.py` lấy mã đã commit từ Git, tạo gói notebook riêng tư và bật GPU cùng Internet. Gói dùng revision của Git cho provenance, tải dữ liệu từ manifest khi chạy, và giữ log, adapter cùng dự đoán trong output của notebook. [Tài liệu Kaggle CLI](https://github.com/Kaggle/kaggle-cli/blob/main/docs/kernels.md)

Kaggle CLI đọc token mới từ `~/.kaggle/access_token` hoặc file legacy từ `~/.kaggle/kaggle.json`. Với một case Meta, tạo notebook bằng `kaggle kernels push --no-run` trước, gán secret `HF_TOKEN` trong notebook, rồi chạy. Token đó phải thuộc tài khoản đã được Meta cấp quyền model tương ứng. [Xác thực CLI](https://github.com/Kaggle/kaggle-cli/blob/main/docs/README.md#authentication) · [Kaggle Secrets](https://github.com/Kaggle/kaggle-cli/blob/main/docs/kernels.md#using-secrets-in-kernels)

```sh
python -m experiments.commonsense.kaggle_bundle \
  --owner <kaggle-username> --output runs/commonsense/kaggle-pilot
kaggle kernels push -p runs/commonsense/kaggle-pilot --accelerator NvidiaTeslaT4 -t 900
```

Mặc định gói dùng SmolLM2-135M để thử CUDA. Dùng `--case table1-llama-7b-dora-r32` để thử hai bước với checkpoint công khai. Thêm `--extended` để thử 12 bước trên 192 mẫu train, 16 mẫu dev và 12 mẫu mỗi bộ test. Lượt hai bước dùng warmup 0 để cả hai bước có LR dương. Lượt 12 bước dùng warmup 1. Cả hai giữ batch hiệu dụng 16 và dùng micro-batch 1. Dùng `--full` cho cấu hình bài báo, với lịch warmup 100 bước từ manifest.

### Ba cấu hình cho bài tập cuối kỳ

DoRA rank 32 so với LoRA rank 32 cho phép đối chiếu phương pháp trên cùng backbone và rank. DoRA rank 32 so với DoRA rank 16 cho phép đo ảnh hưởng của rank với cùng thuật toán. Bảng 15 của DoRA v6 công bố đủ ba mốc tương ứng. LLaMA-7B đã được kiểm tra trên T4 và nạp từ checkpoint công khai của script tác giả. [DoRA v6](https://arxiv.org/html/2402.09353v6)

Cả ba dùng seed 42, cùng 320 mẫu train, 24 dev, 20 mẫu mỗi bộ test, 20 bước thử, micro-batch 1, batch hiệu dụng 16, LR 1e−4 và warmup một bước. Giữ FP16 với scale khởi tạo 1024, beam 4 và tối đa 32 token mới. Báo cáo tính hai phép so sánh theo đúng ID câu hỏi chung. Các mốc Bảng 15 dùng để tham chiếu trên dữ liệu đầy đủ.

Từ lượt LLaMA-7B đã đo, mỗi case cần khoảng `20 × 19,98 + 160 × 2,73 ≈ 837 giây` cho train và chấm. Hai T4 xử lý được hai case cùng lúc khi Kaggle cấp đủ thiết bị. Một T4 chạy tuần tự khoảng 42 phút trước thời gian tải model và cài đặt. Phiên được giới hạn 60 phút.

```sh
python -m experiments.commonsense.kaggle_bundle --owner <kaggle-username> \
  --comparison --output runs/commonsense/kaggle-paired-comparison
kaggle kernels push -p runs/commonsense/kaggle-paired-comparison --accelerator NvidiaTeslaT4 -t 3600
python -m experiments.commonsense.paired_report \
  --runs-dir runs/commonsense/kaggle-paired-comparison-output \
  --output runs/commonsense/paired-report --notebook-url <kaggle-notebook-url>
```

Khi tải output về để tạo báo cáo, giữ `run.json`, `train.jsonl`, `test/evaluation.json` và tám tệp dự đoán `test/*.jsonl` cho từng cấu hình. Báo cáo xuất HTML tự chứa, cấu hình và log JSON, cùng dự đoán theo ID.

### Kiểm tra rank thấp và mục tiêu huấn luyện

Giữ BoolQ, PIQA và ARC-e vì chúng kiểm tra ba kiểu nhãn và có các hàng đối chiếu rank 4, 8 và 32 trong Bảng 15. Các số rank 32 trên ba bộ này cũng có ở Bảng 1. Chấm đúng 40 câu cố định mỗi bộ, trong đó giữ 20 câu từ lượt trước. Tính trung bình tham chiếu của bài báo trên cùng ba bộ. [DoRA v6](https://arxiv.org/html/2402.09353v6)

Cả bốn cấu hình dùng 896 mẫu train, 120 mẫu dev, 56 bước thử và LR 2e−4 theo script LLaMA-7B. Cặp DoRA rank 32 nhận cùng tensor đầu vào, chỉ thay cách tính loss toàn chuỗi hoặc loss đáp án. Hai rank 4 và 8 dùng loss đáp án. Với prompt vượt cutoff, cả bốn lượt giữ phần đuôi chứa đáp án. Micro-batch 1 và warmup 4 giúp chạy trong ngân sách. Từ tốc độ DoRA rank 32 đo trước đó, dự kiến khoảng 50–55 phút trên hai T4 và đặt giới hạn một giờ.

```sh
python -m experiments.commonsense.audit_focus --output runs/commonsense/focus-audit.json
python -m experiments.commonsense.kaggle_bundle --owner <kaggle-username> \
  --focused --output runs/commonsense/kaggle-focused-ranks
kaggle kernels push -p runs/commonsense/kaggle-focused-ranks --accelerator NvidiaTeslaT4 -t 3600
python -m experiments.commonsense.focused_report \
  --runs-dir runs/commonsense/kaggle-focused-ranks-output \
  --audit runs/commonsense/focus-audit.json --output runs/commonsense/focused-report \
  --notebook-url <kaggle-notebook-url>
```

`--follow-up` giữ loss toàn chuỗi cho rank 4 và 8 với cùng 56 bước. Nó chạy thêm rank 32 trên 1.536
mẫu train với 96 bước, chọn adapter theo dev loss tại bước 48 hoặc 96. Trong cấp phát hai T4,
một card chạy hai rank thấp tuần tự và card còn lại chạy rank 32. Giới hạn phiên gợi ý là 3.180 giây.
Để gộp hai phiên, truyền output và URL của phiên sau vào `--follow-up-runs-dir` và `--follow-up-url`.
