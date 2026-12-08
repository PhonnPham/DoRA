# Quy trình tái lập suy luận thường thức

Nhánh `team/01-commonsense` phụ trách Bảng 1, 6, 8, 15, phần LLaMA của Bảng 7 và Hình 3, 5, 8. Lượt tích hợp đầu tiên là DoRA rank 32 trên LLaMA2-7B. Mốc BoolQ 71,8% chỉ là một ô trong Bảng 1. Đầu ra đầy đủ gồm tám điểm test và trung bình của chúng. [DoRA v6 §5.1](https://arxiv.org/html/2402.09353v6#S5.SS1)

## 1. Khóa đầu vào

1. Xác minh quyền tải và ghim revision của LLaMA-7B, LLaMA-13B, LLaMA2-7B, LLaMA3-8B và tokenizer tương ứng. Ghi GPU, phiên bản CUDA/PyTorch/Transformers, kiểu số và estimated VRAM.
2. Lấy `commonsense_170k.json` và test BoolQ, PIQA, SIQA, HellaSwag, WinoGrande, ARC-e, ARC-c, OBQA. Ghi SHA nguồn, checksum, số mẫu và quy tắc ID. Với cấu hình LLaMA2-7B tham chiếu, tách 120 dev bằng seed 42. Giữ các bộ test riêng cho lượt chấm cuối và ghi lại trùng lặp nếu có. [Nguồn dữ liệu và mã tham chiếu](https://github.com/NVlabs/DoRA/tree/7e2f10abbe8efe212c8fca1d983ae1d04ef13a18/commonsense_reasoning)
3. Lập cấu hình theo từng checkpoint. Bảng 8 dùng AdamW, lịch tuyến tính, warmup 100, batch 16, dropout 0,05, 3 epoch và Q/K/V/Up/Down. Với rank 32 dùng α = 64, với rank 16 dùng α = 32. LR tùy model và rank. Cấu hình khởi đầu LLaMA2-7B rank 32 dùng LR 2e−4, cutoff 256 và gradient checkpointing theo script. [Bảng 8](https://arxiv.org/html/2402.09353v6#A1.SS3) · [Script LLaMA2-7B](https://raw.githubusercontent.com/NVlabs/DoRA/7e2f10abbe8efe212c8fca1d983ae1d04ef13a18/commonsense_reasoning/llama2_7B_DoRA.sh)

## 2. Viết adapter và làm pilot

1. Tự triển khai adapter dùng chung ở `src/dora.py`. Giữ W₀ và bias cố định, học độ lớn m và hai ma trận A/B, tính norm theo từng đầu ra. Bắt đầu với m là norm của W₀, A Kaiming uniform và B bằng 0. Hỗ trợ hai chế độ có và không detach, cùng chế độ chỉ học độ lớn cho Bảng 6.
2. Kiểm tra logits ban đầu, gradient, tham số gốc sau một optimizer step và tương đương trước/sau khi merge ở eval. Kiểm tra lưu/nạp adapter và số tham số học theo lớp.
3. Viết pipeline dưới `experiments/commonsense/`. Thử tokenization và prompt gốc trên mẫu dev. Với BoolQ, bộ chấm nhận phần trả lời sinh mới và lấy khớp `true|false` đầu tiên theo giao thức gốc. Vận hành riêng các parser còn lại. Đối chiếu số mẫu đúng, lỗi định dạng và mẫu được chấm.
4. Chạy pilot một số optimizer step và vài mẫu dev. Đo số giây/bước, số giây/mẫu test và VRAM. Nếu cần, giảm micro-batch trước và tăng tích lũy để giữ batch 16. Nếu phải lấy tập con, lưu danh sách mẫu trước khi chấm test và ghi rõ số lượng.

## 3. Chạy ma trận và dựng bảng/hình

| Hạng mục | Lượt cần thực hiện và đối chiếu |
| --- | --- |
| Bảng 1 | Chạy DoRA và DoRA† trên bốn mô hình. Chạy baseline phù hợp nếu xây lại được thiết lập. Gắn nguồn riêng cho Prefix, Series, Parallel, ChatGPT và các baseline được bài trích. |
| Hình 5, Bảng 15 | Quét LoRA và DoRA trên LLaMA-7B ở rank 4, 8, 16, 32 và 64. Giữ mỗi hàng đủ tám benchmark và tính trung bình số học. |
| Bảng 6 | Trên LLaMA-7B/13B, so học cả m và hướng ở QKVUD với m ở QKVOGUD và hướng chỉ ở QKV. Ghi phần trăm tham số học và accuracy trung bình. |
| Bảng 7 | Giữ cùng model, dữ liệu, batch và tích lũy gradient. Bật/tắt detach norm trên LLaMA-7B rồi đo bộ nhớ GPU và điểm. |
| Hình 3, 8 | Lấy ma trận Q/K/V sau merge từ LoRA và DoRA trên LLaMA2-7B. Tính ΔM mean absolute norm difference và ΔD mean cosine distance theo tầng so với W₀. |

## 4. Bàn giao và commit

Lưu cấu hình, manifest, SHA mã, seed, tham số học, log, dự đoán theo ID, điểm từng tác vụ và đường dẫn checkpoint theo run ID. Ghi riêng số tự chạy, số dẫn lại, thiết lập thay đổi và ô chưa chạy. Dùng kết quả pilot để lên lịch lượt chính trước khi tổng hợp báo cáo.

Commit adapter dùng chung riêng để hai nhánh kia xem xét tích hợp. Commit mã dữ liệu, cấu hình và kết quả theo phần đã kiểm tra. Khi chuyển mã về `main`, dùng nhánh tích hợp chứa các commit mã/kết quả cần gộp để file quy trình này tiếp tục ở nhánh thực nghiệm.
