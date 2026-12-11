# Kết quả chạy trên máy cục bộ

Pilot dùng mã tại `9aa2f8f`. Bốn cấu hình cùng dùng SmolLM2-135M ở revision `93efa2f097d58c2a74874c7e644dbc9b0cee75a2`, CPU float32, seed 42, rank 8, α = 16, tập train 16 mẫu, tập dev loss 8 mẫu và 4 bước optimizer. Cutoff 192 token cắt ngắn 3/16 prompt huấn luyện theo tokenizer đã ghim. Khi chấm, mỗi benchmark dùng 4 mẫu test cố định, greedy, tối đa 16 token mới. Lượt sinh trên dev dùng 4 mẫu và parser hỗn hợp.

| Case | Tham số học | Dev loss | Train (giây) | Test (giây) | Đúng / 32 | Sai định dạng / 32 | Accuracy TB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `pilot-dora` | 1,751,040 | 3.7467 | 28.0 | 33.7 | 1 | 31 | 3.12% |
| `pilot-lora` | 1,658,880 | 3.7520 | 25.2 | 89.2 | 0 | 32 | 0.00% |
| `pilot-dora-full` | 1,751,040 | 3.7467 | 74.1 | 39.7 | 1 | 31 | 3.12% |
| `pilot-dora-qkv` | 800,640 | 3.7959 | 31.3 | 55.5 | 0 | 32 | 0.00% |

Các lượt trên kiểm tra toàn tuyến huấn luyện, chọn adapter theo dev loss, nạp lại, gộp trọng số, sinh đáp án, xử lý đầu ra sai định dạng và tính ΔM/ΔD. Số mẫu nhỏ và số phản hồi sai định dạng cao giới hạn việc diễn giải chênh lệch accuracy giữa các adapter. Bộ nhớ CUDA để trống vì pilot chạy CPU.

- [Cấu hình, log, phép đo và kết quả từng benchmark](pilot-runs.json)
- [Dự đoán dev và test theo ID](pilot-predictions.jsonl)

## Trạng thái tái lập bài gốc

| Hạng mục | Pipeline và đầu ra | Lượt theo cấu hình bài |
| --- | --- | --- |
| Bảng 1 | DoRA/DoRA† trên bốn backbone, LoRA và các baseline có nguồn dẫn riêng | LLaMA-7B rank 32 đã chạy trên tập con. Lượt đủ cấu hình đang chờ GPU. |
| Bảng 6 | DoRA chuẩn và cấu hình QKV, với các lớp còn lại chỉ học độ lớn | Chưa chạy |
| Bảng 7 | Hai cấu hình detach, peak CUDA allocation và reservation | Chưa chạy |
| Bảng 15 và Hình 5 | Quét rank LoRA/DoRA, CSV accuracy và SVG theo rank | Chưa chạy |
| Hình 3 và 8 | Độ lớn và hướng Q/K/V theo tầng từ trọng số đã gộp | Chưa chạy |

Lệnh chạy LLaMA2-7B rank 32 đã được thử trên máy này và dừng tại kiểm tra CUDA. Hai model Meta trả HTTP 401 khi truy cập ẩn danh. Kiểm tra tiếp ngày 11/12/2026 với token đọc xác thực thành công, nhưng tokenizer và shard đầu của cả hai model đều trả `403 GatedRepo` vì tài khoản chưa được cấp quyền. LLaMA-13B đang dùng thông tin checkpoint ứng viên trong manifest. Nguồn tham chiếu cho các bảng là DoRA v6. [Bài báo gốc](https://arxiv.org/html/2402.09353v6)

## Pilot CUDA trên Kaggle

Notebook riêng tư phiên bản 2 chạy SmolLM2-135M FP16 trên Tesla T4, với mã nguồn
`7f02f8e`. Có 3/4 bước áp dụng cập nhật và GradScaler bỏ qua một bước
khi giảm scale. Chấm 4 mẫu ở mỗi benchmark, với 0/32 dự đoán đúng và 32/32 phản hồi sai định dạng.
Peak CUDA allocation đo được là 1.075 GiB. [Log, cấu hình và kết quả](kaggle-pilot.json) ·
[Dự đoán theo ID](kaggle-pilot-predictions.jsonl)

Phiên bản đầu gặp xung đột Protobuf trên Python 3.13. Phiên bản 2 giữ phụ thuộc tương thích với
môi trường Kaggle. Các lượt LLaMA2-7B và LLaMA3-8B chờ quyền truy cập checkpoint Meta.

## Kiểm tra LLaMA-7B rank 32 trên Kaggle

Notebook riêng tư phiên bản 1 đã huấn luyện, lưu, nạp và gộp adapter DoRA trên một Tesla T4 với
checkpoint công khai `yahma/llama-7b-hf` tại revision trong `inputs.json`. Giữ rank 32, α = 64,
FP16, LR 1e−4, batch hiệu dụng 16, và chế độ chấm beam 4 với tối đa 32 token mới.
Để vừa bộ nhớ và thời lượng của lượt kiểm tra, đặt micro-batch 1, dùng 32 mẫu train và 8 mẫu dev,
giới hạn hai bước optimizer, và chấm 4 mẫu mỗi benchmark. Cả hai bước qua kiểm tra GradScaler.
Bước warmup đầu có LR bằng 0, nên trọng số chỉ đổi ở bước thứ hai.

DoRA học 56.975.360 tham số. Huấn luyện và lưu adapter mất 43,0 giây, với peak CUDA allocation
13,77 GiB. Chấm mất 92,0 giây, với 5/32 đáp án đúng (15,625%) và 19/32 phản hồi sai định dạng.
Đã xuất 96 phép đo ΔM/ΔD cho Q/K/V. Báo cáo Bảng 1 ghi trạng thái `adjusted_comparison` vì lượt này
dùng tập con và lịch huấn luyện rút gọn. Ngoại suy từ hai bước cho thấy một cấu hình đủ ba epoch
cần khoảng 191 giờ GPU trên T4 với micro-batch 1. Đây là ước tính sơ bộ từ lượt ngắn,
bao gồm chi phí chọn và lưu checkpoint cuối lượt, nên dùng để dự trù tài nguyên.

- [Cấu hình, log và kết quả từng benchmark](kaggle-llama7-preflight.json)
- [Dự đoán theo ID](kaggle-llama7-preflight-predictions.jsonl)
- [Notebook Kaggle](https://www.kaggle.com/code/vnphnphm/dora-table1-llama-7b-dora-r32-preflight-7f02f8e)

## Lượt chạy lại LLaMA-7B rank 32

Mã `24edda3` chạy trên một Tesla T4 với cùng checkpoint, rank 32, α = 64, FP16, batch hiệu dụng 16,
micro-batch 1, LR 1e−4 và giao thức chấm của lượt trước. Tăng tập con lên 192 train, 16 dev và
12 test mỗi benchmark. Trong 12 bước thử, 9 bước cập nhật với LR dương, một bước warmup có LR bằng 0,
và GradScaler bỏ qua hai bước. Dev loss cuối là 2,1499. Huấn luyện mất 239,7 giây, chấm mất 262,5 giây,
và peak CUDA allocation là 13,80 GiB.

| Bộ dữ liệu | Đúng / 12 | Sai định dạng / 12 |
| --- | ---: | ---: |
| BoolQ | 6 | 0 |
| PIQA | 1 | 11 |
| SIQA | 2 | 7 |
| HellaSwag | 0 | 12 |
| WinoGrande | 7 | 0 |
| ARC-e | 0 | 4 |
| ARC-c | 1 | 8 |
| OBQA | 2 | 2 |
| Tổng trên 96 mẫu | 19 | 44 |

Accuracy trung bình tám bộ là 19,79%. Trên đúng 32 mẫu chấm chung, số đáp án đúng giảm từ 5 xuống 3,
còn số phản hồi sai định dạng giảm từ 19 xuống 14. Các lượt dùng tập con và lịch huấn luyện rút gọn,
nên báo cáo Bảng 1 giữ trạng thái `adjusted_comparison`.

- [Cấu hình, log, số điểm và phép đo ΔM/ΔD](kaggle-llama7-extended.json)
- [Dự đoán theo ID](kaggle-llama7-extended-predictions.jsonl)
- [Notebook Kaggle](https://www.kaggle.com/code/vnphnphm/dora-table1-llama-7b-dora-r32-extended)

## So sánh ba cấu hình LLaMA-7B

Phiên Kaggle dùng hai Tesla T4 và hoàn tất sau 30,33 phút theo log. Mỗi cấu hình có cùng 320 mẫu train,
24 mẫu dev và 160 câu test đã ghim. Cả ba có 19 bước cập nhật với LR dương và một bước warmup LR bằng 0.

| Cấu hình | Đúng / 160 | Accuracy | Bảng 15 | Sai định dạng | Train và chấm |
| --- | ---: | ---: | ---: | ---: | ---: |
| DoRA rank 32 | 55 | 34,38% | 78,4% | 4 | 12,71 phút |
| LoRA rank 32 | 54 | 33,75% | 74,7% | 6 | 9,35 phút |
| DoRA rank 16 | 46 | 28,75% | 77,5% | 26 | 14,35 phút |

Ở rank 32 có hai câu chỉ DoRA đúng và một câu chỉ LoRA đúng. Chênh lệch ghép cặp là 0,625 điểm phần trăm,
với khoảng tin cậy bootstrap 95% từ −1,25 đến 2,50. Tăng rank DoRA từ 16 lên 32 cho chênh lệch 5,625
điểm phần trăm, với khoảng từ −3,125 đến 14,375. Hai khoảng đều chứa 0. DoRA rank 16 học 28,93 triệu
tham số và dùng peak 13,31 GiB. DoRA rank 32 học 56,98 triệu tham số và dùng peak 13,81 GiB.

- [Báo cáo HTML theo IMRaD](paired/report.html)
- [Cấu hình, log và kết quả](paired/summary.json)
- [480 dự đoán theo ID](paired/predictions.jsonl)
- [Notebook Kaggle](https://www.kaggle.com/code/vnphnphm/dora-llama-7b-paired-comparison)
