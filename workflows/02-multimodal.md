# Quy trình tái lập hiểu ảnh, video và chỉ dẫn thị giác

Nhánh `team/02-multimodal` phụ trách §3, §5.2–5.3, Bảng 2–4, phần VL-BART của Bảng 7, Bảng 9–10, Bảng 12 và Hình 2, 7. Chạy hai pipeline VL-BART và LLaVA độc lập dưới `experiments/multimodal/`. [DoRA v6 §5](https://arxiv.org/html/2402.09353v6#S5)

## 1. Ghim nguồn, cấu hình và giao thức chấm

| Pipeline | Mô hình và dữ liệu | Cấu hình gốc cần ghi |
| --- | --- | --- |
| VL-BART ảnh | BART Base + CLIP-ResNet101, VQA v2, GQA, NLVR², COCO Caption | Rank 128, α = 128, dropout 0, AdamW, LR 1e−3, lịch tuyến tính, warmup 0,1, batch 300, 20 epoch, Q/K theo Bảng 9. |
| VL-BART video | Cùng họ backbone và đặc trưng video theo hướng dẫn, TVQA, How2QA, TVC, YC2C | Giữ cấu hình chung Bảng 9, dùng LR 3e−4, batch 40, 7 epoch. |
| LLaVA-1.5-7B | Vicuna-1.5-7B + CLIP ViT-L/336px, tập chỉ dẫn LLaVA 665k và ảnh nguồn | DoRA/LoRA rank 128, α = 256, dropout 0,05, AdamW, LR 2e−4, cosine, warmup 0,03, batch 16, 1 epoch, Q/K/V/O/Up/Down/Gate. |

- Ghim revision backbone, tệp annotation, split, checkpoint mẫu và checksum. Kiểm tra phần đặc trưng thị giác có thể tái tạo hoặc tải đúng bản. Với mỗi benchmark, ghi metric, tập đánh giá, script và chế độ chấm tại máy hoặc qua máy chủ. [Bảng 9–10](https://arxiv.org/html/2402.09353v6#A1.SS3) · [Pipeline VL-BART](https://github.com/NVlabs/DoRA/tree/7e2f10abbe8efe212c8fca1d983ae1d04ef13a18/image_video_text_understanding) · [Pipeline LLaVA](https://github.com/NVlabs/DoRA/tree/7e2f10abbe8efe212c8fca1d983ae1d04ef13a18/visual_instruction_tuning)
- Với LLaVA, chuẩn bị bảy bộ chấm VQA v2, GQA, VizWiz, ScienceQA, TextVQA, POPE và MMBench. Ghi riêng các tác vụ cần tệp submission và score do máy chủ trả về.

## 2. Tích hợp và pilot

1. Dùng adapter đã được nhánh commonsense kiểm tra, rồi tự gắn vào pipeline VL-BART và LLaVA. Kiểm tra đúng số lớp đích, tham số học và đầu ra trước/sau merge.
2. Trên mỗi pipeline, chạy một batch thật đi hết đường từ đọc dữ liệu, qua forward/backward đến dự đoán và tính metric. Dùng fixture nhỏ để bắt lỗi đường dẫn ảnh/video, dạng câu trả lời và thiếu nhãn.
3. Đo VRAM và throughput với một cấu hình đủ chạy. Nếu cần, hạ micro-batch và dùng tích lũy gradient. Ghi cấu hình gốc và cấu hình đã đổi, cùng ảnh hưởng đến batch hiệu dụng, số bước và phạm vi chấm.

## 3. Chạy chính thức và mô phỏng lại các phân tích

1. Huấn luyện VL-BART cho nhóm ảnh và nhóm video riêng. Giữ cấu hình, log và dự đoán từng task. Chép số FT/LoRA từ đúng nguồn nếu dùng đối chứng đã công bố, gắn nhãn rõ trong bảng, và chạy đối chứng tự huấn luyện nếu điều kiện cho phép. Tính cột trung bình theo cách bài dùng và giữ metric của từng task. Các mốc trung bình DoRA là 77,4 ở Bảng 2 và 85,4 ở Bảng 3.
2. Tinh chỉnh LLaVA, chấm bảy benchmark và điền Bảng 12 trước khi tổng hợp Bảng 4. Điểm DoRA trung bình bài gốc là 67,6. Nếu bộ chấm trực tuyến yêu cầu nộp tệp, chuẩn bị đúng định dạng và ghi trạng thái chấm để kết quả chờ được nhận diện.
3. Để dựng Hình 2 và 7, lưu W₀ và checkpoint của FT/LoRA/DoRA tại ba mốc trung gian và mốc cuối, trên cấu hình nghiên cứu hành vi ở §3. Đo ΔM và ΔD theo tầng của Q/V, tách nhãn model và bước. Ghi rõ lựa chọn module Q/V cho phân tích này và Q/K ghi ở bảng cấu hình VL-BART.
4. Với phần VL-BART của Bảng 7, chạy lại hai chế độ có và không detach norm. Giữ thiết bị, batch và cách đo peak VRAM giống nhau. So bộ nhớ và điểm trung bình với 23,4 → 20,5 GB và 77,3 → 77,4 trong bài. [Bảng 7](https://arxiv.org/html/2402.09353v6#A1.SS2)

## 4. Bàn giao và commit

Lưu từng cấu hình, tệp dự đoán, kết quả theo từng metric, bảng tổng hợp, đồ thị, thiết bị và log theo run ID. Mỗi ô có nguồn số liệu, trạng thái và điều chỉnh nếu có. Chốt một lượt demo đầu cuối có thể chạy lại theo manifest. Commit thành các phần setup, pipeline và kết quả. Khi tích hợp về `main`, chuyển các commit phục vụ thực nghiệm qua nhánh tích hợp để file quy trình ở lại nhánh này.
