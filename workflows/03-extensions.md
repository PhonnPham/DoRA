# Quy trình tái lập DVoRA, QDoRA và SDXL DreamBooth

Nhánh `team/03-extensions` phụ trách Bảng 5, 11, 13–14, Hình 4, 6, 9–11 và các thực nghiệm §5.4, §6.1–6.2. Dùng ba thư mục con độc lập dưới `experiments/extensions/` để quản lý môi trường, checkpoint và kết quả. [DoRA v6 §5.4](https://arxiv.org/html/2402.09353v6#S5.SS4) · [DoRA v6 §6](https://arxiv.org/html/2402.09353v6#S6)

## 1. Cleaned Alpaca → MT-Bench

1. Ghim LLaMA-7B, LLaMA2-7B, cleaned Alpaca, danh sách ID ở cỡ 1.000/4.000/7.000/10.000 và MT-Bench 80 câu hỏi nhiều lượt. Ghi phiên bản judge, prompt chấm và cách lấy điểm trung bình. Kiểm tra quyền sử dụng judge và ngân sách trước khi chạy toàn bộ.
2. DoRA dùng rank 64 và LR 4e−4. DVoRA dùng rank 1024 và LR 4e−3. Bảng 11 ghi AdamW, cosine, dropout 0, warmup 0,1, micro-batch 4, tích lũy 4, một epoch và Q/K/V/O/Up/Down/Gate. Dùng cấu hình baseline của quy trình VeRA đã dẫn trong bài.
3. Pilot trên vài mẫu train và vài câu hỏi thử. Kiểm tra giữ đúng thứ tự lượt hội thoại, đáp án sinh và định dạng input của judge. Sau đó chạy DoRA/LoRA/DVoRA/VeRA theo model và cỡ tập. Lưu prompt, response, điểm theo lượt và model phán xét. Nếu phải dùng judge khác, chạy cùng judge cho cả nhóm phương pháp và ghi khác biệt.
4. Tái lập Bảng 5 ở 10.000 mẫu và đường cong Hình 4/9 theo cỡ tập. Lưu ví dụ câu hỏi 24 và 33 theo Bảng 13–14 cùng điểm và nhận xét. [Bảng 11](https://arxiv.org/html/2402.09353v6#A1.SS3) · [Pipeline DVoRA](https://github.com/NVlabs/DoRA/tree/7e2f10abbe8efe212c8fca1d983ae1d04ef13a18/instruction_tuning_dvora)

## 2. Orca-Math → QDoRA/FSDP

1. Ghim pipeline QDoRA của tác giả/Answer.AI, LLaMA2-7B và LLaMA3-8B, Orca-Math quy mô 100.000 mẫu và 500 mẫu eval. Ghi phiên bản backend 4-bit, tham số FSDP, số GPU, prompt và quy tắc trích đáp án.
2. Chạy pilot QDoRA và QLoRA để kiểm tra nạp mô hình, forward/backward, lưu và chấm exact match. Dùng cùng split và format trả lời. Nếu môi trường không hỗ trợ FSDP gốc, ghi cấu hình thay thế và ghi riêng chênh lệch tài nguyên.
3. Chạy QDoRA, QLoRA, FT và các mốc zero-shot, five-shot theo Hình 6, với số dẫn lại được ghi nguồn nếu sử dụng. Ghi riêng FT có PTQ NF4 nếu tái hiện thiết lập bổ sung mô tả trong bài. Dựng đồ thị exact match và giữ log bộ nhớ. Trên nhãn làm tròn của hình, QDoRA đạt 0,31/0,56, QLoRA đạt 0,12/0,32 và FT đạt 0,26/0,51. [Pipeline QDoRA](https://github.com/NVlabs/DoRA/tree/7e2f10abbe8efe212c8fca1d983ae1d04ef13a18/QDoRA) · [DoRA v6 §6.1](https://arxiv.org/html/2402.09353v6#S6.SS1)

## 3. 3D Icon và LEGO → SDXL DreamBooth

1. Ghim SDXL, phiên bản DreamBooth/Diffusers và hai bộ ảnh. Ghi ID ảnh train, kích thước, preprocessing, caption và toàn bộ cài đặt huấn luyện có thể xác minh. Ghi giá trị do nhóm chọn khi giấy tờ tham chiếu thiếu chi tiết.
2. Chạy pilot để xác nhận ảnh và caption vào đúng pipeline. Với mỗi tập, huấn luyện DoRA và LoRA từ cùng SDXL, dùng cùng siêu tham số, prompt, seed, scheduler và bước suy luận khi sinh cặp ảnh.
3. Dựng lưới ảnh huấn luyện, LoRA và DoRA cho Hình 10/11. Ghi seed từng cặp, lưu cả mẫu tốt và mẫu lỗi, nhận xét chi tiết phong cách, khung bo và logo dựa trên đúng ảnh hiển thị. [Phụ lục A.9](https://arxiv.org/html/2402.09353v6#A1.SS9) · [3D Icon](https://huggingface.co/datasets/linoyts/3d_icon) · [LEGO](https://huggingface.co/datasets/merve/lego_sets_latest)

## 4. Bàn giao và commit

Lưu manifest, cấu hình, trường hợp pilot, bảng điểm, ví dụ dự đoán, lưới ảnh và sai khác so với thiết lập bài gốc. Gắn nhãn rõ lượt tự chạy, số dẫn và phần chưa chạy. Commit riêng theo ba họ thí nghiệm để review và chạy lại được từng nhóm. Khi tích hợp về `main`, đưa các commit thực nghiệm qua nhánh tích hợp để file quy trình ở lại nhánh này.
