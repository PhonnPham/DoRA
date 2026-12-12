# Quy trình DoRA Commonsense

Nhánh `team/01-commonsense` phụ trách hai mô hình base LLaMA2-7B và LLaMA3-8B.
Chấm toàn bộ BoolQ, PIQA, HellaSwag và ARC-c. [Lệnh chạy và cấu hình](../experiments/commonsense/README.md)

1. **Xác minh đầu vào.** Kiểm tra quyền tải base, revision và checksum adapter chính thức. Hai adapter
   đã xác minh dùng DoRA rank 16. Chuẩn bị đúng các split đã ghim và kiểm tra môi trường CUDA, PEFT.
2. **Experiment 1.** Chạy smoke 20–50 câu mỗi bộ rồi chấm đủ bốn split. Lưu dự đoán theo ID và khôi phục
   từ chunk nếu đổi phiên. So với DoRA trong Bảng 1 ở cùng rank.
3. **Experiment 2.** Dùng mẫu train 5.000 dòng lấy theo tám nguồn và seed 42. Khởi tạo QDoRA mới từ base
   NF4, chạy pilot riêng và chạy một epoch. Lưu cả adapter lẫn trạng thái huấn luyện để tiếp tục.
   Chấm adapter cuối trên cùng bốn split với Experiment 1.
4. **Báo cáo.** Xuất CSV, biểu đồ và HTML. Ghi riêng số bài báo, số tự đo và cấu hình điều chỉnh.
   Chỉ dùng các lượt đã chấm đủ để tính trung bình bốn bộ. [DoRA v6](https://arxiv.org/html/2402.09353v6#S5.T1)
