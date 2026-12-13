# Tái lập thực nghiệm DoRA trên ngôn ngữ, đa phương thức và sinh ảnh

**Học phần** Hệ thống thông minh · **Lớp** 22Nh10

**Bài báo nghiên cứu** *DoRA: Weight-Decomposed Low-Rank Adaptation*

**Nhóm thực hiện** [Phạm Văn Phôn (@PhonnPham)](https://github.com/PhonnPham), [Nguyễn Thành Nam (@thanhnam1307)](https://github.com/thanhnam1307) và [Phạm Quốc Đức (@phamquocduc)](https://github.com/phamquocduc)

[Báo cáo chính thức (PDF)](Bao-cao-cuoi-ky-DoRA/Bao-cao-DoRA-Chinh-thuc.pdf) · [Bản Word](Bao-cao-cuoi-ky-DoRA/Bao-cao-DoRA-Chinh-thuc.docx) · [Slide trình bày](Bao-cao-cuoi-ky-DoRA/Trinh-bay-DoRA-Chinh-thuc.pptx)

## Tóm tắt

Nghiên cứu đánh giá mức độ có thể tái lập kết quả DoRA trên tài nguyên của nhóm. Trên 72.356 dự đoán suy luận thường thức, sai lệch lớn nhất so với accuracy DoRA công bố là 0,20 điểm phần trăm. Các lượt tự tinh chỉnh bổ sung khảo sát chất lượng, bộ nhớ và khả năng triển khai DoRA trong điều kiện GPU giới hạn.

## Giới thiệu

LoRA tinh chỉnh mô hình bằng một cập nhật hạng thấp cộng vào trọng số nền. DoRA dùng cập nhật hạng thấp để điều chỉnh hướng của vector trọng số, đồng thời học một hệ số riêng cho độ lớn. Nhóm kiểm tra mức độ khớp khi dùng lại checkpoint công bố và khảo sát những thay đổi khi tự tinh chỉnh với ít dữ liệu và tài nguyên hơn. [Bài báo DoRA v6](https://arxiv.org/abs/2402.09353v6) · [Bài báo LoRA](https://arxiv.org/abs/2106.09685v2)

## Phương pháp

- **Suy luận thường thức.** Nhóm hợp nhất adapter DoRA do tác giả phát hành với LLaMA2-7B và LLaMA3-8B ở hạng 16 và 32, sau đó tự chạy suy luận và kiểm tra độ phủ mẫu trước khi tính accuracy. Sáu bộ kiểm thử gồm BoolQ, PIQA, HellaSwag, ARC-Challenge, OpenBookQA và WinoGrande.
- **Đa phương thức.** Nhóm tự tinh chỉnh VL-BART và LLaVA-1.5-7B trên một Tesla T4. VL-BART được huấn luyện ba epoch với khoảng 10.000 mẫu mỗi tác vụ. LLaVA dùng lượng tử hóa 4 bit (NF4), 60 mẫu ScienceQA để tinh chỉnh và chấm cục bộ tối đa 100 mẫu mỗi bộ.
- **Thực nghiệm mở rộng.** Nhóm đánh giá QDoRA và QLoRA trên Orca-Math, DVoRA trên MT-Bench, và dùng SDXL DreamBooth để tạo ảnh LoRA–DoRA theo từng cặp cùng prompt và seed.

## Kết quả

### Suy luận thường thức

Avg6 là trung bình đều của accuracy trên cùng sáu bộ kiểm thử. Hai cột bài báo được tính lại trên sáu bộ này từ Bảng 1 của DoRA v6. Cột cuối là kết quả nhóm tự chấm với adapter DoRA công bố.

| Mô hình | Hạng DoRA | LoRA bài báo (%) | DoRA bài báo (%) | DoRA nhóm đánh giá (%) |
| --- | ---: | ---: | ---: | ---: |
| LLaMA2-7B | 16 | 76,93 | 79,90 | 79,92 |
| LLaMA2-7B | 32 | 76,93 | 79,63 | 79,65 |
| LLaMA3-8B | 16 | 80,37 | 84,97 | 84,90 |
| LLaMA3-8B | 32 | 80,37 | 85,20 | 85,20 |

Trong 24 phép đối chiếu, hai điểm chênh nhiều nhất thuộc PIQA và OpenBookQA. Avg6 của DoRA do nhóm chấm cao hơn mốc LoRA công bố **2,72–4,83 điểm phần trăm**. [Điểm và số mẫu theo từng bộ kiểm thử](experiments/commonsense/results/dora-paper-comparison.csv)

### Đa phương thức

| Mô hình | LoRA bài báo | DoRA bài báo | LoRA nhóm | DoRA nhóm |
| --- | ---: | ---: | ---: | ---: |
| VL-BART · điểm trung bình trên bốn tác vụ ảnh | 76,5 | 77,4 | 31,82 | 32,06 |
| LLaVA-1.5-7B · điểm trung bình trên bảy bộ kiểm thử | 66,9 | 67,6 | 62,92 | 61,94 |

Trong thử nghiệm bộ nhớ trên BART-base, dừng gradient qua phép tính chuẩn giảm VRAM đỉnh từ **3,45 xuống 3,36 GiB** với batch 32. [Bảng điểm đa phương thức và cấu hình thực chạy](experiments/multimodal/results/RESULTS_SUMMARY.md)

### Thực nghiệm mở rộng

- **Orca-Math.** Trên Qwen2.5-3B ở hạng 8, QDoRA đạt **62,4%** và QLoRA đạt **62,8%** exact match trên 500 bài toán. Bài báo báo cáo QDoRA đạt 31% với LLaMA2 và 56% với LLaMA3, trong cấu hình dùng mô hình nền và số mẫu huấn luyện khác. [Dataset Orca-Math](https://huggingface.co/datasets/microsoft/orca-math-word-problems-200k) · [Notebook Orca-Math](experiments/extensions/QDoRA_OrcaMath_Colab.ipynb)
- **MT-Bench.** DVoRA đạt **6,63 điểm** trên 62 câu chấm hợp lệ sau khi tinh chỉnh trên 10.000 mẫu cleaned Alpaca. DVoRA học **0,0752%** số tham số trong cấu hình của nhóm. [Dataset Cleaned Alpaca](https://huggingface.co/datasets/yahma/alpaca-cleaned) · [Dataset MT-Bench](https://huggingface.co/datasets/HuggingFaceH4/mt_bench_prompts) · [Báo cáo tổng hợp thực nghiệm mở rộng](experiments/extensions/Visualize_Report_Colab.ipynb)
- **SDXL.** Hai bộ ảnh 3D Icon và LEGO cho phép đối chiếu định tính hình dáng, bố cục và phong cách từ các cặp LoRA–DoRA cùng prompt và bốn seed. [Dataset 3D Icon](https://huggingface.co/datasets/linoyts/3d_icon) · [Dataset LEGO](https://huggingface.co/datasets/merve/lego_sets_latest) · [Ảnh đối chiếu trong báo cáo chính thức](Bao-cao-cuoi-ky-DoRA/Bao-cao-DoRA-Chinh-thuc.pdf)

## Thảo luận

Phép kiểm commonsense xác nhận độ khớp của quy trình hợp nhất adapter, sinh dự đoán và tính điểm khi checkpoint được giữ cố định. Phần tự huấn luyện nằm ở các thực nghiệm đa phương thức và mở rộng, nơi thiết lập của nhóm quyết định phạm vi so sánh với bài báo.

- Với **VL-BART**, lịch học giảm từ 20 xuống 3 epoch, batch từ 300 xuống 64, và các lượt LoRA–DoRA của nhóm dùng cách chia sẻ adapter khác nhau. Với **LLaVA**, tập tinh chỉnh, cỡ tập chấm và quy tắc chấm cục bộ đều thay đổi. Chênh lệch trong bảng vì vậy phản ánh cả thiết lập huấn luyện lẫn giao thức đánh giá.
- Với **Orca-Math**, chênh lệch là hai câu trên 500 và tốc độ học của hai adapter khác nhau. **MT-Bench** dùng giám khảo Qwen thay cho GPT-4, với số câu chấm hợp lệ khác nhau giữa các phương pháp.
- Khi phiên GPU kết thúc, nhóm khôi phục huấn luyện từ checkpoint. Thời gian và VRAM đỉnh thu theo từng phiên chỉ mô tả phiên đo. Ảnh SDXL được phân tích theo cặp ở phạm vi các prompt và seed đã chạy.

## Tài liệu thực nghiệm

Hướng dẫn bên dưới ghi dữ liệu, môi trường và cách chạy cho từng nhóm thí nghiệm.

- [Suy luận thường thức](experiments/commonsense/README.md) · [Notebook đánh giá trên Kaggle](notebooks/commonsense/README.md)
- [VL-BART và LLaVA](experiments/multimodal/README.md)
- [QDoRA, DVoRA và SDXL DreamBooth](experiments/extensions/README.md)
