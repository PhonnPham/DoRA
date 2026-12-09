# Nhánh `team/02-multimodal` · Tái lập DoRA v6 (Hiểu ảnh, video & chỉ dẫn thị giác)

Thư mục này triển khai **độc lập hoàn toàn** (không phụ thuộc `src/dora.py` từ nhánh 01) và tối ưu để chạy trực tiếp trên **Google Colab** (T4 / L4 / A100), bám sát quy trình tại [02-multimodal.md](../../workflows/02-multimodal.md) và bài báo [DoRA v6](https://arxiv.org/abs/2402.09353v6).

## Cấu trúc thư mục

```text
experiments/multimodal/
├── manifest.json              # Ghim commit NVlabs/DoRA, model, dataset, split và số tham chiếu Bảng 2,3,4,7,12
├── requirements.txt           # Gói Python cho máy cục bộ và Google Colab
├── dora/                      # Adapter DoRA & LoRA viết độc lập (hỗ trợ detach_norm, merge/unmerge)
│   ├── layers.py              # DoRALinear, LoRALinear (khớp công thức §4 & NVlabs/DoRA)
│   └── inject.py              # Gắn adapter tự động, đếm tham số, lưu/nạp, trích W' hiệu dụng
├── configs/                   # Cấu hình gốc Bảng 9–10 + profile Google Colab (T4 / L4 / A100)
│   ├── vl_bart_image.yaml
│   ├── vl_bart_video.yaml
│   ├── vl_bart_table7.yaml
│   └── llava_1_5_7b.yaml
├── vl_bart/
│   ├── pilot.py               # Pilot VL-BART + đo ΔM/ΔD & vẽ Hình 2/7 đầu cuối
│   └── run_vl_bart.py         # Trình chạy VL-BART ảnh/video theo NVlabs/DoRA trên Colab
├── analysis/
│   ├── delta_md.py            # Công thức §3 Eq. (2)–(4): tính ΔM, ΔD, Pearson r cho Q/V
│   ├── plot_fig2_fig7.py      # Vẽ Hình 2 (Query) và Hình 7 (Value)
│   └── table7_vram.py         # Đo peak VRAM & tốc độ: DoRA detach_norm=False vs True (Bảng 7)
├── llava/
│   ├── pilot.py               # Pilot kiến trúc LLaVA-1.5 (7 target modules + mm_projector)
│   ├── run_llava.py           # Trình chạy tinh chỉnh LLaVA-1.5-7B trên Colab (A100/L4)
│   └── eval_tracker.py        # Quản lý chấm 7 benchmark Bảng 12 + kiểm tra tệp nộp EvalAI/OpenCompass
├── scripts/
│   ├── run_logger.py          # Ghi log JSON chuẩn theo run_id (commit, GPU, VRAM, seed, sai khác)
│   └── build_tables.py        # Tổng hợp Bảng 2, 3, 4, 7, 12 kèm nhãn nguồn (self-run/adjusted/paper-cited)
├── notebooks/                 # 4 notebook Google Colab chạy trực tiếp
│   ├── 01_setup_and_pilot_colab.ipynb
│   ├── 02_vl_bart_image_video_colab.ipynb
│   ├── 03_weight_analysis_fig2_fig7_colab.ipynb
│   └── 04_llava_1_5_7b_colab.ipynb
└── tests/
    └── test_dora.py           # Unit test khởi tạo, gradient detach vs full, merge/unmerge, save/load
```

## Chạy nhanh trên máy cục bộ (kiểm tra trước khi lên Colab)

```bash
# 1. Chạy unit test adapter DoRA/LoRA
python experiments/multimodal/tests/test_dora.py

# 2. Chạy pilot VL-BART + vẽ Hình 2 & Hình 7 (chạy được cả CPU)
python experiments/multimodal/vl_bart/pilot.py --steps 16

# 3. Chạy pilot kiến trúc LLaVA-1.5
python experiments/multimodal/llava/pilot.py --steps 6

# 4. Chạy benchmark Bảng 7 (detach_norm=False vs True)
python experiments/multimodal/analysis/table7_vram.py --tiny_fixture --batch_size 8 --steps 3

# 5. Tổng hợp bảng kết quả Markdown
python experiments/multimodal/scripts/build_tables.py
```

## Lộ trình chạy trên Google Colab (khuyên dùng)

1. Mở **`notebooks/01_setup_and_pilot_colab.ipynb`** (chọn GPU T4/L4/A100) → chạy kiểm chứng adapter, pilot `facebook/bart-base` và đo **Bảng 7 (VRAM detach vs no-detach)** trên GPU thật.
2. Mở **`notebooks/02_vl_bart_image_video_colab.ipynb`** → tải CLIP features một lần lên Google Drive, chạy **VL-BART ảnh (Bảng 2)** và **VL-BART video (Bảng 3)**.
3. Mở **`notebooks/03_weight_analysis_fig2_fig7_colab.ipynb`** → trích `W0` + 3 checkpoint trung gian + checkpoint cuối của FT/LoRA/DoRA ở lớp **Q/V** (lưu ý: phân tích §3 đo trên Q/V, còn huấn luyện Bảng 9 dùng Q/K), xuất **Hình 2** và **Hình 7**.
4. Mở **`notebooks/04_llava_1_5_7b_colab.ipynb`** → chạy tinh chỉnh / đánh giá **LLaVA-1.5-7B** trên 7 benchmark (**Bảng 12 & Bảng 4**), xuất tệp nộp EvalAI (VQAv2, VizWiz) và OpenCompass (MMBench).

## Ghi chú về điều chỉnh tài nguyên Colab

- Mọi sai khác so với cấu hình gốc bài báo (ví dụ hạ micro-batch và tăng `gradient_accumulation_steps` để giữ nguyên batch hiệu dụng, dùng `fp16` trên T4, hay 4-bit QDoRA trên L4 24GB) đều được định nghĩa rõ trong `configs/*.yaml` và tự động ghi vào trường `deviations` + `provenance: "adjusted"` trong log JSON của từng run.
