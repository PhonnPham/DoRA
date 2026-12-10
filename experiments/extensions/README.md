# Thực nghiệm `team/03-extensions` (DVoRA, QDoRA, SDXL DreamBooth)

Thư mục này triển khai 3 họ thực nghiệm của nhánh `team/03-extensions` theo [quy trình hướng dẫn](../../workflows/03-extensions.md), hỗ trợ **lưu checkpoint trực tiếp lên Google Drive** và **tự động khôi phục (auto-resume)** nếu phiên Colab bị ngắt kết nối hoặc hết hạn mức giữa chừng.

## Cấu trúc thư mục

- [common.py](common.py): Tự động nhận diện Google Drive (`/content/drive/MyDrive/DoRA_extensions`), ghi JSON nguyên tử (`atomic_write_json`), quản lý `checkpoint-<step>` và lưu kết quả đánh giá từng dòng (`JSONL` + `fsync`) để không mất tiến độ khi gặp sự cố.
- [dvora_mtbench/](dvora_mtbench/):
  - [dvora_adapter.py](dvora_mtbench/dvora_adapter.py): Cài đặt `LoRALinear`, `DVoRALinear` (`VeRA` + `DoRA`), dùng chung `DoRALinear` từ [src/dora.py](../../src/dora.py).
  - [train_alpaca.py](dvora_mtbench/train_alpaca.py): Huấn luyện trên `yahma/alpaca-cleaned` (tự resume từ `checkpoint-<step>`).
  - [eval_mtbench.py](dvora_mtbench/eval_mtbench.py): Sinh câu trả lời MT-Bench và chấm điểm (`colab_ai`, `hf_local`, hoặc `openai`), resume từng `question_id`.
- [qdora_orcamath/run_orcamath.py](qdora_orcamath/run_orcamath.py): Chạy `zero_shot`, `qlora`, `qdora` (4-bit NF4) hoặc `ft` trên `microsoft/orca-math-word-problems-200k`, tự resume Trainer + resume từng bài khi chấm `exact_match`.
- [sdxl_dreambooth/run_dreambooth.py](sdxl_dreambooth/run_dreambooth.py): Huấn luyện `LoRA` và `DoRA` trên SDXL (`3d_icon` / `lego`), resume từng step và xuất ảnh lưới so sánh cùng prompt & seed.
- [DoRA_Extensions_Colab.ipynb](DoRA_Extensions_Colab.ipynb): Notebook Google Colab dựng sẵn cho toàn bộ quy trình.

## Cơ chế bảo vệ dữ liệu trên Google Drive

1. Khi Google Drive được mount tại `/content/drive`, mọi checkpoint, adapter cuối, `config.json`, `metrics.json`, ảnh mẫu và file dự đoán đều được ghi thẳng vào `/content/drive/MyDrive/DoRA_extensions/<experiment>/<run_name>/`.
2. Trong quá trình train, script lưu `checkpoint-<step>` định kỳ (`--save_steps`, mặc định `50`–`100` step) và chỉ giữ 2 checkpoint gần nhất để không đầy Drive. Khi chạy lại cùng lệnh, script tự động tìm checkpoint mới nhất để học tiếp.
3. Trong quá trình đánh giá (`eval_mtbench.py`, `run_orcamath.py`) và sinh ảnh (`run_dreambooth.py`), kết quả từng mẫu được ghi xuống Drive ngay lập tức; nếu bị ngắt ở mẫu thứ `k`, lần chạy sau sẽ bỏ qua các mẫu đã xong và chạy tiếp từ mẫu `k + 1`.

## Lệnh chạy nhanh (trên Colab sau khi mount Drive)

```bash
# 0. Cài thư viện và kiểm tra unit test
pip install -q -r experiments/extensions/requirements.txt
python3 -m unittest discover -s tests
python3 -m unittest experiments/extensions/test_common.py experiments/extensions/dvora_mtbench/test_dvora.py

# 1. SDXL DreamBooth (khuyên chạy trên L4 24GB)
python3 experiments/extensions/sdxl_dreambooth/run_dreambooth.py \
  --preset 3d_icon --method both --resolution 768 --max_train_steps 500 \
  --save_steps 100 --gradient_checkpointing --use_8bit_adam

# 2. Orca-Math: Zero-shot / QLoRA / QDoRA (L4 24GB hoặc A100 40GB)
for MODE in zero_shot qlora qdora; do
  python3 experiments/extensions/qdora_orcamath/run_orcamath.py \
    --mode "$MODE" --model_name Qwen/Qwen2.5-3B --train_size 10000 --eval_size 500 --save_steps 50
done

# 3. Cleaned Alpaca -> MT-Bench (L4 24GB cho 3B, hoặc A100 40GB cho LLaMA2-7B)
for METHOD in lora dora vera dvora; do
  python3 experiments/extensions/dvora_mtbench/train_alpaca.py \
    --method "$METHOD" --model_name Qwen/Qwen2.5-3B --num_samples 4000 --save_steps 50 --gradient_checkpointing
  python3 experiments/extensions/dvora_mtbench/eval_mtbench.py \
    --run_name "Qwen2.5-3B_${METHOD}_n4000_r$([ "$METHOD" = "vera" -o "$METHOD" = "dvora" ] && echo 1024 || echo 64)_s42" \
    --max_questions 40 --judge_backend hf_local --judge_model Qwen/Qwen2.5-7B-Instruct
done
```
