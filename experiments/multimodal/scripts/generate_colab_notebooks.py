"""Generate the four turnkey Google Colab notebooks under experiments/multimodal/notebooks/."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

NB_DIR = Path(__file__).resolve().parents[1] / "notebooks"


def md(text: str) -> Dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in text.strip().splitlines()],
    }


def code(text: str) -> Dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in text.strip().splitlines()],
    }


def make_nb(cells: List[Dict], gpu_type: str = "T4") -> Dict:
    return {
        "nbformat": 4,
        "nbformat_minor": 0,
        "metadata": {
            "colab": {"provenance": [], "gpuType": gpu_type},
            "kernelspec": {"name": "python3", "display_name": "Python 3"},
            "language_info": {"name": "python"},
            "accelerator": "GPU",
        },
        "cells": cells,
    }


SETUP_CELL = """# 1. Mount Google Drive de luu checkpoint & ket qua (khong bi mat khi Colab ngat ket noi)
from google.colab import drive
drive.mount('/content/drive')

import getpass, os, shutil, subprocess, torch

REPO_OWNER_NAME = 'PhonnPham/DoRA'
BRANCH = 'team/02-multimodal'
REPO_DIR = '/content/DoRA'
DRIVE_REPO = '/content/drive/MyDrive/DoRA'
DRIVE_OUT = '/content/drive/MyDrive/DoRA_team02_results'
os.makedirs(DRIVE_OUT, exist_ok=True)

def _get_github_token():
    try:
        from google.colab import userdata
        t = userdata.get('GITHUB_TOKEN')
        if t:
            return t.strip()
    except Exception:
        pass
    return None

# 2. Lay ma nguon: uu tien GITHUB_TOKEN de luon keo ban code moi nhat tu GitHub
token = _get_github_token()
if token:
    if os.path.exists(os.path.join(REPO_DIR, '.git')):
        print('Cap nhat code moi nhat tu GitHub bang GITHUB_TOKEN...')
        subprocess.run(['git', '-C', REPO_DIR, 'pull', f'https://{token}@github.com/{REPO_OWNER_NAME}.git', BRANCH], check=True)
    else:
        if os.path.exists(REPO_DIR):
            shutil.rmtree(REPO_DIR)
        print('Dang clone ban moi nhat tu GitHub...')
        subprocess.run(['git', 'clone', '-b', BRANCH, f'https://{token}@github.com/{REPO_OWNER_NAME}.git', REPO_DIR], check=True)
        subprocess.run(['git', '-C', REPO_DIR, 'remote', 'set-url', 'origin', f'https://github.com/{REPO_OWNER_NAME}.git'], check=True)
elif os.path.exists(os.path.join(DRIVE_REPO, 'experiments', 'multimodal')):
    print('Tim thay thu muc DoRA tren Google Drive! Dang copy vao /content/DoRA...')
    if os.path.exists(REPO_DIR):
        shutil.rmtree(REPO_DIR)
    shutil.copytree(DRIVE_REPO, REPO_DIR)
else:
    if os.path.exists(REPO_DIR):
        shutil.rmtree(REPO_DIR)
    print('Repo PhonnPham/DoRA la PRIVATE. Dan GitHub Token (ghp_...) hoac upload DoRA len MyDrive/DoRA.')
    token = getpass.getpass('GitHub Token (ghp_...): ').strip()
    if not token:
        raise RuntimeError('Chua co GITHUB_TOKEN va chua thay /content/drive/MyDrive/DoRA.')
    subprocess.run(['git', 'clone', '-b', BRANCH, f'https://{token}@github.com/{REPO_OWNER_NAME}.git', REPO_DIR], check=True)
    subprocess.run(['git', '-C', REPO_DIR, 'remote', 'set-url', 'origin', f'https://github.com/{REPO_OWNER_NAME}.git'], check=True)

os.chdir(REPO_DIR)
# Giu nguyen PyTorch CUDA co san cua Colab; chi cai them cac goi can thiet
!pip -q install "transformers>=4.37.0,<4.49.0" accelerate peft datasets pyyaml gdown

if torch.cuda.is_available():
    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    print(f'GPU: {gpu_name} ({vram_gb:.1f} GB VRAM)')
    PROFILE = 'a100_40gb' if vram_gb >= 35 else ('l4_24gb' if vram_gb >= 20 else 't4_15gb')
else:
    gpu_name, vram_gb, PROFILE = 'CPU', 0.0, 't4_15gb'
    print('WARNING: Chua bat GPU! Vao Runtime -> Change runtime type -> GPU.')
print('Auto-selected Colab profile:', PROFILE)"""


def build_all_notebooks() -> List[Path]:
    NB_DIR.mkdir(parents=True, exist_ok=True)

    nb1 = make_nb(
        [
            md(
                "# 01 · Thiết lập môi trường, Pilot & Bảng 7 (VRAM detach norm)\n\n"
                "Notebook này chạy trên Google Colab (T4 / L4 / A100) để:\n"
                "1. Kiểm tra bộ unit test của adapter DoRA độc lập (`experiments/multimodal/dora/`).\n"
                "2. Chạy pilot VL-BART (`facebook/bart-base`) + LLaVA-1.5.\n"
                "3. Đo peak VRAM **Bảng 7** trên GPU thật (`detach_norm=False` vs `detach_norm=True`).\n"
                "4. Lưu toàn bộ log và bảng kết quả lên Google Drive."
            ),
            code(SETUP_CELL),
            md("## 1. Chạy Unit Test Adapter DoRA / LoRA"),
            code("!python experiments/multimodal/tests/test_dora.py"),
            md("## 2. Chạy Pilot VL-BART (`facebook/bart-base`) & vẽ thử Hình 2 / Hình 7"),
            code(
                "!python experiments/multimodal/vl_bart/pilot.py \\\n"
                "    --use_pretrained \\\n"
                "    --steps 16 \\\n"
                "    --rank 32 \\\n"
                "    --alpha 32 \\\n"
                "    --batch_size 8 \\\n"
                "    --out_dir /content/drive/MyDrive/DoRA_team02_results/pilot_vl_bart\n\n"
                "from IPython.display import Image, display\n"
                "display(Image('/content/drive/MyDrive/DoRA_team02_results/pilot_vl_bart/figures/figure2_query_vl_bart_base_pilot.png'))\n"
                "display(Image('/content/drive/MyDrive/DoRA_team02_results/pilot_vl_bart/figures/figure7_value_vl_bart_base_pilot.png'))"
            ),
            md("## 3. Chạy Pilot kiến trúc LLaVA-1.5"),
            code(
                "!python experiments/multimodal/llava/pilot.py \\\n"
                "    --method dora --rank 16 --alpha 32 --steps 6 \\\n"
                "    --out_dir /content/drive/MyDrive/DoRA_team02_results/pilot_llava"
            ),
            md(
                "## 4. Đo Peak VRAM Bảng 7 (`detach_norm=False` vs `detach_norm=True`) trên GPU thật\n\n"
                "So sánh với mốc bài gốc DoRA v6 Table 7: `23.4 GB -> 20.5 GB (-12.4%)` trên VL-BART batch 300."
            ),
            code(
                "import torch\n"
                "vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3) if torch.cuda.is_available() else 0\n"
                "bs = 300 if vram_gb >= 35 else (128 if vram_gb >= 20 else 32)\n"
                "fp16_flag = '' if vram_gb >= 35 else '--fp16'\n"
                "print(f'Running Table 7 VRAM benchmark with batch_size={bs} {fp16_flag}')\n"
                "!python experiments/multimodal/analysis/table7_vram.py \\\n"
                "    --use_pretrained \\\n"
                "    --batch_size {bs} \\\n"
                "    --seq_len 64 \\\n"
                "    --steps 3 \\\n"
                "    --rank 128 \\\n"
                "    --alpha 128 \\\n"
                "    {fp16_flag} \\\n"
                "    --out_dir /content/drive/MyDrive/DoRA_team02_results/table7"
            ),
            md("## 5. Tổng hợp bảng kết quả Markdown"),
            code(
                "!python experiments/multimodal/scripts/build_tables.py \\\n"
                "    --results_dir /content/drive/MyDrive/DoRA_team02_results \\\n"
                "    --out /content/drive/MyDrive/DoRA_team02_results/RESULTS_SUMMARY.md\n"
                "!cat /content/drive/MyDrive/DoRA_team02_results/RESULTS_SUMMARY.md"
            ),
        ]
    )

    nb2 = make_nb(
        [
            md(
                "# 02 · VL-BART Hiểu ảnh (Bảng 2) & Hiểu video (Bảng 3)\n\n"
                "Chạy pipeline tham chiếu `NVlabs/DoRA` (commit ghim `7e2f10ab`) trên Google Colab với cache dữ liệu ở Google Drive:\n"
                "- **Ảnh (Bảng 2):** VQAv2, GQA, NLVR², COCO Caption (`rank=128, alpha=128, Q/K, LR=1e-3, 20 epochs`, mốc DoRA: `77.4`).\n"
                "- **Video (Bảng 3):** TVQA, How2QA, TVC, YC2C (`rank=128, alpha=128, LR=3e-4, 7 epochs`, mốc DoRA: `85.4`)."
            ),
            code(SETUP_CELL),
            md("## 1. Tải mã tham chiếu `NVlabs/DoRA` (pinned commit), vá tương thích Colab & cài gói VL-T5"),
            code(
                "import sys\n"
                "from pathlib import Path\n"
                "sys.path.insert(0, 'experiments/multimodal')\n"
                "from vl_bart.run_vl_bart import ensure_nvlabs_repo\n"
                "from vl_bart.patch_vlt5 import patch_vlt5_repo\n"
                "repo_dir = ensure_nvlabs_repo(Path('/content/vendor'))\n"
                "vlt5_dir = repo_dir / 'image_video_text_understanding' / 'VL-T5'\n"
                "print('NVlabs/DoRA ready at:', repo_dir)\n"
                "print('Applied patches:', patch_vlt5_repo(vlt5_dir))\n"
                "!pip -q install einops sentencepiece sacrebleu ftfy timm h5py wandb wget pyarrow huggingface_hub\n"
                "!pip -q install git+https://github.com/bckim92/language-evaluation.git\n"
                "!python -c \"import language_evaluation; language_evaluation.download('coco')\"\n"
                "# Kiem tra import modeling_bart truoc khi tai du lieu\n"
                "!WANDB_MODE=disabled PYTHONPATH=/content/vendor/NVlabs_DoRA/image_video_text_understanding/VL-T5/src python -c \"import modeling_bart, vqa_clip_data, trainer_base, multitask; print('VL-T5 full import check OK!')\""
            ),
            md(
                "## 2. Tải CLIP-ResNet101 Image Features siêu tốc (đóng gói 1 file/dataset, ~10 phút thay vì 12 tiếng)\n\n"
                "Dùng `fast_prepare_datasets.py` tải trực tiếp từ `ylsung/VL-Adapter-datasets` trên Hugging Face và ghi nối tiếp vào `packed_features.bin` (không tạo 510,000 file `.h5` nhỏ gây nghẽn ổ ảo Colab).\n"
                "- Ổ trống `>= 120 GB`: tải đủ **4 task Bảng 2** (`vqa, gqa, nlvr, caption`, ~10–12 phút).\n"
                "- Ổ trống `65–119 GB`: tải `COCO` + `annotations` (`vqa, caption`, ~5 phút).\n"
                "- Ổ trống `< 65 GB`: tải `nlvr` + `annotations` (`nlvr`, ~2.5 phút)."
            ),
            code(
                "import shutil\n"
                "free_gb = shutil.disk_usage('/content').free / (1024**3)\n"
                "print(f'Colab free disk: {free_gb:.1f} GB')\n\n"
                "if free_gb >= 120:\n"
                "    VL_TASKS = 'vqa,gqa,nlvr,caption'\n"
                "    DS_ARGS = 'COCO GQA nlvr'\n"
                "elif free_gb >= 65:\n"
                "    VL_TASKS = 'vqa,caption'\n"
                "    DS_ARGS = 'COCO'\n"
                "else:\n"
                "    VL_TASKS = 'nlvr'\n"
                "    DS_ARGS = 'nlvr'\n\n"
                "print('Selected VL-BART image tasks:', VL_TASKS)\n"
                "!python experiments/multimodal/vl_bart/fast_prepare_datasets.py --out /content/datasets --datasets {DS_ARGS}\n"
                "!ls -la /content/datasets"
            ),
            md("## 3. Kiểm tra lệnh chạy (Dry-Run) trước khi train"),
            code(
                "!python experiments/multimodal/vl_bart/run_vl_bart.py \\\n"
                "    --modality image --method dora --profile {PROFILE} --tasks {VL_TASKS} --epochs 1 --dry_run"
            ),
            md(
                "## 4. Chạy VL-BART Ảnh (Pilot 1 epoch -> đổi `--epochs 20` để chạy chính thức)\n\n"
                "Để chạy đối chứng Bảng 7 không detach norm, thêm cờ `--no_detach_norm`."
            ),
            code(
                "import os\n"
                "ram_gb = os.sysconf('SC_PAGE_SIZE') * os.sysconf('SC_PHYS_PAGES') / (1024**3)\n"
                "print(f'System CPU RAM: {ram_gb:.1f} GB')\n"
                "# Colab thuong co 12.7 GB RAM -> dung train_topk=10000/task (40,000 mau thuc) de tranh OOM RAM;\n"
                "# neu bat High-RAM (>=25 GB) thi chay full (-1).\n"
                "TOPK_FLAGS = '--train_topk 10000 --valid_topk 1000 --num_workers 0' if ram_gb < 25 else ''\n"
                "!python experiments/multimodal/vl_bart/run_vl_bart.py \\\n"
                "    --modality image \\\n"
                "    --method dora \\\n"
                "    --profile {PROFILE} \\\n"
                "    --tasks {VL_TASKS} \\\n"
                "    --datasets_dir /content/datasets \\\n"
                "    --out_dir /content/drive/MyDrive/DoRA_team02_results/vl_bart \\\n"
                "    --epochs 3 \\\n"
                "    {TOPK_FLAGS}"
            ),
            md(
                "## 5. Chạy VL-BART Video (VALUE benchmark: TVQA, How2QA, TVC, YC2C)\n\n"
                "Tải trước đặc trưng video từ `https://github.com/VALUE-Leaderboard/DataRelease` vào `/content/datasets/video/` (`ann/` và `vis_features/`)."
            ),
            code(
                "# Bo comment de chay khi da chuan bi /content/datasets/video/\n"
                "# !python experiments/multimodal/vl_bart/run_vl_bart.py \\\n"
                "#     --modality video \\\n"
                "#     --method dora \\\n"
                "#     --profile {PROFILE} \\\n"
                "#     --datasets_dir /content/datasets \\\n"
                "#     --out_dir /content/drive/MyDrive/DoRA_team02_results/vl_bart \\\n"
                "#     --epochs 7"
            ),
            md("## 6. Ghi nhận kết quả vào Bảng 2 / Bảng 3 và cập nhật báo cáo"),
            code(
                "import json\n"
                "from pathlib import Path\n"
                "t2_path = Path('/content/drive/MyDrive/DoRA_team02_results/vl_bart/table2_self_runs.json')\n"
                "t2_path.parent.mkdir(parents=True, exist_ok=True)\n"
                "if not t2_path.exists():\n"
                "    t2_path.write_text(json.dumps({'runs': []}, indent=2), encoding='utf-8')\n"
                "print('Update your evaluated metrics in:', t2_path)\n"
                "!python experiments/multimodal/scripts/build_tables.py \\\n"
                "    --results_dir /content/drive/MyDrive/DoRA_team02_results \\\n"
                "    --out /content/drive/MyDrive/DoRA_team02_results/RESULTS_SUMMARY.md"
            ),
        ]
    )

    nb3 = make_nb(
        [
            md(
                "# 03 · Phân tích độ lớn & hướng trọng số (Hình 2 & Hình 7 — §3)\n\n"
                "Tái lập phân tích phân rã trọng số theo công thức Eq. (2)–(4) trong DoRA v6 §3:\n"
                "- Trích trọng số ban đầu $W_0$, 3 checkpoint trung gian và checkpoint cuối của **FT**, **LoRA**, **DoRA**.\n"
                "- Đo $\\Delta M$ và $\\Delta D$ trên các ma trận **Query (Hình 2)** và **Value (Hình 7)** qua từng tầng.\n"
                "- Tính hệ số tương quan Pearson $r(\\Delta D, \\Delta M)$ (kỳ vọng: FT và DoRA tương quan âm, LoRA tương quan dương).\n"
                "- Ghi chú: Phân tích §3 khảo sát trên **Q/V** (theo VL-Adapter), còn bảng cấu hình huấn luyện VL-BART (Bảng 9) dùng **Q/K**."
            ),
            code(SETUP_CELL),
            md("## Cách A · Chạy trực tiếp FT / LoRA / DoRA trên `facebook/bart-base` (thu đủ 3 mốc trung gian + cuối)"),
            code(
                "!python experiments/multimodal/vl_bart/pilot.py \\\n"
                "    --use_pretrained \\\n"
                "    --steps 40 \\\n"
                "    --rank 128 \\\n"
                "    --alpha 128 \\\n"
                "    --batch_size 8 \\\n"
                "    --out_dir /content/drive/MyDrive/DoRA_team02_results/fig2_fig7_bart_base\n\n"
                "from IPython.display import Image, display\n"
                "display(Image('/content/drive/MyDrive/DoRA_team02_results/fig2_fig7_bart_base/figures/figure2_query_vl_bart_base_pilot.png'))\n"
                "display(Image('/content/drive/MyDrive/DoRA_team02_results/fig2_fig7_bart_base/figures/figure7_value_vl_bart_base_pilot.png'))"
            ),
            md(
                "## Cách B · Phân tích từ các file checkpoint `.pth` thực tế của VL-BART (từ Notebook 02)\n\n"
                "Chỉnh đường dẫn tới `W0.pth` và 4 checkpoint (3 trung gian + cuối) của từng phương pháp (`FT`, `LoRA`, `DoRA`)."
            ),
            code(
                "import sys, torch\n"
                "from pathlib import Path\n"
                "sys.path.insert(0, 'experiments/multimodal')\n"
                "from analysis.delta_md import (\n"
                "    reconstruct_effective_weights_from_state_dict,\n"
                "    analyze_method_trajectory,\n"
                "    save_delta_analysis,\n"
                ")\n"
                "from analysis.plot_fig2_fig7 import load_delta_csv, plot_module_figure\n\n"
                "CKPT_ROOT = Path('/content/drive/MyDrive/DoRA_team02_results/vl_bart_checkpoints')\n"
                "w0_path = CKPT_ROOT / 'W0.pth'\n\n"
                "if w0_path.exists():\n"
                "    w0_raw = torch.load(w0_path, map_location='cpu')\n"
                "    w0 = reconstruct_effective_weights_from_state_dict(w0_raw, target_types=('Q', 'V'))\n"
                "    all_pts = []\n"
                "    for method in ['FT', 'LoRA', 'DoRA']:\n"
                "        snaps = []\n"
                "        for label in ['epoch_5', 'epoch_10', 'epoch_15', 'final']:\n"
                "            p = CKPT_ROOT / method / f'{label}.pth'\n"
                "            if p.exists():\n"
                "                sd = torch.load(p, map_location='cpu')\n"
                "                snaps.append((label, reconstruct_effective_weights_from_state_dict(sd, base_weights=w0, alpha=128.0, target_types=('Q', 'V'))))\n"
                "        if snaps:\n"
                "            all_pts.extend(analyze_method_trajectory(w0, snaps, method=method, target_types=('Q', 'V')))\n"
                "    out_dir = Path('/content/drive/MyDrive/DoRA_team02_results/fig2_fig7_full')\n"
                "    csv_p, json_p = save_delta_analysis(all_pts, out_dir, prefix='vl_bart_full')\n"
                "    rows = load_delta_csv(csv_p)\n"
                "    plot_module_figure(rows, 'Q', out_dir / 'figure2_query_full.png', 'Figure 2 · Query Weight Updates (VL-BART)')\n"
                "    plot_module_figure(rows, 'V', out_dir / 'figure7_value_full.png', 'Figure 7 · Value Weight Updates (VL-BART)')\n"
                "    print('Done! Saved full Fig 2 & Fig 7 to:', out_dir)\n"
                "else:\n"
                "    print('Chua co W0.pth tai', w0_path, '— dung Cach A o tren hoac luu checkpoint tu Notebook 02.')"
            ),
        ]
    )

    nb4 = make_nb(
        [
            md(
                "# 04 · LLaVA-1.5-7B Chỉ dẫn thị giác (Bảng 4 & Bảng 12)\n\n"
                "Chạy trên Google Colab:\n"
                "- **A100 80GB / 40GB:** Tinh chỉnh DoRA `bf16` (`r=128, alpha=256, Q/K/V/O/Up/Down/Gate, effective_batch=16`).\n"
                "- **L4 24GB:** Fallback 4-bit QDoRA (tự động ghi nhận `adjusted`).\n"
                "- **T4 15GB:** Chấm 4-bit trên trọng số DoRA đã tinh chỉnh hoặc bản phát hành `sliuau/DoRA-weights`.\n"
                "- **7 benchmark Bảng 12:** GQA, SQA, TextVQA, POPE (chấm cục bộ) + VQAv2, VizWiz, MMBench (xuất tệp nộp EvalAI / OpenCompass)."
            ),
            code(SETUP_CELL),
            md("## 1. Chọn profile Colab phù hợp theo VRAM GPU"),
            code(
                "import torch\n"
                "vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3) if torch.cuda.is_available() else 0\n"
                "if vram_gb >= 70:\n"
                "    LLAVA_PROFILE = 'a100_80gb'\n"
                "elif vram_gb >= 35:\n"
                "    LLAVA_PROFILE = 'a100_40gb'\n"
                "elif vram_gb >= 20:\n"
                "    LLAVA_PROFILE = 'l4_24gb'\n"
                "else:\n"
                "    LLAVA_PROFILE = 't4_15gb_eval_only'\n"
                "print(f'GPU VRAM: {vram_gb:.1f} GB -> LLaVA profile: {LLAVA_PROFILE}')"
            ),
            md("## 2. Tải `NVlabs/DoRA` (`visual_instruction_tuning`), projector tiền huấn luyện & bộ đánh giá"),
            code(
                "import os, sys\n"
                "from pathlib import Path\n"
                "sys.path.insert(0, 'experiments/multimodal')\n"
                "from vl_bart.run_vl_bart import ensure_nvlabs_repo\n"
                "print('NVlabs/DoRA ready at:', ensure_nvlabs_repo(Path('/content/vendor')))\n"
                "!pip -q install bitsandbytes huggingface_hub sentencepiece protobuf\n\n"
                "# Tai pretrained mm_projector.bin tu Hugging Face\n"
                "!huggingface-cli download liuhaotian/llava-v1.5-mlp2x-336px-pretrain-vicuna-7b-v1.5 \\\n"
                "    mm_projector.bin --local-dir /content/checkpoints/llava-v1.5-7b-pretrain\n\n"
                "# Tai eval.zip (Google Drive ID: 1atZSBBrAX54yYpxtVVW33zFvcnaHeFPy) vao Drive cache\n"
                "EVAL_ZIP = '/content/drive/MyDrive/DoRA_datasets/llava_eval.zip'\n"
                "os.makedirs('/content/drive/MyDrive/DoRA_datasets', exist_ok=True)\n"
                "if not os.path.exists(EVAL_ZIP):\n"
                "    !gdown --id 1atZSBBrAX54yYpxtVVW33zFvcnaHeFPy -O {EVAL_ZIP}\n"
                "!mkdir -p /content/data/eval\n"
                "!unzip -q -n {EVAL_ZIP} -d /content/data/eval"
            ),
            md("## 3. Kiểm tra lệnh huấn luyện LLaVA-1.5-7B (Dry-Run)"),
            code(
                "train_profile = LLAVA_PROFILE if LLAVA_PROFILE != 't4_15gb_eval_only' else 'l4_24gb'\n"
                "!python experiments/multimodal/llava/run_llava.py \\\n"
                "    --method dora --profile {train_profile} --max_steps 50 --dry_run"
            ),
            md("## 4. Chạy tinh chỉnh LLaVA-1.5-7B (Pilot `--max_steps 50` hoặc bỏ `--max_steps` để chạy đủ 1 epoch)"),
            code(
                "# Bo comment khi da tai xong llava_v1_5_mix665k.json va anh nguon vao /content/data/\n"
                "# !python experiments/multimodal/llava/run_llava.py \\\n"
                "#     --method dora \\\n"
                "#     --profile {train_profile} \\\n"
                "#     --data_path /content/data/llava_v1_5_mix665k.json \\\n"
                "#     --image_folder /content/data \\\n"
                "#     --projector_path /content/checkpoints/llava-v1.5-7b-pretrain/mm_projector.bin \\\n"
                "#     --out_dir /content/drive/MyDrive/DoRA_team02_results/llava \\\n"
                "#     --max_steps 50"
            ),
            md("## 5. Ghi nhận điểm 7 benchmark (Bảng 12) & trạng thái nộp máy chủ (VQAv2 / VizWiz / MMBench)"),
            code(
                "# Vi du ghi nhan diem tung benchmark sau khi chay xong eval (thay bang diem thuc te):\n"
                "# !python experiments/multimodal/llava/eval_tracker.py --method DoRA --checkpoint llava-v1.5-7b-dora --benchmark gqa --score 62.9\n"
                "# !python experiments/multimodal/llava/eval_tracker.py --method DoRA --checkpoint llava-v1.5-7b-dora --benchmark sqa --score 69.9\n"
                "# !python experiments/multimodal/llava/eval_tracker.py --method DoRA --checkpoint llava-v1.5-7b-dora --benchmark vqat --score 57.0\n"
                "# !python experiments/multimodal/llava/eval_tracker.py --method DoRA --checkpoint llava-v1.5-7b-dora --benchmark pope --score 87.2\n"
                "# !python experiments/multimodal/llava/eval_tracker.py --method DoRA --checkpoint llava-v1.5-7b-dora --benchmark vqav2 --status submitted_pending --notes 'Submitted to EvalAI #830'\n\n"
                "!python experiments/multimodal/scripts/build_tables.py \\\n"
                "    --results_dir /content/drive/MyDrive/DoRA_team02_results \\\n"
                "    --out /content/drive/MyDrive/DoRA_team02_results/RESULTS_SUMMARY.md\n"
                "!cat /content/drive/MyDrive/DoRA_team02_results/RESULTS_SUMMARY.md"
            ),
        ],
        gpu_type="A100",
    )

    written: List[Path] = []
    for filename, nb in [
        ("01_setup_and_pilot_colab.ipynb", nb1),
        ("02_vl_bart_image_video_colab.ipynb", nb2),
        ("03_weight_analysis_fig2_fig7_colab.ipynb", nb3),
        ("04_llava_1_5_7b_colab.ipynb", nb4),
    ]:
        out_path = NB_DIR / filename
        out_path.write_text(json.dumps(nb, indent=2, ensure_ascii=False), encoding="utf-8")
        written.append(out_path)
    return written


if __name__ == "__main__":
    for p in build_all_notebooks():
        print("Wrote", p)
