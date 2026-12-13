"""Gradio demo app (Replay + Colab GPU Live Inference) for the 3 DoRA extension experiments."""

from __future__ import annotations

import argparse
import gc
import inspect
import json
import sys
import threading
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
EXT_ROOT = REPO_ROOT / "experiments" / "extensions"
if str(EXT_ROOT) not in sys.path:
    sys.path.insert(0, str(EXT_ROOT))

from common import DEFAULT_DRIVE_ROOT, LOCAL_FALLBACK_ROOT  # noqa: E402
from visualize_results import (  # noqa: E402
    METHOD_LABELS,
    METHOD_ORDER,
    ORCA_LABELS,
    ORCA_ORDER,
    PAPER_FIG6,
    PAPER_SDXL_PROMPTS,
    PAPER_TABLE5,
    load_dvora_runs,
    load_orcamath_runs,
    load_sdxl_runs,
)

# Avoid importing torch/transformers/gradio at module top so replay helpers are testable locally.
_INFERENCE_LOCK = threading.Lock()


# Strict 2-color minimalist palette (#ffffff background, #111111 ink/accent), zero gradients.
MINIMAL_CSS = """
:root, body, .gradio-container {
    --color-accent: #111111;
    --checkbox-background-color-selected: #111111;
    --checkbox-border-color-selected: #111111;
    --checkbox-background-color-focus: #111111;
    --checkbox-border-color-focus: #111111;
    --button-primary-background-fill: #111111;
    --button-primary-text-color: #ffffff;
    --slider-color: #111111;
    background: #ffffff !important;
    background-image: none !important;
    color: #111111 !important;
    font-family: system-ui, -apple-system, sans-serif !important;
}
.gradio-container .block,
.gradio-container .panel,
.gradio-container .form,
.gradio-container button {
    background-image: none !important;
    box-shadow: none !important;
}
.gradio-container .block,
.gradio-container .panel,
.gradio-container .form,
.gradio-container input:not([type="checkbox"]):not([type="radio"]):not([type="range"]),
.gradio-container textarea,
.gradio-container select {
    background: #ffffff !important;
    color: #111111 !important;
    border-color: #111111 !important;
    border-radius: 4px !important;
}
.gradio-container input[type="checkbox"],
.gradio-container input[type="radio"] {
    accent-color: #111111 !important;
    border-color: #111111 !important;
    cursor: pointer !important;
}
.gradio-container input[type="checkbox"]:checked,
.gradio-container input[type="radio"]:checked {
    background-color: #111111 !important;
    border-color: #111111 !important;
}
.gradio-container input[type="range"] {
    accent-color: #111111 !important;
}
.gradio-container button {
    background: #ffffff !important;
    color: #111111 !important;
    border: 1px solid #111111 !important;
    border-radius: 4px !important;
}
.gradio-container button.primary,
.gradio-container .tab-nav button.selected {
    background: #111111 !important;
    color: #ffffff !important;
    border-color: #111111 !important;
}
.gradio-container .tab-nav {
    border-bottom: 1px solid #111111 !important;
}
footer {
    display: none !important;
}
"""


def _clear_cuda_cache() -> None:
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


def _cuda_status_text() -> str:
    try:
        import torch

        if torch.cuda.is_available():
            name = torch.cuda.get_device_name(0)
            total_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
            return f"GPU sẵn sàng: `{name}` (`{total_gb:.1f} GB` VRAM) — hỗ trợ cả **Xem kết quả** và **Live Inference**."
    except ImportError:
        pass
    return "Chạy trên **CPU** (không có CUDA GPU) — chế độ **Xem kết quả** hoạt động bình thường; **Live Inference** cần Colab GPU."


class ExtensionDemoStore:
    """In-memory index of completed runs across SDXL, Orca-Math, and DVoRA/MT-Bench."""

    def __init__(self, drive_root: Path, sdxl_root: Path | None = None, orca_root: Path | None = None) -> None:
        self.drive_root = Path(drive_root)
        self.sdxl_root = Path(sdxl_root) if sdxl_root else self.drive_root
        self.orca_root = Path(orca_root) if orca_root else self.drive_root
        self.refresh()

    def refresh(self) -> None:
        self.sdxl_runs, self.sdxl_pairs = load_sdxl_runs([self.sdxl_root])
        self.orca_runs = load_orcamath_runs(self.orca_root)
        self.dvora_runs = load_dvora_runs(self.drive_root)

        self.pair_by_label: dict[str, dict[str, Any]] = {}
        for p in self.sdxl_pairs:
            te_lbl = "with TE" if p["train_text_encoder"] else "UNet-only"
            label = f"{p['preset']} ({p['resolution']}px, r={p['rank']}, {te_lbl})"
            self.pair_by_label[label] = p

        self.orca_by_mode = {r["mode"]: r for r in self.orca_runs}
        self.orca_problems = self._index_orca_problems()

        self.dvora_sizes = sorted({r["num_samples"] for r in self.dvora_runs})
        self.dvora_by_size_method: dict[tuple[int, str], dict[str, Any]] = {
            (r["num_samples"], r["method"]): r for r in self.dvora_runs
        }

    def _index_orca_problems(self) -> list[dict[str, Any]]:
        by_id: dict[str, dict[str, Any]] = {}
        for run in self.orca_runs:
            mode = run["mode"]
            for row in run.get("predictions", []):
                pid = str(row.get("id"))
                entry = by_id.setdefault(pid, {"id": pid, "gold": row.get("gold"), "modes": {}})
                if entry.get("gold") is None and row.get("gold") is not None:
                    entry["gold"] = row.get("gold")
                entry["modes"][mode] = row

        problems = list(by_id.values())
        problems.sort(key=lambda item: (0, int(item["id"])) if item["id"].isdigit() else (1, item["id"]))
        return problems

    def status_markdown(self) -> str:
        return (
            f"**Nguồn dữ liệu:** TN1 `{self.sdxl_root}` (`{len(self.sdxl_pairs)}` cặp) · "
            f"TN2 `{self.orca_root}` (`{len(self.orca_runs)}` lượt) · "
            f"TN3 `{self.drive_root}` (`{len(self.dvora_runs)}` lượt)\n\n"
            f"{_cuda_status_text()}"
        )

    # --- Exp 1: SDXL helpers ---
    def list_sdxl_labels(self) -> list[str]:
        return list(self.pair_by_label.keys())

    def get_sdxl_seeds(self, pair_label: str) -> list[int]:
        pair = self.pair_by_label.get(pair_label)
        return list(pair["common_seeds"]) if pair else []

    def get_sdxl_replay(self, pair_label: str, seed: int | None) -> tuple[str | None, str | None, str]:
        pair = self.pair_by_label.get(pair_label)
        if not pair:
            return None, None, f"_Chưa tìm thấy cặp LoRA/DoRA trong `{self.sdxl_root}`._"
        seeds = pair["common_seeds"]
        chosen_seed = int(seed) if seed in seeds else seeds[0]
        l_run, d_run = pair["lora"], pair["dora"]
        lora_img = l_run["seeds"].get(chosen_seed)
        dora_img = d_run["seeds"].get(chosen_seed)
        info = (
            f"**Preset:** `{pair['preset']}` | **Seed:** `{chosen_seed}` | "
            f"**Độ phân giải:** `{pair['resolution']}px` | **Rank:** `{pair['rank']}` | "
            f"**Text Encoder:** `{'Mở (LoRA FP32)' if pair['train_text_encoder'] else 'Đóng băng'}`\n\n"
            f"**Prompt:** `{l_run.get('eval_prompt') or PAPER_SDXL_PROMPTS.get(pair['preset'], '')}`\n\n"
            f"- **LoRA:** VRAM `{l_run.get('peak_vram_gb')} GB`, Time `{l_run.get('elapsed_sec')} s`\n"
            f"- **DoRA:** VRAM `{d_run.get('peak_vram_gb')} GB`, Time `{d_run.get('elapsed_sec')} s`"
        )
        return lora_img, dora_img, info

    # --- Exp 2: Orca-Math helpers ---
    def orca_summary_markdown(self) -> str:
        if not self.orca_runs:
            return f"_Chưa tìm thấy dữ liệu `qdora_orcamath` trong `{self.orca_root}`._"
        lines = [
            "| Phương pháp | Model | Train / Eval | Đúng / Tổng | Exact Match | Peak VRAM (GB) | Time (s) |",
            "| --- | --- | --- | ---: | ---: | ---: | ---: |",
        ]
        for r in self.orca_runs:
            lines.append(
                f"| {ORCA_LABELS.get(r['mode'], r['mode'])} | `{r['model_name']}` "
                f"| {r['train_size']} / {r['eval_size']} | {r['correct']}/{r['eval_size']} "
                f"| **{r['exact_match']}** | {r['peak_vram_gb']} | {r['elapsed_sec']} |"
            )
        lines.append("")
        lines.append(
            f"_Đối chiếu bài báo (§6.1, Hình 6 — 100k train):_ "
            f"`LLaMA2-7B` QLoRA `{PAPER_FIG6['LLaMA2-7B']['qlora']}` vs QDoRA `{PAPER_FIG6['LLaMA2-7B']['qdora']}` | "
            f"`LLaMA3-8B` QLoRA `{PAPER_FIG6['LLaMA3-8B']['qlora']}` vs QDoRA `{PAPER_FIG6['LLaMA3-8B']['qdora']}`."
        )
        return "\n".join(lines)

    def filter_orca_ids(self, filter_mode: str) -> list[str]:
        out: list[str] = []
        for p in self.orca_problems:
            modes = p["modes"]
            q_ok = bool(modes.get("qlora", {}).get("correct"))
            d_ok = bool(modes.get("qdora", {}).get("correct"))
            if filter_mode == "Chỉ QDoRA đúng" and not (d_ok and not q_ok):
                continue
            if filter_mode == "Chỉ QLoRA đúng" and not (q_ok and not d_ok):
                continue
            if filter_mode == "Cùng đúng" and not (q_ok and d_ok):
                continue
            if filter_mode == "Cùng sai" and (q_ok or d_ok or "qlora" not in modes or "qdora" not in modes):
                continue
            out.append(p["id"])
        return out

    def get_orca_problem_view(self, problem_id: str | None) -> str:
        if not self.orca_problems:
            return "_Chưa có file `eval_predictions.jsonl` trong thư mục kết quả TN2._"
        target = next((p for p in self.orca_problems if p["id"] == str(problem_id)), self.orca_problems[0])
        lines = [f"### Bài toán ID `{target['id']}` — Đáp án chuẩn: **`{target.get('gold')}`**", ""]
        for m in ORCA_ORDER:
            row = target["modes"].get(m)
            if not row:
                continue
            badge = "[Đúng]" if row.get("correct") else "[Sai]"
            lines.append(f"#### {ORCA_LABELS.get(m, m)} — Dự đoán: `{row.get('pred')}` ({badge})")
            lines.append(row.get("response", "").strip()[:1200] or "_(Trống)_")
            lines.append("")
        return "\n".join(lines)

    # --- Exp 3: DVoRA MT-Bench helpers ---
    def dvora_summary_markdown(self) -> str:
        if not self.dvora_runs:
            return f"_Chưa tìm thấy dữ liệu `dvora_mtbench` trong `{self.drive_root}`._"
        lines = [
            "| Cỡ Alpaca | Phương pháp | % Params | Score | Số câu đã chấm | Peak VRAM (GB) | Train (s) |",
            "| ---: | --- | ---: | ---: | ---: | ---: | ---: |",
        ]
        for r in self.dvora_runs:
            lines.append(
                f"| {r['num_samples']} | {METHOD_LABELS.get(r['method'], r['method'])} "
                f"| {r.get('trainable_pct')} | **{r.get('avg_mtbench_score')}** "
                f"| {r.get('num_scored_questions')} | {r.get('peak_vram_gb')} | {r.get('elapsed_sec')} |"
            )
        lines.append("")
        lines.append(
            f"_Đối chiếu Bảng 5 bài báo (10k Alpaca, GPT-4):_ "
            f"`LLaMA-7B`: LoRA `{PAPER_TABLE5['LLaMA-7B']['lora'][1]}` < DoRA `{PAPER_TABLE5['LLaMA-7B']['dora'][1]}`, "
            f"VeRA `{PAPER_TABLE5['LLaMA-7B']['vera'][1]}` < DVoRA `{PAPER_TABLE5['LLaMA-7B']['dvora'][1]}` | "
            f"`LLaMA2-7B`: LoRA `{PAPER_TABLE5['LLaMA2-7B']['lora'][1]}` < DoRA `{PAPER_TABLE5['LLaMA2-7B']['dora'][1]}`, "
            f"VeRA `{PAPER_TABLE5['LLaMA2-7B']['vera'][1]}` < DVoRA `{PAPER_TABLE5['LLaMA2-7B']['dvora'][1]}`."
        )
        return "\n".join(lines)

    def list_mtbench_question_ids(self, num_samples: int | None) -> list[str]:
        if num_samples is None:
            return []
        qids: set[str] = set()
        for m in METHOD_ORDER:
            run = self.dvora_by_size_method.get((int(num_samples), m))
            if run:
                for row in run.get("answers", []):
                    qids.add(str(row["question_id"]))
        return sorted(qids, key=lambda x: (0, int(x)) if x.isdigit() else (1, x))

    def get_mtbench_question_view(self, num_samples: int | None, qid: str | None) -> str:
        if num_samples is None or qid is None:
            return "_Chưa có dữ liệu trả lời MT-Bench trong thư mục TN3._"
        sz = int(num_samples)
        q_str = str(qid)
        turns: list[str] = []
        category = ""
        blocks: list[str] = []
        for m in METHOD_ORDER:
            run = self.dvora_by_size_method.get((sz, m))
            if not run:
                continue
            ans_row = next((a for a in run.get("answers", []) if str(a["question_id"]) == q_str), None)
            jud_row = next((j for j in run.get("judgments", []) if str(j["question_id"]) == q_str), None)
            if ans_row and not turns:
                turns = ans_row.get("turns", [])
                category = ans_row.get("category", "")
            if ans_row:
                score_txt = f"Score `{jud_row.get('score')}`" if jud_row and jud_row.get("score") is not None else "Chưa chấm"
                blocks.append(f"#### {METHOD_LABELS[m]} ({score_txt})")
                for t_idx, resp in enumerate(ans_row.get("responses", []), start=1):
                    blocks.append(f"**Lượt {t_idx}:** {resp.strip()[:900]}")
                if jud_row and jud_row.get("reviews"):
                    blocks.append(f"*Nhận xét Judge:* {jud_row['reviews'][0][:300]}")
                blocks.append("")
        if not blocks:
            return f"_Không tìm thấy câu hỏi `{q_str}` ở mốc `{sz}` mẫu._"
        header = [f"### MT-Bench Question ID `{q_str}` ({category}, `n={sz}`)"]
        for t_idx, q_txt in enumerate(turns, start=1):
            header.append(f"- **Đề bài lượt {t_idx}:** {q_txt}")
        header.append("")
        return "\n".join(header + blocks)


# ---------------------------------------------------------------------------
# Live Inference Handlers (lazy-loaded on Colab GPU; safe fallback on CPU)
# ---------------------------------------------------------------------------


def _ensure_cuda_or_message() -> str | None:
    try:
        import torch

        if torch.cuda.is_available():
            return None
    except ImportError:
        return "Chưa cài `torch` trên môi trường này. Hãy chạy notebook trên Google Colab GPU (`L4`/`A100`) để dùng Live Inference."
    return "Không phát hiện GPU CUDA trên máy hiện tại. Tab Xem kết quả vẫn dùng bình thường; Live Inference cần Colab GPU (`L4`/`A100`)."


def infer_sdxl_pair(
    store: ExtensionDemoStore,
    pair_label: str,
    prompt: str,
    seed: int,
    num_steps: int,
) -> tuple[Any, Any, str]:
    err = _ensure_cuda_or_message()
    if err:
        return None, None, err
    pair = store.pair_by_label.get(pair_label)
    if not pair:
        return None, None, "Chưa chọn cặp mô hình SDXL hợp lệ."
    prompt_clean = (prompt or "").strip() or PAPER_SDXL_PROMPTS.get(pair["preset"], "")

    with _INFERENCE_LOCK:
        import torch
        from peft import PeftModel
        from sdxl_dreambooth.run_dreambooth import _load_sdxl_pipe

        _clear_cuda_cache()
        device = torch.device("cuda")
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        model_id = "stabilityai/stable-diffusion-xl-base-1.0"
        outputs: dict[str, Any] = {}

        for key in ("lora", "dora"):
            run_dir = Path(pair[key]["run_dir"])
            final_dir = run_dir / "final_lora"
            if not (final_dir / "adapter_config.json").exists():
                return None, None, f"Không tìm thấy checkpoint `{final_dir}`."
            cfg_file = run_dir / "config.json"
            if cfg_file.exists():
                model_id = json.loads(cfg_file.read_text(encoding="utf-8")).get("model_id", model_id)
            pipe = None
            try:
                pipe = _load_sdxl_pipe(model_id, dtype)
                pipe.unet = PeftModel.from_pretrained(pipe.unet, str(final_dir))
                if (final_dir / "text_encoder").exists():
                    pipe.text_encoder = PeftModel.from_pretrained(pipe.text_encoder, str(final_dir / "text_encoder"))
                if (final_dir / "text_encoder_2").exists():
                    pipe.text_encoder_2 = PeftModel.from_pretrained(pipe.text_encoder_2, str(final_dir / "text_encoder_2"))
                pipe.to(device=device, dtype=dtype)
                g = torch.Generator(device=device).manual_seed(int(seed))
                outputs[key] = pipe(
                    prompt=prompt_clean,
                    num_inference_steps=int(num_steps),
                    height=int(pair["resolution"]),
                    width=int(pair["resolution"]),
                    generator=g,
                ).images[0]
            finally:
                del pipe
                _clear_cuda_cache()

        return outputs["lora"], outputs["dora"], f"Đã sinh xong cặp `LoRA` vs `DoRA` cho prompt: `{prompt_clean}` (`seed={int(seed)}`)."


def infer_orcamath_pair(
    store: ExtensionDemoStore,
    question: str,
    max_new_tokens: int,
) -> str:
    err = _ensure_cuda_or_message()
    if err:
        return err
    q_text = (question or "").strip()
    if not q_text:
        return "Vui lòng nhập đề bài toán."
    if "qlora" not in store.orca_by_mode or "qdora" not in store.orca_by_mode:
        return f"Cần đủ thư mục `qlora` và `qdora` (chứa `final_model`) trong `{store.orca_root}`."

    with _INFERENCE_LOCK:
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
        from qdora_orcamath.run_orcamath import PROMPT_TEMPLATE, extract_number

        _clear_cuda_cache()
        compute_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        bnb_cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=compute_dtype,
        )
        prompt = PROMPT_TEMPLATE.format(question=q_text)
        sections = [f"**Đề bài:** {q_text}", ""]

        for mode in ("qlora", "qdora"):
            run = store.orca_by_mode[mode]
            final_dir = Path(run["run_dir"]) / "final_model"
            if not final_dir.exists():
                sections.append(f"#### {ORCA_LABELS[mode]}\n_Thiếu `{final_dir}`._\n")
                continue
            model_name = run["model_name"]
            tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
            if tokenizer.pad_token is None:
                tokenizer.pad_token = tokenizer.eos_token
            base = None
            model = None
            try:
                base = AutoModelForCausalLM.from_pretrained(
                    model_name, quantization_config=bnb_cfg, torch_dtype=compute_dtype, device_map="auto"
                )
                model = PeftModel.from_pretrained(base, str(final_dir))
                model.eval()
                inputs = tokenizer(prompt, return_tensors="pt").to(next(model.parameters()).device)
                with torch.no_grad():
                    out = model.generate(
                        **inputs,
                        max_new_tokens=int(max_new_tokens),
                        do_sample=False,
                        pad_token_id=tokenizer.pad_token_id,
                    )
                reply = tokenizer.decode(out[0, inputs["input_ids"].shape[1] :], skip_special_tokens=True).strip()
                pred = extract_number(reply)
                sections.append(f"#### {ORCA_LABELS[mode]} — Đáp án trích xuất: **`{pred}`**\n{reply}\n")
            finally:
                del model, base
                _clear_cuda_cache()

        return "\n".join(sections)


def infer_dvora_compare(
    store: ExtensionDemoStore,
    num_samples: int | None,
    methods: list[str],
    user_prompt: str,
    max_new_tokens: int,
) -> str:
    err = _ensure_cuda_or_message()
    if err:
        return err
    if num_samples is None or not methods:
        return "Vui lòng chọn cỡ dữ liệu Alpaca và ít nhất 1 phương pháp."
    q_text = (user_prompt or "").strip()
    if not q_text:
        return "Vui lòng nhập câu hỏi / yêu cầu."

    with _INFERENCE_LOCK:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from dvora_mtbench.dvora_adapter import inject_adapters, load_adapter_state_dict
        from dvora_mtbench.eval_mtbench import generate_reply

        _clear_cuda_cache()
        device = torch.device("cuda")
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        sz = int(num_samples)
        sections = [f"**Câu hỏi (`n={sz}`):** {q_text}", ""]

        for method in methods:
            run = store.dvora_by_size_method.get((sz, method))
            if not run:
                sections.append(f"#### {METHOD_LABELS.get(method, method)}\n_Không có run ở mốc `{sz}`._\n")
                continue
            run_dir = Path(run["run_dir"])
            adapter_path = run_dir / "final_adapter" / "adapter_state.pt"
            if not adapter_path.exists():
                sections.append(f"#### {METHOD_LABELS[method]}\n_Thiếu `{adapter_path}`._\n")
                continue
            cfg = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
            tokenizer = AutoTokenizer.from_pretrained(cfg["model_name"], use_fast=True)
            if tokenizer.pad_token is None:
                tokenizer.pad_token = tokenizer.eos_token
            model = None
            try:
                model = AutoModelForCausalLM.from_pretrained(cfg["model_name"], torch_dtype=dtype)
                inject_adapters(
                    model,
                    cfg["method"],
                    rank=int(cfg["rank"]),
                    alpha=cfg.get("alpha"),
                    dropout=0.0,
                    vera_seed=int(cfg["seed"]),
                )
                state = torch.load(adapter_path, map_location="cpu", weights_only=False)
                load_adapter_state_dict(model, state)
                model.to(device).eval()
                reply = generate_reply(model, tokenizer, [], q_text, int(max_new_tokens))
                sections.append(f"#### {METHOD_LABELS[method]}\n{reply}\n")
            finally:
                del model
                _clear_cuda_cache()

        return "\n".join(sections)


def build_demo(store: ExtensionDemoStore):
    import gradio as gr

    sdxl_labels = store.list_sdxl_labels()
    init_sdxl = sdxl_labels[0] if sdxl_labels else None
    init_seeds = store.get_sdxl_seeds(init_sdxl) if init_sdxl else [0, 1, 2, 3]
    l0, d0, init_sdxl_info = store.get_sdxl_replay(init_sdxl or "", init_seeds[0] if init_seeds else 0)
    init_live_prompt = (
        (store.pair_by_label[init_sdxl]["lora"].get("eval_prompt") or "")
        if init_sdxl
        else PAPER_SDXL_PROMPTS["3d_icon"]
    ).replace("Prompt: ", "")

    init_orca_ids = store.filter_orca_ids("Tất cả")
    init_orca_id = init_orca_ids[0] if init_orca_ids else None

    init_size = store.dvora_sizes[-1] if store.dvora_sizes else None
    init_qids = store.list_mtbench_question_ids(init_size)
    init_qid = "24" if "24" in init_qids else (init_qids[0] if init_qids else None)

    blocks_kwargs: dict[str, Any] = {"title": "DoRA Extensions"}
    if "css" in inspect.signature(gr.Blocks.__init__).parameters and "css" not in inspect.signature(gr.Blocks.launch).parameters:
        blocks_kwargs["css"] = MINIMAL_CSS

    with gr.Blocks(**blocks_kwargs) as demo:
        with gr.Tabs():
            # ---------------- TAB 1: SDXL DreamBooth ----------------
            with gr.Tab("SDXL DreamBooth"):
                with gr.Row():
                    sdxl_pair_dd = gr.Dropdown(choices=sdxl_labels, value=init_sdxl, label="Cấu hình")
                    sdxl_seed_dd = gr.Dropdown(
                        choices=init_seeds,
                        value=init_seeds[0] if init_seeds else 0,
                        label="Seed",
                    )
                with gr.Row():
                    sdxl_lora_img = gr.Image(value=l0, label="LoRA", type="filepath")
                    sdxl_dora_img = gr.Image(value=d0, label="DoRA", type="filepath")
                sdxl_replay_info = gr.Markdown(init_sdxl_info)

                with gr.Row():
                    sdxl_live_prompt = gr.Textbox(label="Prompt", value=init_live_prompt, scale=3)
                    sdxl_live_seed = gr.Number(value=0, precision=0, label="Seed", scale=1)
                    sdxl_live_steps = gr.Slider(15, 40, value=25, step=1, label="Steps", scale=1)

                def _on_sdxl_pair_change(pair_lbl: str):
                    seeds = store.get_sdxl_seeds(pair_lbl)
                    s0 = seeds[0] if seeds else 0
                    l_img, d_img, info = store.get_sdxl_replay(pair_lbl, s0)
                    pair = store.pair_by_label.get(pair_lbl)
                    live_p = (
                        (pair["lora"].get("eval_prompt") or PAPER_SDXL_PROMPTS.get(pair["preset"], ""))
                        if pair
                        else ""
                    ).replace("Prompt: ", "")
                    return gr.update(choices=seeds, value=s0), l_img, d_img, info, live_p

                sdxl_pair_dd.change(
                    _on_sdxl_pair_change,
                    inputs=[sdxl_pair_dd],
                    outputs=[sdxl_seed_dd, sdxl_lora_img, sdxl_dora_img, sdxl_replay_info, sdxl_live_prompt],
                )
                sdxl_seed_dd.change(
                    lambda lbl, s: store.get_sdxl_replay(lbl, s),
                    inputs=[sdxl_pair_dd, sdxl_seed_dd],
                    outputs=[sdxl_lora_img, sdxl_dora_img, sdxl_replay_info],
                )
                sdxl_live_btn = gr.Button("Sinh ảnh LoRA vs DoRA", variant="primary")
                with gr.Row():
                    sdxl_live_lora = gr.Image(label="LoRA")
                    sdxl_live_dora = gr.Image(label="DoRA")
                sdxl_live_status = gr.Markdown()
                sdxl_live_btn.click(
                    lambda lbl, pr, s, st: infer_sdxl_pair(store, lbl, pr, int(s), int(st)),
                    inputs=[sdxl_pair_dd, sdxl_live_prompt, sdxl_live_seed, sdxl_live_steps],
                    outputs=[sdxl_live_lora, sdxl_live_dora, sdxl_live_status],
                )

            # ---------------- TAB 2: Orca-Math QDoRA ----------------
            with gr.Tab("QDoRA Orca-Math"):
                gr.Markdown(store.orca_summary_markdown())
                with gr.Row():
                    orca_filter_rd = gr.Radio(
                        choices=["Tất cả", "Chỉ QDoRA đúng", "Chỉ QLoRA đúng", "Cùng đúng", "Cùng sai"],
                        value="Chỉ QDoRA đúng" if store.filter_orca_ids("Chỉ QDoRA đúng") else "Tất cả",
                        label="Lọc kết quả",
                    )
                    start_filter = "Chỉ QDoRA đúng" if store.filter_orca_ids("Chỉ QDoRA đúng") else "Tất cả"
                    start_ids = store.filter_orca_ids(start_filter)
                    orca_id_dd = gr.Dropdown(
                        choices=start_ids,
                        value=start_ids[0] if start_ids else init_orca_id,
                        label="Question ID",
                    )
                orca_problem_md = gr.Markdown(store.get_orca_problem_view(start_ids[0] if start_ids else init_orca_id))

                def _on_orca_filter(flt: str):
                    ids = store.filter_orca_ids(flt)
                    first = ids[0] if ids else None
                    return gr.update(choices=ids, value=first), store.get_orca_problem_view(first)

                orca_filter_rd.change(_on_orca_filter, inputs=[orca_filter_rd], outputs=[orca_id_dd, orca_problem_md])
                orca_id_dd.change(lambda pid: store.get_orca_problem_view(pid), inputs=[orca_id_dd], outputs=[orca_problem_md])

                orca_live_q = gr.Textbox(
                    lines=3,
                    label="Bài toán",
                    value="A store had 120 apples. It sold 35 apples in the morning and 25% of the remaining apples in the afternoon. How many apples are left?",
                )
                orca_live_tokens = gr.Slider(128, 768, value=512, step=64, label="Max tokens")
                orca_live_btn = gr.Button("Giải toán QLoRA vs QDoRA", variant="primary")
                orca_live_out = gr.Markdown()
                orca_live_btn.click(
                    lambda q, t: infer_orcamath_pair(store, q, int(t)),
                    inputs=[orca_live_q, orca_live_tokens],
                    outputs=[orca_live_out],
                )

            # ---------------- TAB 3: DVoRA MT-Bench ----------------
            with gr.Tab("DVoRA MT-Bench"):
                gr.Markdown(store.dvora_summary_markdown())
                with gr.Row():
                    dvora_size_dd = gr.Dropdown(choices=store.dvora_sizes, value=init_size, label="Cỡ mẫu")
                    dvora_qid_dd = gr.Dropdown(choices=init_qids, value=init_qid, label="Question ID")
                dvora_replay_md = gr.Markdown(store.get_mtbench_question_view(init_size, init_qid))

                def _on_dvora_size(sz: int):
                    qids = store.list_mtbench_question_ids(sz)
                    q0 = "24" if "24" in qids else (qids[0] if qids else None)
                    return gr.update(choices=qids, value=q0), store.get_mtbench_question_view(sz, q0)

                dvora_size_dd.change(_on_dvora_size, inputs=[dvora_size_dd], outputs=[dvora_qid_dd, dvora_replay_md])
                dvora_qid_dd.change(
                    lambda sz, q: store.get_mtbench_question_view(sz, q),
                    inputs=[dvora_size_dd, dvora_qid_dd],
                    outputs=[dvora_replay_md],
                )

                dvora_methods_cg = gr.CheckboxGroup(
                    choices=list(METHOD_ORDER),
                    value=["vera", "dvora"],
                    label="Phương pháp",
                )
                dvora_live_prompt = gr.Textbox(
                    lines=2,
                    label="Câu hỏi",
                    value="Explain the difference between LoRA and DoRA to a high school student in 3 clear bullet points.",
                )
                dvora_live_tokens = gr.Slider(128, 512, value=256, step=64, label="Max tokens")
                dvora_live_btn = gr.Button("Trả lời", variant="primary")
                dvora_live_out = gr.Markdown()
                dvora_live_btn.click(
                    lambda sz, ms, pr, t: infer_dvora_compare(store, sz, ms, pr, int(t)),
                    inputs=[dvora_size_dd, dvora_methods_cg, dvora_live_prompt, dvora_live_tokens],
                    outputs=[dvora_live_out],
                )

    return demo


def parse_args() -> argparse.Namespace:
    default_root = DEFAULT_DRIVE_ROOT if DEFAULT_DRIVE_ROOT.parent.exists() else LOCAL_FALLBACK_ROOT
    parser = argparse.ArgumentParser(description="Launch Gradio demo for DoRA team/03-extensions.")
    parser.add_argument("--drive_root", default=str(default_root), help="Primary Drive root with dvora_mtbench.")
    parser.add_argument("--sdxl_root", default=None, help="Optional separate Drive root with sdxl_dreambooth.")
    parser.add_argument("--orca_root", default=None, help="Optional separate Drive root with qdora_orcamath.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--share", action="store_true", help="Create public gradio.live link (recommended on Colab).")
    parser.add_argument("--check_only", action="store_true", help="Verify data loading without starting Gradio server.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    store = ExtensionDemoStore(
        drive_root=Path(args.drive_root),
        sdxl_root=Path(args.sdxl_root) if args.sdxl_root else None,
        orca_root=Path(args.orca_root) if args.orca_root else None,
    )
    print(store.status_markdown())
    if args.check_only:
        return
    demo = build_demo(store)
    allowed_paths = sorted({str(p) for p in (store.drive_root, store.sdxl_root, store.orca_root)})
    demo.queue()
    launch_kwargs: dict[str, Any] = {
        "server_name": args.host,
        "server_port": args.port,
        "share": args.share,
        "allowed_paths": allowed_paths,
    }
    if "css" in inspect.signature(demo.launch).parameters:
        launch_kwargs["css"] = MINIMAL_CSS
    demo.launch(**launch_kwargs)


if __name__ == "__main__":
    main()
