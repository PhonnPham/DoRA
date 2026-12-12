"""Aggregate extension results from Drive and render paper-style comparison figures and tables."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

EXT_ROOT = Path(__file__).resolve().parent
if str(EXT_ROOT) not in sys.path:
    sys.path.insert(0, str(EXT_ROOT))

from common import DEFAULT_DRIVE_ROOT, LOCAL_FALLBACK_ROOT, atomic_write_json  # noqa: E402

# Verified baselines from docs/2402.09353v6.pdf (Table 5, Figure 6, Appendix A.9).
PAPER_TABLE5: dict[str, dict[str, tuple[float, float]]] = {
    "LLaMA-7B": {
        "lora": (2.31, 5.1),
        "dora": (2.33, 5.5),
        "vera": (0.02, 4.3),
        "dvora": (0.04, 5.0),
    },
    "LLaMA2-7B": {
        "lora": (2.31, 5.7),
        "dora": (2.33, 6.0),
        "vera": (0.02, 5.5),
        "dvora": (0.04, 6.0),
    },
}

PAPER_FIG6: dict[str, dict[str, float]] = {
    "LLaMA2-7B": {
        "zero_shot": 0.07,
        "five_shot": 0.08,
        "ft": 0.26,
        "qlora": 0.12,
        "qdora": 0.31,
    },
    "LLaMA3-8B": {
        "zero_shot": 0.23,
        "five_shot": 0.27,
        "ft": 0.51,
        "qlora": 0.32,
        "qdora": 0.56,
    },
}

PAPER_SDXL_PROMPTS: dict[str, str] = {
    "3d_icon": "Prompt: a TOK icon of an astronaut riding a horse, in the style of TOK",
    "lego": "Prompt: a lego set in the style of TOK, an orange horse eating ramen",
}

METHOD_ORDER = ("lora", "dora", "vera", "dvora")
METHOD_LABELS = {"lora": "LoRA", "dora": "DoRA", "vera": "VeRA", "dvora": "DVoRA"}
ORCA_ORDER = ("zero_shot", "five_shot", "ft", "qlora", "qdora")
ORCA_LABELS = {
    "zero_shot": "Zero-shot",
    "five_shot": "Five-shot",
    "ft": "Full Finetune",
    "qlora": "QLoRA",
    "qdora": "QDoRA",
}


def _read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return rows


def load_dvora_runs(drive_root: Path) -> list[dict[str, Any]]:
    """Scan dvora_mtbench runs and attach metrics, summaries, answers, and judge scores."""
    exp_dir = drive_root / "dvora_mtbench"
    if not exp_dir.exists():
        return []

    runs: list[dict[str, Any]] = []
    order_idx = {m: i for i, m in enumerate(METHOD_ORDER)}
    for run_dir in sorted(exp_dir.iterdir()):
        if not run_dir.is_dir():
            continue
        cfg = _read_json(run_dir / "config.json")
        metrics = _read_json(run_dir / "metrics.json")
        summary = _read_json(run_dir / "mtbench_summary.json")
        if not (cfg or metrics or summary):
            continue

        method = str(summary.get("method") or metrics.get("method") or cfg.get("method") or "").lower()
        num_samples = int(summary.get("num_samples") or metrics.get("num_samples") or cfg.get("num_samples") or 0)
        judgment_files = sorted(run_dir.glob("mtbench_judgments_*.jsonl"))
        judgments = _read_jsonl(judgment_files[0]) if judgment_files else []
        answers = _read_jsonl(run_dir / "mtbench_answers.jsonl")

        runs.append(
            {
                "run_name": run_dir.name,
                "run_dir": str(run_dir),
                "method": method,
                "model_name": summary.get("model_name") or metrics.get("model_name") or cfg.get("model_name"),
                "num_samples": num_samples,
                "rank": metrics.get("rank") or cfg.get("rank"),
                "trainable_pct": metrics.get("trainable_pct"),
                "trainable_params": metrics.get("trainable_params"),
                "avg_mtbench_score": summary.get("avg_mtbench_score"),
                "num_scored_questions": summary.get("num_scored_questions"),
                "judge_backend": summary.get("judge_backend"),
                "judge_model": summary.get("judge_model"),
                "peak_vram_gb": metrics.get("peak_vram_gb"),
                "elapsed_sec": metrics.get("elapsed_sec"),
                "eval_elapsed_sec": summary.get("elapsed_sec"),
                "answers": answers,
                "judgments": judgments,
            }
        )

    runs.sort(key=lambda r: (r["num_samples"], order_idx.get(r["method"], 99), r["run_name"]))
    return runs


def load_orcamath_runs(drive_root: Path) -> list[dict[str, Any]]:
    """Scan qdora_orcamath runs and attach exact-match metrics and per-problem predictions."""
    exp_dir = drive_root / "qdora_orcamath"
    if not exp_dir.exists():
        return []

    runs: list[dict[str, Any]] = []
    order_idx = {m: i for i, m in enumerate(ORCA_ORDER)}
    for run_dir in sorted(exp_dir.iterdir()):
        if not run_dir.is_dir():
            continue
        cfg = _read_json(run_dir / "config.json")
        metrics = _read_json(run_dir / "metrics.json")
        if not (cfg or metrics):
            continue

        mode = str(metrics.get("mode") or cfg.get("mode") or "").lower()
        predictions = _read_jsonl(run_dir / "eval_predictions.jsonl")
        runs.append(
            {
                "run_name": run_dir.name,
                "run_dir": str(run_dir),
                "mode": mode,
                "model_name": metrics.get("model_name") or cfg.get("model_name"),
                "train_size": metrics.get("train_size") or cfg.get("train_size"),
                "eval_size": metrics.get("eval_size") or cfg.get("eval_size"),
                "correct": metrics.get("correct"),
                "exact_match": metrics.get("exact_match"),
                "rank": cfg.get("rank"),
                "peak_vram_gb": metrics.get("peak_vram_gb"),
                "elapsed_sec": metrics.get("elapsed_sec"),
                "predictions": predictions,
            }
        )

    runs.sort(key=lambda r: (order_idx.get(r["mode"], 99), -(r["train_size"] or 0), r["run_name"]))
    return runs


def load_sdxl_runs(roots: list[Path]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Scan sdxl_dreambooth directories across one or more roots and pair LoRA vs DoRA runs."""
    runs: list[dict[str, Any]] = []
    seen_dirs: set[Path] = set()

    for root in roots:
        exp_dir = root / "sdxl_dreambooth"
        if not exp_dir.exists():
            continue
        for run_dir in sorted(exp_dir.iterdir()):
            if not run_dir.is_dir():
                continue
            resolved = run_dir.resolve()
            if resolved in seen_dirs:
                continue
            seen_dirs.add(resolved)

            cfg = _read_json(run_dir / "config.json")
            metrics = _read_json(run_dir / "metrics.json")
            samples_dir = run_dir / "samples"
            sample_files = sorted(samples_dir.glob("seed_*.png")) if samples_dir.exists() else []
            if not (cfg or metrics) or not sample_files:
                continue

            seeds = {}
            for img_path in sample_files:
                suffix = img_path.stem.replace("seed_", "")
                if suffix.isdigit():
                    seeds[int(suffix)] = str(img_path)

            runs.append(
                {
                    "source": root.name,
                    "run_name": run_dir.name,
                    "run_dir": str(run_dir),
                    "preset": str(metrics.get("preset") or cfg.get("preset") or ""),
                    "method": str(metrics.get("method") or cfg.get("method") or "").lower(),
                    "resolution": int(metrics.get("resolution") or cfg.get("resolution") or 0),
                    "rank": int(metrics.get("rank") or cfg.get("rank") or 0),
                    "max_train_steps": int(metrics.get("max_train_steps") or cfg.get("max_train_steps") or 0),
                    "grad_accum": int(metrics.get("grad_accum") or cfg.get("grad_accum") or 1),
                    "train_text_encoder": bool(
                        metrics.get("train_text_encoder")
                        if "train_text_encoder" in metrics
                        else cfg.get("train_text_encoder", False)
                    ),
                    "seed": int(cfg.get("seed") or 42),
                    "eval_prompt": cfg.get("eval_prompt") or PAPER_SDXL_PROMPTS.get(str(cfg.get("preset") or ""), ""),
                    "peak_vram_gb": metrics.get("peak_vram_gb"),
                    "elapsed_sec": metrics.get("elapsed_sec"),
                    "seeds": seeds,
                }
            )

    grouped: dict[tuple[Any, ...], dict[str, dict[str, Any]]] = {}
    for run in runs:
        key = (
            run["source"],
            run["preset"],
            run["resolution"],
            run["rank"],
            run["train_text_encoder"],
            run["seed"],
        )
        grouped.setdefault(key, {})[run["method"]] = run

    pairs: list[dict[str, Any]] = []
    for key, pair_map in sorted(grouped.items()):
        if "lora" not in pair_map or "dora" not in pair_map:
            continue
        lora_run = pair_map["lora"]
        dora_run = pair_map["dora"]
        common_seeds = sorted(set(lora_run["seeds"]) & set(dora_run["seeds"]))
        if not common_seeds:
            continue
        pairs.append(
            {
                "source": key[0],
                "preset": key[1],
                "resolution": key[2],
                "rank": key[3],
                "train_text_encoder": key[4],
                "seed": key[5],
                "common_seeds": common_seeds,
                "lora": lora_run,
                "dora": dora_run,
            }
        )
    return runs, pairs


def extract_mtbench_qualitative_examples(
    dvora_runs: list[dict[str, Any]],
    preferred_samples: int = 10000,
    max_examples: int = 4,
) -> list[dict[str, Any]]:
    """Select Table 13/14-style VeRA vs DVoRA pairs plus largest DVoRA score gains."""
    by_size: dict[int, dict[str, dict[str, Any]]] = {}
    for run in dvora_runs:
        by_size.setdefault(run["num_samples"], {})[run["method"]] = run

    candidate_sizes = sorted(
        (sz for sz, mp in by_size.items() if "vera" in mp and "dvora" in mp),
        key=lambda sz: (sz != preferred_samples, -sz),
    )
    if not candidate_sizes:
        return []

    chosen_size = candidate_sizes[0]
    vera_run = by_size[chosen_size]["vera"]
    dvora_run = by_size[chosen_size]["dvora"]

    vera_ans = {str(r["question_id"]): r for r in vera_run["answers"]}
    dvora_ans = {str(r["question_id"]): r for r in dvora_run["answers"]}
    vera_jud = {str(r["question_id"]): r for r in vera_run["judgments"]}
    dvora_jud = {str(r["question_id"]): r for r in dvora_run["judgments"]}

    merged: list[dict[str, Any]] = []
    for qid, d_row in dvora_ans.items():
        if qid not in vera_ans:
            continue
        v_row = vera_ans[qid]
        q_text = " ".join(d_row.get("turns", [])).strip()
        v_score = vera_jud.get(qid, {}).get("score")
        d_score = dvora_jud.get(qid, {}).get("score")
        gain = (d_score - v_score) if (d_score is not None and v_score is not None) else 0.0
        q_lower = q_text.lower()
        is_paper_ref = (
            qid in {"24", "33", "104", "113"}
            or ("superhero" in q_lower and "origin" in q_lower)
            or ("paper map" in q_lower and "gps" in q_lower)
        )
        merged.append(
            {
                "question_id": qid,
                "num_samples": chosen_size,
                "category": d_row.get("category", ""),
                "is_paper_ref": is_paper_ref,
                "question": d_row.get("turns", [""])[0],
                "vera_response": v_row.get("responses", [""])[0],
                "dvora_response": d_row.get("responses", [""])[0],
                "vera_score": v_score,
                "dvora_score": d_score,
                "gain": round(gain, 2),
                "dvora_review": (dvora_jud.get(qid, {}).get("reviews") or [""])[0],
            }
        )

    merged.sort(key=lambda item: (not item["is_paper_ref"], -item["gain"], int(item["question_id"]) if item["question_id"].isdigit() else 9999))
    return merged[:max_examples]


def extract_orcamath_case_studies(
    orca_runs: list[dict[str, Any]],
    limit: int = 3,
) -> dict[str, Any]:
    """Compare QLoRA vs QDoRA problem-by-problem predictions."""
    by_mode = {r["mode"]: r for r in orca_runs}
    qlora = by_mode.get("qlora")
    qdora = by_mode.get("qdora")
    if not qlora or not qdora:
        return {"counts": None, "qdora_wins": []}

    q_preds = {str(r["id"]): r for r in qlora["predictions"]}
    d_preds = {str(r["id"]): r for r in qdora["predictions"]}
    both_right = only_qdora = only_qlora = both_wrong = 0
    qdora_wins: list[dict[str, Any]] = []

    for pid, d_row in d_preds.items():
        if pid not in q_preds:
            continue
        q_row = q_preds[pid]
        d_ok = bool(d_row.get("correct"))
        q_ok = bool(q_row.get("correct"))
        if d_ok and q_ok:
            both_right += 1
        elif d_ok and not q_ok:
            only_qdora += 1
            if len(qdora_wins) < limit:
                qdora_wins.append(
                    {
                        "id": pid,
                        "gold": d_row.get("gold"),
                        "qlora_pred": q_row.get("pred"),
                        "qdora_pred": d_row.get("pred"),
                        "qlora_response": q_row.get("response", ""),
                        "qdora_response": d_row.get("response", ""),
                    }
                )
        elif q_ok and not d_ok:
            only_qlora += 1
        else:
            both_wrong += 1

    return {
        "counts": {
            "both_right": both_right,
            "only_qdora": only_qdora,
            "only_qlora": only_qlora,
            "both_wrong": both_wrong,
            "total_paired": both_right + only_qdora + only_qlora + both_wrong,
        },
        "qdora_wins": qdora_wins,
    }


def _fmt(val: Any, digits: int = 2) -> str:
    if val is None:
        return "-"
    if isinstance(val, float):
        return f"{val:.{digits}f}"
    return str(val)


def build_markdown_report(
    dvora_runs: list[dict[str, Any]],
    orca_runs: list[dict[str, Any]],
    sdxl_pairs: list[dict[str, Any]],
    mtbench_examples: list[dict[str, Any]],
    orca_cases: dict[str, Any],
    generated_figures: list[str],
) -> str:
    lines: list[str] = [
        "# Tổng hợp kết quả & Đối chiếu bài báo (`team/03-extensions`)",
        "",
    ]
    if generated_figures:
        lines.append("## Danh sách hình trực quan đã tạo")
        for fig in generated_figures:
            lines.append(f"- `{fig}`")
        lines.append("")

    # Table 1: Experiment 3 (DVoRA / MT-Bench)
    lines.extend(["## 1. Thực nghiệm 3: DVoRA trên Cleaned Alpaca -> MT-Bench (Đối chiếu Bảng 5 & Hình 4/9)", ""])
    if dvora_runs:
        lines.append("### 1.1. Bảng kết quả tự chạy theo từng cỡ dữ liệu")
        lines.append("| Cỡ tập | Phương pháp | Model | # Params (%) | Score | Đã chấm | Peak VRAM (GB) | Train (s) |")
        lines.append("| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |")
        for r in dvora_runs:
            lines.append(
                f"| {r['num_samples']} | {METHOD_LABELS.get(r['method'], r['method'])} | `{r['model_name']}` "
                f"| {_fmt(r['trainable_pct'], 4)} | {_fmt(r['avg_mtbench_score'], 2)} "
                f"| {_fmt(r['num_scored_questions'], 0)} | {_fmt(r['peak_vram_gb'], 2)} | {_fmt(r['elapsed_sec'], 1)} |"
            )
        lines.append("")

        lines.append("### 1.2. Đối chiếu trực tiếp với Bảng 5 bài báo gốc")
        lines.append("| Hệ quy chiếu | LoRA (% / Score) | DoRA (% / Score) | VeRA (% / Score) | DVoRA (% / Score) |")
        lines.append("| --- | --- | --- | --- | --- |")
        for model_label, ref in PAPER_TABLE5.items():
            lines.append(
                f"| Bài báo `{model_label}` (10k, GPT-4) "
                f"| {ref['lora'][0]}% / {ref['lora'][1]} "
                f"| {ref['dora'][0]}% / {ref['dora'][1]} "
                f"| {ref['vera'][0]}% / {ref['vera'][1]} "
                f"| {ref['dvora'][0]}% / {ref['dvora'][1]} |"
            )
        max_sz = max(r["num_samples"] for r in dvora_runs)
        max_map = {r["method"]: r for r in dvora_runs if r["num_samples"] == max_sz}
        cells = []
        for m in METHOD_ORDER:
            r = max_map.get(m)
            cells.append(f"{_fmt(r['trainable_pct'], 3)}% / {_fmt(r['avg_mtbench_score'], 2)}" if r else "-")
        model_tag = next((r["model_name"] for r in max_map.values() if r.get("model_name")), "local")
        lines.append(f"| **Nhóm tự chạy** (`{model_tag}`, {max_sz} mẫu) | {' | '.join(cells)} |")
        lines.append("")
    else:
        lines.append("_Chưa tìm thấy dữ liệu chạy cho `dvora_mtbench`._\n")

    # Table 2: Experiment 2 (QDoRA / Orca-Math)
    lines.extend(["## 2. Thực nghiệm 2: QDoRA trên Orca-Math (Đối chiếu Hình 6)", ""])
    if orca_runs:
        lines.append("| Phương pháp | Model | Train | Eval | Đúng / Tổng | Exact Match | Peak VRAM (GB) | Time (s) |")
        lines.append("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |")
        for r in orca_runs:
            lines.append(
                f"| {ORCA_LABELS.get(r['mode'], r['mode'])} | `{r['model_name']}` "
                f"| {_fmt(r['train_size'], 0)} | {_fmt(r['eval_size'], 0)} "
                f"| {_fmt(r['correct'], 0)}/{_fmt(r['eval_size'], 0)} "
                f"| {_fmt(r['exact_match'], 4)} | {_fmt(r['peak_vram_gb'], 2)} | {_fmt(r['elapsed_sec'], 1)} |"
            )
        lines.append("")
        lines.append("### Đối chiếu Hình 6 bài báo gốc (100k train / 500 eval)")
        lines.append("| Mô hình bài báo | Zero-shot | Five-shot | Full Finetune | QLoRA | QDoRA |")
        lines.append("| --- | ---: | ---: | ---: | ---: | ---: |")
        for model_label, ref in PAPER_FIG6.items():
            lines.append(
                f"| Bài báo `{model_label}` | {ref['zero_shot']:.2f} | {ref['five_shot']:.2f} "
                f"| {ref['ft']:.2f} | {ref['qlora']:.2f} | {ref['qdora']:.2f} |"
            )
        lines.append("")

        counts = orca_cases.get("counts")
        if counts:
            lines.append(
                f"- **Phân tích đối cặp `QLoRA` vs `QDoRA` ({counts['total_paired']} bài):** "
                f"Cùng đúng `{counts['both_right']}`, chỉ `QDoRA` đúng `{counts['only_qdora']}`, "
                f"chỉ `QLoRA` đúng `{counts['only_qlora']}`, cùng sai `{counts['both_wrong']}`."
            )
            for ex in orca_cases.get("qdora_wins", []):
                lines.append(
                    f"  - Bài `id={ex['id']}` (đáp án chuẩn `{ex['gold']}`): "
                    f"`QLoRA` -> `{ex['qlora_pred']}`, **`QDoRA` -> `{ex['qdora_pred']}`**."
                )
            lines.append("")
    else:
        lines.append("_Chưa tìm thấy dữ liệu chạy cho `qdora_orcamath`._\n")

    # Table 3: Experiment 1 (SDXL DreamBooth)
    lines.extend(["## 3. Thực nghiệm 1: SDXL DreamBooth (Đối chiếu Hình 10–11)", ""])
    if sdxl_pairs:
        lines.append("| Nguồn | Bộ ảnh | Độ phân giải | Rank | Steps × GradAccum | Mở Text Encoder | LoRA VRAM / Time | DoRA VRAM / Time |")
        lines.append("| --- | --- | ---: | ---: | --- | --- | --- | --- |")
        for p in sdxl_pairs:
            l_run, d_run = p["lora"], p["dora"]
            lines.append(
                f"| `{p['source']}` | `{p['preset']}` | {p['resolution']} | {p['rank']} "
                f"| {d_run['max_train_steps']} × {p['lora']['grad_accum']} | {p['train_text_encoder']} "
                f"| {_fmt(l_run['peak_vram_gb'], 2)}GB / {_fmt(l_run['elapsed_sec'], 0)}s "
                f"| {_fmt(d_run['peak_vram_gb'], 2)}GB / {_fmt(d_run['elapsed_sec'], 0)}s |"
            )
        lines.append("")
    else:
        lines.append("_Chưa tìm thấy cặp LoRA/DoRA hoàn chỉnh cho `sdxl_dreambooth`._\n")

    # Qualitative MT-Bench (Table 13/14 style)
    if mtbench_examples:
        lines.extend(["## 4. Ví dụ định tính MT-Bench: VeRA vs DVoRA (Tương ứng Bảng 13–14)", ""])
        for ex in mtbench_examples:
            lines.append(
                f"### Question ID `{ex['question_id']}` ({ex['category']}, `num_samples={ex['num_samples']}`)"
            )
            lines.append(f"- **Câu hỏi:** {ex['question']}")
            lines.append(f"- **VeRA (Score `{_fmt(ex['vera_score'], 1)}`):** {ex['vera_response'][:400]}")
            lines.append(f"- **DVoRA (Score `{_fmt(ex['dvora_score'], 1)}`):** {ex['dvora_response'][:400]}")
            if ex.get("dvora_review"):
                lines.append(f"- **Nhận xét Judge cho DVoRA:** {ex['dvora_review'][:300]}")
            lines.append("")

    # Interpretation section
    lines.extend(
        [
            "## 5. Điểm khác biệt chính cần nêu khi so sánh với bài báo gốc",
            "- **Mô hình nền & Judge (Thực nghiệm 2 & 3):** Nhóm dùng `Qwen/Qwen2.5-3B` (3B tham số, open weights) và judge open-source thay cho `LLaMA-7B/LLaMA2-7B/LLaMA3-8B` và GPT-4 API trong bài báo nên thang điểm tuyệt đối khác bài báo; tiêu chí so sánh chính là **xu hướng cải thiện tương đối** (`DVoRA > VeRA`, `DoRA > LoRA`, `QDoRA > QLoRA`).",
            "- **Cỡ dữ liệu Orca-Math:** Nhóm train trên `25.000` (hoặc `10.000`) mẫu thay vì `100.000` mẫu và không chạy `Full Finetune` trên 1 GPU, nhưng giữ nguyên tập đánh giá `500` câu theo chuẩn Hình 6.",
            "- **SDXL DreamBooth:** Khi chạy đủ cả bản chỉ mở UNet và bản mở `Text Encoder` (`--train_text_encoder`, `grad_accum=4`), nhóm có thêm đối chứng trực tiếp về vai trò thích nghi từ khóa `TOK` so với Hình 10–11 gốc.",
            "",
        ]
    )
    return "\n".join(lines)


def _setup_matplotlib():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.edgecolor": "#444444",
            "axes.linewidth": 0.8,
            "figure.facecolor": "white",
            "savefig.dpi": 300,
        }
    )
    return plt


def plot_mtbench_scaling(dvora_runs: list[dict[str, Any]], out_path: Path) -> bool:
    """Plot MT-Bench score vs Alpaca sample size (Figure 4 / Figure 9 style)."""
    sizes = sorted({r["num_samples"] for r in dvora_runs if r.get("avg_mtbench_score") is not None})
    if len(sizes) < 2:
        return False

    plt = _setup_matplotlib()
    styles = {
        "dora": {"color": "#1b7837", "marker": "o", "label": "DoRA"},
        "lora": {"color": "#555555", "marker": "s", "label": "LoRA"},
        "dvora": {"color": "#2166ac", "marker": "^", "label": "DVoRA"},
        "vera": {"color": "#d9822b", "marker": "D", "label": "VeRA"},
    }
    by_method: dict[str, dict[int, float]] = {}
    model_name = ""
    for r in dvora_runs:
        if r.get("avg_mtbench_score") is not None:
            by_method.setdefault(r["method"], {})[r["num_samples"]] = float(r["avg_mtbench_score"])
            model_name = model_name or str(r.get("model_name") or "")

    fig, ax = plt.subplots(figsize=(6.8, 4.4))
    for method in ("dora", "lora", "dvora", "vera"):
        pts = by_method.get(method)
        if not pts:
            continue
        xs = sorted(pts)
        ys = [pts[x] for x in xs]
        st = styles[method]
        ax.plot(xs, ys, color=st["color"], marker=st["marker"], linewidth=2.0, markersize=6, label=st["label"])
        for x, y in zip(xs, ys):
            ax.annotate(f"{y:.2f}", (x, y), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=8)

    ax.set_xticks(sizes)
    ax.set_xlabel("Number of Alpaca training samples")
    ax.set_ylabel("MT-Bench Score")
    short_model = model_name.split("/")[-1] if model_name else "Model"
    ax.set_title(f"{short_model} on MT-Bench (cf. Paper Figure 4 / Figure 9)")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(frameon=True, loc="best")
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return True


def plot_table5_comparison(dvora_runs: list[dict[str, Any]], out_path: Path) -> bool:
    """Plot Table 5 side-by-side comparison: our max-sample runs vs paper LLaMA-7B/LLaMA2-7B."""
    scored = [r for r in dvora_runs if r.get("avg_mtbench_score") is not None]
    if not scored:
        return False

    plt = _setup_matplotlib()
    max_sz = max(r["num_samples"] for r in scored)
    ours_map = {r["method"]: r for r in scored if r["num_samples"] == max_sz}
    model_tag = next((str(r.get("model_name") or "").split("/")[-1] for r in ours_map.values()), "Ours")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.3), gridspec_kw={"width_ratios": [1, 1.35]})
    colors = {"lora": "#8c8c8c", "dora": "#1b7837", "vera": "#d9822b", "dvora": "#2166ac"}

    # Panel (a): Ours
    xs = list(range(len(METHOD_ORDER)))
    vals = [float(ours_map[m]["avg_mtbench_score"]) if m in ours_map else 0.0 for m in METHOD_ORDER]
    bars = ax1.bar(xs, vals, color=[colors[m] for m in METHOD_ORDER], width=0.58)
    for idx, (bar, m) in enumerate(zip(bars, METHOD_ORDER)):
        if m in ours_map:
            pct = ours_map[m].get("trainable_pct")
            pct_txt = f"\n({pct:.2f}%)" if pct is not None else ""
            ax1.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.08,
                f"{vals[idx]:.2f}{pct_txt}",
                ha="center",
                va="bottom",
                fontsize=8,
            )
    ax1.set_xticks(xs)
    ax1.set_xticklabels([METHOD_LABELS[m] for m in METHOD_ORDER])
    ax1.set_ylim(0, max(vals + [7.5]) + 1.2)
    ax1.set_ylabel("MT-Bench Score")
    ax1.set_title(f"(a) Ours: {model_tag} ({max_sz} samples)")
    ax1.grid(axis="y", linestyle="--", alpha=0.35)

    # Panel (b): Paper Table 5
    width = 0.34
    x_pos = list(range(len(METHOD_ORDER)))
    y_l1 = [PAPER_TABLE5["LLaMA-7B"][m][1] for m in METHOD_ORDER]
    y_l2 = [PAPER_TABLE5["LLaMA2-7B"][m][1] for m in METHOD_ORDER]
    b1 = ax2.bar([x - width / 2 for x in x_pos], y_l1, width=width, color="#74add1", label="LLaMA-7B (Paper)")
    b2 = ax2.bar([x + width / 2 for x in x_pos], y_l2, width=width, color="#1b7837", label="LLaMA2-7B (Paper)")
    for bars_grp in (b1, b2):
        for bar in bars_grp:
            ax2.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.08,
                f"{bar.get_height():.1f}",
                ha="center",
                va="bottom",
                fontsize=8,
            )
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels([f"{METHOD_LABELS[m]}\n({PAPER_TABLE5['LLaMA2-7B'][m][0]}%)" for m in METHOD_ORDER], fontsize=8.5)
    ax2.set_ylim(0, 7.5)
    ax2.set_ylabel("GPT-4 Judge Score")
    ax2.set_title("(b) Paper Table 5 (10k Alpaca, GPT-4 Judge)")
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.legend(loc="upper left", fontsize=8.5)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return True


def plot_orcamath_fig6(orca_runs: list[dict[str, Any]], out_path: Path) -> bool:
    """Plot horizontal bar comparison matching Paper Figure 6."""
    scored = [r for r in orca_runs if r.get("exact_match") is not None]
    if not scored:
        return False

    plt = _setup_matplotlib()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.2))
    palette = {
        "zero_shot": "#bdbdbd",
        "five_shot": "#9ecae1",
        "ft": "#74c476",
        "qlora": "#2b8cbe",
        "qdora": "#006d2c",
    }

    # Panel (a): Ours
    by_mode = {r["mode"]: r for r in scored}
    modes_present = [m for m in ORCA_ORDER if m in by_mode]
    labels_a = [ORCA_LABELS[m] for m in modes_present]
    vals_a = [float(by_mode[m]["exact_match"]) for m in modes_present]
    bars_a = ax1.barh(labels_a, vals_a, color=[palette[m] for m in modes_present], height=0.52)
    for bar, val in zip(bars_a, vals_a):
        ax1.text(val + 0.01, bar.get_y() + bar.get_height() / 2, f"{val:.3f}", va="center", fontsize=8.5)
    model_tag = next((str(r.get("model_name") or "").split("/")[-1] for r in scored), "Ours")
    train_sz = next((r.get("train_size") for r in scored if r.get("mode") in ("qlora", "qdora")), "")
    eval_sz = next((r.get("eval_size") for r in scored), 500)
    ax1.set_xlim(0, max(vals_a + [0.6]) + 0.12)
    ax1.set_xlabel(f"Exact match score (Eval size: {eval_sz})")
    ax1.set_title(f"(a) Ours: {model_tag} ({train_sz} train)")
    ax1.grid(axis="x", linestyle="--", alpha=0.35)

    # Panel (b): Paper Figure 6
    y_pos = list(range(len(ORCA_ORDER)))
    h = 0.35
    v_l2 = [PAPER_FIG6["LLaMA2-7B"][m] for m in ORCA_ORDER]
    v_l3 = [PAPER_FIG6["LLaMA3-8B"][m] for m in ORCA_ORDER]
    b1 = ax2.barh([y - h / 2 for y in y_pos], v_l2, height=h, color="#a1d99b", label="LLaMA2-7B (Paper)")
    b2 = ax2.barh([y + h / 2 for y in y_pos], v_l3, height=h, color="#006d2c", label="LLaMA3-8B (Paper)")
    for bars_grp in (b1, b2):
        for bar in bars_grp:
            w = bar.get_width()
            ax2.text(w + 0.01, bar.get_y() + bar.get_height() / 2, f"{w:.2f}", va="center", fontsize=8)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([ORCA_LABELS[m] for m in ORCA_ORDER])
    ax2.set_xlim(0, 0.68)
    ax2.set_xlabel("Exact match score (Eval size: 500)")
    ax2.set_title("(b) Paper Figure 6 (100k Orca-Math)")
    ax2.grid(axis="x", linestyle="--", alpha=0.35)
    ax2.legend(loc="lower right", fontsize=8.5)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return True


def plot_sdxl_paper_figure(pair: dict[str, Any], out_path: Path) -> bool:
    """Render Figure 10/11-style LoRA vs DoRA comparison figure for one SDXL pair."""
    from PIL import Image

    plt = _setup_matplotlib()
    seeds = pair["common_seeds"]
    cols = len(seeds)
    fig, axes = plt.subplots(2, cols, figsize=(2.8 * cols + 0.8, 6.2))
    if cols == 1:
        axes = [[axes[0]], [axes[1]]]

    for row_idx, (label, r_key) in enumerate([("LoRA", "lora"), ("DoRA", "dora")]):
        for col_idx, seed in enumerate(seeds):
            ax = axes[row_idx][col_idx]
            img = Image.open(pair[r_key]["seeds"][seed]).convert("RGB")
            ax.imshow(img)
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
            if row_idx == 0:
                ax.set_title(f"Seed {seed}", fontsize=9.5)
            if col_idx == 0:
                ax.set_ylabel(label, fontsize=11, fontweight="bold", rotation=0, labelpad=28, va="center")

    te_txt = "with Text Encoder" if pair["train_text_encoder"] else "UNet only"
    fig.suptitle(
        f"SDXL DreamBooth ({pair['preset']}, {pair['resolution']}px, rank={pair['rank']}, {te_txt})",
        fontsize=11.5,
        y=0.98,
    )
    prompt_caption = pair["dora"].get("eval_prompt") or PAPER_SDXL_PROMPTS.get(pair["preset"], "")
    if prompt_caption:
        if not prompt_caption.startswith("Prompt:"):
            prompt_caption = f"Prompt: {prompt_caption}"
        fig.text(0.5, 0.01, prompt_caption, ha="center", fontsize=9.5, style="italic")

    fig.tight_layout(rect=[0.02, 0.04, 1.0, 0.94])
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return True


def parse_args() -> argparse.Namespace:
    default_root = DEFAULT_DRIVE_ROOT if DEFAULT_DRIVE_ROOT.parent.exists() else LOCAL_FALLBACK_ROOT
    parser = argparse.ArgumentParser(description="Visualize and compare team/03-extensions results against DoRA v6.")
    parser.add_argument("--drive_root", default=str(default_root), help="Primary run root (e.g. DoRA_extensions_v2).")
    parser.add_argument(
        "--sdxl_root",
        nargs="*",
        default=[],
        help="Optional extra Drive root(s) containing separate sdxl_dreambooth runs (e.g. DoRA_sdxl_te).",
    )
    parser.add_argument("--out_dir", default=None, help="Output folder for PNG figures and Markdown report.")
    parser.add_argument("--skip_plots", action="store_true", help="Write Markdown/JSON summaries without rendering PNGs.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    drive_root = Path(args.drive_root)
    sdxl_roots = [Path(p) for p in args.sdxl_root] + [drive_root]
    out_dir = Path(args.out_dir) if args.out_dir else (drive_root / "report_artifacts")
    out_dir.mkdir(parents=True, exist_ok=True)

    dvora_runs = load_dvora_runs(drive_root)
    orca_runs = load_orcamath_runs(drive_root)
    sdxl_runs, sdxl_pairs = load_sdxl_runs(sdxl_roots)
    mtbench_examples = extract_mtbench_qualitative_examples(dvora_runs)
    orca_cases = extract_orcamath_case_studies(orca_runs)

    generated_figures: list[str] = []
    if not args.skip_plots:
        fig_t5 = out_dir / "exp3_table5_comparison.png"
        if plot_table5_comparison(dvora_runs, fig_t5):
            generated_figures.append(fig_t5.name)

        fig_scale = out_dir / "exp3_fig4_mtbench_scaling.png"
        if plot_mtbench_scaling(dvora_runs, fig_scale):
            generated_figures.append(fig_scale.name)

        fig_orca = out_dir / "exp2_fig6_orcamath.png"
        if plot_orcamath_fig6(orca_runs, fig_orca):
            generated_figures.append(fig_orca.name)

        for pair in sdxl_pairs:
            te_tag = "_te" if pair["train_text_encoder"] else ""
            fig_name = f"exp1_{pair['source']}_{pair['preset']}_r{pair['rank']}{te_tag}.png"
            fig_sdxl = out_dir / fig_name
            if plot_sdxl_paper_figure(pair, fig_sdxl):
                generated_figures.append(fig_name)

    report_md = build_markdown_report(
        dvora_runs=dvora_runs,
        orca_runs=orca_runs,
        sdxl_pairs=sdxl_pairs,
        mtbench_examples=mtbench_examples,
        orca_cases=orca_cases,
        generated_figures=generated_figures,
    )
    (out_dir / "report_summary.md").write_text(report_md, encoding="utf-8")

    # Strip bulky per-sample lists from the compact summary JSON.
    compact_dvora = [{k: v for k, v in r.items() if k not in ("answers", "judgments")} for r in dvora_runs]
    compact_orca = [{k: v for k, v in r.items() if k != "predictions"} for r in orca_runs]
    compact_sdxl = [{k: v for k, v in r.items() if k != "seeds"} for r in sdxl_runs]
    atomic_write_json(
        out_dir / "report_summary.json",
        {
            "drive_root": str(drive_root),
            "sdxl_roots": [str(p) for p in sdxl_roots],
            "generated_figures": generated_figures,
            "dvora_runs": compact_dvora,
            "orca_runs": compact_orca,
            "sdxl_runs": compact_sdxl,
            "orca_paired_counts": orca_cases.get("counts"),
        },
    )
    print(f"[done] Wrote {len(generated_figures)} figures and report_summary.md to {out_dir}")


if __name__ == "__main__":
    main()
