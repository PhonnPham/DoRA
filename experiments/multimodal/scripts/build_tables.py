"""Generate Markdown summary tables (Tables 2, 3, 4, 7, 12) from manifest + self-run logs.

Clearly distinguishes every row's provenance per assignment guidelines:
  - ``paper-cited``: Reference numbers from DoRA v6 (arXiv:2402.09353v6)
  - ``self-run``: Executed with exact paper hyperparameters
  - ``adjusted``: Executed with documented Colab resource adjustments
  - ``pilot``: Pilot / smoke-test run
  - ``pending_server`` / ``not_run``: Explicitly flagged as incomplete
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

MULTIMODAL_ROOT = Path(__file__).resolve().parents[1]


def _fmt(val: Any) -> str:
    if val is None:
        return "—"
    if isinstance(val, float):
        return f"{val:.2f}".rstrip("0").rstrip(".") if abs(val) >= 10 else f"{val:.2f}"
    return str(val)


def load_json_if_exists(path: Path) -> Dict[str, Any]:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {}


def build_markdown_report(manifest: Dict[str, Any], results_dir: Path) -> str:
    ref = manifest["paper_reference_results"]
    lines: List[str] = [
        "# Kết quả tái lập nhánh `team/02-multimodal` (DoRA v6)",
        "",
        "Chú thích nguồn số liệu (`Nguồn`): `paper-cited` = trích từ bài gốc DoRA v6; "
        "`self-run` = tự chạy đúng cấu hình bài; `adjusted` = tự chạy có điều chỉnh cho Colab; "
        "`pilot` = chạy pilot kiểm chứng; `pending_server` = đã nộp máy chủ, chờ điểm; `not_run` = chưa chạy.",
        "",
    ]

    # --- Table 2: VL-BART Image ---
    lines += [
        "## Bảng 2 · VL-BART hiểu ảnh đa nhiệm (VQAv2, GQA, NLVR², COCO Caption)",
        "",
        "| Method | Nguồn | # Params (%) | VQAv2 | GQA | NLVR² | COCO Cap (CIDEr) | Avg | Ghi chú |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for m, row in ref["table_2_vl_bart_image"].items():
        lines.append(
            f"| {m} | `paper-cited` | {row['params_pct']} | {row['vqav2']} | {row['gqa']} | "
            f"{row['nlvr2']} | {row['coco_cap']} | **{row['avg']}** | DoRA v6 Table 2 |"
        )
    img_custom = load_json_if_exists(results_dir / "vl_bart" / "table2_self_runs.json")
    for entry in img_custom.get("runs", []):
        lines.append(
            f"| {entry['method']} | `{entry['provenance']}` | {_fmt(entry.get('params_pct'))} | "
            f"{_fmt(entry.get('vqav2'))} | {_fmt(entry.get('gqa'))} | {_fmt(entry.get('nlvr2'))} | "
            f"{_fmt(entry.get('coco_cap'))} | **{_fmt(entry.get('avg'))}** | {entry.get('notes', '')} |"
        )
    if not img_custom.get("runs"):
        lines.append("| DoRA (self) | `not_run` | — | — | — | — | — | — | Chạy trên Colab notebook 02 |")
    lines.append("")

    # --- Table 3: VL-BART Video ---
    lines += [
        "## Bảng 3 · VL-BART hiểu video đa nhiệm (TVQA, How2QA, TVC, YC2C)",
        "",
        "| Method | Nguồn | # Params (%) | TVQA | How2QA | TVC | YC2C | Avg | Ghi chú |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for m, row in ref["table_3_vl_bart_video"].items():
        lines.append(
            f"| {m} | `paper-cited` | {row['params_pct']} | {row['tvqa']} | {row['how2qa']} | "
            f"{row['tvc']} | {row['yc2c']} | **{row['avg']}** | DoRA v6 Table 3 |"
        )
    vid_custom = load_json_if_exists(results_dir / "vl_bart" / "table3_self_runs.json")
    for entry in vid_custom.get("runs", []):
        lines.append(
            f"| {entry['method']} | `{entry['provenance']}` | {_fmt(entry.get('params_pct'))} | "
            f"{_fmt(entry.get('tvqa'))} | {_fmt(entry.get('how2qa'))} | {_fmt(entry.get('tvc'))} | "
            f"{_fmt(entry.get('yc2c'))} | **{_fmt(entry.get('avg'))}** | {entry.get('notes', '')} |"
        )
    if not vid_custom.get("runs"):
        lines.append("| DoRA (self) | `not_run` | — | — | — | — | — | — | Chạy trên Colab notebook 02 |")
    lines.append("")

    # --- Table 7: VL-BART Detach Norm Memory ---
    lines += [
        "## Bảng 7 (phần VL-BART) · Tác động tách gradient qua norm (`detach_norm`)",
        "",
        "| Biến thể | Nguồn | Batch | Peak VRAM (GB) | Chênh lệch VRAM | # Params (%) | Avg | Ghi chú |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    t7_ref = ref["table_7_vl_bart_memory"]
    lines.append(
        f"| DoRA w/o detach | `paper-cited` | {t7_ref['DoRA_no_detach']['batch_size']} | "
        f"{t7_ref['DoRA_no_detach']['vram_gb']} | baseline | {t7_ref['DoRA_no_detach']['params_pct']} | "
        f"{t7_ref['DoRA_no_detach']['avg']} | DoRA v6 Table 7 |"
    )
    lines.append(
        f"| DoRA (detach) | `paper-cited` | {t7_ref['DoRA_detach']['batch_size']} | "
        f"{t7_ref['DoRA_detach']['vram_gb']} | {t7_ref['DoRA_detach']['vram_delta_pct']}% | "
        f"{t7_ref['DoRA_detach']['params_pct']} | {t7_ref['DoRA_detach']['avg']} | DoRA v6 Table 7 |"
    )
    t7_self = load_json_if_exists(results_dir / "table7" / "table7_vram_comparison.json")
    if t7_self:
        nd = t7_self["dora_no_detach"]
        dt = t7_self["dora_detach"]
        tag = "self-run" if nd["batch_size"] == 300 else "adjusted"
        delta = f"{t7_self['vram_delta_pct']}%" if t7_self.get("vram_delta_pct") is not None else "CPU (0 GB)"
        lines.append(
            f"| DoRA w/o detach (self) | `{tag}` | {nd['batch_size']} | {nd['peak_vram_gb']} | "
            f"baseline | {nd['params']['trainable_pct']} | — | Device: {t7_self['device']} |"
        )
        lines.append(
            f"| DoRA detach (self) | `{tag}` | {dt['batch_size']} | {dt['peak_vram_gb']} | "
            f"{delta} | {dt['params']['trainable_pct']} | — | Device: {t7_self['device']} |"
        )
    lines.append("")

    # --- Table 12 & Table 4: LLaVA-1.5-7B ---
    lines += [
        "## Bảng 12 & Bảng 4 · LLaVA-1.5-7B (7 benchmark chỉ dẫn thị giác)",
        "",
        "| Method | Nguồn | # Params (%) | VQAv2* | GQA | VizWiz* | SQA | VQAT | POPE | MMBench* | Avg | Ghi chú |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for m, row in ref["table_4_and_12_llava_1_5_7b"].items():
        lines.append(
            f"| {m} | `paper-cited` | {row['params_pct']} | {row['vqav2']} | {row['gqa']} | "
            f"{row['vizwiz']} | {row['sqa']} | {row['vqat']} | {row['pope']} | {row['mmbench']} | "
            f"**{row['avg']}** | DoRA v6 Tables 4 & 12 |"
        )
    llava_card = load_json_if_exists(results_dir / "llava" / "table12_scorecard.json")
    llava_params_by_method: Dict[str, float] = {}
    llava_runs_dir = results_dir / "llava" / "runs"
    if llava_runs_dir.exists():
        for rp in sorted(llava_runs_dir.glob("*.json")):
            rec = load_json_if_exists(rp)
            m_name = rec.get("method")
            p_pct = rec.get("effective_config", {}).get("params", {}).get("trainable_pct")
            if m_name and p_pct is not None:
                llava_params_by_method[m_name] = float(p_pct)
    if llava_card.get("runs"):
        for run_key, card in llava_card["runs"].items():
            b = card["benchmarks"]

            def cell(k: str) -> str:
                st = b[k]["status"]
                if b[k]["score"] is not None:
                    return _fmt(b[k]["score"])
                if st in {"generated_submission", "submitted_pending"}:
                    return f"`{st}`"
                return "—"

            p_str = _fmt(llava_params_by_method.get(card["method"]))
            lines.append(
                f"| {card['method']} ({card['checkpoint']}) | `{card['provenance']}` | {p_str} | "
                f"{cell('vqav2')} | {cell('gqa')} | {cell('vizwiz')} | {cell('sqa')} | "
                f"{cell('vqat')} | {cell('pope')} | {cell('mmbench')} | **{_fmt(card.get('avg'))}** | "
                f"Scored {card['scored_count']}/7 |"
            )
    else:
        lines.append(
            "| DoRA (self) | `not_run` | — | — | — | — | — | — | — | — | — | Chạy trên Colab notebook 04 |"
        )
    lines += [
        "",
        "*Ghi chú: VQAv2, VizWiz và MMBench yêu cầu nộp tệp dự đoán lên máy chủ chấm (EvalAI / OpenCompass).*",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Markdown summary tables for team/02-multimodal.")
    parser.add_argument("--manifest", type=Path, default=MULTIMODAL_ROOT / "manifest.json")
    parser.add_argument("--results_dir", type=Path, default=MULTIMODAL_ROOT / "results")
    parser.add_argument("--out", type=Path, default=MULTIMODAL_ROOT / "results" / "RESULTS_SUMMARY.md")
    args = parser.parse_args()

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    md = build_markdown_report(manifest, args.results_dir)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(md, encoding="utf-8")
    print(f"Wrote summary tables to {args.out}")


if __name__ == "__main__":
    main()
