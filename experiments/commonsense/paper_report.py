"""Build the final Commonsense report from the four verified DoRA adapter evaluations."""

import argparse
from html import escape
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.colors import TwoSlopeNorm

from .matrix import REFERENCE
from .prepare_data import REPO_ROOT, sha256
from .report_html import STYLE, figure, table
from .study import DEFAULT_STUDY, MODELS, OFFICIAL_RANKS
from .study_report import DISPLAY_TASKS, MODEL_LABELS, TASK_COLUMNS, collect, number, paper_reference


PAPER = "https://arxiv.org/html/2402.09353v6"
COLORS = ("#176B86", "#C76235")
VERIFIED_DIR = REPO_ROOT / "experiments/commonsense/results"


def signed(value):
    if abs(value) < 0.005:
        return "0,00"
    return ("+" if value > 0 else "") + number(value)


def count(value):
    return f"{value:,}".replace(",", ".")


def verified_results(runs, manifests):
    summary, details = collect(runs)
    measured = {(row["model"], row["rank"]): row for row in summary if row["source"] == "Reproduced"}
    tasks = {(row["model"], row["rank"], row["task"]): row for row in details if row["source"] == "Reproduced"}
    for rank in OFFICIAL_RANKS:
        manifest = json.loads((manifests / f"dora-rank{rank}" / "verified.json").read_bytes())
        if len(manifest) != len(MODELS) or {entry["model"] for entry in manifest} != set(MODELS):
            raise ValueError(f"Rank {rank} requires a verified run for each model")
        for entry in manifest:
            model = entry["model"]
            outcome = measured[model, rank]
            if entry["rank"] != rank or outcome["status"] != "complete" or abs(outcome["avg4"] - entry["avg4"]) > 1e-9:
                raise ValueError(f"Verified score differs from the reproduced run for {model} rank {rank}")
            if len(entry["tasks"]) != len(TASK_COLUMNS) or {item["task"] for item in entry["tasks"]} != set(TASK_COLUMNS):
                raise ValueError(f"Verification manifest is incomplete for {model} rank {rank}")
            outcome["kaggle_kernel"] = entry["kaggle_kernel"]
            experiment = "reproduction" if rank == 16 else "reproduction_r32"
            for item in entry["tasks"]:
                name = item["task"]
                actual = tasks[model, rank, name]
                path = runs / experiment / model / "test" / "predictions" / f"{name}.jsonl"
                if (item["prediction_file_sha256"] != sha256(path)
                        or any(item[key] != actual[key] for key in ("count", "correct", "invalid"))
                        or abs(item["accuracy_pct"] - actual["accuracy_pct"]) > 1e-9):
                    raise ValueError(f"Prediction evidence changed for {model} rank {rank} / {name}")
    return measured, tasks


def save_figure(fig, output, name):
    path = output / name
    fig.savefig(path, bbox_inches="tight", metadata={"Date": None})
    plt.close(fig)
    path.write_text("".join(line.rstrip() + "\n" for line in path.read_text(encoding="utf-8").splitlines()),
                    encoding="utf-8")


def draw_figures(output, measured, tasks):
    with plt.rc_context({"svg.hashsalt": "dora-commonsense", "font.family": "DejaVu Sans",
                         "axes.spines.top": False, "axes.spines.right": False, "font.size": 11}):
        fig, axis = plt.subplots(figsize=(7.8, 4.4), layout="constrained")
        for method, color in zip(("DoRA", "LoRA"), COLORS, strict=True):
            rows = sorted((row for row in REFERENCE["tables"]["15"]
                           if row["model"] == "llama-7b" and row["method"] == method), key=lambda row: row["rank"])
            axis.plot([row["rank"] for row in rows], [row["average"] for row in rows],
                      marker="o", linewidth=2, color=color, label=method)
        axis.set_xscale("log", base=2)
        axis.set_xticks([4, 8, 16, 32, 64], ["4", "8", "16", "32", "64"])
        axis.set(xlabel="Rank", ylabel="Accuracy trung bình 8 bộ (%)", title="LLaMA-7B · Số liệu Bảng 15")
        axis.grid(axis="y", alpha=.25)
        axis.legend(frameon=False, loc="lower right")
        save_figure(fig, output, "hinh-5-so-lieu-bai-bao.svg")

        fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.4), layout="constrained")
        for model, axis in zip(MODELS, axes, strict=True):
            values = [measured[model, rank]["avg4"] for rank in OFFICIAL_RANKS]
            published = [paper_reference(model, "DoRA", rank)["avg4"] for rank in OFFICIAL_RANKS]
            axis.plot(OFFICIAL_RANKS, published, "--", color=COLORS[1], linewidth=2, label="Bảng 1")
            axis.plot(OFFICIAL_RANKS, values, color=COLORS[0], marker="o", label="Đo trên Kaggle")
            for rank, value in zip(OFFICIAL_RANKS, values, strict=True):
                axis.annotate(number(value), (rank, value), xytext=(0, 8), textcoords="offset points", ha="center",
                              color=COLORS[0], fontweight="bold")
            axis.set_xticks(OFFICIAL_RANKS)
            axis.set(xlabel="Rank", ylabel="Avg. (4) (%)", title=MODEL_LABELS[model])
            axis.grid(axis="y", alpha=.24)
            axis.margins(x=.2, y=.4)
        axes[0].legend(frameon=False, loc="lower left")
        save_figure(fig, output, "accuracy-theo-rank.svg")

        fig, axis = plt.subplots(figsize=(8.5, 4.1), layout="constrained")
        keys = list(measured)
        values = [[tasks[model, rank, task]["delta_pp"] for task in TASK_COLUMNS] for model, rank in keys]
        limit = max(abs(value) for row in values for value in row)
        image = axis.imshow(values, cmap="RdBu", norm=TwoSlopeNorm(vmin=-limit, vcenter=0, vmax=limit), aspect="auto")
        for y, row in enumerate(values):
            for x, value in enumerate(row):
                axis.text(x, y, signed(value), ha="center", va="center",
                          color="white" if abs(value) > .68 * limit else "#172741", fontweight="bold")
        axis.set_xticks(range(len(TASK_COLUMNS)), [DISPLAY_TASKS[task] for task in TASK_COLUMNS])
        axis.set_yticks(range(len(keys)), [f"{MODEL_LABELS[model]} · r{rank}" for model, rank in keys])
        axis.set_title("Chênh lệch accuracy so với Bảng 1")
        fig.colorbar(image, ax=axis, label="Điểm phần trăm", shrink=.88)
        save_figure(fig, output, "chenh-lech-benchmark.svg")

        fig, axis = plt.subplots(figsize=(8, 4.7), layout="constrained")
        for model, color in zip(MODELS, COLORS, strict=True):
            rows = [measured[model, rank] for rank in OFFICIAL_RANKS]
            axis.plot([row["params_pct"] for row in rows], [row["avg4"] for row in rows],
                      marker="o", linewidth=2, color=color, label=MODEL_LABELS[model])
            for row in rows:
                axis.annotate(f'r{row["rank"]}', (row["params_pct"], row["avg4"]), xytext=(0, 9),
                              textcoords="offset points", ha="center", color=color, fontweight="bold")
        axis.set(xlabel="Tỷ lệ tham số adapter (%)", ylabel="Avg. (4) (%)",
                 title="Accuracy và tỷ lệ tham số theo rank")
        axis.margins(x=.16, y=.21)
        axis.grid(alpha=.23)
        axis.legend(frameon=False, loc="center right")
        save_figure(fig, output, "accuracy-va-tham-so.svg")


def render(output, measured, tasks):
    scores = []
    efficiency = []
    resources = []
    for (model, rank), row in measured.items():
        paper = paper_reference(model, "DoRA", rank)
        scores.append([MODEL_LABELS[model], rank, *(f"{number(row[task])} / {number(paper[task])}" for task in TASK_COLUMNS),
                       number(row["avg4"]), number(paper["avg4"]), signed(row["delta_avg4_pp"])])
        total_invalid = sum(tasks[model, rank, task]["invalid"] for task in TASK_COLUMNS)
        peak = max(device["allocated_bytes"] for device in json.loads(row["eval_peak_vram"]).values()) / 2**30
        efficiency.append([MODEL_LABELS[model], rank, count(row["trainable_params"]), number(row["params_pct"]),
                           number(row["evaluation_seconds"] / 60), number(peak), total_invalid])
        resources.append(f'<a href="https://www.kaggle.com/code/{escape(row["kaggle_kernel"], quote=True)}">'
                         f'{MODEL_LABELS[model]} r{rank} trên Kaggle</a>')
    l2_delta = measured["llama2-7b", 32]["avg4"] - measured["llama2-7b", 16]["avg4"]
    l3_delta = measured["llama3-8b", 32]["avg4"] - measured["llama3-8b", 16]["avg4"]
    largest = max(tasks.values(), key=lambda row: abs(row["delta_pp"]))
    predictions = sum(row["count"] for row in tasks.values())
    lora = [paper_reference(model, "LoRA", 32) for model in MODELS]
    lora_rows = [[MODEL_LABELS[row["model"]], *(number(row[task]) for task in TASK_COLUMNS), number(row["avg4"])]
                 for row in lora]
    benchmark_headers = [DISPLAY_TASKS[task] for task in TASK_COLUMNS]
    source_links = " · ".join(resources)
    html = f"""<!doctype html>
<html lang="vi">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Tái lập DoRA trên bốn benchmark Commonsense</title>
<style>{STYLE} nav {{ display:flex; flex-wrap:wrap; gap:.5rem 1.25rem; }}
figure {{ background:white; border:1px solid #d9e1ec; border-radius:.5rem; padding:1rem; }}
figcaption {{ font-size:.93rem; }}</style>
</head>
<body><main>
<h1>Tái lập DoRA trên bốn benchmark Commonsense</h1>
<p>LLaMA2-7B và LLaMA3-8B với adapter chính thức DoRA† rank 16 và DoRA rank 32.</p>
<nav aria-label="Mục lục"><a href="#methods">Phương pháp</a><a href="#results">Kết quả</a>
<a href="#figures">Biểu đồ</a><a href="#discussion">Thảo luận</a></nav>
<section><h2>Tóm tắt</h2>
<p>Hoàn tất {len(tasks)} lượt đánh giá toàn split và đối soát {count(predictions)} dự đoán với nhãn gốc.
Chênh lệch tuyệt đối lớn nhất so với Bảng 1 là {number(abs(largest["delta_pp"]))} điểm phần trăm.</p>
</section>
<section id="methods"><h2>Phương pháp</h2>
<p>DoRA tách trọng số thành độ lớn và hướng. Adapter cập nhật độ lớn bằng một vector học được và cập nhật hướng bằng hai ma trận hạng thấp.</p>
<p>Mỗi cấu hình chấm BoolQ (3.270), PIQA (1.838), HellaSwag (10.042) và ARC-c (1.172) bằng adapter tác giả công bố.
DoRA† dùng r = 16 và α = 32. DoRA dùng r = 32 và α = 64. Hai cấu hình giữ α/r = 2.</p>
<p>Kaggle dùng hai Tesla T4, FP16, beam search 4 và tối đa 32 token sinh. Batch chấm 4 là một điều chỉnh so với bộ chấm gốc.
Mỗi đáp án lỗi parse vẫn nằm trong mẫu số. Avg. (4) tính trung bình đồng trọng số của bốn accuracy và được tính lại theo cùng công thức cho điểm công bố.</p>
<p><a href="{PAPER}#S5.T1">Bảng 1 của DoRA v6</a> · <a href="https://github.com/NVlabs/DoRA/tree/main/commonsense_reasoning">Mã và checkpoint của tác giả</a></p>
</section>
<section id="results"><h2>Kết quả</h2>
<p>Mỗi ô benchmark trình bày accuracy trên Kaggle / accuracy trong Bảng 1. Các cột Δ dùng điểm phần trăm và tính trước khi làm tròn.</p>
{table(["Model", "Rank", *benchmark_headers, "Avg. (4) Kaggle", "Avg. (4) bài báo", "Δ Avg. (4)"], scores)}
<h3>Chi phí đánh giá và lỗi parse</h3>
<p>Thời gian chấm là tổng thời gian xử lý các câu hỏi. VRAM đỉnh là lượng cấp phát cao nhất trên một GPU.</p>
{table(["Model", "Rank", "Tham số adapter", "Tỷ lệ (%)", "Chấm (phút)", "VRAM đỉnh (GiB)", "Lỗi parse"], efficiency)}
</section>
<section id="figures"><h2>Biểu đồ</h2>
{figure(output, "hinh-5-so-lieu-bai-bao.svg", "Hình 1. Vẽ lại Hình 5 từ số liệu công bố trong Bảng 15 trên LLaMA-7B, trung bình 8 bộ.")}
{figure(output, "accuracy-theo-rank.svg", "Hình 2. Áp dụng cách so sánh theo rank của Hình 5 cho hai model và bốn bộ đã chấm.")}
{figure(output, "chenh-lech-benchmark.svg", "Hình 3. Accuracy trên Kaggle trừ accuracy của cùng model, rank và benchmark trong bài báo.")}
{figure(output, "accuracy-va-tham-so.svg", "Hình 4. Tỷ lệ tham số adapter và Avg. (4) của bốn cấu hình được đánh giá.")}
<p><a href="{PAPER}#S5.F5">Hình 5 của bài báo</a> · <a href="{PAPER}#A1.T15">Bảng 15 của bài báo</a></p>
</section>
<section id="discussion"><h2>Thảo luận</h2>
<p>Chuyển từ rank 16 lên 32 làm Avg. (4) của LLaMA2-7B thay đổi {signed(l2_delta)} điểm phần trăm và của LLaMA3-8B thay đổi {signed(l3_delta)} điểm phần trăm.
ARC-c có mức thay đổi giữa hai rank lớn nhất trên cả hai model. Tỷ lệ tham số adapter gần gấp đôi khi tăng rank.</p>
<p>Ô lệch nhiều nhất là {DISPLAY_TASKS[largest["task"]]} của {MODEL_LABELS[largest["model"]]} rank {largest["rank"]}, ở mức {signed(largest["delta_pp"])} điểm phần trăm.
Kết luận này áp dụng cho hai checkpoint, hai rank và bốn bộ đã đo.</p>
<h3>Dữ liệu cần cho các phân tích huấn luyện</h3>
<p>Quỹ đạo độ lớn và hướng trong Hình 2 của bài báo cần trọng số gốc và checkpoint ở nhiều bước huấn luyện.
Hình 8 cần trọng số fine-tune LoRA và DoRA để đối chiếu từng lớp Q/K/V của LLaMA2-7B.
Đường cong của Hình 4 cần kết quả MT-Bench ở nhiều kích thước tập Alpaca. Bảng và biểu đồ thực nghiệm trên dùng dữ liệu đánh giá adapter DoRA do tác giả công bố.</p>
<h3>LoRA công bố để tham chiếu</h3>
{table(["Model", *benchmark_headers, "Avg. (4)"], lora_rows)}
<p>{source_links}</p>
</section>
</main></body></html>
"""
    (output / "report.html").write_text(html, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-dir", type=Path, default=DEFAULT_STUDY)
    parser.add_argument("--verified-dir", type=Path, default=VERIFIED_DIR)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    measured, tasks = verified_results(args.runs_dir, args.verified_dir)
    args.output.mkdir(parents=True, exist_ok=False)
    draw_figures(args.output, measured, tasks)
    render(args.output, measured, tasks)


if __name__ == "__main__":
    main()
