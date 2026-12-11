"""Aggregate full study runs and published Table 1 baselines into CSV and HTML."""

import argparse
import csv
from decimal import Decimal, ROUND_HALF_UP
import json
from pathlib import Path
from statistics import mean

from .cases import INPUTS
from .data import answer_from_response
from .matrix import REFERENCE
from .report_html import STYLE, figure, table
from .study import CONFIG, DEFAULT_STUDY, MODELS, OFFICIAL_RANKS, TASKS


DISPLAY_TASKS = {"boolq": "BoolQ", "piqa": "PIQA", "arc_c": "ARC-c", "hellaswag": "HellaSwag"}
MODEL_LABELS = {"llama2-7b": "LLaMA2-7B", "llama3-8b": "LLaMA3-8B"}
TASK_COLUMNS = ("boolq", "piqa", "hellaswag", "arc_c")


def rounded(value):
    return str(Decimal(str(value)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


def number(value):
    return "—" if value is None else rounded(value).replace(".", ",")


def verify_predictions(path, task, expected):
    seen = set()
    correct = invalid = 0
    with path.open(encoding="utf-8") as file:
        for index, line in enumerate(file):
            row = json.loads(line)
            key = row["id"]
            answer = answer_from_response(task, row["response"])
            if key != f"{task}:{index}" or key in seen or answer != row["prediction"] or row["correct"] != (answer == row["gold"]):
                raise ValueError(f"Invalid published prediction: {path}, row {index + 1}")
            seen.add(key)
            correct += row["correct"]
            invalid += answer is None
    if len(seen) != expected:
        raise ValueError(f"Incomplete prediction file: {path}")
    return correct, invalid


def read_measurement(root, experiment, model, rank):
    experiment_folder = "reproduction_r32" if experiment == "reproduction" and rank == 32 else experiment
    folder = root / experiment_folder / model / "test"
    path = folder / "metrics.json"
    if not path.exists():
        return None
    result = json.loads(path.read_bytes())
    if result["status"] not in {"partial", "complete"} or result["scope"] != "full":
        return None
    protocol = result["protocol"]
    if ((result["experiment"], result["model"], result["dataset_revision"]) !=
            (experiment, model, INPUTS["dataset"]["revision"]) or set(result["tasks"]) != set(TASKS)
            or protocol.get("limit_per_task") is not None or protocol.get("decode") != "generation"
            or protocol.get("batch_size") not in (1, 2, 4, 8)
            or any(protocol.get(key) != value for key, value in CONFIG["evaluation"].items() if key != "batch_size")):
        raise ValueError(f"Unexpected evaluation identity: {folder}")
    verified = {}
    for task in TASKS:
        metrics = result["tasks"][task]
        expected = INPUTS["dataset"]["tests"][task]["rows"]
        if metrics["expected"] != expected or not 0 <= metrics["count"] <= expected:
            raise ValueError(f"Evaluation count differs from the pinned split: {folder} / {task}")
        if metrics["count"] < expected:
            continue
        actual = verify_predictions(folder / "predictions" / f"{task}.jsonl", task, expected)
        if actual != (metrics["correct"], metrics["invalid"]):
            raise ValueError(f"Evaluation metrics differ from predictions: {folder} / {task}")
        verified[task] = {**metrics, "accuracy_pct": 100 * actual[0] / expected}
    if (len(verified) == len(TASKS)) != (result["status"] == "complete"):
        raise ValueError(f"Evaluation status differs from the verified splits: {folder}")
    if not verified:
        return None
    if result["rank"] != rank:
        raise ValueError(f"Reported adapter rank differs from the selected run: {folder}")
    result["tasks"] = verified
    return result


def paper_reference(model, method, rank):
    row = next(item for item in REFERENCE["tables"]["1"]
               if item["model"] == model and item["rank"] == rank and item["method"].rstrip("†") == method)
    scores = {task: row[task] for task in TASKS}
    return {"model": model, "method": method, "rank": rank, "source": "Paper", "params_pct": row["params_pct"],
            **scores, "avg4": mean(scores.values()), "status": "published"}


def collect(root):
    summary, tasks = [], []
    for model in MODELS:
        published_lora = paper_reference(model, "LoRA", 32)
        published_dora = {rank: paper_reference(model, "DoRA", rank) for rank in OFFICIAL_RANKS}
        summary.extend((published_lora, *published_dora.values()))
        runs = [("reproduction", "Reproduced", "DoRA", rank) for rank in OFFICIAL_RANKS]
        runs.append(("self_training", "Self-trained", "QDoRA", CONFIG["training"]["rank"]))
        for experiment, source, name, rank in runs:
            row = {"model": model, "method": name, "source": source, "rank": rank, "status": "pending"}
            measurement = read_measurement(root, experiment, model, rank)
            if measurement:
                trained = measurement["adapter"].get("training", {})
                ref = published_dora[rank] if experiment == "reproduction" else published_lora
                scores = {task: value["accuracy_pct"] for task, value in measurement["tasks"].items()}
                row.update(rank=measurement["rank"], status=measurement["status"], **scores,
                           comparator=f"{ref['method']} r{ref['rank']} (Paper)",
                           precision=measurement["precision"], placement=measurement["placement"],
                           eval_batch_size=measurement["protocol"]["batch_size"],
                           params_pct=100 * measurement["adapter_params"] / measurement["total_params"],
                           trainable_params=measurement["adapter_params"], adapter_bytes=measurement["adapter_bytes"],
                           evaluation_seconds=measurement["evaluation_seconds"], training_seconds=trained.get("training_seconds"),
                           last_loss=trained.get("last_loss"), tokens_per_second=trained.get("tokens_per_second"),
                           eval_peak_vram=json.dumps(measurement.get("peak_vram", {}), sort_keys=True),
                           train_peak_vram=json.dumps(trained.get("peak_vram", {}), sort_keys=True))
                if row["status"] == "complete":
                    avg4 = mean(scores.values())
                    row.update(avg4=avg4, delta_avg4_pp=avg4 - ref["avg4"])
                for task, value in measurement["tasks"].items():
                    tasks.append({"model": model, "source": source, "task": task, "rank": measurement["rank"], **value,
                                  "reference_accuracy_pct": ref[task], "delta_pp": value["accuracy_pct"] - ref[task]})
            summary.append(row)
    return summary, tasks


def csv_export(path, records, columns):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(records)


def label(row):
    method = "DoRA†" if (row["method"], row["rank"]) == ("DoRA", 16) else row["method"]
    return f"{method} r{row['rank']} · {row['source']}"


def draw_figures(output, rows):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    for name, fields, title, unit in (
        ("accuracy.svg", (*TASK_COLUMNS, "avg4"), "Accuracy theo benchmark và trung bình", "%"),
        ("parameters.svg", ("params_pct",), "Tỷ lệ tham số adapter", "%"),
        ("time.svg", ("training_seconds", "evaluation_seconds"), "Thời gian đo", "giây"),
    ):
        measured = [row for row in rows if any(row.get(key) is not None for key in fields)]
        if name == "time.svg":
            measured = [row for row in rows if row.get("evaluation_seconds") is not None]
        if not measured:
            continue
        fig, axes = plt.subplots(1, len(MODELS), figsize=(12, 3.8), squeeze=False)
        for model, axis in zip(MODELS, axes[0], strict=True):
            relevant = [row for row in measured if row["model"] == model]
            for index, row in enumerate(relevant):
                x = [position + index * 0.18 for position, key in enumerate(fields) if row.get(key) is not None]
                axis.bar(x, [row[key] for key in fields if row.get(key) is not None], width=0.17, label=label(row))
            axis.set_title(MODEL_LABELS[model])
            axis.set_ylabel(unit)
            axis.set_xticks(range(len(fields)), [DISPLAY_TASKS.get(key, {"avg4": "TB (4)", "params_pct": "Adapter",
                             "training_seconds": "Train", "evaluation_seconds": "Chấm"}.get(key, key)) for key in fields])
            if relevant:
                axis.legend(fontsize=7, loc="best")
        fig.suptitle(title)
        fig.tight_layout()
        fig.savefig(output / name)
        plt.close(fig)


def render_html(output, summary, details):
    comparison = [[MODEL_LABELS[row["model"]], label(row), row.get("precision", "—"), row.get("eval_batch_size", "—"),
                   number(row.get("params_pct")),
                   *(number(row.get(key)) for key in TASK_COLUMNS), number(row.get("avg4")),
                   number(row.get("delta_avg4_pp")), row.get("comparator", "—"), row["status"]] for row in summary]
    benchmark = [[MODEL_LABELS[row["model"]], row["source"], row["rank"], DISPLAY_TASKS[row["task"]], row["count"], row["invalid"],
                  number(row["accuracy_pct"]), number(row["reference_accuracy_pct"]), number(row["delta_pp"])] for row in details]
    timing = [[MODEL_LABELS[row["model"]], label(row),
               number(row["training_seconds"]) if row.get("training_seconds") is not None else "N/A",
               number(row["evaluation_seconds"]) if row.get("evaluation_seconds") is not None else "N/A",
               number(row.get("last_loss")), number(row.get("tokens_per_second")),
               row.get("trainable_params", "—"), row.get("adapter_bytes", "—"), row.get("train_peak_vram", "—"),
               row.get("eval_peak_vram", "—")] for row in summary if row["status"] != "pending"]
    finished = sum(row["status"] == "complete" for row in summary)
    total_runs = sum(row["status"] != "published" for row in summary)
    findings = []
    for row in summary:
        identity = (row["model"], row["source"], row["rank"])
        measured = [item for item in details if (item["model"], item["source"], item["rank"]) == identity]
        if measured:
            lowest = min(measured, key=lambda item: item["delta_pp"])
            highest = max(measured, key=lambda item: item["delta_pp"])
            findings.append([MODEL_LABELS[row["model"]], label(row), f"{len(measured)}/{len(TASKS)}",
                             DISPLAY_TASKS[lowest["task"]], number(lowest["delta_pp"]),
                             DISPLAY_TASKS[highest["task"]], number(highest["delta_pp"])])
    html = f"""<!doctype html>
<html lang="vi"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>DoRA và QDoRA trên bốn benchmark Commonsense</title><style>{STYLE}</style><body><main>
<h1>DoRA và QDoRA trên bốn benchmark Commonsense</h1>
<section><h2>1. Giới thiệu</h2><p>Đánh giá adapter DoRA công bố và adapter QDoRA huấn luyện độc lập
trên LLaMA2-7B và LLaMA3-8B. <a href="https://arxiv.org/html/2402.09353v6#S5.T1">Bảng 1 DoRA v6</a></p></section>
<section><h2>2. Phương pháp</h2><p>Giữ toàn bộ bốn split đã ghim. Accuracy tính lỗi parse trong mẫu số.
Trung bình lấy đồng trọng số bốn bộ. Mỗi adapter QDoRA khởi tạo mới trên base NF4 và dùng cùng mẫu 5.000 dòng.</p></section>
<section><h2>3. Kết quả</h2><p>Hoàn tất {finished}/{total_runs} lượt chấm đủ bốn bộ, tương ứng {len(details)}/{total_runs * len(TASKS)} bộ đánh giá.
Mỗi điểm thực nghiệm dùng toàn bộ split kiểm thử. Dấu — thể hiện chưa có số đo hoặc không áp dụng.</p>
{table(['Model', 'Cấu hình', 'Precision', 'Batch chấm', 'Params (%)', *(DISPLAY_TASKS[key] for key in TASK_COLUMNS), 'TB (4)', 'Δ TB', 'Mốc Δ', 'Trạng thái'], comparison)}
{table(['Model', 'Nguồn', 'Rank', 'Benchmark', 'Số câu', 'Sai parse', 'Nhóm (%)', 'Bài báo (%)', 'Δ (điểm %)'], benchmark)}
{table(['Model', 'Cấu hình', 'Train (s)', 'Chấm (s)', 'Loss cuối', 'Token/s', 'Số tham số adapter', 'Adapter (byte)', 'Peak train/GPU (byte)', 'Peak chấm/GPU (byte)'], timing)}
{figure(output, 'accuracy.svg', 'Accuracy trên từng benchmark và trung bình bốn bộ')}
{figure(output, 'parameters.svg', 'Tỷ lệ tham số adapter')}
{figure(output, 'time.svg', 'Thời gian đã đo')}
</section><section><h2>4. Thảo luận</h2>
{table(['Model', 'Cấu hình', 'Bộ đã chấm đủ', 'Bộ có Δ thấp nhất', 'Δ (điểm %)', 'Bộ có Δ cao nhất', 'Δ (điểm %)'], findings) if findings else ''}
<p>DoRA† dùng rank 16 và α = 32. DoRA dùng rank 32 và α = 64. Chênh lệch Experiment 1 dùng điểm bài báo của cùng rank.
Lượt reproduction ở NF4 là đánh giá với precision điều chỉnh.
Batch chấm lớn hơn một là thay đổi so với mã tác giả. Chênh lệch
Experiment 2 dùng LoRA paper làm mốc tham chiếu. QDoRA 5K dùng khác dữ liệu huấn luyện, số epoch và precision,
nên phép đối chiếu này chưa xác định ảnh hưởng riêng của phương pháp trong cùng điều kiện.</p></section>
</main></body></html>
"""
    (output / "report.html").write_text(html, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-dir", type=Path, default=DEFAULT_STUDY)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    summary, details = collect(args.runs_dir)
    args.output.mkdir(parents=True, exist_ok=False)
    csv_rows = [dict(row, training_seconds=("N/A" if row["status"] == "published" else row.get("training_seconds")))
                for row in summary]
    for row in csv_rows:
        if "avg4" in row:
            row["avg4"] = rounded(row["avg4"])
    csv_export(args.output / "comparison.csv", csv_rows, ("model", "method", "rank", "source", "status", "precision",
               "placement", "eval_batch_size", "params_pct", *TASK_COLUMNS, "avg4", "delta_avg4_pp", "comparator", "trainable_params",
               "adapter_bytes", "evaluation_seconds", "training_seconds", "last_loss", "tokens_per_second",
               "eval_peak_vram", "train_peak_vram"))
    csv_export(args.output / "benchmarks.csv", details, ("model", "source", "task", "rank", "count", "expected", "correct",
               "invalid", "accuracy_pct", "reference_accuracy_pct", "delta_pp", "seconds", "eta_seconds"))
    draw_figures(args.output, summary)
    render_html(args.output, summary, details)


if __name__ == "__main__":
    main()
