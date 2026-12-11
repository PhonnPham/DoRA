"""Save and compare the three matched LLaMA-7B runs on their shared test IDs."""

import argparse
from html import escape
import json
from pathlib import Path
import random
from statistics import mean

from .cases import TASKS
from .data import answer_from_response
from .kaggle_bundle import COMPARISON_CASES
from .matrix import REFERENCE
from .report_html import STYLE, TASK_NAMES, number, table


LABELS = dict(zip(COMPARISON_CASES, ("DoRA rank 32", "LoRA rank 32", "DoRA rank 16"), strict=True))


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_lines(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def read_case(folder, case, tasks=TASKS):
    run = read_json(folder / "run.json")
    evaluation = read_json(folder / "test/evaluation.json")
    steps = read_lines(folder / "train.jsonl")
    if run["status"] != "trained" or evaluation["status"] != "complete" or evaluation["case"] != case:
        raise ValueError(f"{case} needs a completed train and test run")
    if run["config"] != evaluation["config"] or run["split_sha256"] != evaluation["split_sha256"]:
        raise ValueError(f"{case} does not match its training configuration and split")
    if set(evaluation["tasks"]) != set(tasks) or len(steps) != run["optimizer_step_attempts"]:
        raise ValueError(f"{case} has incomplete test tasks or training log")
    predictions = {}
    for task in tasks:
        rows = read_lines(folder / "test" / f"{task}.jsonl")
        by_id = {row["id"]: row for row in rows}
        metrics = evaluation["tasks"][task]
        if (len(by_id) != len(rows) or len(rows) != metrics["count"]
                or sum(row["correct"] for row in rows) != metrics["correct"]
                or sum(row["prediction"] is None for row in rows) != metrics["invalid"]):
            raise ValueError(f"Prediction counts do not match {case} / {task}")
        for row in rows:
            parsed = answer_from_response(task, row["response"])
            if parsed != row["prediction"] or (parsed == row["gold"]) != row["correct"]:
                raise ValueError(f"Prediction does not match the evaluator for {row['id']}")
        predictions[task] = by_id
    return {"run": run, "test": evaluation, "training_log": steps}, predictions


def paired_difference(left, right, tasks=TASKS):
    differences = []
    for task in tasks:
        left_rows, right_rows = left[task], right[task]
        if left_rows.keys() != right_rows.keys():
            raise ValueError(f"Paired runs contain different test IDs for {task}")
        values = []
        for sample_id in sorted(left_rows):
            a, b = left_rows[sample_id], right_rows[sample_id]
            if a["gold"] != b["gold"]:
                raise ValueError(f"Paired runs disagree on the target for {sample_id}")
            values.append(int(a["correct"]) - int(b["correct"]))
        differences.append(values)

    rng = random.Random(42)
    boot = sorted(100 * mean(mean(rng.choices(values, k=len(values))) for values in differences)
                  for _ in range(5000))
    return {
        "delta_pp": 100 * mean(mean(values) for values in differences),
        "low_pp": boot[125], "high_pp": boot[4874],
        "only_left_correct": sum(values.count(1) for values in differences),
        "only_right_correct": sum(values.count(-1) for values in differences),
        "examples": sum(map(len, differences)),
    }


def experiment_signature(record, varying=()):
    run, evaluation = record["run"], record["test"]
    group_keys = {"id", "method", "rank", "alpha", *varying}
    settings = {key: value for key, value in run["config"].items() if key not in group_keys}
    return (settings, run["split_sha256"], run["train_rows"], run["dev_rows"],
            evaluation["protocol"], run["environment"]["commit"], run["environment"]["device_name"])


def write_report(output, records, pairs, paper, url, session_seconds=None):
    task_rows, overall = [], []
    references = {row["case"]: row for row in REFERENCE["tables"]["15"] if row["case"] in records}
    first = records[COMPARISON_CASES[0]]
    for task, label in zip(TASKS, TASK_NAMES, strict=True):
        cells = []
        for case in COMPARISON_CASES:
            measured = records[case]["test"]["tasks"][task]["accuracy"] * 100
            reference = references[case][task]
            cells.append(f"{number(measured)} / {number(reference)} / {number(measured - reference)}")
        task_rows.append([label, *cells])
    for case, record in records.items():
        run, evaluation = record["run"], record["test"]
        updates = sum(row["optimizer_applied"] and row["lr"] > 0 for row in record["training_log"])
        correct = sum(row["correct"] for row in evaluation["tasks"].values())
        count = sum(row["count"] for row in evaluation["tasks"].values())
        invalid = sum(row["invalid"] for row in evaluation["tasks"].values())
        overall.append([LABELS[case], f"{correct}/{count}", number(100 * evaluation["macro_accuracy"]),
                        number(paper[case]), invalid, updates, f"{run['trainable_parameters']:,}".replace(",", "."),
                        number(run["best_dev_loss"]), number(run["peak_cuda_allocated_bytes"] / 2**30),
                        number((run["training_seconds"] + evaluation["evaluation_seconds"]) / 60)])
    pair_rows = [[f"{LABELS[pair['left']]} − {LABELS[pair['right']]}", number(pair["delta_pp"]),
                  f"{number(pair['low_pp'])} đến {number(pair['high_pp'])}",
                  f"{pair['only_left_correct']} / {pair['only_right_correct']}", number(pair["paper_delta_pp"])]
                 for pair in pairs]
    conclusions = "".join(
        f"<li>{LABELS[pair['left']]} trừ {LABELS[pair['right']]} cho {number(pair['delta_pp'])} điểm phần trăm. "
        + ("Khoảng tin cậy chứa 0, nên tập con chưa phân biệt rõ hai cấu hình."
           if pair["low_pp"] <= 0 <= pair["high_pp"] else "Khoảng tin cậy trên tập con nằm về một phía của 0.")
        + "</li>" for pair in pairs
    )
    run = first["run"]
    config = run["config"]
    model = config["model_spec"]
    duration = (f"Phiên Kaggle kết thúc sau {number(session_seconds / 60)} phút theo log. "
                if session_seconds is not None else "")
    invalid_rank32 = sum(task["invalid"] for task in records[COMPARISON_CASES[0]]["test"]["tasks"].values())
    invalid_rank16 = sum(task["invalid"] for task in records[COMPARISON_CASES[2]]["test"]["tasks"].values())
    output.joinpath("report.html").write_text(f"""<!doctype html>
<html lang="vi">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Đối chiếu DoRA và LoRA trên LLaMA-7B</title>
<style>{STYLE}</style>
<body><main>
<h1>Đối chiếu DoRA và LoRA trên LLaMA-7B</h1>
<section><h2>1. Giới thiệu</h2>
<p>Thí nghiệm kiểm tra ảnh hưởng của phương pháp thích nghi ở rank 32 và ảnh hưởng của rank trong DoRA.
Ba cấu hình tương ứng các hàng đã công bố trong Bảng 15 của DoRA v6. <a href="https://arxiv.org/html/2402.09353v6">Bài báo gốc</a></p></section>
<section><h2>2. Phương pháp</h2>
<p>Cùng checkpoint {escape(model['repo_id'])}, revision <code>{escape(model['revision'])}</code>, nguồn mã
<code>{escape(run['environment']['commit'])}</code> và loại GPU {escape(run['environment']['device_name'])}.
Cả ba dùng {run['train_rows']} mẫu train, {run['dev_rows']} mẫu dev, {run['optimizer_step_attempts']} bước thử
và {first['test']['protocol']['limit_per_task']} mẫu test cố định mỗi bộ. Batch hiệu dụng {config['effective_batch_size']}
qua micro-batch {config['micro_batch_size']}, FP16, LR {config['learning_rate']:.0e} và warmup {run['warmup_steps_used']} bước.
Seed chia và chọn mẫu là {config['seed']}. Mỗi lượt sử dụng beam search 4 nhánh, tối đa 32 token mới và cùng parser.</p>
<p>Bài báo dùng đủ dữ liệu và ba epoch. Thí nghiệm này rút gọn dữ liệu, số bước và đặt chung LR để kiểm soát
hai phép đối chiếu. Script tái lập đặt 2e−4 cho DoRA rank 16 và 3e−4 cho LoRA rank 32 theo các lượt chuẩn.
Alpha bằng hai lần rank, giữ cùng tỷ lệ scale adapter.</p></section>
<section><h2>3. Kết quả</h2>
<p>{duration}Số bài báo là mốc trên bộ test đầy đủ. Phút đo dưới đây gồm thời gian train và chấm, tính từ log của từng case.</p>
{table(['Cấu hình', 'Đúng', 'Accuracy nhóm (%)', 'Bảng 15 (%)', 'Sai định dạng', 'Bước có cập nhật', 'Tham số học', 'Dev loss', 'VRAM (GiB)', 'Phút'], overall)}
<h3>Kết quả từng bộ</h3>
<p>Mỗi ô ghi accuracy nhóm (%), accuracy Bảng 15 (%) và chênh lệch (điểm phần trăm), theo thứ tự.</p>
{table(['Bộ dữ liệu', *(LABELS[case] for case in COMPARISON_CASES)], task_rows)}
<h3>Đối chiếu theo từng câu test chung</h3>
{table(['Cặp so sánh', 'Δ nhóm (điểm %)', 'Khoảng tin cậy 95%', 'Chỉ vế trái đúng / chỉ vế phải đúng', 'Δ Bảng 15 (điểm %)'], pair_rows)}
</section>
<section><h2>4. Thảo luận</h2>
<ul>{conclusions}</ul>
<p>Khoảng tin cậy dùng 5.000 lượt bootstrap ghép cặp, lấy mẫu riêng trong từng benchmark. Chỉ số này phản ánh
độ bất định do mẫu test. Một seed và số bước nhỏ giới hạn khả năng suy rộng sang toàn bộ bài báo.</p>
<p>Các lỗi định dạng được tính sai như giao thức gốc. DoRA rank 16 có {invalid_rank16} phản hồi sai định dạng,
DoRA rank 32 có {invalid_rank32}. Chênh lệch này cần được xét cùng độ đúng của đáp án và tỷ lệ sinh đúng nhãn
trước khi diễn giải kết quả theo rank. <a href="{escape(url)}">Notebook Kaggle</a></p>
</section>
</main></body></html>
""", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--notebook-url", required=True)
    args = parser.parse_args()

    results = {case: read_case(args.runs_dir / case, case) for case in COMPARISON_CASES}
    records = {case: value[0] for case, value in results.items()}
    reference = experiment_signature(records[COMPARISON_CASES[0]])
    if any(experiment_signature(record) != reference for record in records.values()):
        raise ValueError("The three runs must share the same training and evaluation settings")
    paper = {row["case"]: row["average"] for row in REFERENCE["tables"]["15"] if row["case"] in records}
    left = COMPARISON_CASES[0]
    pairs = [{"left": left, "right": right, "paper_delta_pp": paper[left] - paper[right],
              **paired_difference(results[left][1], results[right][1])} for right in COMPARISON_CASES[1:]]
    logs = list(args.runs_dir.glob("*.log"))
    session_seconds = max((event["time"] for event in read_json(logs[0])), default=None) if len(logs) == 1 else None

    args.output.mkdir(parents=True, exist_ok=False)
    write_report(args.output, records, pairs, paper, args.notebook_url, session_seconds)
    summary = {"notebook_url": args.notebook_url, "session_seconds": session_seconds, "results": records,
               "paired_comparisons": pairs, "paper_table15_average": paper}
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    with (args.output / "predictions.jsonl").open("w", encoding="utf-8") as output:
        for case, (_, predictions) in results.items():
            for task, rows in predictions.items():
                for row in rows.values():
                    output.write(json.dumps({"case": case, "task": task, **row}, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
