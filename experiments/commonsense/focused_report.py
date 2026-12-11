"""Compare focused DoRA runs with the paper and the previous seed-matched run."""

import argparse
from collections import Counter
from html import escape
import json
from pathlib import Path
from statistics import mean

from .cases import CASES
from .kaggle_bundle import FOCUSED_CASES, FOCUSED_FOLLOW_UP, FOCUSED_TASKS
from .matrix import REFERENCE
from .paired_report import experiment_signature, paired_difference, read_case, read_json, read_lines
from .prepare_data import REPO_ROOT
from .report_html import STYLE, number, table


LABELS = dict(zip(FOCUSED_CASES, ("Rank 32 · loss toàn chuỗi", "Rank 32 · loss đáp án",
                                "Rank 4 · loss đáp án", "Rank 8 · loss đáp án"), strict=True))
LABELS.update(dict(zip(FOCUSED_FOLLOW_UP, ("Rank 4 · loss toàn chuỗi", "Rank 32 · loss toàn chuỗi, 96 bước",
                                          "Rank 8 · loss toàn chuỗi"), strict=True)))
LABELS["previous"] = "Rank 32 · lượt 20 bước"
TASK_LABELS = dict(zip(FOCUSED_TASKS, ("BoolQ", "PIQA", "ARC-e"), strict=True))
PAPER = {row["rank"]: row for row in REFERENCE["tables"]["15"]
         if row["model"] == "llama-7b" and row["method"] == "DoRA"}


def old_predictions(path):
    rows = {task: {} for task in FOCUSED_TASKS}
    for row in read_lines(path):
        if row["case"] == "table15-llama-7b-dora-r32" and row["task"] in rows:
            rows[row["task"]][row["id"]] = row
    if any(len(rows[task]) != 20 for task in FOCUSED_TASKS):
        raise ValueError("The previous run must provide 20 samples for every selected task")
    return rows


def compare_pair(left, right, predictions):
    a, b = predictions[left], predictions[right]
    if right == "previous":
        a = {task: {sample_id: a[task][sample_id] for sample_id in b[task]} for task in FOCUSED_TASKS}
    return {"left": left, "right": right, **paired_difference(a, b, FOCUSED_TASKS)}


def build_summary(records, predictions):
    rows = []
    for case, record in records.items():
        config = record["run"]["config"]
        paper = PAPER[config["rank"]]
        for task in FOCUSED_TASKS:
            metrics = record["test"]["tasks"][task]
            predicted = Counter(row["prediction"] or "Sai định dạng" for row in predictions[case][task].values())
            top, top_count = predicted.most_common(1)[0]
            rows.append({"case": case, "task": task, **metrics, "paper_accuracy_pct": paper[task],
                         "gap_pp": 100 * metrics["accuracy"] - paper[task],
                         "top_prediction": top, "top_prediction_count": top_count})
    return rows


def render_report(records, rows, pairs, audit, url, seconds, follow_up_url=None):
    details, overall = [], []
    for row in rows:
        details.append([LABELS[row["case"]], TASK_LABELS[row["task"]], f"{row['correct']}/{row['count']}",
                        number(row["accuracy"] * 100), number(row["paper_accuracy_pct"]), number(row["gap_pp"]),
                        row["invalid"], f"{row['top_prediction']} ({row['top_prediction_count']}/{row['count']})"])
    for case, record in records.items():
        train, test = record["run"], record["test"]
        rank = train["config"]["rank"]
        same_tasks = mean(PAPER[rank][task] for task in FOCUSED_TASKS)
        accuracy = 100 * test["macro_accuracy"]
        updates = sum(step["optimizer_applied"] and step["lr"] > 0 for step in record["training_log"])
        elapsed = (train["training_seconds"] + test["evaluation_seconds"]) / 60
        overall.append([LABELS[case], number(accuracy), number(same_tasks), number(accuracy - same_tasks),
                        updates, number(train["peak_cuda_allocated_bytes"] / 2**30), number(elapsed)])
    paired = [[LABELS[pair["left"]], LABELS[pair["right"]], pair["examples"], number(pair["delta_pp"]),
               f"{number(pair['low_pp'])} đến {number(pair['high_pp'])}",
               f"{pair['only_left_correct']} / {pair['only_right_correct']}"] for pair in pairs]
    improvements = [f"{LABELS[pair['left']]} thay đổi {number(pair['delta_pp'])} điểm phần trăm"
                    for pair in pairs if pair["right"] == "previous"]
    full, answer, _, _ = FOCUSED_CASES
    loss_pair = next(pair for pair in pairs if pair["left"] == answer and pair["right"] == full)
    answer_piqa = next(row for row in rows if row["case"] == answer and row["task"] == "piqa")
    answer_arc = next(row for row in rows if row["case"] == answer and row["task"] == "arc_e")
    answer_share = 100 * audit["previous_answer_tokens"] / audit["previous_supervised_tokens"]
    overlap = sum(audit["focus_test_overlaps_with_train_or_dev"].values())
    session = f"Phiên Kaggle mất {number(seconds / 60)} phút theo log. " if seconds is not None else ""
    follow_up = ""
    if follow_up_url:
        longer = records["focus-dora-r32-inputs-longer"]["run"]
        long_arc = next(row for row in rows if row["case"] == longer["config"]["id"] and row["task"] == "arc_e")
        short_arc = next(row for row in rows if row["case"] == full and row["task"] == "arc_e")
        follow_up = (
            f"<p>Đợt tiếp theo giữ loss toàn chuỗi cho rank 4 và 8 để đối chiếu với rank 32, dùng cùng 56 bước. "
            f"Lượt rank 32 dài hơn dùng {longer['train_rows']} mẫu train và {longer['optimizer_step_attempts']} bước. "
            f"Adapter được chọn theo dev loss ở bước {longer['best_step']}. Mã đợt này được ghim tại "
            f"<code>{escape(longer['environment']['commit'])}</code>. "
            f"Trên cùng 40 câu ARC-e, lượt 56 bước đúng {short_arc['correct']} câu và lượt 96 bước đúng "
            f"{long_arc['correct']} câu. Mốc bài báo trên toàn bộ ARC-e là {number(long_arc['paper_accuracy_pct'])}%. "
            "Lượt dài thay đổi cả số mẫu train và lịch learning rate. "
            f'<a href="{escape(follow_up_url)}">Notebook đợt tiếp theo</a></p>'
        )
        session = f"Tổng thời lượng hai phiên Kaggle là {number(seconds / 60)} phút theo log. " if seconds else ""
    first = records[FOCUSED_CASES[0]]["run"]
    spec = first["config"]["model_spec"]
    return f"""<!doctype html>
<html lang="vi"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>DoRA trên BoolQ, PIQA và ARC-e</title>
<style>{STYLE}</style>
<body><main>
<h1>DoRA trên BoolQ, PIQA và ARC-e</h1>
<section><h2>1. Giới thiệu</h2>
<p>Thí nghiệm kiểm tra tác động của mục tiêu loss và rank trong giới hạn hai giờ. Chọn trước BoolQ, PIQA
và ARC-e để bao phủ ba dạng nhãn. Các mốc rank 4, 8 và 32 lấy từ Bảng 15. Ba mốc rank 32 trùng hàng
LLaMA-7B DoRA của Bảng 1. <a href="https://arxiv.org/html/2402.09353v6">DoRA v6</a></p></section>
<section><h2>2. Phương pháp</h2>
<p>Giữ checkpoint {escape(spec['repo_id'])} ở <code>{escape(spec['revision'])}</code>, AdamW, batch hiệu dụng 16,
dropout 0,05, cutoff 256, năm lớp đích và giải mã beam 4. Chọn LR 2e−4 theo script LLaMA-7B của tác giả.
Cấu hình chuẩn của loạt chạy ngắn dùng 56 bước trên 896 train và 120 dev. Micro-batch 1, warmup 4 và α = 2 × rank.
Mỗi bộ test dùng 40 câu cố định với seed 42, chấm bằng parser gốc.
<a href="https://raw.githubusercontent.com/NVlabs/DoRA/7e2f10abbe8efe212c8fca1d983ae1d04ef13a18/commonsense_reasoning/llama_7B_Dora.sh">Script tác giả</a></p>
<p>Cặp rank 32 nhận cùng token đầu vào. Khi prompt vượt cutoff, cả hai giữ phần đuôi để bảo toàn câu trả lời.
Một nhánh tính loss toàn chuỗi, nhánh kia chỉ tính loss từ ranh giới câu trả lời. Hai rank thấp dùng cùng loss đáp án.
Kiểm tra prompt sau chuẩn hóa ghi nhận {overlap} câu test trùng với train hoặc dev đã chọn.
Mã chạy được ghim tại <code>{escape(first['environment']['commit'])}</code>.</p></section>
<section><h2>3. Kết quả</h2>
<p>{session}Mốc trung bình bài báo bên dưới được tính lại trên đúng ba benchmark được chọn. Tác giả chấm
toàn bộ từng bộ. Kết quả nhóm dùng 40 câu mỗi bộ nên chênh lệch mang tính mô tả.</p>
{table(['Cấu hình', 'TB nhóm (%)', 'TB bài báo (%)', 'Δ (điểm %)', 'Bước cập nhật', 'VRAM (GiB)', 'Train và chấm (phút)'], overall)}
<h3>Đối chiếu trực tiếp từng benchmark</h3>
{table(['Cấu hình', 'Bộ test', 'Đúng', 'Nhóm (%)', 'Bài báo (%)', 'Δ (điểm %)', 'Sai định dạng', 'Nhãn sinh nhiều nhất'], details)}
<h3>So sánh trên cùng câu hỏi</h3>
{table(['Vế trái', 'Vế phải', 'Câu chung', 'Δ (điểm %)', 'Khoảng 95%', 'Chỉ trái đúng / chỉ phải đúng'], paired)}
<p>Khoảng 95% tính bằng 5.000 lượt bootstrap ghép cặp, lấy mẫu trong từng benchmark.</p>
</section>
<section><h2>4. Thảo luận</h2>
<p>Lượt cũ chỉ có 20 bước trên 320 mẫu, trong khi cấu hình đủ ba epoch cần khoảng 31.932 bước.
Ở lượt cũ, khoảng {number(answer_share)}% token tính loss thuộc phần đáp án và EOS theo ranh giới tokenizer.
Cutoff 256 làm mất toàn bộ đáp án ở {audit['previous_without_answer']}/{audit['previous_train_rows']} mẫu.
DoRA rank 16 sinh cùng nhãn <code>answer1</code> cho cả 20 câu ARC-e, cho thấy nhiều câu sai dù parser nhận được nhãn.</p>
<p>Trên 60 câu chung với lượt trước, {escape(' và '.join(improvements))}.
Đối chiếu này phản ánh đồng thời thay đổi về số mẫu train, learning rate, cắt prompt và warmup.
Cặp rank 32 mới giữ các yếu tố đó giống nhau để kiểm tra riêng loss đáp án.</p>
<p>Ở rank 32, loss đáp án thay đổi accuracy {number(loss_pair['delta_pp'])} điểm phần trăm so với loss toàn chuỗi,
với khoảng 95% từ {number(loss_pair['low_pp'])} đến {number(loss_pair['high_pp'])}.
Lượt loss đáp án sinh <code>{escape(answer_piqa['top_prediction'])}</code> cho {answer_piqa['top_prediction_count']}
câu PIQA và <code>{escape(answer_arc['top_prediction'])}</code> cho {answer_arc['top_prediction_count']} câu ARC-e,
trên 40 câu mỗi bộ. Tần suất này cho thấy mô hình lặp lại một nhãn ngay cả khi phản hồi qua được parser.</p>
{follow_up}
</section>
<p><a href="{escape(url)}">Notebook Kaggle</a></p>
</main></body></html>
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-dir", type=Path, required=True)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--notebook-url", required=True)
    parser.add_argument("--follow-up-runs-dir", type=Path)
    parser.add_argument("--follow-up-url")
    args = parser.parse_args()
    if bool(args.follow_up_runs_dir) != bool(args.follow_up_url):
        parser.error("Provide both follow-up output directory and URL")

    runs = {case: read_case(args.runs_dir / case, case, FOCUSED_TASKS) for case in FOCUSED_CASES}
    records = {case: value[0] for case, value in runs.items()}
    signatures = [experiment_signature(record, varying=("train_on_inputs",)) for record in records.values()]
    if any(signature != signatures[0] for signature in signatures):
        raise ValueError("The focused runs must share the same data and setup")
    if args.follow_up_runs_dir:
        extra = {case: read_case(args.follow_up_runs_dir / case, case, FOCUSED_TASKS) for case in FOCUSED_FOLLOW_UP}
        for case, (record, _) in extra.items():
            if record["run"]["config"] != CASES[case]:
                raise ValueError(f"Follow-up configuration mismatch for {case}")
            _, split, _, _, protocol, _, device = experiment_signature(record)
            if (split, protocol, device) != (signatures[0][1], signatures[0][4], signatures[0][6]):
                raise ValueError(f"Follow-up changed the split, decoding or GPU for {case}")
        runs.update(extra)
        records.update({case: value[0] for case, value in extra.items()})
    predictions = {case: value[1] for case, value in runs.items()}
    base = REPO_ROOT / "experiments/commonsense/results/paired/predictions.jsonl"
    predictions["previous"] = old_predictions(base)
    full, answer, rank4, rank8 = FOCUSED_CASES
    targets = [(full, "previous"), (answer, "previous"), (answer, full), (answer, rank4), (answer, rank8)]
    if args.follow_up_runs_dir:
        low4, longer, low8 = FOCUSED_FOLLOW_UP
        targets += [(full, low4), (full, low8), (rank4, low4), (rank8, low8), (longer, full), (longer, "previous")]
    pairs = [compare_pair(left, right, predictions) for left, right in targets]
    rows = build_summary(records, predictions)
    audit = read_json(args.audit)
    folders = [args.runs_dir]
    if args.follow_up_runs_dir:
        folders.append(args.follow_up_runs_dir)
    logs = [path for folder in folders for path in folder.glob("*.log")]
    seconds = sum(max(event["time"] for event in read_json(path)) for path in logs) if len(logs) == len(folders) else None

    args.output.mkdir(parents=True, exist_ok=False)
    html = render_report(records, rows, pairs, audit, args.notebook_url, seconds, args.follow_up_url)
    (args.output / "report.html").write_text(html, encoding="utf-8")
    summary = {"notebook_url": args.notebook_url, "follow_up_url": args.follow_up_url,
               "session_seconds": seconds, "audit": audit,
               "results": records, "paper_comparisons": rows, "paired_comparisons": pairs}
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    with (args.output / "predictions.jsonl").open("w", encoding="utf-8") as output:
        for case in records:
            for task, answers in predictions[case].items():
                for row in answers.values():
                    output.write(json.dumps({"case": case, "task": task, **row}, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
