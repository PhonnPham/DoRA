"""Render a standalone Vietnamese IMRaD report from measured commonsense results."""

from base64 import b64encode
from html import escape

from .cases import INPUTS, TASKS


STATUS = {
    "measured": "Đủ cấu hình",
    "adjusted_comparison": "Lượt điều chỉnh",
    "source_only": "Số liệu dẫn lại",
    "not_run": "Chưa có số tự đo",
}
TASK_NAMES = ("BoolQ", "PIQA", "SIQA", "HellaSwag", "WinoGrande", "ARC-e", "ARC-c", "OBQA")
STYLE = """
body { max-width: 78rem; margin: auto; padding: 2rem 5vw; font: 16px/1.6 system-ui, sans-serif;
       background: #f7f8fb; color: #172741; }
h1, h2 { line-height: 1.2; }
h2 { margin-top: 2.2rem; }
.table { overflow-x: auto; border: 1px solid #d9e1ec; border-radius: .5rem; }
table { border-collapse: collapse; width: 100%; background: white; }
th, td { border-bottom: 1px solid #d9e1ec; padding: .55rem .75rem; text-align: left; }
thead { background: #e9eef6; }
td { white-space: nowrap; }
figure { margin: 1rem 0; }
img { max-width: 100%; height: auto; }
a { color: #174d9e; }
summary { cursor: pointer; }
@media print { body { background: white; padding: 0; font-size: 10pt; }
  th, td { padding: .2rem; white-space: normal; } tr, figure { break-inside: avoid; } }
"""


def number(value):
    return "—" if value is None else f"{value:.2f}".replace(".", ",")


def table(headers, rows):
    titles = "".join(f'<th scope="col">{escape(title)}</th>' for title in headers)
    body = "".join("<tr>" + "".join(f"<td>{escape(str(cell))}</td>" for cell in row) + "</tr>"
                   for row in rows)
    return f'<div class="table" tabindex="0"><table><thead><tr>{titles}</tr></thead><tbody>{body}</tbody></table></div>'


def comparison_table(rows):
    columns = [(key, title) for key, title in zip(TASKS, TASK_NAMES, strict=True)
               if any(row.get(key) is not None for row in rows)]
    columns.append(("average", "TB accuracy (%)"))
    if any(row.get("gpu_memory_gb") is not None for row in rows):
        columns.append(("gpu_memory_gb", "Bộ nhớ GPU (GB)"))
    columns.append(("params_pct", "Tham số học (%)"))
    configurations = []
    for row in rows:
        identity = [row["model"], row["method"], str(row["rank"] or "—"), STATUS[row["status"]]]
        if "detach_norm" in row:
            identity[1] += " có detach" if row["detach_norm"] else " không detach"
        if row.get("magnitude_modules"):
            identity[1] += f" ({row['magnitude_modules']} / {row['direction_modules']})"
        scores = [f"{number(row.get(key))} / {number(row.get('measured_' + key))}" for key, _ in columns]
        configurations.append([*identity, *scores, number(row.get("delta_average"))])
    return table(["Backbone", "Phương pháp", "Rank", "Trạng thái",
                  *(title for _, title in columns), "Δ TB (điểm %)"], configurations)


def figure(output, filename, title):
    path = output / filename
    if not path.is_file():
        return f"<p>{escape(title)} đang chờ số đo từ cấu hình tương ứng.</p>"
    svg = b64encode(path.read_bytes()).decode("ascii")
    return (f'<figure><img src="data:image/svg+xml;base64,{svg}" alt="{escape(title)}">'
            f"<figcaption>{escape(title)}</figcaption></figure>")


def discussion(tables):
    paragraphs = []
    for section, rows in tables.items():
        comparable = [row for row in rows if "delta_average" in row]
        if not comparable:
            paragraphs.append(f"<li>Bảng {section} đang chờ lượt đủ dữ liệu và giao thức để tính chênh lệch.</li>")
            continue
        largest = max(comparable, key=lambda row: abs(row["delta_average"]))
        points = number(largest["delta_average"])
        paragraphs.append(f"<li>Bảng {section} có {len(comparable)} hàng so sánh trực tiếp. "
                          f"Chênh lệch tuyệt đối lớn nhất thuộc {escape(largest['model'])}, "
                          f"{escape(largest['method'])} rank {largest['rank']}, ở mức {points} điểm phần trăm.</li>")
    measured = {row["case"]: row for rows in tables.values() for row in rows if row["status"] == "measured"}
    for model in ("llama-7b", "llama-13b"):
        full = measured.get(f"table6-{model}-full")
        qkv = measured.get(f"table6-{model}-qkv")
        if full and qkv:
            accuracy = number(qkv["measured_average"] - full["measured_average"])
            parameters = number(full["measured_params_pct"] - qkv["measured_params_pct"])
            paragraphs.append(f"<li>Trên {model}, thích nghi hướng ở Q/K/V thay đổi accuracy trung bình "
                              f"{accuracy} điểm phần trăm và giảm tỷ lệ tham số học {parameters} điểm phần trăm.</li>")
    full = measured.get("table7-llama-7b-full")
    detached = measured.get("table7-llama-7b-detach")
    if full and detached and "measured_gpu_memory_gb" in full and "measured_gpu_memory_gb" in detached:
        memory = number(detached["measured_gpu_memory_gb"] - full["measured_gpu_memory_gb"])
        accuracy = number(detached["measured_average"] - full["measured_average"])
        paragraphs.append(f"<li>Trên LLaMA-7B, detach norm thay đổi bộ nhớ cấp phát đỉnh {memory} GB "
                          f"và accuracy trung bình {accuracy} điểm phần trăm.</li>")
    return "<ul>" + "".join(paragraphs) + "</ul>"


def write_html(output, tables, runs):
    totals = [row for rows in tables.values() for row in rows if row["case"]]
    measured = sum(row["status"] == "measured" for row in totals)
    planned_cases = {row["case"] for row in totals}
    selected_counts = {run["case"] for run in runs if all(
        run["tasks"].get(task, {}).get("count") == spec["rows"]
        for task, spec in INPUTS["dataset"]["tests"].items()
    )} & planned_cases
    state = "Kết quả tái lập" if selected_counts == planned_cases else "Kết quả đang cập nhật"
    examples = f"{sum(entry['rows'] for entry in INPUTS['dataset']['tests'].values()):,}".replace(",", ".")
    comparisons = "".join(f"<section><h3>Bảng {key}</h3>{comparison_table(rows)}</section>"
                          for key, rows in tables.items())
    provenance = table(["Lượt chạy", "Nguồn và revision", "Commit mã", "Mẫu test", "Sai định dạng", "TB (%)"], [
        [run["run_id"], f"{run['config']['model_spec']['repo_id']} @ {run['config']['model_spec']['revision']}",
         run["environment"]["commit"] or "—", sum(task["count"] for task in run["tasks"].values()),
         sum(task["invalid"] for task in run["tasks"].values()), number(run["macro_accuracy"] * 100)]
        for run in runs
    ])
    document = f"""<!doctype html>
<html lang="vi">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Tái lập DoRA v6 · Suy luận thường thức</title>
<style>{STYLE}</style>
<body>
<header><h1>Tái lập DoRA v6 trên suy luận thường thức</h1>
<p>{state}. Đã chấm toàn bộ test cho {len(selected_counts)}/{len(planned_cases)} cấu hình.
Có {measured}/{len(totals)} hàng đủ điều kiện đối chiếu trực tiếp.</p></header>
<main>
<section><h2>1. Giới thiệu</h2>
<p>Nhóm đánh giá DoRA trên tám bộ suy luận thường thức, đo tác động của rank, lớp thích nghi và
phép detach norm. LoRA cung cấp mốc đối chiếu ở các cấu hình tương ứng.</p></section>
<section><h2>2. Phương pháp</h2>
<p>Thiết lập gốc dùng 170.300 mẫu train, 120 mẫu dev và {examples} mẫu test. Giao thức chấm dùng
beam search 4 nhánh, tối đa 32 token mới. Accuracy lấy trung bình số học của tám bộ, tính cả phản
hồi sai định dạng. Số cơ sở lấy từ DoRA v6. <a href="https://arxiv.org/html/2402.09353v6">Bài báo gốc</a></p>
<p>Mỗi lượt lưu revision checkpoint, commit mã và dự đoán theo ID. Chênh lệch tính bằng điểm phần
trăm khi lượt chạy dùng đủ tập test, giao thức chấm và cấu hình huấn luyện của bài.</p></section>
<section><h2>3. Kết quả</h2>
<p>Mỗi cặp số trong bảng hiển thị mốc bài báo rồi đến số nhóm tự đo.</p>
{comparisons}
{figure(output, "figure5-rank.svg", "Hình 5 · Accuracy trung bình theo rank")}
{figure(output, "figure3-query.svg", "Hình 3 · Thay đổi độ lớn và hướng của Q")}
{figure(output, "figure8-qkv.svg", "Hình 8 · Thay đổi độ lớn và hướng của Q, K và V")}
<details><summary>Nguồn gốc các lượt đã chấm</summary>{provenance}</details></section>
<section><h2>4. Thảo luận</h2>
{discussion(tables)}
<p>Diễn giải từng chênh lệch cần xem cùng tỷ lệ phản hồi sai định dạng, kích thước tập chấm,
checkpoint và loại GPU đã dùng. Kết quả đo bộ nhớ phụ thuộc vào phần cứng và cách đo bộ cấp phát.</p>
</section>
</main>
</body>
</html>
"""
    (output / "report.html").write_text(document, encoding="utf-8")
