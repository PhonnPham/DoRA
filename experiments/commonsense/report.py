"""Build auditable paper comparison tables and plots from completed runs."""

import argparse
import csv
import json
from pathlib import Path
import re

from .cases import INPUTS, TASKS
from .matrix import REFERENCE
from .prepare_data import REPO_ROOT
from .report_html import write_html


def save_csv(path, rows):
    if not rows:
        return
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def full_protocol(run):
    protocol = run["protocol"]
    return (protocol["limit_per_task"] is None and protocol["beams"] == 4
            and protocol["max_new_tokens"] == 32 and protocol["batch_size"] == 1
            and all(run["tasks"].get(task, {}).get("count") == spec["rows"]
                    for task, spec in INPUTS["dataset"]["tests"].items()))


def compare(reference, run):
    row = {**reference, "status": "source_only" if not reference["case"] else "not_run"}
    if not run:
        return row
    comparable = full_protocol(run) and run["scope"] == "paper"
    row.update(status="measured" if comparable else "adjusted_comparison",
               run_id=run["run_id"], measured_split=run["split"])
    metrics = {task: run["tasks"][task]["accuracy"] * 100 for task in TASKS if task in run["tasks"]}
    metrics["average"] = run["macro_accuracy"] * 100
    if run["peak_cuda_allocated_bytes"] is not None:
        metrics["gpu_memory_gb"] = run["peak_cuda_allocated_bytes"] / 1e9
    metrics["params_pct"] = 100 * run["trainable_parameters"] / run["total_parameters"]
    for key, value in metrics.items():
        row[f"measured_{key}"] = value
        if comparable and reference.get(key) is not None:
            row[f"delta_{key}"] = value - reference[key]
    return row


def test_reports(run_dir):
    reports = []
    for path in sorted(run_dir.glob("*/test/evaluation.json")):
        report = json.loads(path.read_bytes())
        if report["status"] == "complete" and report["split"] == "test":
            report.update(run_id=path.parents[1].name, report_directory=path.parent)
            reports.append(report)
    return reports


def plot_rank(output, rows):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    fig, axis = plt.subplots(figsize=(7, 4.4))
    for method, color in (("LoRA", "#38628a"), ("DoRA", "#087c5f")):
        group = sorted((row for row in rows if row["method"] == method), key=lambda row: row["rank"])
        axis.plot([row["rank"] for row in group], [row["average"] for row in group],
                  marker="o", linestyle="--", color=color, label=f"{method} · DoRA v6")
        measured = [row for row in group if row["status"] == "measured"]
        if measured:
            axis.plot([row["rank"] for row in measured], [row["measured_average"] for row in measured],
                      marker="s", color=color, label=f"{method} · measured")
    axis.set_xscale("log", base=2)
    axis.set_xticks([4, 8, 16, 32, 64], labels=["4", "8", "16", "32", "64"])
    axis.set(xlabel="Rank", ylabel="Macro accuracy across eight tasks (%)",
             title="LLaMA-7B commonsense · Figure 5 reference")
    axis.grid(axis="y", alpha=0.25)
    axis.legend()
    fig.tight_layout()
    fig.savefig(output / "figure5-rank.svg")
    plt.close(fig)


def weight_plots(output, runs):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    rows = []
    for run in runs:
        path = run["report_directory"] / "weight_deltas.json"
        if path.exists():
            for value in json.loads(path.read_bytes()):
                match = re.search(r"\.layers\.(\d+)\.", value["module"])
                rows.append({"case": run["case"], "run_id": run["run_id"], "scope": run["scope"],
                             "model": run["config"]["model"], "method": run["config"]["method"],
                             "layer": int(match.group(1)) if match else None, **value})
    save_csv(output / "weight_deltas.csv", rows)
    groups = {
        "paper": [r for r in rows if r["scope"] in ("paper", "baseline-comparison")
                  and r["case"] in ("table1-llama2-7b-dora-r32", "table1-llama2-7b-lora-r32")],
        "pilot": [r for r in rows if r["case"] in ("pilot-dora", "pilot-lora")],
    }
    for tag, group in groups.items():
        group = [row for row in group if row["layer"] is not None]
        if not group:
            continue
        layouts = [("pilot-weight-deltas.svg", ("q_proj", "k_proj", "v_proj"))] if tag == "pilot" else [
            ("figure3-query.svg", ("q_proj",)), ("figure8-qkv.svg", ("q_proj", "k_proj", "v_proj"))
        ]
        for name, projections in layouts:
            fig, axes = plt.subplots(len(projections), 2, figsize=(9, 2.6 * len(projections)), squeeze=False)
            for projection, pair in zip(projections, axes, strict=True):
                for key, axis in zip(("delta_m", "delta_d"), pair, strict=True):
                    for run_id in sorted({row["run_id"] for row in group}):
                        values = sorted((row for row in group if row["run_id"] == run_id
                                         and row["projection"] == projection), key=lambda row: row["layer"])
                        if values:
                            axis.plot([row["layer"] for row in values], [row[key] for row in values],
                                      label=run_id)
                    axis.set(xlabel="Transformer layer", ylabel=key, title=projection)
                    axis.grid(alpha=0.25)
            axes[0][0].legend(fontsize="small")
            title = "SmolLM2 CPU pilot" if tag == "pilot" else "LLaMA2-7B experiments"
            fig.suptitle(title + " · merged weights relative to frozen backbone")
            fig.tight_layout()
            fig.savefig(output / name)
            plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-dir", type=Path, default=REPO_ROOT / "runs/commonsense")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--html", action="store_true", help="Write an offline IMRaD report")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    runs = test_reports(args.runs_dir)
    by_case = {}
    for run in runs:
        if run["case"] not in by_case or (full_protocol(run) and run["scope"] == "paper"):
            by_case[run["case"]] = run
    tables = {}
    for table, references in REFERENCE["tables"].items():
        compared = [compare(row, by_case.get(row["case"])) for row in references]
        tables[table] = compared
        save_csv(args.output / f"table{table}.csv", compared)
        if table == "15":
            plot_rank(args.output, compared)

    run_scores = []
    for run in runs:
        for task, metrics in run["tasks"].items():
            run_scores.append({
                "case": run["case"], "run_id": run["run_id"], "scope": run["scope"],
                "model": run["config"]["model_spec"]["repo_id"],
                "revision": run["config"]["model_spec"]["revision"], "rank": run["config"]["rank"],
                "dataset_revision": run["dataset_revision"], "checkpoint_sha256": run["checkpoint_sha256"],
                "commit": run["environment"]["commit"], "task": task, **metrics,
            })
    save_csv(args.output / "run_scores.csv", run_scores)
    weight_plots(args.output, runs)
    if args.html:
        write_html(args.output, tables, runs)
    print(f"Reports: {args.output} ({len(runs)} completed test runs)", flush=True)


if __name__ == "__main__":
    main()
