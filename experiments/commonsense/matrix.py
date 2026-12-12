"""List or run the executable cases for the paper's commonsense tables."""

import argparse
import json
from pathlib import Path
import subprocess
import sys

from .cases import CASES, TASKS
from .prepare_data import REPO_ROOT


REFERENCE = json.loads(Path(__file__).with_name("paper_reference.json").read_bytes())
MODULE = "experiments.commonsense"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--table", nargs="+", choices=tuple(REFERENCE["tables"]))
    parser.add_argument("--case", nargs="+", choices=CASES)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--runs-dir", type=Path, default=REPO_ROOT / "runs/commonsense")
    parser.add_argument("--data-dir", type=Path, default=REPO_ROOT / "runs/commonsense/data")
    parser.add_argument("--device", choices=("cpu", "cuda", "mps"), default="cuda")
    args = parser.parse_args()
    tables = args.table or REFERENCE["tables"]
    rows = [row for table in tables for row in REFERENCE["tables"][table]]
    cases = args.case or [case for case in dict.fromkeys(row["case"] for row in rows) if case]
    for case in cases:
        config = CASES[case]
        print(f"{case}\t{config['scope']}\t{config['model_spec']['repo_id']}", flush=True)
    if not args.case:
        for row in rows:
            if not row["case"]:
                print(f"{row['model']} / {row['method']}\t{row['source_kind']}", flush=True)
    if not args.execute:
        return
    for case in cases:
        directory = args.runs_dir.resolve() / case
        common = ["--run-dir", str(directory), "--data-dir", str(args.data_dir.resolve()),
                  "--device", args.device]
        metadata = directory / "run.json"
        if not metadata.exists():
            train = [sys.executable, "-m", f"{MODULE}.train", "--case", case, *common]
            subprocess.run(train, cwd=REPO_ROOT, check=True)
        record = json.loads(metadata.read_bytes())
        if record["status"] != "trained" or record["config"] != CASES[case]:
            raise ValueError(f"{directory} is unfinished or uses a different case. Choose another --runs-dir.")
        report_path = directory / "test" / "evaluation.json"
        pilot = CASES[case]["scope"] == "pilot"
        protocol = {"limit_per_task": 4, "beams": 1, "max_new_tokens": 16, "batch_size": 2} if pilot else {
            "limit_per_task": None, "beams": 4, "max_new_tokens": 32, "batch_size": 1,
        }
        if report_path.exists():
            report = json.loads(report_path.read_bytes())
            if (report["status"] != "complete" or set(report["tasks"]) != set(TASKS)
                    or any(report["protocol"][key] != value for key, value in protocol.items())):
                raise ValueError(f"{directory / 'test'} has an incomplete or different protocol.")
            continue
        evaluate = [sys.executable, "-m", f"{MODULE}.evaluate", *common]
        if pilot or case in ("table1-llama2-7b-lora-r32", "table1-llama2-7b-dora-r32"):
            evaluate.append("--measure-weights")
        if pilot:
            evaluate += ["--limit", "4", "--beams", "1", "--max-new-tokens", "16", "--batch-size", "2"]
        subprocess.run(evaluate, cwd=REPO_ROOT, check=True)


if __name__ == "__main__":
    main()
