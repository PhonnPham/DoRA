"""Notebook Python để chấm adapter DoRA công bố trên bốn bộ Commonsense."""

# %% Thư viện và các bộ kiểm thử
import argparse
import os
from pathlib import Path
import subprocess
import sys


REPO = Path(__file__).resolve().parents[2]
BENCHMARKS = ("boolq", "piqa", "arc_c", "hellaswag")


# %% Các bước đánh giá
def main():
    # 1. Chọn model, rank và bộ câu hỏi.
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("llama2-7b", "llama3-8b"), required=True)
    parser.add_argument("--rank", type=int, choices=(16, 32), default=16)
    parser.add_argument("--tasks", nargs="+", choices=BENCHMARKS, default=BENCHMARKS)
    parser.add_argument("--smoke", action="store_true", help="Chỉ chấm thử 20 câu mỗi bộ")
    parser.add_argument("--verified-mirror", action="store_true", help="Dùng bản sao base model có checksum xác minh")
    args = parser.parse_args()

    folder = "reproduction" if args.rank == 16 else "reproduction_r32"
    scope = "smoke" if args.smoke else "test"
    output = REPO / "runs/commonsense/study" / folder / args.model / scope
    environment = os.environ.copy()
    if args.verified_mirror:
        environment["DORA_STUDY_BASE_SOURCE"] = "verified-mirror"

    # 2. Tải và kiểm tra checksum của các split.
    subprocess.run([sys.executable, "-m", "experiments.commonsense.prepare_data"],
                   cwd=REPO, env=environment, check=True)

    # 3. Nạp adapter và chấm bằng FP16 trên hai GPU.
    command = [sys.executable, "-m", "experiments.commonsense.study_eval",
               "--experiment", "reproduction", "--model", args.model, "--rank", str(args.rank),
               "--precision", "fp16", "--placement", "balanced", "--batch-size", "4",
               "--output", str(output), "--tasks", *args.tasks]
    if args.smoke:
        command.extend(["--smoke", "20"])
    subprocess.run(command, cwd=REPO, env=environment, check=True)

    # 4. Xem điểm và đáp án đã lưu để đối soát.
    print(output / "metrics.json")
    print(output / "predictions")

# %% Chạy toàn bộ
if __name__ == "__main__":
    main()
