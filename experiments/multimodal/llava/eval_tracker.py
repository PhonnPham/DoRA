"""7-benchmark evaluation tracker & submission validator for LLaVA-1.5-7B (Table 12 & Table 4).

Tracks all 7 benchmarks specified in DoRA v6 Table 12:
  - Local benchmarks:   GQA, ScienceQA (SQA), TextVQA (VQAT), POPE
  - Online submissions: VQAv2 (EvalAI #830), VizWiz (EvalAI #1911), MMBench (OpenCompass)

Allows updating individual benchmark scores or submission statuses as each finishes
on Colab, validating submission file format, and persisting a unified JSON scorecard
consumed by ``scripts/build_tables.py``.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
from pathlib import Path
from typing import Any, Dict, Optional

MULTIMODAL_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SCORECARD = MULTIMODAL_ROOT / "results" / "llava" / "table12_scorecard.json"

BENCHMARK_SPECS = {
    "vqav2": {"name": "VQAv2", "mode": "online_server", "server": "https://eval.ai/web/challenges/challenge-page/830/my-submission"},
    "gqa": {"name": "GQA", "mode": "local", "server": None},
    "vizwiz": {"name": "VizWiz", "mode": "online_server", "server": "https://eval.ai/web/challenges/challenge-page/1911/my-submission"},
    "sqa": {"name": "ScienceQA", "mode": "local", "server": None},
    "vqat": {"name": "TextVQA", "mode": "local", "server": None},
    "pope": {"name": "POPE", "mode": "local", "server": None},
    "mmbench": {"name": "MMBench", "mode": "online_server", "server": "https://opencompass.org.cn/leaderboard-multimodal"},
}


def init_empty_scorecard(method: str, checkpoint: str, provenance: str = "self-run") -> Dict[str, Any]:
    return {
        "method": method,
        "checkpoint": checkpoint,
        "provenance": provenance,
        "updated_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "benchmarks": {
            key: {
                "display_name": spec["name"],
                "eval_mode": spec["mode"],
                "server_url": spec["server"],
                "status": "not_run",  # not_run | generated_submission | submitted_pending | scored
                "score": None,
                "submission_file": None,
                "notes": "",
            }
            for key, spec in BENCHMARK_SPECS.items()
        },
        "avg": None,
        "scored_count": 0,
    }


def recompute_average(card: Dict[str, Any]) -> Dict[str, Any]:
    scores = [
        float(entry["score"])
        for entry in card["benchmarks"].values()
        if entry["score"] is not None
    ]
    card["scored_count"] = len(scores)
    card["avg"] = round(sum(scores) / len(scores), 2) if len(scores) == len(BENCHMARK_SPECS) else None
    card["partial_avg"] = round(sum(scores) / len(scores), 2) if scores else None
    card["updated_utc"] = dt.datetime.now(dt.timezone.utc).isoformat()
    return card


def update_benchmark_entry(
    scorecard_path: Path,
    *,
    method: str,
    checkpoint: str,
    benchmark: str,
    status: str,
    score: Optional[float] = None,
    submission_file: Optional[str] = None,
    notes: str = "",
    provenance: str = "self-run",
) -> Dict[str, Any]:
    if benchmark not in BENCHMARK_SPECS:
        raise ValueError(f"Unknown benchmark '{benchmark}'. Expected one of {list(BENCHMARK_SPECS)}")

    if scorecard_path.exists():
        data = json.loads(scorecard_path.read_text(encoding="utf-8"))
    else:
        data = {"runs": {}}

    run_key = f"{method}::{checkpoint}"
    card = data["runs"].get(run_key) or init_empty_scorecard(method, checkpoint, provenance=provenance)

    if submission_file:
        p = Path(submission_file)
        if not p.exists() or p.stat().st_size == 0:
            raise FileNotFoundError(f"Submission file missing or empty: {submission_file}")

    entry = card["benchmarks"][benchmark]
    entry["status"] = status
    if score is not None:
        entry["score"] = round(float(score), 2)
        entry["status"] = "scored"
    if submission_file is not None:
        entry["submission_file"] = str(submission_file)
    if notes:
        entry["notes"] = notes

    data["runs"][run_key] = recompute_average(card)
    scorecard_path.parent.mkdir(parents=True, exist_ok=True)
    scorecard_path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    return data["runs"][run_key]


def main() -> None:
    parser = argparse.ArgumentParser(description="Record & track LLaVA-1.5-7B 7-benchmark evaluation results.")
    parser.add_argument("--scorecard", type=Path, default=DEFAULT_SCORECARD)
    parser.add_argument("--method", default="DoRA", choices=["FT", "LoRA", "DoRA"])
    parser.add_argument("--checkpoint", default="llava-v1.5-7b-dora")
    parser.add_argument("--benchmark", choices=list(BENCHMARK_SPECS.keys()), required=True)
    parser.add_argument(
        "--status",
        choices=["not_run", "generated_submission", "submitted_pending", "scored"],
        default="scored",
    )
    parser.add_argument("--score", type=float, default=None)
    parser.add_argument("--submission_file", type=str, default=None)
    parser.add_argument("--provenance", choices=["self-run", "adjusted", "official-ckpt-eval"], default="self-run")
    parser.add_argument("--notes", type=str, default="")
    args = parser.parse_args()

    updated = update_benchmark_entry(
        args.scorecard,
        method=args.method,
        checkpoint=args.checkpoint,
        benchmark=args.benchmark,
        status=args.status,
        score=args.score,
        submission_file=args.submission_file,
        notes=args.notes,
        provenance=args.provenance,
    )
    print(json.dumps(updated, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
