"""Pure-Python unit tests for extension result aggregation and Markdown reporting."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

EXT_ROOT = Path(__file__).resolve().parent
if str(EXT_ROOT) not in sys.path:
    sys.path.insert(0, str(EXT_ROOT))

from visualize_results import (  # noqa: E402
    build_exp1_markdown,
    build_exp2_markdown,
    build_exp3_markdown,
    build_markdown_report,
    build_settings_diff_table,
    extract_mtbench_qualitative_examples,
    extract_orcamath_case_studies,
    load_dvora_runs,
    load_orcamath_runs,
    load_sdxl_runs,
)


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")


class VisualizeResultsTest(unittest.TestCase):
    def _build_synthetic_tree(self, tmp: str) -> tuple[Path, Path]:
        root_main = Path(tmp) / "DoRA_extensions_v2"
        root_sdxl = Path(tmp) / "DoRA_sdxl_te"

        for sz, bonus in ((1000, 0.0), (10000, 0.5)):
            for method, base_score, pct in (
                ("lora", 5.2, 2.31),
                ("dora", 5.6, 2.33),
                ("vera", 4.6, 0.02),
                ("dvora", 5.3, 0.04),
            ):
                rdir = root_main / "dvora_mtbench" / f"Qwen2.5-3B_{method}_n{sz}_s42"
                _write_json(rdir / "config.json", {"method": method, "model_name": "Qwen/Qwen2.5-3B", "num_samples": sz})
                _write_json(
                    rdir / "metrics.json",
                    {"method": method, "num_samples": sz, "trainable_pct": pct, "peak_vram_gb": 12.1, "elapsed_sec": 300.0},
                )
                _write_json(
                    rdir / "mtbench_summary.json",
                    {
                        "method": method,
                        "model_name": "Qwen/Qwen2.5-3B",
                        "num_samples": sz,
                        "avg_mtbench_score": base_score + bonus,
                        "num_scored_questions": 80,
                        "judge_backend": "hf_local",
                        "judge_model": "Qwen/Qwen2.5-7B-Instruct",
                    },
                )
                if sz == 10000 and method in ("vera", "dvora"):
                    _write_jsonl(
                        rdir / "mtbench_answers.jsonl",
                        [
                            {
                                "question_id": 24,
                                "category": "roleplay",
                                "turns": ["As a superhero, explain your origin story."],
                                "responses": ["Vague story" if method == "vera" else "Detailed structured story"],
                            },
                            {
                                "question_id": 1,
                                "category": "writing",
                                "turns": ["Write an essay."],
                                "responses": ["Short" if method == "vera" else "Clear"],
                            },
                        ],
                    )
                    _write_jsonl(
                        rdir / "mtbench_judgments_hf_local.jsonl",
                        [
                            {"question_id": 24, "score": 5.0 if method == "vera" else 8.0, "reviews": ["Good structure"]},
                            {"question_id": 1, "score": 6.0 if method == "vera" else 6.5, "reviews": ["Okay"]},
                        ],
                    )

        for mode, acc in (("zero_shot", 0.348), ("five_shot", 0.39), ("qlora", 0.45), ("qdora", 0.54)):
            odir = root_main / "qdora_orcamath" / f"Qwen2.5-3B_{mode}_n25000_s42"
            _write_json(odir / "config.json", {"mode": mode, "model_name": "Qwen/Qwen2.5-3B", "train_size": 25000, "eval_size": 500})
            _write_json(
                odir / "metrics.json",
                {"mode": mode, "model_name": "Qwen/Qwen2.5-3B", "train_size": 25000, "eval_size": 500, "correct": int(acc * 500), "exact_match": acc, "peak_vram_gb": 7.5, "elapsed_sec": 900.0},
            )
        _write_jsonl(
            root_main / "qdora_orcamath" / "Qwen2.5-3B_qlora_n25000_s42" / "eval_predictions.jsonl",
            [
                {"id": 0, "gold": "12", "pred": "10", "correct": False, "response": "#### 10"},
                {"id": 1, "gold": "5", "pred": "5", "correct": True, "response": "#### 5"},
            ],
        )
        _write_jsonl(
            root_main / "qdora_orcamath" / "Qwen2.5-3B_qdora_n25000_s42" / "eval_predictions.jsonl",
            [
                {"id": 0, "gold": "12", "pred": "12", "correct": True, "response": "#### 12"},
                {"id": 1, "gold": "5", "pred": "5", "correct": True, "response": "#### 5"},
            ],
        )

        for method in ("lora", "dora"):
            sdir = root_sdxl / "sdxl_dreambooth" / f"3d_icon_{method}_res1024_r8_te_s42"
            _write_json(sdir / "config.json", {"preset": "3d_icon", "method": method, "resolution": 1024, "rank": 8, "train_text_encoder": True, "grad_accum": 4, "max_train_steps": 500, "seed": 42})
            _write_json(sdir / "metrics.json", {"preset": "3d_icon", "method": method, "resolution": 1024, "rank": 8, "train_text_encoder": True, "grad_accum": 4, "max_train_steps": 500, "peak_vram_gb": 16.4, "elapsed_sec": 1200.0})
            (sdir / "samples").mkdir(parents=True, exist_ok=True)
            for seed in (0, 1):
                (sdir / "samples" / f"seed_{seed}.png").write_bytes(b"PNG_PLACEHOLDER")

        return root_main, root_sdxl

    def test_aggregation_deltas_and_modular_markdown(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root_main, root_sdxl = self._build_synthetic_tree(tmp)
            dvora_runs = load_dvora_runs(root_main)
            orca_runs = load_orcamath_runs(root_main)
            sdxl_runs, sdxl_pairs = load_sdxl_runs([root_sdxl, root_main])
            self.assertEqual(len(dvora_runs), 8)
            self.assertEqual(len(orca_runs), 4)
            self.assertEqual(len(sdxl_runs), 2)
            self.assertEqual(len(sdxl_pairs), 1)
            self.assertEqual(sdxl_pairs[0]["source"], "DoRA_sdxl_te")

            examples = extract_mtbench_qualitative_examples(dvora_runs)
            self.assertEqual(examples[0]["question_id"], "24")
            self.assertEqual(examples[0]["gain"], 3.0)

            cases = extract_orcamath_case_studies(orca_runs)
            self.assertEqual(cases["counts"]["both_right"], 1)
            self.assertEqual(cases["counts"]["only_qdora"], 1)
            self.assertEqual(cases["qdora_wins"][0]["id"], "0")

            settings_md = build_settings_diff_table(dvora_runs, orca_runs, sdxl_pairs)
            exp1_md = build_exp1_markdown(sdxl_pairs)
            exp2_md = build_exp2_markdown(orca_runs, cases)
            exp3_md = build_exp3_markdown(dvora_runs, examples)
            self.assertIn("TN1: SDXL DreamBooth", settings_md)
            self.assertIn("DoRA_sdxl_te", exp1_md)
            self.assertIn("+0.090", exp2_md)
            self.assertIn("+0.40", exp3_md)
            self.assertIn("+0.70", exp3_md)
            self.assertIn("Question ID `24`", exp3_md)

            report = build_markdown_report(dvora_runs, orca_runs, sdxl_pairs, examples, cases, ["exp2_fig6_orcamath.png"])
            self.assertIn("Bảng 5 bài báo gốc", report)
            self.assertIn("Hình 6 bài báo gốc", report)

    def test_cli_writes_all_modular_artifacts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root_main, root_sdxl = self._build_synthetic_tree(tmp)
            for method in ("lora", "dora"):
                v2_sdir = root_main / "sdxl_dreambooth" / f"3d_icon_{method}_res1024_r8_s42"
                _write_json(v2_sdir / "config.json", {"preset": "3d_icon", "method": method, "resolution": 1024, "rank": 8, "train_text_encoder": False, "grad_accum": 1, "max_train_steps": 800, "seed": 42})
                _write_json(v2_sdir / "metrics.json", {"preset": "3d_icon", "method": method, "resolution": 1024, "rank": 8, "train_text_encoder": False, "grad_accum": 1, "max_train_steps": 800, "peak_vram_gb": 15.0, "elapsed_sec": 1000.0})
                (v2_sdir / "samples").mkdir(parents=True, exist_ok=True)
                (v2_sdir / "samples" / "seed_0.png").write_bytes(b"PNG_PLACEHOLDER")

            root_orca = Path(tmp) / "DoRA_orcamath_opt"
            for mode, acc in (("zero_shot", 0.448), ("five_shot", 0.554), ("qlora", 0.628), ("qdora", 0.624)):
                odir = root_orca / "qdora_orcamath" / f"Qwen2.5-3B_{mode}_opt"
                _write_json(odir / "config.json", {"mode": mode, "model_name": "Qwen/Qwen2.5-3B", "train_size": 25000, "eval_size": 500})
                _write_json(
                    odir / "metrics.json",
                    {"mode": mode, "model_name": "Qwen/Qwen2.5-3B", "train_size": 25000, "eval_size": 500, "correct": int(round(acc * 500)), "exact_match": acc, "peak_vram_gb": 8.0, "elapsed_sec": 1200.0},
                )

            out_dir = root_main / "report_artifacts"
            subprocess.run(
                [
                    sys.executable,
                    str(EXT_ROOT / "visualize_results.py"),
                    "--drive_root",
                    str(root_main),
                    "--sdxl_root",
                    str(root_sdxl),
                    "--orca_root",
                    str(root_orca),
                    "--out_dir",
                    str(out_dir),
                    "--skip_plots",
                ],
                check=True,
            )
            for fname in (
                "settings_comparison.md",
                "exp1_report.md",
                "exp2_report.md",
                "exp3_report.md",
                "report_summary.md",
                "report_summary.json",
            ):
                self.assertTrue((out_dir / fname).exists(), msg=f"Missing {fname}")

            summary = json.loads((out_dir / "report_summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["orca_root"], str(root_orca))
            self.assertEqual(summary["sdxl_roots"], [str(root_sdxl)])
            self.assertEqual(len(summary["sdxl_runs"]), 2)
            self.assertTrue(all(r["source"] == "DoRA_sdxl_te" for r in summary["sdxl_runs"]))
            self.assertEqual(len(summary["dvora_runs"]), 8)
            self.assertEqual(len(summary["orca_runs"]), 4)
            by_mode = {r["mode"]: r["exact_match"] for r in summary["orca_runs"]}
            self.assertEqual(by_mode["qdora"], 0.624)


if __name__ == "__main__":
    unittest.main()
