"""Pure-Python unit tests for demos/extensions/app.py replay and error-handling helpers."""

import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

DEMO_DIR = Path(__file__).resolve().parent
APP_PATH = DEMO_DIR / "app.py"

_SPEC = importlib.util.spec_from_file_location("extensions_demo_app", APP_PATH)
assert _SPEC is not None and _SPEC.loader is not None
demo_app = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(demo_app)


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")


class ExtensionDemoStoreTest(unittest.TestCase):
    def _make_roots(self, tmp: str) -> tuple[Path, Path, Path]:
        root_main = Path(tmp) / "DoRA_extensions_v2"
        root_sdxl = Path(tmp) / "DoRA_sdxl_te"
        root_orca = Path(tmp) / "DoRA_orcamath_opt"

        for method in ("lora", "dora"):
            sdir = root_sdxl / "sdxl_dreambooth" / f"lego_{method}_res1024_r8_te_s42"
            _write_json(sdir / "config.json", {"preset": "lego", "method": method, "resolution": 1024, "rank": 8, "train_text_encoder": True, "seed": 42})
            _write_json(sdir / "metrics.json", {"preset": "lego", "method": method, "resolution": 1024, "rank": 8, "train_text_encoder": True, "peak_vram_gb": 17.5, "elapsed_sec": 3200.0})
            (sdir / "samples").mkdir(parents=True, exist_ok=True)
            (sdir / "samples" / "seed_0.png").write_bytes(b"PNG0")
            (sdir / "samples" / "seed_3.png").write_bytes(b"PNG3")

        for mode, acc in (("zero_shot", 0.448), ("five_shot", 0.554), ("qlora", 0.628), ("qdora", 0.624)):
            odir = root_orca / "qdora_orcamath" / f"Qwen2.5-3B_{mode}_opt"
            _write_json(odir / "config.json", {"mode": mode, "model_name": "Qwen/Qwen2.5-3B", "train_size": 25000, "eval_size": 500})
            _write_json(odir / "metrics.json", {"mode": mode, "model_name": "Qwen/Qwen2.5-3B", "train_size": 25000, "eval_size": 500, "correct": int(round(acc * 500)), "exact_match": acc, "peak_vram_gb": 8.0, "elapsed_sec": 1200.0})
        _write_jsonl(
            root_orca / "qdora_orcamath" / "Qwen2.5-3B_qlora_opt" / "eval_predictions.jsonl",
            [
                {"id": 1, "gold": "530", "pred": "20", "correct": False, "response": "wrong"},
                {"id": 2, "gold": "10", "pred": "10", "correct": True, "response": "ok"},
            ],
        )
        _write_jsonl(
            root_orca / "qdora_orcamath" / "Qwen2.5-3B_qdora_opt" / "eval_predictions.jsonl",
            [
                {"id": 1, "gold": "530", "pred": "530", "correct": True, "response": "step by step #### 530"},
                {"id": 2, "gold": "10", "pred": "5", "correct": False, "response": "wrong"},
            ],
        )

        for method, score in (("lora", 6.55), ("dora", 6.70), ("vera", 6.51), ("dvora", 6.63)):
            ddir = root_main / "dvora_mtbench" / f"Qwen2.5-3B_{method}_n10000_s42"
            _write_json(ddir / "config.json", {"method": method, "model_name": "Qwen/Qwen2.5-3B", "num_samples": 10000, "rank": 64, "seed": 42})
            _write_json(ddir / "metrics.json", {"method": method, "num_samples": 10000, "trainable_pct": 0.075, "peak_vram_gb": 14.0, "elapsed_sec": 800.0})
            _write_json(ddir / "mtbench_summary.json", {"method": method, "model_name": "Qwen/Qwen2.5-3B", "num_samples": 10000, "avg_mtbench_score": score, "num_scored_questions": 60})
            _write_jsonl(ddir / "mtbench_answers.jsonl", [{"question_id": 24, "category": "roleplay", "turns": ["Q1"], "responses": [f"Ans {method}"]}])
            _write_jsonl(ddir / "mtbench_judgments_hf_local.jsonl", [{"question_id": 24, "score": score, "reviews": [f"Rev {method}"]}])

        return root_main, root_sdxl, root_orca

    def test_store_indexing_filtering_and_cli_check_only(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root_main, root_sdxl, root_orca = self._make_roots(tmp)
            store = demo_app.ExtensionDemoStore(drive_root=root_main, sdxl_root=root_sdxl, orca_root=root_orca)

            labels = store.list_sdxl_labels()
            self.assertEqual(len(labels), 1)
            self.assertEqual(store.get_sdxl_seeds(labels[0]), [0, 3])
            l_img, d_img, info = store.get_sdxl_replay(labels[0], 3)
            self.assertTrue(l_img and l_img.endswith("seed_3.png"))
            self.assertTrue(d_img and d_img.endswith("seed_3.png"))
            self.assertIn("lego", info)

            self.assertEqual(store.filter_orca_ids("Chỉ QDoRA đúng"), ["1"])
            self.assertEqual(store.filter_orca_ids("Chỉ QLoRA đúng"), ["2"])
            self.assertIn("530", store.get_orca_problem_view("1"))
            self.assertNotIn("gradient(", demo_app.MINIMAL_CSS.lower())
            self.assertNotIn(".gradio-container *", demo_app.MINIMAL_CSS)
            self.assertIn("input[type=\"checkbox\"]:checked", demo_app.MINIMAL_CSS)

            self.assertEqual(store.dvora_sizes, [10000])
            self.assertEqual(store.list_mtbench_question_ids(10000), ["24"])
            mt_view = store.get_mtbench_question_view(10000, "24")
            self.assertIn("DVoRA", mt_view)
            self.assertIn("Ans dvora", mt_view)

            # Live handlers fail gracefully without GPU/torch rather than crashing.
            _, _, sdxl_msg = demo_app.infer_sdxl_pair(store, labels[0], "a lego set", 0, 20)
            self.assertTrue("GPU" in sdxl_msg or "torch" in sdxl_msg)
            orca_msg = demo_app.infer_orcamath_pair(store, "1+1?", 128)
            self.assertTrue("GPU" in orca_msg or "torch" in orca_msg)
            dvora_msg = demo_app.infer_dvora_compare(store, 10000, ["dvora"], "Hi", 128)
            self.assertTrue("GPU" in dvora_msg or "torch" in dvora_msg)

            subprocess.run(
                [
                    sys.executable,
                    str(APP_PATH),
                    "--check_only",
                    "--drive_root",
                    str(root_main),
                    "--sdxl_root",
                    str(root_sdxl),
                    "--orca_root",
                    str(root_orca),
                ],
                check=True,
            )


if __name__ == "__main__":
    unittest.main()
