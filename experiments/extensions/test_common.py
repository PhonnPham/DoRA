"""Pure-Python unit tests for Drive-safe checkpointing and resume helpers."""

import json
import sys
import tempfile
import unittest
from pathlib import Path

EXT_ROOT = Path(__file__).resolve().parent
if str(EXT_ROOT) not in sys.path:
    sys.path.insert(0, str(EXT_ROOT))

from common import (  # noqa: E402
    append_jsonl_durable,
    atomic_write_json,
    find_latest_checkpoint,
    load_done_ids,
    prune_old_checkpoints,
    resolve_run_dir,
)


class CommonCheckpointTest(unittest.TestCase):
    def test_resolve_checkpoint_find_and_prune(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = resolve_run_dir("qdora_orcamath", "demo_run", drive_root=tmp)
            ckpt_root = run_dir / "checkpoints"
            self.assertIsNone(find_latest_checkpoint(ckpt_root))

            for step in (50, 100, 150, 200):
                (ckpt_root / f"checkpoint-{step}").mkdir()
            (ckpt_root / "ignore_me").mkdir()

            latest = find_latest_checkpoint(ckpt_root)
            self.assertIsNotNone(latest)
            self.assertEqual(latest.name, "checkpoint-200")

            prune_old_checkpoints(ckpt_root, keep_last=2)
            remaining = sorted(p.name for p in ckpt_root.iterdir())
            self.assertEqual(remaining, ["checkpoint-150", "checkpoint-200", "ignore_me"])

    def test_atomic_json_and_truncated_jsonl_recovery(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            metrics_path = tmp_path / "metrics.json"
            atomic_write_json(metrics_path, {"exact_match": 0.42, "step": 100})
            self.assertEqual(json.loads(metrics_path.read_text(encoding="utf-8"))["step"], 100)
            self.assertFalse(metrics_path.with_suffix(".json.tmp").exists())

            jsonl_path = tmp_path / "preds.jsonl"
            append_jsonl_durable(jsonl_path, {"id": 0, "correct": True})
            append_jsonl_durable(jsonl_path, {"id": 1, "correct": False})
            # Simulate sudden Colab disconnect leaving a half-written trailing line.
            with jsonl_path.open("a", encoding="utf-8") as handle:
                handle.write('{"id": 2, "corru')

            done = load_done_ids(jsonl_path, id_key="id")
            self.assertEqual(done, {"0", "1"})


if __name__ == "__main__":
    unittest.main()
