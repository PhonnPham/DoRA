from copy import deepcopy
import tempfile
import unittest
from pathlib import Path

import torch
from torch import nn

from experiments.commonsense.adapters import attach_adapters, load_adapter, merge_adapters, save_adapter
from experiments.commonsense.cases import CASES, TASKS
from experiments.commonsense.data import answer_from_response, training_batch
from experiments.commonsense.matrix import REFERENCE
from experiments.commonsense.report import compare


class CommonsenseTest(unittest.TestCase):
    def test_reference_rows_map_to_executable_cases(self):
        self.assertEqual(tuple(REFERENCE["tables"]), ("1", "6", "7", "15"))
        self.assertEqual(len(REFERENCE["tables"]["1"]), 19)
        for rows in REFERENCE["tables"].values():
            for row in rows:
                if row["case"]:
                    self.assertIn(row["case"], CASES)
        for model in ("llama-7b", "llama-13b", "llama2-7b", "llama3-8b"):
            self.assertIn(f"table1-{model}-dora-r32", CASES)
            self.assertIn(f"table1-{model}-dora-r16", CASES)

    def test_first_match_for_all_eight_tasks(self):
        cases = (
            ("boolq", "The answer is false or true", "false"),
            ("piqa", "solution2, then solution1", "solution2"),
            ("siqa", "the correct answer is answer3", "answer3"),
            ("hellaswag", "ending4 or ending1", "ending4"),
            ("winogrande", "option1 / option2", "option1"),
            ("arc_e", "use answer5", "answer5"),
            ("arc_c", "use answer4", "answer4"),
            ("obqa", "The answer is answer2", "answer2"),
        )
        self.assertEqual({row[0] for row in cases}, set(TASKS))
        for task, text, expected in cases:
            self.assertEqual(answer_from_response(task, text), expected)
            self.assertIsNone(answer_from_response(task, "INVALID"))
        self.assertIsNone(answer_from_response("boolq", "False"))
        self.assertEqual(answer_from_response("mixed", "The answer is solution2"), "solution2")

    def test_padding_masks_loss_and_appends_eos(self):
        class Tokenizer:
            eos_token_id = 2
            pad_token_id = 0

            def __call__(self, prompt, *, truncation, max_length):
                self.prompt = prompt
                return {"input_ids": [1, 7, 8]}

        tokenizer = Tokenizer()
        result = training_batch(tokenizer, [{"instruction": "Q", "input": "Context", "output": "A"}], 16)
        self.assertIn("### Input:\n                Context", tokenizer.prompt)
        self.assertIn("### Response:\n                A", tokenizer.prompt)
        self.assertEqual(result["input_ids"], [[0, 0, 0, 0, 1, 7, 8, 2]])
        self.assertEqual(result["attention_mask"], [[0, 0, 0, 0, 1, 1, 1, 1]])
        self.assertEqual(result["labels"], [[-100, -100, -100, -100, 1, 7, 8, 2]])

    def test_answer_loss_keeps_the_same_focus_inputs_at_the_cutoff(self):
        class Tokenizer:
            eos_token_id = 2
            pad_token_id = 0

            def __call__(self, prompt, *, truncation, max_length):
                ids = [1, 3, 4, 5, 6, 7]
                if prompt.endswith("answer"):
                    ids = [1, 3, 4, 5, 6, 8, 9]
                return {"input_ids": ids}

        rows = [{"instruction": "Q", "input": "", "output": "answer"}]
        kwargs = {"preserve_answer": True}
        full = training_batch(Tokenizer(), rows, 4, **kwargs)
        answer = training_batch(Tokenizer(), rows, 4, train_on_inputs=False, **kwargs)
        self.assertEqual(full["input_ids"], answer["input_ids"])
        self.assertEqual(answer["input_ids"], [[0, 0, 0, 0, 5, 6, 8, 9]])
        self.assertEqual(answer["labels"], [[-100, -100, -100, -100, -100, -100, 8, 9]])

    def test_checkpoint_and_merge_for_both_methods(self):
        for method in ("dora", "lora"):
            with self.subTest(method=method), tempfile.TemporaryDirectory() as folder:
                torch.manual_seed(23)
                model = nn.Sequential(nn.ModuleDict({"q_proj": nn.Linear(5, 3)}))
                other = deepcopy(model)
                layer = model[0]["q_proj"]
                base_before = layer.weight.detach().clone()
                inputs = torch.randn(2, 3, 5)
                initial = layer(inputs)
                config = {"method": method, "rank": 2, "alpha": 4, "dropout": 0.0,
                          "detach_norm": True, "target_modules": ["q_proj"], "magnitude_only_modules": []}
                attach_adapters(model, config)
                torch.testing.assert_close(model[0]["q_proj"](inputs), initial)
                optimizer = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=0.1)
                model[0]["q_proj"](inputs).square().mean().backward()
                optimizer.step()
                torch.testing.assert_close(layer.weight, base_before)
                expected = model[0]["q_proj"](inputs)
                self.assertFalse(torch.allclose(initial, expected))
                path = Path(folder) / "adapter.safetensors"
                save_adapter(model, path)
                adapters = attach_adapters(other, config)
                load_adapter(other, path)
                torch.testing.assert_close(other[0]["q_proj"](inputs), expected)
                deltas = merge_adapters(other.eval(), adapters, measure=True)
                torch.testing.assert_close(other[0]["q_proj"](inputs), expected)
                self.assertGreater(deltas[0]["delta_m"], 0)
                self.assertGreater(deltas[0]["delta_d"], 0)

    def test_report_does_not_present_pilot_as_a_reproduction(self):
        row = REFERENCE["tables"]["1"][-1]
        evaluation = {"scope": "pilot", "run_id": "demo", "split": "test",
                      "tasks": {"boolq": {"count": 1, "accuracy": 1.0}},
                      "protocol": {"limit_per_task": 1}, "macro_accuracy": 1.0,
                      "peak_cuda_allocated_bytes": None, "trainable_parameters": 10, "total_parameters": 100}
        result = compare(row, evaluation)
        self.assertEqual(result["status"], "adjusted_comparison")
        self.assertEqual(result["measured_boolq"], 100)
        self.assertNotIn("delta_boolq", result)
        self.assertEqual(compare(row, None)["status"], "not_run")
