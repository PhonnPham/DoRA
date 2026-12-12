"""Reference prompts, immutable split, and the eight response parsers."""

import json
import random
import re
from pathlib import Path

from .cases import INPUTS, TASKS
from .prepare_data import get_records


LABEL_PATTERNS = {
    "boolq": r"true|false",
    "piqa": r"solution1|solution2",
    "siqa": r"answer[1-5]",
    "hellaswag": r"ending[1-4]",
    "winogrande": r"option[1-2]",
    "arc_e": r"answer[1-5]",
    "arc_c": r"answer[1-5]",
    "obqa": r"answer[1-5]",
}
LABEL_PATTERNS["mixed"] = "|".join(dict.fromkeys(LABEL_PATTERNS.values()))


def answer_from_response(task, response):
    match = re.search(LABEL_PATTERNS[task], response.strip())
    return match.group() if match else None


def instruction_prompt(row, *, training=False):
    intro = "Below is an instruction that describes a task"
    context = row["input"]
    if context:
        intro += ", paired with an input that provides further context"
    trailing_spaces = "  " if training and not context else (" " if training or not context else "")
    prompt = (
        f"{intro}. Write a response that appropriately completes the request.{trailing_spaces}"
        f"\n\n                ### Instruction:\n                {row['instruction']}"
    )
    if context:
        separator = "\n                \n" if training else "\n\n"
        prompt += f"{separator}                ### Input:\n                {context}"
    separator = "\n                \n" if training and context else "\n\n"
    prompt += f"{separator}                ### Response:\n                "
    return prompt + row["output"] if training else prompt


def training_batch(tokenizer, rows, max_length, *, train_on_inputs=True, preserve_answer=False):
    encoded = []
    for row in rows:
        prompt = instruction_prompt(row, training=True)
        if train_on_inputs and not preserve_answer:
            ids = tokenizer(prompt, truncation=True, max_length=max_length)["input_ids"]
            prompt_length = 0
        else:
            prefix = instruction_prompt({**row, "output": ""}, training=True)
            prefix_ids = tokenizer(prefix, truncation=False, max_length=None)["input_ids"]
            ids = tokenizer(prompt, truncation=False, max_length=None)["input_ids"]
            prompt_length = 0
            for prefix_id, full_id in zip(prefix_ids, ids):
                if prefix_id != full_id:
                    break
                prompt_length += 1
            if prompt_length == len(ids) or len(ids) - prompt_length >= max_length:
                raise ValueError("The answer must leave room for at least one preceding token")
            if len(ids) > max_length:
                prompt_length -= len(ids) - max_length
                ids = ids[-max_length:]
            if train_on_inputs:
                prompt_length = 0
        if tokenizer.eos_token_id is not None and len(ids) < max_length and ids[-1] != tokenizer.eos_token_id:
            ids.append(tokenizer.eos_token_id)
        encoded.append((ids, prompt_length))

    width = ((max(len(ids) for ids, _ in encoded) + 7) // 8) * 8
    batch = {"input_ids": [], "attention_mask": [], "labels": []}
    for ids, prompt_length in encoded:
        padding = width - len(ids)
        batch["input_ids"].append([tokenizer.pad_token_id] * padding + ids)
        batch["attention_mask"].append([0] * padding + [1] * len(ids))
        batch["labels"].append([-100] * (padding + prompt_length) + ids[prompt_length:])
    return batch


class CommonsenseData:
    def __init__(self, directory):
        self.directory = Path(directory)
        self.spec = INPUTS["dataset"]
        self.source = f"{self.spec['source']}/{self.spec['revision']}"
        self.index = json.loads((self.directory / "splits.json").read_bytes())
        if self.index["dataset_revision"] != self.spec["revision"]:
            raise ValueError("Dataset revision changed. Run prepare_data.py again.")

    def _records(self, spec):
        return get_records(self.directory / "original", self.source, spec, offline=True)

    def training(self, train_limit=None, dev_limit=None):
        rows = self._records(self.spec["train"])
        train = [rows[index] for index in self.index["train_indices"][:train_limit]]
        dev = [rows[index] for index in self.index["dev_indices"][:dev_limit]]
        return train, dev

    def evaluation(self, split, tasks, limit, seed):
        if split == "dev":
            rows = self._records(self.spec["train"])
            indices = self.index["dev_indices"][:limit]
            yield "mixed", [(f"commonsense_170k:{index}", rows[index]) for index in indices]
            return

        for task in tasks or TASKS:
            rows = self._records(self.spec["tests"][task])
            indices = range(len(rows))
            if limit is not None and limit < len(rows):
                indices = sorted(random.Random(f"{seed}:{task}").sample(indices, limit))
            yield task, [(f"{task}:{index}", rows[index]) for index in indices]
