"""Verify the pinned Commonsense inputs and reproduce the reference dev split."""

import argparse
import hashlib
import json
import shutil
import tempfile
from pathlib import Path
from urllib.request import urlopen

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[2]
FIELDS = ("instruction", "input", "output", "answer")


def sha256(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def get_records(cache, source, spec, *, offline):
    path = cache / spec["path"]
    expected_hash = spec["sha256"]
    if not path.is_file() or sha256(path) != expected_hash:
        if offline:
            raise ValueError(f"Missing or invalid cached data: {path}")

        path.parent.mkdir(parents=True, exist_ok=True)
        download = tempfile.NamedTemporaryFile(dir=path.parent, delete=False)
        pending = Path(download.name)
        try:
            with download, urlopen(f"{source}/{spec['path']}", timeout=60) as response:
                shutil.copyfileobj(response, download)
            if sha256(pending) != expected_hash:
                raise ValueError(f"SHA-256 mismatch for {spec['path']}")
            pending.replace(path)
        finally:
            pending.unlink(missing_ok=True)

    records = json.loads(path.read_bytes())
    if not isinstance(records, list) or len(records) != spec["rows"]:
        raise ValueError(f"Unexpected sample count for {path}")
    for index, row in enumerate(records):
        if not isinstance(row, dict) or any(not isinstance(row.get(key), str) for key in FIELDS):
            raise ValueError(f"Unexpected schema in {path} at row {index}")
    return records


def prompt_key(row):
    return tuple(" ".join(row[field].casefold().split()) for field in ("instruction", "input"))


def prepare(data_dir, *, offline):
    inputs = json.loads(Path(__file__).with_name("inputs.json").read_bytes())
    dataset = inputs["dataset"]
    run = inputs["first_run"]
    source = f"{dataset['source']}/{dataset['revision']}"
    cache = data_dir / "original"
    source_rows = get_records(cache, source, dataset["train"], offline=offline)

    # The reference uses datasets.train_test_split: the dev indices come first.
    permutation = np.random.default_rng(run["dev_seed"]).permutation(len(source_rows))
    dev = permutation[:run["dev_size"]].tolist()
    train = permutation[run["dev_size"]:].tolist()
    train_prompts = {prompt_key(source_rows[index]) for index in train}
    dev_prompts = {prompt_key(source_rows[index]) for index in dev}
    audit = {"dev_rows_matching_train": sum(prompt_key(source_rows[i]) in train_prompts for i in dev)}

    tests = {}
    for name, spec in dataset["tests"].items():
        records = get_records(cache, source, spec, offline=offline)
        prompts = [prompt_key(row) for row in records]
        tests[name] = {
            "source_path": spec["path"],
            "rows": len(records),
            "rows_matching_train": sum(key in train_prompts for key in prompts),
            "rows_matching_dev": sum(key in dev_prompts for key in prompts),
        }

    split = {
        "dataset_revision": dataset["revision"],
        "train_source_path": dataset["train"]["path"],
        "dev_seed": run["dev_seed"],
        "train_indices": train,
        "dev_indices": dev,
        **audit,
        "tests": tests,
    }
    # Write the derived index only after every source has passed validation.
    output = tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=data_dir, delete=False)
    pending = Path(output.name)
    try:
        with output:
            json.dump(split, output)
            output.write("\n")
        pending.replace(data_dir / "splits.json")
    finally:
        pending.unlink(missing_ok=True)

    return {"train": len(train), "dev": len(dev), **audit, "tests": tests}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=REPO_ROOT / "runs/commonsense/data")
    parser.add_argument("--offline", action="store_true", help="Require verified files already in the cache")
    options = parser.parse_args()
    print(json.dumps(prepare(options.data_dir, offline=options.offline), indent=2))
