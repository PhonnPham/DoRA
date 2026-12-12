"""Verify the eight source datasets and build the shared stratified training sample."""

import argparse
from collections import Counter
import json
from pathlib import Path
from random import Random

from .cases import INPUTS
from .prepare_data import get_records, prepare, prompt_key, sha256
from .runtime import write_json
from .study import CONFIG, DEFAULT_DATA, DEFAULT_STUDY, TASKS, fingerprint


def find_strata(rows, native_sources):
    """Require exact content equality to verify source identity, including ARC and OBQA."""
    labels = []
    for task, source in native_sources.items():
        stop = len(labels) + len(source)
        if rows[len(labels):stop] != source:
            raise ValueError(f"Source rows for {task} do not match the pinned training corpus")
        labels.extend([task] * len(source))
    if len(labels) != len(rows):
        raise ValueError("The verified sources do not cover the entire corpus")
    return labels


def make_sample(rows, labels, dev_ids, prohibited, *, seed, size):
    groups = {key: [] for key in dict.fromkeys(labels)}
    counts = Counter(labels)
    allocations = {key: size * count // len(labels) for key, count in counts.items()}
    extra = size - sum(allocations.values())
    order = sorted(counts, key=lambda key: -(size * counts[key] % len(labels)))
    for key in order[:extra]:
        allocations[key] += 1
    excluded_test = Counter()
    for index, (row, task) in enumerate(zip(rows, labels, strict=True)):
        if index in dev_ids:
            continue
        if prompt_key(row) in prohibited:
            excluded_test[task] += 1
            continue
        groups[task].append(index)
    rng = Random(seed)
    sampled = []
    for task, count in allocations.items():
        if count > len(groups[task]):
            raise ValueError(f"Only {len(groups[task])} clean examples available for {task}")
        sampled.extend(rng.sample(groups[task], count))
    rng.shuffle(sampled)
    members = [{"id": f"commonsense_170k:{index}", "dataset": labels[index], "sha256": fingerprint(rows[index])}
               for index in sampled]
    return [rows[index] for index in sampled], members, allocations, dict(excluded_test)


def prepare_study(data_dir, output, *, offline=False):
    if not (data_dir / "splits.json").is_file() or not offline:
        prepare(data_dir, offline=offline)
    spec = INPUTS["dataset"]
    source = f"{spec['source']}/{spec['revision']}"
    cache = data_dir / "original"
    rows = get_records(cache, source, spec["train"], offline=offline)
    native = {task: get_records(cache, source, entry, offline=offline)
              for task, entry in CONFIG["native_train"].items()}
    labels = find_strata(rows, native)
    splits_path = data_dir / "splits.json"
    split = json.loads(splits_path.read_bytes())
    if split["dataset_revision"] != spec["revision"]:
        raise ValueError("Invalid split revision")
    dev = set(split["dev_indices"])
    if len(dev) != INPUTS["first_run"]["dev_size"] or any(i < 0 or i >= len(rows) for i in dev):
        raise ValueError("Invalid pinned dev split")
    prohibited = set()
    for test in spec["tests"].values():
        prohibited.update(prompt_key(row) for row in get_records(cache, source, test, offline=offline))
    seed, size = CONFIG["training"]["seed"], CONFIG["training"]["train_size"]
    sample, members, allocations, excluded = make_sample(rows, labels, dev, prohibited, seed=seed, size=size)
    output.mkdir(parents=True, exist_ok=True)
    train_file = output / f"train_5k_seed{seed}.json"
    write_json(train_file, sample)
    manifest = {"dataset_revision": spec["revision"], "train_source_sha256": spec["train"]["sha256"],
                "split_sha256": sha256(splits_path), "native_train": CONFIG["native_train"],
                "seed": seed, "count": len(sample), "train_file": train_file.name, "sha256": sha256(train_file),
                "allocation": allocations, "excluded_test_matches": excluded, "members": members,
                "tests": {task: spec["tests"][task] for task in TASKS}}
    write_json(output / "sampling_manifest.json", manifest)
    return manifest


def read_sample(directory, data_dir):
    manifest = json.loads((directory / "sampling_manifest.json").read_bytes())
    config = CONFIG["training"]
    if (manifest["seed"], manifest["count"], manifest["dataset_revision"], manifest["split_sha256"]) != (
        config["seed"], config["train_size"], INPUTS["dataset"]["revision"], sha256(data_dir / "splits.json")
    ):
        raise ValueError("The training manifest differs from the pinned study inputs")
    file = directory / f"train_5k_seed{config['seed']}.json"
    if sha256(file) != manifest["sha256"]:
        raise ValueError("Training sample checksum mismatch")
    rows = json.loads(file.read_bytes())
    if len(rows) != config["train_size"]:
        raise ValueError("Training sample has the wrong size")
    return rows, manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--output", type=Path, default=DEFAULT_STUDY / "data")
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    result = prepare_study(args.data_dir, args.output, offline=args.offline)
    print(json.dumps({key: result[key] for key in ("count", "sha256", "allocation", "excluded_test_matches")}, indent=2))


if __name__ == "__main__":
    main()
