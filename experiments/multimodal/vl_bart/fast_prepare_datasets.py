"""Ultra-fast packed dataset downloader for ylsung/VL-Adapter-datasets on Colab.

Why this exists:
  The upstream ``restore_datasets.py`` unpacks 513,000+ individual ``.h5`` files
  into a single directory per dataset. On Google Colab's overlayfs filesystem,
  creating hundreds of thousands of files in one folder degrades to ~6 min/shard
  (~12 hours total).

  This script downloads the exact same Parquet shards from Hugging Face Hub
  (``ylsung/VL-Adapter-datasets``) and appends every image's ``(49, 2048)``
  float16 CLIP-RN101 feature matrix sequentially into ONE flat binary file
  (``packed_features.bin``) + ``packed_index.json`` per dataset.
  Result: ~4-6 seconds/shard (~10-12 minutes total for all 4 Table 2 tasks!)
  and O(1) microsecond memmap reads during VL-BART training.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import gzip
import json
import shutil
import time
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np


REPO_ID = "ylsung/VL-Adapter-datasets"

DATASET_OUT_SUBDIR = {
    "COCO": "COCO/clip_features/data_clip_RN101_att",
    "GQA": "GQA/clip_features/data_clip_RN101_att",
    "VG": "VG/clip_features/data_clip_RN101_att",
    "nlvr": "nlvr/clip_features/data_clip_RN101_att",
}


def _hf_download(filename: str, cache_dir: Path) -> Path:
    from huggingface_hub import hf_hub_download  # type: ignore[import-not-found]

    local_path = hf_hub_download(
        repo_id=REPO_ID,
        repo_type="dataset",
        filename=filename,
        local_dir=str(cache_dir),
    )
    return Path(local_path)


def _group_manifest_by_shard(manifest: Dict) -> Dict[str, List[Dict]]:
    """Group ``manifest["files"]`` records by ``rec["shard"]`` (matching restore_datasets.py)."""
    if "shards" in manifest and isinstance(manifest["shards"], dict):
        return manifest["shards"]
    by_shard: Dict[str, List[Dict]] = defaultdict(list)
    for rec in manifest.get("files", []):
        by_shard[rec["shard"]].append(rec)
    return dict(by_shard)


def restore_annotations(by_shard: Dict[str, List[Dict]], out_root: Path, cache_dir: Path) -> None:
    """Download the 43 verbatim JSON/TXT annotation files (~5.7 GB total)."""
    ann_shards = sorted(k for k in by_shard.keys() if k.startswith("annotations/"))
    print(f"[annotations] Restoring {len(ann_shards)} annotation files...")
    for idx, shard in enumerate(ann_shards, 1):
        recs = by_shard[shard]
        rel_dest = recs[0]["path"]
        dest = out_root / rel_dest
        if dest.exists() and dest.stat().st_size == recs[0].get("size", -1):
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        dl = _hf_download(shard, cache_dir)
        shutil.copyfile(dl, dest)
        try:
            dl.unlink()
        except OSError:
            pass
        if idx % 10 == 0 or idx == len(ann_shards):
            print(f"  [annotations {idx}/{len(ann_shards)}] -> {rel_dest}")


def pack_feature_dataset(
    dataset_name: str,
    by_shard: Dict[str, List[Dict]],
    out_root: Path,
    cache_dir: Path,
    limit_shards: int = 0,
) -> Path:
    """Stream parquet shards for one dataset into a single flat float16 memmap file."""
    import pyarrow.parquet as pq  # type: ignore[import-not-found]

    if dataset_name not in DATASET_OUT_SUBDIR:
        raise ValueError(f"Unknown dataset '{dataset_name}', expected one of {list(DATASET_OUT_SUBDIR)}")

    prefix = f"features/{dataset_name}/data_clip_RN101_att/"
    shard_files = sorted(k for k in by_shard.keys() if k.startswith(prefix))
    if limit_shards > 0:
        shard_files = shard_files[:limit_shards]

    target_dir = out_root / DATASET_OUT_SUBDIR[dataset_name]
    target_dir.mkdir(parents=True, exist_ok=True)

    bin_path = target_dir / "packed_features.bin"
    idx_path = target_dir / "packed_index.json"
    meta_path = target_dir / "packed_meta.json"
    done_path = target_dir / "packed_done_shards.json"

    # Resume state if previously interrupted
    if idx_path.exists() and done_path.exists() and bin_path.exists():
        index: Dict[str, int] = json.loads(idx_path.read_text(encoding="utf-8"))
        done_shards: List[str] = json.loads(done_path.read_text(encoding="utf-8"))
        done_set = set(done_shards)
        next_row = len(index)
        print(f"[{dataset_name}] Resuming: {len(done_shards)}/{len(shard_files)} shards already packed ({next_row} images).")
    else:
        index = {}
        done_shards = []
        done_set = set()
        next_row = 0
        if bin_path.exists():
            bin_path.unlink()

    feat_shape: List[int] = [49, 2048]
    t_start = time.perf_counter()

    with bin_path.open("ab") as f_bin:
        for i, shard in enumerate(shard_files, 1):
            if shard in done_set:
                continue
            t0 = time.perf_counter()
            dl = _hf_download(shard, cache_dir)
            table = pq.read_table(dl, columns=["id", "features"])
            ids = table["id"].to_pylist()

            # Zero-copy / fast conversion of fixed_size_list<fixed_size_list<float16>[2048]>[49]
            col = table["features"].combine_chunks()
            # Flatten two levels of FixedSizeListArray directly into a contiguous float16 buffer
            inner = col.values
            flat = inner.values.to_numpy(zero_copy_only=False).astype(np.float16, copy=False)
            n_rows = len(ids)
            arr = flat.reshape(n_rows, 49, 2048)

            f_bin.write(arr.tobytes())
            for img_id in ids:
                index[str(img_id)] = next_row
                next_row += 1

            done_shards.append(shard)
            done_set.add(shard)

            # Free shard from cache immediately to keep disk usage tiny
            try:
                dl.unlink()
            except OSError:
                pass

            # Checkpoint metadata every 5 shards (or on last shard)
            if i % 5 == 0 or i == len(shard_files):
                f_bin.flush()
                idx_path.write_text(json.dumps(index), encoding="utf-8")
                done_path.write_text(json.dumps(done_shards, indent=2), encoding="utf-8")
                meta_path.write_text(
                    json.dumps(
                        {
                            "dataset": dataset_name,
                            "count": next_row,
                            "shape": feat_shape,
                            "dtype": "float16",
                            "format": "packed_flat_bin_v1",
                        },
                        indent=2,
                    ),
                    encoding="utf-8",
                )

            dt = time.perf_counter() - t0
            print(f"  [{dataset_name} {i}/{len(shard_files)}] +{n_rows} imgs -> total {next_row} ({dt:.1f}s)")

    total_sec = time.perf_counter() - t_start
    print(f"[{dataset_name}] Done! {next_row} images packed into {bin_path} in {total_sec:.1f}s.")
    return target_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Fast single-file packed restorer for VL-Adapter CLIP-RN101 datasets.")
    parser.add_argument("--out", type=Path, default=Path("/content/datasets"), help="Output datasets directory")
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["COCO", "GQA", "nlvr"],
        choices=["COCO", "GQA", "VG", "nlvr"],
        help="Feature datasets to pack (default: COCO GQA nlvr for Table 2)",
    )
    parser.add_argument("--skip_annotations", action="store_true")
    parser.add_argument("--limit_shards", type=int, default=0, help="Limit shards per dataset (for smoke tests)")
    parser.add_argument("--cache_dir", type=Path, default=Path("/content/_hf_shard_cache"))
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    args.cache_dir.mkdir(parents=True, exist_ok=True)

    print(f"Downloading manifest from {REPO_ID}...")
    man_file = _hf_download("manifest.json.gz", args.cache_dir)
    with gzip.open(man_file, "rt", encoding="utf-8") as fh:
        manifest = json.load(fh)
    by_shard = _group_manifest_by_shard(manifest)
    print(f"Manifest loaded: {len(by_shard)} shards across {len(manifest.get('files', []))} files.")

    if not args.skip_annotations:
        restore_annotations(by_shard, args.out, args.cache_dir)

    for ds in args.datasets:
        pack_feature_dataset(
            ds,
            by_shard,
            args.out,
            args.cache_dir,
            limit_shards=args.limit_shards,
        )

    shutil.rmtree(args.cache_dir, ignore_errors=True)
    print("All requested datasets prepared in packed format at:", args.out)


if __name__ == "__main__":
    main()
