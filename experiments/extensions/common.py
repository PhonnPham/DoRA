"""Shared Drive-safe checkpointing, resume, and logging utilities for extensions."""

from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path
from typing import Any

DEFAULT_DRIVE_ROOT = Path("/content/drive/MyDrive/DoRA_extensions")
LOCAL_FALLBACK_ROOT = Path(__file__).resolve().parent / "_runs"


def is_drive_mounted(drive_root: Path = DEFAULT_DRIVE_ROOT) -> bool:
    """Return True when running in Colab with Google Drive mounted."""
    return drive_root.parent.exists()


def resolve_run_dir(
    experiment: str,
    run_name: str,
    drive_root: str | Path | None = None,
) -> Path:
    """Resolve run directory in Google Drive if mounted, else local fallback."""
    if drive_root is not None:
        base = Path(drive_root)
    elif is_drive_mounted():
        base = DEFAULT_DRIVE_ROOT
    else:
        base = LOCAL_FALLBACK_ROOT
    run_dir = base / experiment / run_name
    (run_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
    return run_dir


def atomic_write_json(path: Path, payload: Any) -> None:
    """Write JSON atomically so mid-write Colab disconnects cannot corrupt state."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp_path, path)


def find_latest_checkpoint(ckpt_root: Path) -> Path | None:
    """Find the highest-step checkpoint directory under ckpt_root."""
    if not ckpt_root.exists():
        return None
    candidates: list[tuple[int, Path]] = []
    for entry in ckpt_root.iterdir():
        if not entry.is_dir():
            continue
        match = re.fullmatch(r"checkpoint-(\d+)", entry.name)
        if match:
            candidates.append((int(match.group(1)), entry))
    if not candidates:
        return None
    candidates.sort(key=lambda item: item[0])
    return candidates[-1][1]


def prune_old_checkpoints(ckpt_root: Path, keep_last: int = 2) -> None:
    """Keep only the most recent `keep_last` step checkpoints to save Drive quota."""
    if keep_last <= 0 or not ckpt_root.exists():
        return
    import shutil

    numbered: list[tuple[int, Path]] = []
    for entry in ckpt_root.iterdir():
        if not entry.is_dir():
            continue
        match = re.fullmatch(r"checkpoint-(\d+)", entry.name)
        if match:
            numbered.append((int(match.group(1)), entry))
    numbered.sort(key=lambda item: item[0])
    for _, old_dir in numbered[:-keep_last]:
        shutil.rmtree(old_dir, ignore_errors=True)


def load_done_ids(jsonl_path: Path, id_key: str = "id") -> set[str]:
    """Load already-processed item IDs from a JSONL file for crash-safe resume."""
    done: set[str] = set()
    if not jsonl_path.exists():
        return done
    with jsonl_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                # Ignore a truncated trailing line caused by sudden runtime termination.
                continue
            if id_key in record:
                done.add(str(record[id_key]))
    return done


def append_jsonl_durable(jsonl_path: Path, record: dict[str, Any]) -> None:
    """Append one JSONL record and fsync immediately to Google Drive."""
    jsonl_path.parent.mkdir(parents=True, exist_ok=True)
    with jsonl_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def collect_gpu_stats() -> dict[str, Any]:
    """Return device name and peak CUDA memory (GB) when torch+CUDA are available."""
    try:
        import torch

        if not torch.cuda.is_available():
            return {"device": "cpu", "peak_vram_gb": 0.0}
        return {
            "device": torch.cuda.get_device_name(0),
            "peak_vram_gb": round(torch.cuda.max_memory_allocated(0) / (1024**3), 3),
        }
    except Exception:
        return {"device": "unknown", "peak_vram_gb": None}


class RunTimer:
    """Simple wall-clock elapsed tracker."""

    def __init__(self) -> None:
        self.start = time.time()

    def elapsed_sec(self) -> float:
        return round(time.time() - self.start, 2)
