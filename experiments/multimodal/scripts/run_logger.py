"""Standardized run logger for experiments/multimodal/ (section 4 of 02-multimodal.md)."""

from __future__ import annotations

import datetime as dt
import json
import platform
import subprocess
from pathlib import Path
from typing import Any, Dict, Optional

import torch


def get_git_commit(repo_dir: Optional[Path] = None) -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(repo_dir) if repo_dir else None,
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out
    except Exception:
        return "unknown"


def get_hardware_info() -> Dict[str, Any]:
    info: Dict[str, Any] = {
        "os": platform.platform(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
    }
    if torch.cuda.is_available():
        idx = torch.cuda.current_device()
        props = torch.cuda.get_device_properties(idx)
        info["gpu_name"] = props.name
        info["gpu_total_vram_gb"] = round(props.total_memory / (1024**3), 2)
        info["gpu_count"] = torch.cuda.device_count()
    else:
        info["gpu_name"] = "CPU"
        info["gpu_total_vram_gb"] = 0.0
        info["gpu_count"] = 0
    return info


def make_run_id(prefix: str) -> str:
    ts = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%d_%H%M%S")
    return f"{prefix}_{ts}"


def save_run_record(
    output_dir: Path,
    *,
    run_id: str,
    experiment: str,
    method: str,
    status: str,
    provenance: str,
    seed: int,
    paper_config: Dict[str, Any],
    effective_config: Dict[str, Any],
    metrics: Dict[str, Any],
    peak_vram_gb: Optional[float] = None,
    runtime_sec: Optional[float] = None,
    deviations: Optional[str] = None,
    artifacts: Optional[Dict[str, str]] = None,
    command: Optional[str] = None,
) -> Path:
    """Persist a structured run log JSON complying with team/02-multimodal criteria."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    record: Dict[str, Any] = {
        "run_id": run_id,
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "git_commit": get_git_commit(),
        "experiment": experiment,
        "method": method,
        "status": status,  # "completed" | "pilot" | "running" | "failed" | "pending_server"
        "provenance": provenance,  # "self-run" | "adjusted" | "paper-cited" | "pilot"
        "seed": seed,
        "hardware": get_hardware_info(),
        "peak_vram_gb": round(peak_vram_gb, 4) if peak_vram_gb is not None else None,
        "runtime_sec": round(runtime_sec, 2) if runtime_sec is not None else None,
        "paper_config": paper_config,
        "effective_config": effective_config,
        "deviations": deviations or "none",
        "metrics": metrics,
        "artifacts": artifacts or {},
        "command": command or "",
    }

    out_path = output_dir / f"{run_id}.json"
    out_path.write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8")
    return out_path
