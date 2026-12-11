"""Pinned configuration and shared paths for the two-experiment study."""

import hashlib
import json
from pathlib import Path

from .cases import INPUTS
from .prepare_data import REPO_ROOT


CONFIG = json.loads(Path(__file__).with_name("study_config.json").read_bytes())
MODELS = tuple(CONFIG["official_adapters"])
TASKS = tuple(CONFIG["evaluation"]["tasks"])
EXPERIMENTS = ("reproduction", "self_training")
DEFAULT_DATA = REPO_ROOT / "runs/commonsense/data"
DEFAULT_STUDY = REPO_ROOT / "runs/commonsense/study"


def model_spec(model):
    if model not in MODELS:
        raise ValueError(f"Unknown study model: {model}")
    return INPUTS["models"][model]


def fingerprint(value):
    body = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(body.encode("utf-8")).hexdigest()
