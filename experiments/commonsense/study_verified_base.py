"""Stage licensed public artifacts after checking them against Meta's pinned files."""

import hashlib
import json
import os
from pathlib import Path
from tempfile import mkdtemp

from huggingface_hub import snapshot_download

from .prepare_data import sha256
from .study import model_spec


METADATA = Path(__file__).with_name("verified_base")
SOURCES = json.loads((METADATA / "sources.json").read_bytes())


def base_distribution(model_key):
    reference = model_spec(model_key)
    if os.environ.get("DORA_STUDY_BASE_SOURCE") != "verified-mirror":
        return {"repository": reference["repo_id"], "revision": reference["revision"], "verified_mirror": False}
    source = SOURCES[model_key]
    if (source["reference_repository"], source["reference_revision"]) != (reference["repo_id"], reference["revision"]):
        raise ValueError("Verified distribution does not match the study base revision")
    return {**source, "verified_mirror": True}


def verify_file(path, spec):
    if spec["algorithm"] == "sha256":
        actual = sha256(path)
    elif spec["algorithm"] == "git-blob-sha1":
        content = path.read_bytes()
        actual = hashlib.sha1(f"blob {len(content)}\0".encode() + content).hexdigest()
    else:
        raise ValueError(f"Unknown fingerprint algorithm for {path.name}")
    if actual != spec["digest"]:
        raise ValueError(f"Base checkpoint verification failed for {path.name}")


def verified_snapshot(model_key, source):
    public_files = [name for name, spec in source["files"].items() if not spec["official_metadata"]]
    cached = Path(snapshot_download(source["repository"], revision=source["revision"], allow_patterns=public_files,
                                    token=False))
    output = Path(mkdtemp(prefix=f"dora-{model_key}-"))
    for name, spec in source["files"].items():
        path = (METADATA / model_key if spec["official_metadata"] else cached) / name
        verify_file(path, spec)
        (output / name).symlink_to(path.resolve(strict=True))
    return output
