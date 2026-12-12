"""Idempotent compatibility patcher for NVlabs/DoRA VL-T5 on Google Colab (PyTorch 2.x / Transformers 4.4x).

Applies two clean, minimal adaptations inside ``VL-T5/src/``:
  1. **Packed CLIP feature loader (``packed_h5_compat.py``):**
     Replaces ``h5py.File(path, 'r')`` in the 4 clip dataloaders
     (``vqa_clip_data.py``, ``gqa_clip_data.py``, ``nlvr_clip_data.py``,
     ``caption_clip_data.py``) with a drop-in reader that serves
     ``packed_features.bin`` + ``packed_index.json`` via ``np.memmap`` in O(1)
     time (falling back to standard ``h5py.File`` if per-image ``.h5`` files exist).
  2. **Transformers 4.2 -> 4.4x import shims:**
     Fixes removed/moved symbols (``BartPretrainedModel``, ``_make_causal_mask``,
     ``_expand_mask``, ``find_pruneable_heads_and_indices``, ``prune_linear_layer``,
     ``DUMMY_INPUTS``, ``DUMMY_MASK``) so VL-T5 runs cleanly on modern Colab Python 3.12/3.13.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List

PACKED_COMPAT_MODULE = '''"""Drop-in h5py.File replacement supporting fast packed CLIP feature memmaps."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Tuple

import h5py
import numpy as np

_STORE_CACHE: Dict[str, "_PackedClipStore"] = {}


class _PackedClipStore:
    def __init__(self, folder: Path) -> None:
        meta = json.loads((folder / "packed_meta.json").read_text(encoding="utf-8"))
        self.index: Dict[str, int] = json.loads((folder / "packed_index.json").read_text(encoding="utf-8"))
        count = int(meta["count"])
        shape = tuple(int(x) for x in meta["shape"])
        dtype = np.dtype(meta.get("dtype", "float16"))
        self.memmap = np.memmap(
            folder / "packed_features.bin",
            mode="r",
            dtype=dtype,
            shape=(count, *shape),
        )

    def get(self, img_id: str) -> np.ndarray:
        idx = self.index[str(img_id)]
        return np.array(self.memmap[idx], copy=True)


class _PackedH5View:
    def __init__(self, store: _PackedClipStore, img_id: str) -> None:
        self._store = store
        self._img_id = img_id

    def __enter__(self) -> "_PackedH5View":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        return None

    def __getitem__(self, key: str) -> np.ndarray:
        # VL-T5 accesses f[f"{img_id}/features"][...]
        img_id = key.split("/", 1)[0] if "/" in key else self._img_id
        return self._store.get(img_id)


def _load_store(folder: Path) -> "_PackedClipStore | None":
    key = str(folder.resolve())
    if key in _STORE_CACHE:
        return _STORE_CACHE[key]
    if (folder / "packed_features.bin").exists() and (folder / "packed_index.json").exists():
        store = _PackedClipStore(folder)
        _STORE_CACHE[key] = store
        return store
    return None


def open_clip_h5(path, mode: str = "r"):
    p = Path(path)
    folder = p.parent
    store = _load_store(folder)
    if store is not None:
        return _PackedH5View(store, p.stem)
    # Fallback: GQA train/val looks in VG/, but ylsung/VL-Adapter-datasets GQA (148k imgs)
    # already includes GQA's Visual Genome images when VG wasn't downloaded separately.
    if "VG" in folder.parts:
        gqa_folder = Path(*["GQA" if part == "VG" else part for part in folder.parts])
        gqa_store = _load_store(gqa_folder)
        if gqa_store is not None and p.stem in gqa_store.index:
            return _PackedH5View(gqa_store, p.stem)
    return h5py.File(p, mode)
'''

TRANSFORMERS_SHIM_BART = """# [DoRA-team02 compat shim for transformers >= 4.35]
import torch as _compat_torch
from transformers.models.bart.modeling_bart import (
    BartLearnedPositionalEmbedding,
    BartEncoderLayer,
    BartConfig,
    ACT2FN,
    shift_tokens_right,
)
try:
    from transformers.models.bart.modeling_bart import BartPretrainedModel
except ImportError:
    from transformers.models.bart.modeling_bart import BartPreTrainedModel as BartPretrainedModel
try:
    from transformers.models.bart.modeling_bart import _make_causal_mask, _expand_mask
except ImportError:
    def _make_causal_mask(input_ids_shape, dtype, device=None, past_key_values_length=0):
        bsz, tgt_len = input_ids_shape
        mask = _compat_torch.full((tgt_len, tgt_len), _compat_torch.finfo(dtype).min, device=device)
        mask_cond = _compat_torch.arange(mask.size(-1), device=device)
        mask.masked_fill_(mask_cond < (mask_cond + 1).view(mask.size(-1), 1), 0)
        mask = mask.to(dtype)
        if past_key_values_length > 0:
            mask = _compat_torch.cat([_compat_torch.zeros(tgt_len, past_key_values_length, dtype=dtype, device=device), mask], dim=-1)
        return mask[None, None, :, :].expand(bsz, 1, tgt_len, tgt_len + past_key_values_length)

    def _expand_mask(mask, dtype, tgt_len=None):
        bsz, src_len = mask.size()
        tgt_len = tgt_len if tgt_len is not None else src_len
        expanded_mask = mask[:, None, None, :].expand(bsz, 1, tgt_len, src_len).to(dtype)
        inverted_mask = 1.0 - expanded_mask
        return inverted_mask.masked_fill(inverted_mask.to(_compat_torch.bool), _compat_torch.finfo(dtype).min)
"""


def _replace_once(path: Path, old: str, new: str) -> bool:
    if not path.exists():
        return False
    text = path.read_text(encoding="utf-8")
    if new in text:
        return False
    if old not in text:
        return False
    path.write_text(text.replace(old, new, 1), encoding="utf-8")
    return True


def patch_vlt5_repo(vlt5_dir: Path) -> List[str]:
    """Patch VL-T5/src in place (idempotent). Returns list of applied patch descriptions."""
    src_dir = vlt5_dir / "src"
    if not src_dir.exists():
        raise FileNotFoundError(f"Expected VL-T5/src at {src_dir}")

    applied: List[str] = []

    # 1. Write packed_h5_compat.py
    compat_file = src_dir / "packed_h5_compat.py"
    compat_file.write_text(PACKED_COMPAT_MODULE, encoding="utf-8")
    applied.append("wrote packed_h5_compat.py")

    # 2. Wire open_clip_h5 into the 4 clip dataloaders
    for fname in ("vqa_clip_data.py", "gqa_clip_data.py", "nlvr_clip_data.py", "caption_clip_data.py"):
        fpath = src_dir / fname
        if not fpath.exists():
            continue
        text = fpath.read_text(encoding="utf-8")
        changed = False
        if "from packed_h5_compat import open_clip_h5" not in text:
            text = text.replace("import h5py", "import h5py\nfrom packed_h5_compat import open_clip_h5", 1)
            changed = True
        if "with h5py.File(path, 'r') as f:" in text:
            text = text.replace("with h5py.File(path, 'r') as f:", "with open_clip_h5(path, 'r') as f:")
            changed = True
        if changed:
            fpath.write_text(text, encoding="utf-8")
            applied.append(f"patched {fname} -> open_clip_h5")

    # 3. Patch transformers 4.4x compatibility in modeling_bart.py & modeling_prefix_bart.py
    old_bart_import = (
        "from transformers.models.bart.modeling_bart import (\n"
        "    BartLearnedPositionalEmbedding,\n"
        "    BartEncoderLayer,\n"
        "    BartPretrainedModel,\n"
        "    BartConfig,\n"
        "    ACT2FN,\n"
        "    shift_tokens_right, _make_causal_mask, _expand_mask\n"
        ")"
    )
    for rel in ("modeling_bart.py", "modeling_prefix_bart.py"):
        if _replace_once(src_dir / rel, old_bart_import, TRANSFORMERS_SHIM_BART):
            applied.append(f"patched {rel} BartPretrainedModel/_make_causal_mask/_expand_mask")

    old_prune = "from transformers.modeling_utils import PreTrainedModel, find_pruneable_heads_and_indices, prune_linear_layer"
    new_prune = (
        "from transformers.modeling_utils import PreTrainedModel\n"
        "try:\n"
        "    from transformers.pytorch_utils import find_pruneable_heads_and_indices, prune_linear_layer\n"
        "except ImportError:\n"
        "    from transformers.modeling_utils import find_pruneable_heads_and_indices, prune_linear_layer"
    )
    for rel in ("modeling_bart.py", "modeling_prefix_bart.py", "modeling_t5.py", "my_transformers/modeling_t5.py"):
        if _replace_once(src_dir / rel, old_prune, new_prune):
            applied.append(f"patched {rel} pytorch_utils prune imports")

    # 4. Patch legacy docstring decorators in my_transformers/modeling_bart.py & modeling_t5.py
    noop_docstrings = (
        "def add_code_sample_docstrings(*args, **kwargs): return lambda fn: fn\n"
        "def add_end_docstrings(*args, **kwargs): return lambda fn: fn\n"
        "def add_start_docstrings(*args, **kwargs): return lambda fn: fn\n"
        "def add_start_docstrings_to_model_forward(*args, **kwargs): return lambda fn: fn\n"
        "def replace_return_docstrings(*args, **kwargs): return lambda fn: fn\n"
    )

    my_bart = src_dir / "my_transformers" / "modeling_bart.py"
    old_bart_docs = (
        "from transformers.file_utils import (\n"
        "    add_code_sample_docstrings,\n"
        "    add_end_docstrings,\n"
        "    add_start_docstrings,\n"
        "    add_start_docstrings_to_model_forward,\n"
        "    replace_return_docstrings,\n"
        ")"
    )
    if _replace_once(my_bart, old_bart_docs, noop_docstrings):
        applied.append("patched my_transformers/modeling_bart.py docstring decorators")

    mt5 = src_dir / "my_transformers" / "modeling_t5.py"
    old_dummy = (
        "from transformers.file_utils import (\n"
        "    DUMMY_INPUTS,\n"
        "    DUMMY_MASK,\n"
        "    add_start_docstrings,\n"
        "    add_start_docstrings_to_model_forward,\n"
        "    replace_return_docstrings,\n"
        ")"
    )
    new_dummy = (
        noop_docstrings
        + "DUMMY_INPUTS = [[7, 6, 0, 0, 1], [1, 2, 3, 0, 0], [0, 0, 0, 4, 5]]\n"
        + "DUMMY_MASK = [[1, 1, 1, 1, 1], [1, 1, 1, 0, 0], [0, 0, 0, 1, 1]]"
    )
    if _replace_once(mt5, old_dummy, new_dummy):
        applied.append("patched my_transformers/modeling_t5.py DUMMY_INPUTS/docstrings")

    # 5. Patch removed transformers.optimization.AdamW -> torch.optim.AdamW in trainer_base.py
    # Use a single line with ';' to preserve the method's exact leading indentation.
    tb_file = src_dir / "trainer_base.py"
    old_adamw = "from transformers.optimization import AdamW, get_linear_schedule_with_warmup"
    broken_adamw = (
        "from torch.optim import AdamW\n"
        "from transformers.optimization import get_linear_schedule_with_warmup"
    )
    new_adamw = "from torch.optim import AdamW; from transformers.optimization import get_linear_schedule_with_warmup"
    if _replace_once(tb_file, old_adamw, new_adamw) or _replace_once(tb_file, broken_adamw, new_adamw):
        applied.append("patched trainer_base.py AdamW -> torch.optim.AdamW")

    # 6. Free redundant raw_dataset copies on train split (saves ~10 GB CPU RAM on 12.7 GB Colab)
    #    and honor args.num_workers for validation loaders instead of hardcoding 4.
    vqa_file = src_dir / "vqa_clip_data.py"
    old_vqa_data = '                print(f"Use only {len(data)} data")\n\n        self.data = data'
    new_vqa_data = (
        '                print(f"Use only {len(data)} data")\n\n'
        '        self.data = data\n'
        '        if self.mode == "train" and self.raw_dataset is not None:\n'
        '            self.raw_dataset.data = []\n'
        '            self.raw_dataset.id2datum = {}\n'
        '            self.raw_dataset.id2datum_gt = {}\n'
        '            import gc; gc.collect()'
    )
    if _replace_once(vqa_file, old_vqa_data, new_vqa_data):
        applied.append("patched vqa_clip_data.py to free train raw_dataset RAM")

    gqa_file = src_dir / "gqa_clip_data.py"
    old_gqa_data = '                print(f"Use only {len(data)} data")\n\n        self.data = data'
    new_gqa_data = (
        '                print(f"Use only {len(data)} data")\n\n'
        '        self.data = data\n'
        '        if self.mode == "train" and self.raw_dataset is not None:\n'
        '            self.raw_dataset.data = []\n'
        '            self.raw_dataset.id2datum = {}\n'
        '            import gc; gc.collect()'
    )
    if _replace_once(gqa_file, old_gqa_data, new_gqa_data):
        applied.append("patched gqa_clip_data.py to free train raw_dataset RAM")

    mt_file = src_dir / "multitask.py"
    if _replace_once(mt_file, "    val_num_workers = 4", "    val_num_workers = args.num_workers"):
        applied.append("patched multitask.py val_num_workers -> args.num_workers")

    # 7. Replace PyTorch 1.8 DDP internal hack in ddp_fix.py for PyTorch 2.x single-GPU Colab
    ddp_file = src_dir / "ddp_fix.py"
    if ddp_file.exists():
        ddp_shim = (
            '"""PyTorch 2.x compatible ddp_forward shim for single-GPU Colab training."""\n'
            "def ddp_forward(model, *inputs, **kwargs):\n"
            "    target = model.module if hasattr(model, 'module') else model\n"
            "    return target.train_step(*inputs, **kwargs)\n"
        )
        if ddp_file.read_text(encoding="utf-8") != ddp_shim:
            ddp_file.write_text(ddp_shim, encoding="utf-8")
            applied.append("patched ddp_fix.py for PyTorch 2.x")

    # 8. Skip broken Java METEOR/SPICE in CocoEvaluator (Table 2 uses CIDEr; pure Python BLEU/ROUGE_L/CIDEr)
    for rel in ("caption_clip_data.py", "caption_data.py"):
        if _replace_once(
            src_dir / rel,
            "self.evaluator = language_evaluation.CocoEvaluator(verbose=False)",
            'self.evaluator = language_evaluation.CocoEvaluator(coco_types=["BLEU", "ROUGE_L", "CIDEr"], verbose=False)',
        ):
            applied.append(f"patched {rel} CocoEvaluator -> BLEU/ROUGE_L/CIDEr (skip Java METEOR/SPICE)")

    return applied


def main() -> None:
    parser = argparse.ArgumentParser(description="Patch NVlabs/DoRA VL-T5 for Colab & packed CLIP features.")
    parser.add_argument("--vlt5_dir", type=Path, required=True)
    args = parser.parse_args()
    applied = patch_vlt5_repo(args.vlt5_dir)
    print("Applied VL-T5 patches:", applied)


if __name__ == "__main__":
    main()
