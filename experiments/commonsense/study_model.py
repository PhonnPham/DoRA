"""Load study backbones, verify author adapters, and initialize QDoRA."""

import argparse
from importlib import metadata
import json
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download
from peft import LoraConfig, get_peft_model, get_peft_model_state_dict, prepare_model_for_kbit_training, set_peft_model_state_dict
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from transformers.utils import is_bitsandbytes_available
from transformers.utils.import_utils import check_torch_load_is_safe

from .cases import INPUTS
from .prepare_data import sha256
from .runtime import environment
from .study import CONFIG, MODELS, OFFICIAL_RANKS, model_spec
from .study_verified_base import base_distribution, verified_snapshot


TARGETS = tuple(INPUTS["table8"]["target_modules"])


def record_environment(output):
    if not torch.cuda.is_available():
        raise RuntimeError("This study requires a CUDA GPU")
    packages = {dist.metadata["Name"]: dist.version for dist in metadata.distributions() if dist.metadata["Name"]}
    freeze = output / "environment.txt"
    if not freeze.exists():
        freeze.write_text("".join(f"{key}=={packages[key]}\n" for key in sorted(packages)), encoding="utf-8")
    return {**environment(torch.device("cuda:0")), "packages": {key: packages.get(key) for key in
            ("torch", "transformers", "peft", "bitsandbytes", "accelerate", "huggingface-hub")},
            "gpus": [{"id": index, "name": torch.cuda.get_device_name(index),
                      "total_bytes": torch.cuda.get_device_properties(index).total_memory}
                     for index in range(torch.cuda.device_count())]}


def memory_peaks():
    return {index: {"allocated_bytes": torch.cuda.max_memory_allocated(index),
                    "reserved_bytes": torch.cuda.max_memory_reserved(index)}
            for index in range(torch.cuda.device_count())}


def reset_memory_tracking():
    for index in range(torch.cuda.device_count()):
        torch.cuda.reset_peak_memory_stats(index)


def load_base(model_key, precision, placement="single"):
    if not torch.cuda.is_available():
        raise RuntimeError("This study requires a CUDA GPU")
    spec = model_spec(model_key)
    if placement == "balanced" and (precision != "fp16" or torch.cuda.device_count() < 2):
        raise ValueError("Balanced placement requires two visible GPUs and FP16")
    if precision == "nf4" and not is_bitsandbytes_available():
        raise RuntimeError("Install the pinned CUDA bitsandbytes package for NF4")

    source = base_distribution(model_key)
    location = verified_snapshot(model_key, source) if source["verified_mirror"] else spec["repo_id"]
    revision = {"local_files_only": True} if source["verified_mirror"] else {"revision": spec["revision"]}
    revision["trust_remote_code"] = False
    tokenizer = AutoTokenizer.from_pretrained(location, **revision,
                                               use_fast=spec["tokenizer_file"] != "tokenizer.model")
    tokenizer.padding_side = "left"
    tokenizer.pad_token_id = 0
    options = {"device_map": {"": 0}, "dtype": torch.float16, "use_safetensors": True, **revision}
    if precision == "nf4":
        options["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                            bnb_4bit_use_double_quant=True,
                                                            bnb_4bit_compute_dtype=torch.float16)
    if placement == "balanced":
        headroom = 1536 * 2**20
        options.update(device_map="balanced", max_memory={idx: torch.cuda.mem_get_info(idx)[0] - headroom
                                                           for idx in range(torch.cuda.device_count())})
    model = AutoModelForCausalLM.from_pretrained(location, **options)
    model.name_or_path = spec["repo_id"]
    if any(str(value) in {"cpu", "disk"} for value in model.hf_device_map.values()):
        raise ValueError("This run needs enough GPU memory to avoid CPU or disk offload")
    if precision == "nf4" and not getattr(model, "is_loaded_in_4bit", False):
        raise RuntimeError("The requested base model did not load in 4-bit")
    model.config.pad_token_id = 0
    return model, tokenizer


def official_files(model_key, folder=None, *, rank=16):
    if rank not in OFFICIAL_RANKS:
        raise ValueError(f"Unsupported official DoRA rank: {rank}")
    adapters = CONFIG["official_adapters"] if rank == 16 else CONFIG["official_adapters_r32"]
    entry = adapters[model_key]

    def locate(name):
        if folder is not None:
            return folder / name
        return Path(hf_hub_download(CONFIG["adapter_repo"], name, subfolder=entry["subfolder"],
                                    revision=CONFIG["adapter_revision"], token=False))

    config_path = locate("adapter_config.json")
    if sha256(config_path) != entry["config_sha256"]:
        raise ValueError("The author adapter configuration does not match the pinned SHA-256")
    config = json.loads(config_path.read_bytes())
    if (config["peft_type"], config["base_model_name_or_path"], config["r"], config["lora_alpha"],
        set(config["target_modules"]), config["bias"], config["fan_in_fan_out"], config["dora_simple"],
        config["Wdecompose_target_modules"], config["only_tune_direction"]) != (
        "DORA", model_spec(model_key)["repo_id"], entry["rank"], entry["alpha"], set(TARGETS), "none",
        False, True, None, False
    ):
        raise ValueError("The released adapter is incompatible with the study model or conversion")
    weight_path = locate("adapter_model.bin")
    if sha256(weight_path) != entry["weights_sha256"]:
        raise ValueError("The author weights do not match the pinned SHA-256")
    source = {"repo": CONFIG["adapter_repo"], "revision": CONFIG["adapter_revision"], "subfolder": entry["subfolder"],
              "weights_sha256": entry["weights_sha256"], "config_sha256": entry["config_sha256"], "config": config}
    return weight_path, source


def convert_legacy_state(state):
    converted = {}
    for name, value in state.items():
        if name.endswith(".weight_m_wdecomp.weight"):
            if value.ndim != 2 or value.shape[1] != 1:
                raise ValueError(f"Invalid magnitude shape for {name}")
            name = name.removesuffix("weight_m_wdecomp.weight") + "lora_magnitude_vector"
            value = value.squeeze(1)
        elif not name.endswith((".lora_A.weight", ".lora_B.weight")):
            raise ValueError(f"Unexpected tensor in the author adapter: {name}")
        if name in converted:
            raise ValueError(f"Duplicate converted adapter tensor: {name}")
        converted[name] = value
    return converted


def dora_config(rank, alpha, dropout):
    return LoraConfig(task_type="CAUSAL_LM", r=rank, lora_alpha=alpha, lora_dropout=dropout,
                      target_modules=list(TARGETS), bias="none", use_dora=True)


def load_official_adapter(base, weight_path, source):
    check_torch_load_is_safe()
    state = convert_legacy_state(torch.load(weight_path, map_location="cpu", weights_only=True))
    config = source["config"]
    model = get_peft_model(base, dora_config(config["r"], config["lora_alpha"], config["lora_dropout"]))
    expected = get_peft_model_state_dict(model, save_embedding_layers=False)
    if {key: value.shape for key, value in state.items()} != {key: value.shape for key, value in expected.items()}:
        raise ValueError("Legacy DoRA tensor names or shapes differ from PEFT's expected adapter")
    outcome = set_peft_model_state_dict(model, state)
    if outcome.unexpected_keys:
        raise ValueError(f"Unexpected tensors after loading the adapter: {outcome.unexpected_keys}")
    return model


def logical_parameter_counts(model):
    adapter = get_peft_model_state_dict(model, save_embedding_layers=False)
    return sum(value.numel() for value in adapter.values()), model.get_nb_trainable_parameters()[1]


def initialize_qdora(base):
    config = CONFIG["training"]
    base = prepare_model_for_kbit_training(base, use_gradient_checkpointing=config["gradient_checkpointing"],
                                           gradient_checkpointing_kwargs={"use_reentrant": False})
    base.config.use_cache = False
    model = get_peft_model(base, dora_config(config["rank"], config["alpha"], config["dropout"]))
    trainable = [name for name, value in model.named_parameters() if value.requires_grad]
    for field in (".lora_A.", ".lora_B.", ".lora_magnitude_vector."):
        if not any(field in name for name in trainable):
            raise RuntimeError(f"Expected trainable DoRA parameter family: {field}")
    if any(".lora_" not in name for name in trainable) or not model.peft_config["default"].use_dora:
        raise RuntimeError("QDoRA must train only the fresh direction and magnitude adapter")
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--official-dir", type=Path)
    parser.add_argument("--rank", type=int, choices=OFFICIAL_RANKS, default=16)
    args = parser.parse_args()
    _, source = official_files(args.model, args.official_dir, rank=args.rank)
    print(json.dumps(source, indent=2))


if __name__ == "__main__":
    main()
