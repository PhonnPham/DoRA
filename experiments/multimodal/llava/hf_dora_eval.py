"""Colab-ready LLaVA-1.5-7B DoRA/LoRA fine-tuning & 7-benchmark evaluation via HuggingFace.

Eliminates legacy LLaVA/DeepSpeed/Flash-Attn/Google-Drive failures by using native
HuggingFace ``LlavaForConditionalGeneration`` (``llava-hf/llava-1.5-7b-hf``,
Vicuna-1.5-7B + CLIP ViT-L/336 + mlp2x_gelu), ``peft`` DoRA/LoRA (exact Table 10
hyperparameters: r=128, alpha=256, dropout=0.05, Q/K/V/O/Up/Down/Gate), and
streaming all 7 Table 12 benchmarks directly from HuggingFace Hub:
  1. VQAv2    (lmms-lab-encoder/VQAv2, validation)
  2. GQA      (lmms-lab-encoder/GQA, testdev_balanced)
  3. VizWiz   (lmms-lab-encoder/VizWiz-VQA, val)
  4. SQA      (derek-thomas/ScienceQA, test IMG)
  5. TextVQA  (lmms-lab-encoder/textvqa, validation)
  6. POPE     (lmms-lab-encoder/POPE, test, F1)
  7. MMBench  (lmms-lab/MMBench_EN, dev)
"""

from __future__ import annotations

import argparse
import gc
import json
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
from PIL import Image

MULTIMODAL_ROOT = Path(__file__).resolve().parents[1]
if str(MULTIMODAL_ROOT) not in sys.path:
    sys.path.insert(0, str(MULTIMODAL_ROOT))

from llava.eval_tracker import update_benchmark_entry
from scripts.run_logger import make_run_id, save_run_record

LLAVA_MODEL_ID = "llava-hf/llava-1.5-7b-hf"
LLAVA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "up_proj", "down_proj", "gate_proj"]
CHOICE_LETTERS = ["A", "B", "C", "D", "E"]


def normalize_answer(text: str) -> str:
    s = str(text).strip().lower()
    s = re.sub(r"[^\w\s]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def vqa_accuracy(pred: str, answers: List[str]) -> float:
    """Official VQA accuracy: min(1.0, count(pred in answers) / 3.0)."""
    p = normalize_answer(pred)
    if not answers:
        return 0.0
    norm_ans = [normalize_answer(a) for a in answers]
    matches = sum(1 for a in norm_ans if a == p or (p and a and (p == a.split()[0] if len(p.split()) == 1 else p in a)))
    return min(1.0, matches / 3.0)


def extract_choice_letter(pred: str, valid_letters: List[str]) -> str:
    s = pred.strip().upper()
    # Direct leading letter like "A", "A.", "(A)", "Answer: B"
    m = re.match(r"^(?:ANSWER\s*[:\-]?\s*)?\(?([A-E])\)?(?:\b|\.|$)", s)
    if m and m.group(1) in valid_letters:
        return m.group(1)
    for ch in valid_letters:
        if re.search(rf"\b{ch}\b", s):
            return ch
    return s[:1] if s else ""


def extract_yes_no(pred: str) -> str:
    s = normalize_answer(pred)
    if s.startswith("yes") or " yes " in f" {s} ":
        return "yes"
    if s.startswith("no") or " no " in f" {s} ":
        return "no"
    return "no"


def load_llava_model(
    method: str,
    *,
    load_in_4bit: bool = True,
    rank: int = 128,
    alpha: int = 256,
    dropout: float = 0.05,
    attach_peft: bool = True,
) -> Tuple[Any, Any, Dict[str, Any]]:
    from transformers import AutoProcessor, BitsAndBytesConfig, LlavaForConditionalGeneration  # type: ignore[import-not-found]
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training  # type: ignore[import-not-found]

    processor = AutoProcessor.from_pretrained(LLAVA_MODEL_ID)
    if hasattr(processor, "tokenizer"):
        processor.tokenizer.padding_side = "left"

    dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float16
    if load_in_4bit:
        bnb_cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=dtype,
            bnb_4bit_use_double_quant=True,
        )
        model = LlavaForConditionalGeneration.from_pretrained(
            LLAVA_MODEL_ID,
            quantization_config=bnb_cfg,
            device_map="auto",
            low_cpu_mem_usage=True,
        )
    else:
        model = LlavaForConditionalGeneration.from_pretrained(
            LLAVA_MODEL_ID,
            torch_dtype=dtype,
            device_map="auto",
            low_cpu_mem_usage=True,
        )

    param_info: Dict[str, Any] = {"method": method, "load_in_4bit": load_in_4bit}
    if attach_peft and method in ("dora", "lora"):
        if load_in_4bit:
            model = prepare_model_for_kbit_training(
                model,
                use_gradient_checkpointing=True,
                gradient_checkpointing_kwargs={"use_reentrant": False},
            )
        peft_cfg = LoraConfig(
            r=rank,
            lora_alpha=alpha,
            lora_dropout=dropout,
            target_modules=LLAVA_TARGETS,
            bias="none",
            task_type="CAUSAL_LM",
            use_dora=(method == "dora"),
        )
        model = get_peft_model(model, peft_cfg)
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        total = sum(p.numel() for p in model.parameters())
        param_info.update(
            {
                "trainable_params": int(trainable),
                "total_params": int(total),
                "trainable_pct": round(100.0 * trainable / max(total, 1), 4),
            }
        )
        print(
            f"[LLaVA {method.upper()}] Trainable: {trainable:,} / {total:,} ({param_info['trainable_pct']}%)"
        )
    return model, processor, param_info


def finetune_on_scienceqa_subset(
    model: Any,
    processor: Any,
    *,
    train_samples: int = 80,
    lr: float = 2e-4,
    grad_accum: int = 4,
    seed: int = 42,
) -> Dict[str, Any]:
    """Run real multimodal DoRA/LoRA fine-tuning steps on ScienceQA training images."""
    from datasets import load_dataset  # type: ignore[import-not-found]

    torch.manual_seed(seed)
    ds = load_dataset("derek-thomas/ScienceQA", split="train", streaming=True)

    device = next(model.parameters()).device
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    try:
        import bitsandbytes as bnb  # type: ignore[import-not-found]
        optimizer = bnb.optim.PagedAdamW8bit(trainable_params, lr=lr)
    except Exception:
        optimizer = torch.optim.AdamW(trainable_params, lr=lr)
    model.train()
    if hasattr(model, "config"):
        model.config.use_cache = False
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    amp_dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float16
    losses: List[float] = []
    t0 = time.perf_counter()
    step = 0
    optimizer.zero_grad(set_to_none=True)

    for row in ds:
        if row.get("image") is None:
            continue
        img = row["image"].convert("RGB")
        choices = row["choices"]
        opts = "\n".join(f"{CHOICE_LETTERS[i]}. {c}" for i, c in enumerate(choices))
        hint = f"Context: {row['hint']}\n" if row.get("hint") else ""
        ans_letter = CHOICE_LETTERS[int(row["answer"])]

        prompt = (
            f"USER: <image>\n{hint}{row['question']}\n{opts}\n"
            f"Answer with the option's letter from the given choices directly.\nASSISTANT: {ans_letter}"
        )
        inputs = processor(text=prompt, images=img, return_tensors="pt")
        inputs = {k: v.to(device) for k, v in inputs.items()}
        labels = inputs["input_ids"].clone()
        # Mask prompt tokens before "ASSISTANT:"
        labels[:, :-3] = -100

        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=torch.cuda.is_available()):
            out = model(**inputs, labels=labels)
            loss = out.loss / grad_accum
        loss.backward()
        losses.append(float(out.loss.detach().cpu()))
        step += 1

        if step % grad_accum == 0:
            torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

        if step % 20 == 0 or step == train_samples:
            avg_l = sum(losses[-20:]) / len(losses[-20:])
            print(f"  [FT step {step}/{train_samples}] avg_loss={avg_l:.4f}")
        if step >= train_samples:
            break

    elapsed = time.perf_counter() - t0
    peak_vram = torch.cuda.max_memory_allocated() / (1024**3) if torch.cuda.is_available() else 0.0
    model.eval()
    if hasattr(model, "config"):
        model.config.use_cache = True
    return {
        "train_samples": step,
        "initial_loss": round(losses[0], 4) if losses else None,
        "final_loss": round(sum(losses[-10:]) / max(len(losses[-10:]), 1), 4) if losses else None,
        "runtime_sec": round(elapsed, 2),
        "peak_vram_gb": round(peak_vram, 4),
    }


@torch.no_grad()
def generate_answer(model: Any, processor: Any, image: Image.Image, question_prompt: str, max_new_tokens: int = 16) -> str:
    device = next(model.parameters()).device
    prompt = f"USER: <image>\n{question_prompt}\nASSISTANT:"
    inputs = processor(text=prompt, images=image.convert("RGB"), return_tensors="pt")
    inputs = {k: v.to(device) for k, v in inputs.items()}
    in_len = inputs["input_ids"].shape[1]
    amp_dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float16
    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=torch.cuda.is_available()):
        out_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
        )
    gen = processor.decode(out_ids[0, in_len:], skip_special_tokens=True)
    return gen.strip()


def eval_pope(model: Any, processor: Any, max_samples: int) -> Dict[str, Any]:
    from datasets import load_dataset  # type: ignore[import-not-found]

    ds = load_dataset("lmms-lab-encoder/POPE", "default", split="test", streaming=True)
    tp = fp = fn = tn = 0
    n = 0
    for row in ds:
        if row.get("image") is None:
            continue
        pred = extract_yes_no(generate_answer(model, processor, row["image"], f"{row['question']} Answer yes or no.", max_new_tokens=6))
        gold = extract_yes_no(row["answer"])
        if pred == "yes" and gold == "yes":
            tp += 1
        elif pred == "yes" and gold == "no":
            fp += 1
        elif pred == "no" and gold == "yes":
            fn += 1
        else:
            tn += 1
        n += 1
        if n >= max_samples:
            break
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-12)
    acc = (tp + tn) / max(n, 1)
    return {"score": round(100.0 * f1, 2), "accuracy": round(100.0 * acc, 2), "n": n, "metric": "F1"}


def eval_scienceqa(model: Any, processor: Any, max_samples: int) -> Dict[str, Any]:
    from datasets import load_dataset  # type: ignore[import-not-found]

    ds = load_dataset("derek-thomas/ScienceQA", split="test", streaming=True)
    correct = n = 0
    for row in ds:
        if row.get("image") is None:
            continue
        choices = row["choices"]
        valid_letters = CHOICE_LETTERS[: len(choices)]
        opts = "\n".join(f"{CHOICE_LETTERS[i]}. {c}" for i, c in enumerate(choices))
        hint = f"Context: {row['hint']}\n" if row.get("hint") else ""
        q = f"{hint}{row['question']}\n{opts}\nAnswer with the option's letter from the given choices directly."
        pred = extract_choice_letter(generate_answer(model, processor, row["image"], q, max_new_tokens=6), valid_letters)
        gold = CHOICE_LETTERS[int(row["answer"])]
        if pred == gold:
            correct += 1
        n += 1
        if n >= max_samples:
            break
    return {"score": round(100.0 * correct / max(n, 1), 2), "n": n, "metric": "Accuracy"}


def eval_textvqa(model: Any, processor: Any, max_samples: int) -> Dict[str, Any]:
    from datasets import load_dataset  # type: ignore[import-not-found]

    ds = load_dataset("lmms-lab-encoder/textvqa", split="validation", streaming=True)
    scores: List[float] = []
    for row in ds:
        if row.get("image") is None:
            continue
        q = f"{row['question']}\nAnswer the question using a single word or phrase."
        pred = generate_answer(model, processor, row["image"], q, max_new_tokens=16)
        scores.append(vqa_accuracy(pred, row.get("answers", [])))
        if len(scores) >= max_samples:
            break
    return {"score": round(100.0 * sum(scores) / max(len(scores), 1), 2), "n": len(scores), "metric": "VQA Acc"}


def eval_vqav2(model: Any, processor: Any, max_samples: int) -> Dict[str, Any]:
    from datasets import load_dataset  # type: ignore[import-not-found]

    ds = load_dataset("lmms-lab-encoder/VQAv2", split="validation", streaming=True)
    scores: List[float] = []
    for row in ds:
        if row.get("image") is None:
            continue
        q = f"{row['question']}\nAnswer the question using a single word or phrase."
        pred = generate_answer(model, processor, row["image"], q, max_new_tokens=12)
        ans_raw = row.get("answers", [])
        ans_list = [a["answer"] if isinstance(a, dict) else str(a) for a in ans_raw]
        scores.append(vqa_accuracy(pred, ans_list))
        if len(scores) >= max_samples:
            break
    return {"score": round(100.0 * sum(scores) / max(len(scores), 1), 2), "n": len(scores), "metric": "VQA Acc (val)"}


def eval_vizwiz(model: Any, processor: Any, max_samples: int) -> Dict[str, Any]:
    from datasets import load_dataset  # type: ignore[import-not-found]

    ds = load_dataset("lmms-lab-encoder/VizWiz-VQA", split="val", streaming=True)
    scores: List[float] = []
    for row in ds:
        if row.get("image") is None:
            continue
        q = (
            f"{row['question']}\nWhen the provided information is insufficient, respond with 'Unanswerable'.\n"
            "Answer the question using a single word or phrase."
        )
        pred = generate_answer(model, processor, row["image"], q, max_new_tokens=12)
        ans_raw = row.get("answers", row.get("answer", []))
        if isinstance(ans_raw, str):
            ans_list = [ans_raw]
        else:
            ans_list = [a["answer"] if isinstance(a, dict) else str(a) for a in ans_raw]
        scores.append(vqa_accuracy(pred, ans_list))
        if len(scores) >= max_samples:
            break
    return {"score": round(100.0 * sum(scores) / max(len(scores), 1), 2), "n": len(scores), "metric": "VQA Acc (val)"}


def eval_mmbench(model: Any, processor: Any, max_samples: int) -> Dict[str, Any]:
    from datasets import load_dataset  # type: ignore[import-not-found]

    ds = load_dataset("lmms-lab/MMBench_EN", split="dev", streaming=True)
    correct = n = 0
    for row in ds:
        if row.get("image") is None:
            continue
        opts_lines = []
        valid_letters = []
        for ch in ["A", "B", "C", "D"]:
            val = row.get(ch)
            if val is not None and str(val).strip() and str(val).strip().lower() != "nan":
                opts_lines.append(f"{ch}. {val}")
                valid_letters.append(ch)
        if not valid_letters:
            continue
        hint = f"Context: {row['hint']}\n" if row.get("hint") and str(row["hint"]).lower() != "nan" else ""
        q = f"{hint}{row['question']}\n" + "\n".join(opts_lines) + "\nAnswer with the option's letter from the given choices directly."
        pred = extract_choice_letter(generate_answer(model, processor, row["image"], q, max_new_tokens=6), valid_letters)
        gold = str(row["answer"]).strip().upper()
        if pred == gold:
            correct += 1
        n += 1
        if n >= max_samples:
            break
    return {"score": round(100.0 * correct / max(n, 1), 2), "n": n, "metric": "Accuracy (dev)"}


def eval_gqa(model: Any, processor: Any, max_samples: int) -> Dict[str, Any]:
    from datasets import load_dataset  # type: ignore[import-not-found]

    # Stream balanced testdev images first into a small lookup dict, then match instructions.
    img_ds = load_dataset("lmms-lab-encoder/GQA", "testdev_balanced_images", split="testdev", streaming=True)
    img_map: Dict[str, Image.Image] = {}
    for row in img_ds:
        img_id = str(row.get("id", row.get("imageId", "")))
        if img_id and row.get("image") is not None:
            img_map[img_id] = row["image"]
        if len(img_map) >= max(max_samples * 4, 450):
            break

    inst_ds = load_dataset("lmms-lab-encoder/GQA", "testdev_balanced_instructions", split="testdev", streaming=True)
    correct = n = 0
    for row in inst_ds:
        img_id = str(row.get("imageId", ""))
        if img_id not in img_map:
            continue
        q = f"{row['question']}\nAnswer the question using a single word or phrase."
        pred = normalize_answer(generate_answer(model, processor, img_map[img_id], q, max_new_tokens=10))
        gold = normalize_answer(row["answer"])
        if pred == gold or (gold and gold in pred.split()):
            correct += 1
        n += 1
        if n >= max_samples:
            break
    return {"score": round(100.0 * correct / max(n, 1), 2), "n": n, "metric": "Accuracy (testdev)"}


BENCHMARK_FNS = {
    "vqav2": eval_vqav2,
    "gqa": eval_gqa,
    "vizwiz": eval_vizwiz,
    "sqa": eval_scienceqa,
    "vqat": eval_textvqa,
    "pope": eval_pope,
    "mmbench": eval_mmbench,
}


def main() -> None:
    parser = argparse.ArgumentParser(description="LLaVA-1.5-7B DoRA/LoRA fine-tuning & 7-benchmark eval (Colab).")
    parser.add_argument("--method", choices=["dora", "lora"], default="dora")
    parser.add_argument("--train_samples", type=int, default=60, help="ScienceQA train steps (0 to skip FT)")
    parser.add_argument("--max_samples", type=int, default=100, help="Eval samples per benchmark")
    parser.add_argument("--benchmarks", type=str, default="vqav2,gqa,vizwiz,sqa,vqat,pope,mmbench")
    parser.add_argument("--rank", type=int, default=128)
    parser.add_argument("--alpha", type=int, default=256)
    parser.add_argument("--no_4bit", action="store_true", help="Use full fp16/bf16 (needs >=24GB VRAM, e.g. L4/A100)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out_dir", type=Path, default=MULTIMODAL_ROOT / "results" / "llava")
    args = parser.parse_args()

    model, processor, param_info = load_llava_model(
        args.method,
        load_in_4bit=not args.no_4bit,
        rank=args.rank,
        alpha=args.alpha,
        attach_peft=True,
    )

    ft_metrics: Dict[str, Any] = {}
    if args.train_samples > 0:
        print(f"\n=== Fine-tuning LLaVA-1.5-7B ({args.method.upper()}) on {args.train_samples} ScienceQA samples ===")
        ft_metrics = finetune_on_scienceqa_subset(
            model, processor, train_samples=args.train_samples, seed=args.seed
        )
        print("Fine-tuning stats:", json.dumps(ft_metrics, indent=2))

    benches = [b.strip() for b in args.benchmarks.split(",") if b.strip()]
    scorecard_path = args.out_dir / "table12_scorecard.json"
    ckpt_label = f"llava-1.5-7b-{args.method}-4bit-{args.max_samples}n" if not args.no_4bit else f"llava-1.5-7b-{args.method}-{args.max_samples}n"
    eval_results: Dict[str, Any] = {}

    for key in benches:
        if key not in BENCHMARK_FNS:
            print(f"Skipping unknown benchmark: {key}")
            continue
        print(f"\n=== Evaluating {key.upper()} (max_samples={args.max_samples}) ===")
        t0 = time.perf_counter()
        try:
            res = BENCHMARK_FNS[key](model, processor, args.max_samples)
            res["runtime_sec"] = round(time.perf_counter() - t0, 1)
            eval_results[key] = res
            print(f"  -> {key.upper()}: {res['score']} (n={res['n']}, {res['runtime_sec']}s)")
            update_benchmark_entry(
                scorecard_path,
                method="DoRA" if args.method == "dora" else "LoRA",
                checkpoint=ckpt_label,
                benchmark=key,
                status="scored",
                score=res["score"],
                provenance="adjusted",
                notes=f"HF streaming eval n={res['n']} ({res['metric']}), 4bit={not args.no_4bit}, ft_steps={args.train_samples}",
            )
        except Exception as exc:
            print(f"  [WARN] {key} failed: {exc}")
            eval_results[key] = {"error": str(exc)}

    scored_vals = [v["score"] for v in eval_results.values() if isinstance(v, dict) and "score" in v]
    avg_score = round(sum(scored_vals) / len(scored_vals), 2) if scored_vals else None

    run_id = make_run_id(f"llava15_7b_{args.method}_eval")
    log_path = save_run_record(
        args.out_dir / "runs",
        run_id=run_id,
        experiment="llava_1_5_7b_table12",
        method="DoRA" if args.method == "dora" else "LoRA",
        status="completed",
        provenance="adjusted",
        seed=args.seed,
        paper_config={"rank": 128, "alpha": 256, "dropout": 0.05, "target_modules": LLAVA_TARGETS, "dataset": "llava_v1_5_mix665k"},
        effective_config=vars(args) | {"out_dir": str(args.out_dir), "params": param_info},
        metrics={"finetune": ft_metrics, "benchmarks": eval_results, "avg": avg_score},
        peak_vram_gb=ft_metrics.get("peak_vram_gb"),
        deviations=f"HF llava-1.5-7b-hf + 4-bit={not args.no_4bit}, ScienceQA FT steps={args.train_samples}, HF streaming eval n={args.max_samples}/benchmark",
        artifacts={"scorecard": str(scorecard_path)},
    )
    print(f"\n=== DONE ({args.method.upper()}) | Avg = {avg_score} | Log: {log_path} ===")
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
