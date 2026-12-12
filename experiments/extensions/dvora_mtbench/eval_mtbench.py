"""Generate MT-Bench multi-turn answers and judge scores with per-question Drive resume."""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import urllib.request
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

EXT_ROOT = Path(__file__).resolve().parents[1]
if str(EXT_ROOT) not in sys.path:
    sys.path.insert(0, str(EXT_ROOT))

from common import (  # noqa: E402
    RunTimer,
    append_jsonl_durable,
    atomic_write_json,
    load_done_ids,
    resolve_run_dir,
)
from dvora_mtbench.dvora_adapter import inject_adapters, load_adapter_state_dict  # noqa: E402

FASTCHAT_MTBENCH_URL = (
    "https://raw.githubusercontent.com/lm-sys/FastChat/main/fastchat/llm_judge/data/mt_bench/question.jsonl"
)

JUDGE_PROMPT = (
    "Please act as an impartial judge and evaluate the quality of the response provided by an AI assistant "
    "to the user question displayed below. Rate the response on a scale of 1 to 10.\n\n"
    "[Question]\n{question}\n\n[Assistant Answer]\n{answer}\n\n"
    "Respond with a brief explanation followed strictly by `Rating: [[score]]`, where score is a number from 1 to 10."
)


def load_mtbench_questions(cache_path: Path, max_questions: int) -> list[dict]:
    if not cache_path.exists():
        try:
            from datasets import load_dataset

            ds = load_dataset("HuggingFaceH4/mt_bench_prompts", split="train")
            rows = [
                {
                    "question_id": int(row["question_id"]),
                    "category": row["category"],
                    "turns": list(row["prompt"]),
                }
                for row in ds
            ]
        except Exception:
            with urllib.request.urlopen(FASTCHAT_MTBENCH_URL, timeout=30) as resp:
                rows = [json.loads(line) for line in resp.read().decode("utf-8").splitlines() if line.strip()]
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    else:
        rows = [json.loads(line) for line in cache_path.read_text(encoding="utf-8").splitlines() if line.strip()]

    rows.sort(key=lambda r: int(r["question_id"]))
    if max_questions > 0:
        rows = rows[:max_questions]
    return rows


def generate_reply(model, tokenizer, history: list[tuple[str, str]], user_msg: str, max_new_tokens: int) -> str:
    parts = ["A chat between a curious user and an artificial intelligence assistant.\n"]
    for prev_u, prev_a in history:
        parts.append(f"USER: {prev_u}\nASSISTANT: {prev_a}\n")
    parts.append(f"USER: {user_msg}\nASSISTANT:")
    prompt = "".join(parts)
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
        )
    new_tokens = output_ids[0, inputs["input_ids"].shape[1] :]
    return tokenizer.decode(new_tokens, skip_special_tokens=True).strip()


def extract_score(text: str) -> float | None:
    match = re.search(r"\[\[(\d+(?:\.\d+)?)\]\]", text)
    if match:
        return float(match.group(1))
    fallback = re.search(r"Rating:\s*(\d+(?:\.\d+)?)", text, flags=re.IGNORECASE)
    return float(fallback.group(1)) if fallback else None


def build_judge_fn(args: argparse.Namespace):
    if args.judge_backend == "none":
        return None
    if args.judge_backend == "colab_ai":
        from google.colab import ai  # type: ignore

        return lambda prompt: ai.generate_text(prompt)
    if args.judge_backend == "openai":
        from openai import OpenAI  # type: ignore

        client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"), base_url=args.openai_base_url)

        def call_openai(prompt: str) -> str:
            resp = client.chat.completions.create(
                model=args.judge_model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.0,
            )
            return resp.choices[0].message.content or ""

        return call_openai

    # Local 4-bit HuggingFace judge
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16, bnb_4bit_quant_type="nf4")
    j_tok = AutoTokenizer.from_pretrained(args.judge_model, use_fast=True)
    j_model = AutoModelForCausalLM.from_pretrained(args.judge_model, quantization_config=bnb, device_map="auto")
    j_model.eval()

    def call_hf(prompt: str) -> str:
        messages = [{"role": "user", "content": prompt}]
        if hasattr(j_tok, "apply_chat_template"):
            text = j_tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        else:
            text = prompt + "\n"
        inputs = j_tok(text, return_tensors="pt").to(j_model.device)
        with torch.no_grad():
            out = j_model.generate(**inputs, max_new_tokens=256, do_sample=False)
        return j_tok.decode(out[0, inputs["input_ids"].shape[1] :], skip_special_tokens=True)

    return call_hf


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate trained adapter on MT-Bench with crash-safe resume.")
    parser.add_argument("--run_name", required=True)
    parser.add_argument("--drive_root", default=None)
    parser.add_argument("--max_questions", type=int, default=40, help="Use 80 for full MT-Bench or 30-40 for fast runs.")
    parser.add_argument("--max_new_tokens", type=int, default=256)
    parser.add_argument("--judge_backend", choices=("none", "colab_ai", "openai", "hf_local"), default="none")
    parser.add_argument("--judge_model", default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--openai_base_url", default=None)
    return parser.parse_args()


def score_answers_with_judge(
    run_dir: Path,
    cfg: dict,
    judge_fn,
    *,
    judge_backend: str,
    judge_model: str,
    timer: RunTimer | None = None,
) -> dict:
    """Score saved answers in Drive line-by-line so interrupted judging resumes cleanly."""
    timer = timer or RunTimer()
    answers_path = run_dir / "mtbench_answers.jsonl"
    judgments_path = run_dir / f"mtbench_judgments_{judge_backend}.jsonl"
    done_judged = load_done_ids(judgments_path, id_key="question_id")
    answer_rows = [json.loads(line) for line in answers_path.read_text(encoding="utf-8").splitlines() if line.strip()]

    for row in answer_rows:
        qid = str(row["question_id"])
        if qid in done_judged:
            continue
        scores: list[float] = []
        raw_reviews: list[str] = []
        for turn_q, turn_a in zip(row["turns"], row["responses"]):
            review = judge_fn(JUDGE_PROMPT.format(question=turn_q, answer=turn_a))
            raw_reviews.append(review)
            parsed = extract_score(review)
            if parsed is not None:
                scores.append(parsed)
        avg_q = sum(scores) / len(scores) if scores else None
        append_jsonl_durable(
            judgments_path,
            {
                "question_id": row["question_id"],
                "category": row["category"],
                "turn_scores": scores,
                "score": avg_q,
                "reviews": raw_reviews,
            },
        )
        print(f"[judge] question_id={qid} score={avg_q}")

    all_judged = [json.loads(line) for line in judgments_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    valid_scores = [r["score"] for r in all_judged if r.get("score") is not None]
    summary = {
        "run_name": run_dir.name,
        "method": cfg["method"],
        "model_name": cfg["model_name"],
        "num_samples": cfg["num_samples"],
        "judge_backend": judge_backend,
        "judge_model": judge_model,
        "num_scored_questions": len(valid_scores),
        "avg_mtbench_score": round(sum(valid_scores) / len(valid_scores), 3) if valid_scores else None,
        "elapsed_sec": timer.elapsed_sec(),
    }
    atomic_write_json(run_dir / "mtbench_summary.json", summary)
    print(f"[done] Summary: {summary}")
    return summary


def main() -> None:
    args = parse_args()
    timer = RunTimer()
    run_dir = resolve_run_dir("dvora_mtbench", args.run_name, args.drive_root)
    cfg = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    questions = load_mtbench_questions(run_dir.parent / "mt_bench_questions.jsonl", args.max_questions)

    answers_path = run_dir / "mtbench_answers.jsonl"
    done_answers = load_done_ids(answers_path, id_key="question_id")

    if len(done_answers) < len(questions):
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else (
            torch.float16 if torch.cuda.is_available() else torch.float32
        )
        tokenizer = AutoTokenizer.from_pretrained(cfg["model_name"], use_fast=True)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        model = AutoModelForCausalLM.from_pretrained(cfg["model_name"], torch_dtype=dtype)
        inject_adapters(
            model,
            cfg["method"],
            rank=int(cfg["rank"]),
            alpha=cfg.get("alpha"),
            dropout=0.0,
            vera_seed=int(cfg["seed"]),
        )
        state = torch.load(run_dir / "final_adapter" / "adapter_state.pt", map_location="cpu", weights_only=False)
        load_adapter_state_dict(model, state)
        model.to(device).eval()

        for q in questions:
            qid = str(q["question_id"])
            if qid in done_answers:
                continue
            history: list[tuple[str, str]] = []
            turn_outputs: list[str] = []
            for turn_prompt in q["turns"]:
                reply = generate_reply(model, tokenizer, history, turn_prompt, args.max_new_tokens)
                history.append((turn_prompt, reply))
                turn_outputs.append(reply)
            append_jsonl_durable(
                answers_path,
                {
                    "question_id": q["question_id"],
                    "category": q["category"],
                    "turns": q["turns"],
                    "responses": turn_outputs,
                },
            )
            print(f"[generate] question_id={qid} saved")
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    judge_fn = build_judge_fn(args)
    if judge_fn is None:
        print(f"[done] Answers saved at {answers_path}. Re-run with --judge_backend to score.")
        return

    score_answers_with_judge(
        run_dir,
        cfg,
        judge_fn,
        judge_backend=args.judge_backend,
        judge_model="google.colab.ai" if args.judge_backend == "colab_ai" else args.judge_model,
        timer=timer,
    )


if __name__ == "__main__":
    main()
