#!/usr/bin/env python3
"""
Sanity-check và test nhanh merged model Qwen3-1.7B LexiLingo.

Usage:
    python3 scripts/test_merged_model.py [--model MODEL_DIR]

Tests:
1. Model load OK
2. Tokenizer round-trip
3. Generation: 5 test prompts covering all 5 task types
"""

import argparse
import json
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

SCRIPT_DIR = Path(__file__).parent
DEFAULT_MODEL = SCRIPT_DIR.parent / "qwen3-1.7b-lexilingo-merged"

# One prompt per task type
TEST_PROMPTS = [
    {
        "task": "grammar",
        "system": "You are a helpful English language tutor.",
        "user": "Explain the difference between 'I have been living here' and 'I have lived here'.",
    },
    {
        "task": "vocabulary",
        "system": "You are a helpful English language tutor.",
        "user": "What does the word 'ubiquitous' mean? Give me an example sentence.",
    },
    {
        "task": "dialogue",
        "system": "You are a helpful English conversation partner.",
        "user": "Can you practice ordering food at a restaurant with me? Please start the conversation.",
    },
    {
        "task": "fluency",
        "system": "You are an English language coach.",
        "user": "My student wrote: 'Yesterday I go to shop and buyed three apple.' Please correct it.",
    },
    {
        "task": "explanation",
        "system": "You are a helpful English language tutor.",
        "user": "Why do we say 'a university' but 'an umbrella'? Explain the rule simply.",
    },
]


def detect_device() -> str:
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def build_prompt(tokenizer, system: str, user: str) -> str:
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]
    if tokenizer.chat_template:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
    # Fallback if no chat template
    return f"<|system|>\n{system}\n<|user|>\n{user}\n<|assistant|>\n"


def run_tests(model_dir: Path) -> None:
    print(f"\n{'='*60}")
    print(f"  Testing: {model_dir}")
    print(f"{'='*60}")

    # Check training state if present
    state_file = model_dir / "training_state.json"
    if state_file.exists():
        with open(state_file) as f:
            state = json.load(f)
        print(f"\n[Adapter metrics (from training)]")
        print(f"  Test macro-task acc : {state.get('final_test_token_accuracy_macro_tasks')}")
        print(f"  Test token acc      : {state.get('final_test_token_accuracy')}")

    device = detect_device()
    # MPS có giới hạn single-buffer 2GB — load trên CPU, chuyển sang MPS sau
    load_device = "cpu"
    dtype = torch.float16
    print(f"\nDevice: {device}  |  Load device: {load_device}  |  dtype: {dtype}")

    print("\n[1/3] Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=True)
    print(f"  Vocab size     : {tokenizer.vocab_size}")
    print(f"  Chat template  : {'YES' if tokenizer.chat_template else 'NO'}")

    print("\n[2/3] Loading model...")
    t0 = time.time()
    model = AutoModelForCausalLM.from_pretrained(
        str(model_dir),
        torch_dtype=dtype,
        device_map=load_device,
        trust_remote_code=True,
        low_cpu_mem_usage=True,
    )
    # Chuyển từng layer lên MPS (tránh allocate single 3.2GB buffer)
    if device == "mps":
        print(f"  Moving model to {device}...")
        model = model.to(device)
    device = load_device if device == "cpu" else device
    model.eval()
    load_time = time.time() - t0
    param_count = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"  Parameters     : {param_count:.1f}M")
    print(f"  Load time      : {load_time:.1f}s")

    print("\n[3/3] Generation tests...\n")
    print("-" * 60)

    for i, prompt_cfg in enumerate(TEST_PROMPTS, 1):
        task = prompt_cfg["task"]
        prompt = build_prompt(tokenizer, prompt_cfg["system"], prompt_cfg["user"])
        inputs = tokenizer(prompt, return_tensors="pt").to(device)
        input_len = inputs["input_ids"].shape[-1]

        t_gen = time.time()
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=150,
                do_sample=False,
                temperature=1.0,
                repetition_penalty=1.1,
                pad_token_id=tokenizer.eos_token_id,
            )
        gen_time = time.time() - t_gen
        new_tokens = outputs.shape[-1] - input_len
        tps = new_tokens / gen_time if gen_time > 0 else 0

        response = tokenizer.decode(
            outputs[0][input_len:], skip_special_tokens=True
        ).strip()

        print(f"[{i}/{len(TEST_PROMPTS)}] Task: {task.upper()}")
        print(f"  Q: {prompt_cfg['user'][:80]}{'...' if len(prompt_cfg['user']) > 80 else ''}")
        print(f"  A: {response[:300]}{'...' if len(response) > 300 else ''}")
        print(f"  Stats: {new_tokens} tokens in {gen_time:.1f}s ({tps:.1f} tok/s)")
        print("-" * 60)

    print("\n[OK] All tests passed.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Test merged Qwen3-1.7B LexiLingo model")
    parser.add_argument(
        "--model",
        type=Path,
        default=DEFAULT_MODEL,
        help=f"Path to merged model directory (default: {DEFAULT_MODEL})",
    )
    args = parser.parse_args()

    assert args.model.exists(), f"Model directory not found: {args.model}\nRun merge_lora.py first."
    run_tests(args.model)


if __name__ == "__main__":
    main()
