#!/usr/bin/env python3
"""
Merge LoRA adapter (unified_lora_adapter) into Qwen3-1.7B base model.

Usage:
    python3 scripts/merge_lora.py [--output OUTPUT_DIR]

The script:
1. Downloads Qwen/Qwen3-1.7B base model (if not cached)
2. Loads the LoRA adapter from ../unified_lora_adapter/
3. Merges via merge_and_unload()
4. Saves merged weights + tokenizer to OUTPUT_DIR
"""

import argparse
import json
import os
import shutil
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

SCRIPT_DIR = Path(__file__).parent
ADAPTER_DIR = SCRIPT_DIR.parent / "unified_lora_adapter"
DEFAULT_OUTPUT = SCRIPT_DIR.parent / "qwen3-1.7b-lexilingo-merged"

# Base model to use on Mac (full-precision, not 4-bit BnB which is CUDA-only)
BASE_MODEL_ID = "Qwen/Qwen3-1.7B"


def print_header(msg: str) -> None:
    print(f"\n{'='*60}")
    print(f"  {msg}")
    print(f"{'='*60}")


def load_training_summary(adapter_dir: Path) -> dict:
    state_file = adapter_dir / "training_state.json"
    if state_file.exists():
        with open(state_file) as f:
            state = json.load(f)
        print("\n[Training Summary]")
        print(f"  Status : {state.get('status')}")
        print(f"  Epochs : {state['training_config']['num_train_epochs']}")
        print(f"  Best eval macro-task acc : {state.get('best_metric', 'N/A')}")
        print(f"  Test  token acc          : {state.get('final_test_token_accuracy', 'N/A')}")
        print(f"  Test  macro-task acc     : {state.get('final_test_token_accuracy_macro_tasks', 'N/A')}")
        per_task = state["split_eval_results"]["test"]
        print("\n  Per-task (test):")
        for key in ["dialogue", "fluency", "grammar", "vocabulary", "explanation"]:
            val = per_task.get(f"test_task_{key}_token_acc", "N/A")
            print(f"    {key:<12}: {val}")
        return state
    return {}


def detect_device() -> str:
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def merge(adapter_dir: Path, output_dir: Path, base_model_id: str = BASE_MODEL_ID) -> None:
    print_header("Checking adapter")
    adapter_dir = adapter_dir.resolve()
    assert adapter_dir.exists(), f"Adapter not found: {adapter_dir}"

    load_training_summary(adapter_dir)

    adapter_config_path = adapter_dir / "adapter_config.json"
    with open(adapter_config_path) as f:
        adapter_cfg = json.load(f)
    print(f"\nAdapter info:")
    print(f"  LoRA rank       : {adapter_cfg['r']}")
    print(f"  LoRA alpha      : {adapter_cfg['lora_alpha']}")
    print(f"  Target modules  : {adapter_cfg['target_modules']}")
    print(f"  Original base   : {adapter_cfg['base_model_name_or_path']}")
    print(f"  Using base      : {base_model_id}  (full-precision, Mac-compatible)")

    device = detect_device()
    # Merge phải chạy trên CPU — MPS có giới hạn buffer 2GB, CUDA cần bitsandbytes
    # Sau khi merge xong mới load inference model lên MPS/CUDA
    merge_device = "cpu"
    dtype = torch.float16
    print(f"\nInference device: {device}  |  Merge device: {merge_device}  |  dtype: {dtype}")

    print_header("Loading base model")
    print(f"  {base_model_id}")
    base_model = AutoModelForCausalLM.from_pretrained(
        base_model_id,
        torch_dtype=dtype,
        device_map=merge_device,
        trust_remote_code=True,
        low_cpu_mem_usage=True,
    )

    print_header("Loading tokenizer")
    # Prefer tokenizer from adapter dir (may have custom chat_template)
    tokenizer = AutoTokenizer.from_pretrained(
        adapter_dir,
        trust_remote_code=True,
    )
    print(f"  Vocab size: {tokenizer.vocab_size}")
    if tokenizer.chat_template:
        print("  Custom chat_template: YES")

    print_header("Applying LoRA adapter")
    model = PeftModel.from_pretrained(
        base_model,
        str(adapter_dir),
        is_trainable=False,
    )

    print_header("Merging weights (merge_and_unload)")
    merged_model = model.merge_and_unload()
    print("  Merge complete.")

    print_header(f"Saving merged model to:\n  {output_dir}")
    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    # Save with safetensors
    merged_model.save_pretrained(str(output_dir), safe_serialization=True)
    tokenizer.save_pretrained(str(output_dir))

    # Copy training_state.json for reference
    shutil.copy(adapter_dir / "training_state.json", output_dir / "training_state.json")

    # Write a model card
    model_card = f"""---
base_model: {base_model_id}
adapter_source: unified_lora_adapter
merged: true
---

# Qwen3-1.7B LexiLingo (Merged)

Full merged model: LoRA adapter applied to {base_model_id}.

## Adapter training results
- Eval macro-task accuracy : {load_training_summary(adapter_dir).get('best_metric', 'N/A')}
- Test token accuracy      : {load_training_summary(adapter_dir).get('final_test_token_accuracy', 'N/A')}
- Test macro-task accuracy : {load_training_summary(adapter_dir).get('final_test_token_accuracy_macro_tasks', 'N/A')}

## Tasks
dialogue · grammar · vocabulary · fluency · explanation
"""
    (output_dir / "README.md").write_text(model_card)

    print("\n[Done]")
    print(f"  Merged model saved to: {output_dir}")
    print(f"  Files: {[f.name for f in sorted(output_dir.iterdir())]}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge LoRA adapter into Qwen3-1.7B")
    parser.add_argument(
        "--adapter",
        type=Path,
        default=ADAPTER_DIR,
        help=f"Path to LoRA adapter directory (default: {ADAPTER_DIR})",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help=f"Output directory for merged model (default: {DEFAULT_OUTPUT})",
    )
    parser.add_argument(
        "--base",
        type=str,
        default=BASE_MODEL_ID,
        help=f"Base model HF repo or local path (default: {BASE_MODEL_ID})",
    )
    args = parser.parse_args()
    merge(args.adapter, args.output, base_model_id=args.base)


if __name__ == "__main__":
    main()
