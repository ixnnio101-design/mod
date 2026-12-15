from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import sys
from pathlib import Path


def log(message: str) -> None:
    print(message, flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="Quality-gated CPU LoRA fine-tuning for NEXUS/Qwen3.")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--adapter-out", required=True)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--ram-limit-gb", type=float, default=9.0)
    args = parser.parse_args()
    if not 10 <= args.steps <= 10000:
        raise SystemExit("--steps must be between 10 and 10000")
    if not 4 <= args.ram_limit_gb <= 12:
        raise SystemExit("--ram-limit-gb must be between 4 and 12")

    try:
        import psutil
        import torch
        from peft import LoraConfig, PeftModel, get_peft_model
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        log("Missing optional fine-tuning packages. Install requirements.txt again.")
        log(f"Import error: {exc}")
        return 2

    torch.set_num_threads(min(4, os.cpu_count() or 4))
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    torch.manual_seed(42)
    random.seed(42)

    dataset_path = Path(args.dataset)
    examples = []
    with dataset_path.open(encoding="utf-8") as handle:
        for line in handle:
            try:
                item = json.loads(line)
                prompt, answer = item.get("prompt", "").strip(), item.get("answer", "").strip()
                if prompt and answer:
                    examples.append({"prompt": prompt, "answer": answer})
            except (json.JSONDecodeError, AttributeError):
                continue
    if len(examples) < 50:
        log(f"Need at least 50 valid examples; found {len(examples)}.")
        return 2
    random.shuffle(examples)
    split = max(10, int(len(examples) * 0.2))
    validation, training = examples[:split], examples[split:]
    if len(training) < 40:
        log("Not enough training examples after validation split; need at least 40.")
        return 2

    process = psutil.Process()
    budget = int(args.ram_limit_gb * 1024**3)

    min_system_available = 1.5 * 1024**3

    def check_memory() -> None:
        used = process.memory_info().rss
        available = psutil.virtual_memory().available
        if used > budget:
            raise MemoryError(
                f"Process RAM budget exceeded: {used / 1024**3:.2f} GiB used, "
                f"limit {args.ram_limit_gb:.2f} GiB. Active adapter was not changed."
            )
        if available < min_system_available:
            raise MemoryError(
                f"System has only {available / 1024**3:.2f} GiB RAM available; "
                "training stopped to preserve 1.5 GiB for Windows and other processes. "
                "Active adapter was not changed."
            )

    model_id = "Qwen/Qwen3-0.6B"
    log(f"Loading {model_id} on CPU in FP32; GPU is deliberately disabled for predictable memory use.")
    tokenizer = AutoTokenizer.from_pretrained(model_id, use_fast=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    check_memory()
    model = AutoModelForCausalLM.from_pretrained(
        model_id, torch_dtype=torch.float32, low_cpu_mem_usage=True,
        attn_implementation="eager",
    )
    check_memory()
    model.config.use_cache = False
    model.gradient_checkpointing_enable()
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()

    # Keep complete answers and prompts; never silently train on truncated targets.
    max_length = 512

    def encode(item):
        messages = [{"role": "user", "content": item["prompt"]}]
        try:
            prompt_text = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
        except TypeError:
            prompt_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        prompt_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
        answer_ids = tokenizer(item["answer"] + (tokenizer.eos_token or ""), add_special_tokens=False)["input_ids"]
        if len(answer_ids) > max_length // 2 or len(prompt_ids) + len(answer_ids) > max_length:
            return None
        ids = prompt_ids + answer_ids
        labels = [-100] * len(prompt_ids) + answer_ids
        return (
            torch.tensor([ids], dtype=torch.long),
            torch.tensor([labels], dtype=torch.long),
        )

    encoded_train = [pair for item in training if (pair := encode(item)) is not None]
    encoded_valid = [pair for item in validation if (pair := encode(item)) is not None]
    log(
        f"Usable examples after length checks: {len(encoded_train)} train, "
        f"{len(encoded_valid)} validation."
    )
    if len(encoded_train) < 40 or len(encoded_valid) < 10:
        log("Too many examples exceed the 512-token sequence budget; need at least 40 train and 10 validation examples.")
        return 2
    check_memory()
    adapter_out = Path(args.adapter_out)
    adapter_out.parent.mkdir(parents=True, exist_ok=True)
    active_exists = (adapter_out / "adapter_config.json").is_file()
    if active_exists:
        log("Continuing from the currently accepted LoRA adapter.")
        model = PeftModel.from_pretrained(model, str(adapter_out), is_trainable=True)
    else:
        config = LoraConfig(
            r=8, lora_alpha=16, lora_dropout=0.05, bias="none",
            task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        )
        model = get_peft_model(model, config)
    model.train()
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    log(f"Trainable parameters: {trainable:,} / {total:,} ({100 * trainable / total:.3f}%).")
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=8e-5)

    def evaluate(items) -> float:
        model.eval()
        losses = []
        with torch.no_grad():
            for ids, labels in items:
                output = model(input_ids=ids, labels=labels)
                losses.append(float(output.loss.detach()))
        model.train()
        return sum(losses) / max(1, len(losses))

    check_memory()
    baseline = evaluate(encoded_valid)
    log(f"Baseline validation loss: {baseline:.6f}")
    optimizer.zero_grad(set_to_none=True)
    for step in range(1, args.steps + 1):
        ids, labels = random.choice(encoded_train)
        output = model(input_ids=ids, labels=labels)
        group_start = ((step - 1) // 4) * 4
        group_size = min(4, args.steps - group_start)
        loss = output.loss / group_size
        loss.backward()
        if step % 4 == 0 or step == args.steps:
            torch.nn.utils.clip_grad_norm_((p for p in model.parameters() if p.requires_grad), 1.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
        check_memory()
        if step == 1 or step % 10 == 0 or step == args.steps:
            log(f"step {step}/{args.steps} train_loss={float(output.loss.detach()):.6f} "
                f"validation_loss=pending rss_gb={process.memory_info().rss / 1024**3:.2f}")
    candidate = evaluate(encoded_valid)
    log(f"Candidate validation loss: {candidate:.6f}")
    improvement = baseline - candidate
    minimum_improvement = max(0.01, abs(baseline) * 0.01)
    log(f"Required validation-loss improvement: {minimum_improvement:.6f}")
    if improvement > minimum_improvement:
        candidate_dir = adapter_out.with_name(adapter_out.name + ".candidate")
        backup_dir = adapter_out.with_name(adapter_out.name + ".previous")
        if candidate_dir.exists():
            shutil.rmtree(candidate_dir)
        model.save_pretrained(candidate_dir, safe_serialization=True)
        if adapter_out.exists():
            if backup_dir.exists():
                shutil.rmtree(backup_dir)
            adapter_out.rename(backup_dir)
        try:
            candidate_dir.rename(adapter_out)
        except BaseException:
            if backup_dir.exists() and not adapter_out.exists():
                backup_dir.rename(adapter_out)
            raise
        log(f"Quality gate: accepted adapter (validation loss improved by {improvement:.6f}).")
        log(f"Active adapter saved to {adapter_out}.")
        if backup_dir.exists():
            log(f"Previous accepted adapter retained for rollback at {backup_dir}.")
    else:
        log(
            f"Quality gate: rejected candidate (baseline={baseline:.6f}, "
            f"candidate={candidate:.6f}, improvement={improvement:.6f}). "
            "Existing adapter remains unchanged."
        )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except MemoryError as exc:
        log(str(exc))
        raise SystemExit(3)
    except KeyboardInterrupt:
        log("Training interrupted. Existing accepted adapter remains unchanged.")
        raise SystemExit(130)
