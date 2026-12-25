import argparse
import json
import random
import time
from pathlib import Path

# Import unsloth before transformers/peft so its fused kernels & patches apply
from unsloth import FastLanguageModel, is_bfloat16_supported

import torch
from torch.utils.data import Dataset
from transformers import DataCollatorForSeq2Seq, Trainer, TrainingArguments


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-tune Qwen2.5-3B on Magicoder OSS-Instruct with Unsloth.")
    parser.add_argument("--model-path", default="./Qwen2.5-3B", help="Base model directory")
    parser.add_argument(
        "--data-path",
        default="./data/data-oss_instruct-decontaminated.jsonl",
        help="Path to Magicoder JSONL file",
    )
    parser.add_argument("--output-dir", default="./qwen2.5-3b-coder-unsloth", help="Where to save LoRA adapter")
    parser.add_argument("--lang", default=None, help="Optional language filter, e.g. 'python'")
    parser.add_argument("--max-samples", type=int, default=None, help="Optional cap on training samples")
    parser.add_argument("--max-seq-len", type=int, default=768, help="Max tokenized sequence length")
    parser.add_argument("--epochs", type=float, default=1.0, help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=1, help="Per-device train batch size")
    parser.add_argument("--grad-accum", type=int, default=16, help="Gradient accumulation steps")
    parser.add_argument("--lr", type=float, default=2e-4, help="Learning rate")
    parser.add_argument("--lora-r", type=int, default=16, help="LoRA rank")
    parser.add_argument("--lora-alpha", type=int, default=32, help="LoRA alpha")
    parser.add_argument("--load-in-4bit", action="store_true", default=None, help="Force 4-bit QLoRA")
    parser.add_argument("--no-4bit", action="store_true", help="Disable 4-bit QLoRA even on <= 12 GB GPUs")
    return parser.parse_args()


def build_prompt_and_response(tokenizer, problem: str, solution: str) -> tuple[str, str]:
    prompt_messages = [{"role": "user", "content": problem}]
    full_messages = [
        {"role": "user", "content": problem},
        {"role": "assistant", "content": solution},
    ]
    prompt_text = tokenizer.apply_chat_template(
        prompt_messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    full_text = tokenizer.apply_chat_template(
        full_messages,
        tokenize=False,
        add_generation_prompt=False,
    )
    return prompt_text, full_text


class LazyCodingDataset(Dataset):
    """Tokenizes JSONL samples on the fly in RAM with zero disk cache."""

    def __init__(self, samples: list[tuple[str, str]], tokenizer, max_seq_len: int) -> None:
        self.samples = samples
        self.tokenizer = tokenizer
        self.max_seq_len = max_seq_len

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict:
        problem, solution = self.samples[idx]
        prompt_text, full_text = build_prompt_and_response(self.tokenizer, problem, solution)
        prompt_ids = self.tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
        full_enc = self.tokenizer(
            full_text,
            truncation=True,
            max_length=self.max_seq_len,
            add_special_tokens=False,
        )
        input_ids = full_enc["input_ids"]
        attention_mask = full_enc["attention_mask"]

        prompt_len = min(len(prompt_ids), len(input_ids))
        labels = [-100] * prompt_len + input_ids[prompt_len:]
        if not any(lbl != -100 for lbl in labels):
            # Ensure at least the last token has a valid label so loss never becomes NaN
            labels[-1] = input_ids[-1]

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        }


class TokenCountingCollator(DataCollatorForSeq2Seq):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.total_tokens = 0

    def __call__(self, features, return_tensors=None):
        batch = super().__call__(features, return_tensors=return_tensors)
        if "attention_mask" in batch:
            self.total_tokens += int(batch["attention_mask"].sum().item())
        return batch


def load_jsonl_samples(data_path: str, lang: str | None, max_samples: int | None) -> list[tuple[str, str]]:
    samples: list[tuple[str, str]] = []
    with open(data_path, "r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            if lang and row.get("lang") != lang:
                continue
            problem = row.get("problem")
            solution = row.get("solution")
            if problem and solution:
                samples.append((problem, solution))

    if max_samples is not None and max_samples < len(samples):
        rng = random.Random(42)
        rng.shuffle(samples)
        samples = samples[:max_samples]
    return samples


def main() -> None:
    args = parse_args()

    use_bf16 = is_bfloat16_supported()
    compute_dtype = torch.bfloat16 if use_bf16 else torch.float16

    vram_gb = (
        torch.cuda.get_device_properties(0).total_memory / (1024**3)
        if torch.cuda.is_available()
        else 0.0
    )
    if args.no_4bit:
        use_4bit = False
    elif args.load_in_4bit is True:
        use_4bit = True
    else:
        use_4bit = torch.cuda.is_available() and vram_gb < 12.5
        if use_4bit:
            print(f"Detected {vram_gb:.1f} GB VRAM (< 12.5 GB): auto-enabling 4-bit QLoRA.")

    print(f"Loading model & tokenizer with Unsloth from {args.model_path} (4-bit={use_4bit}, dtype={compute_dtype})...")
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=args.model_path,
        max_seq_length=args.max_seq_len,
        dtype=compute_dtype,
        load_in_4bit=use_4bit,
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    tokenizer.padding_side = "right"

    model = FastLanguageModel.get_peft_model(
        model,
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=0,  # 0 is optimized in Unsloth
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=42,
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
    )
    model.print_trainable_parameters()

    print(f"Loading dataset from {args.data_path} (in-memory, zero disk cache)...")
    raw_samples = load_jsonl_samples(args.data_path, args.lang, args.max_samples)
    num_samples = len(raw_samples)
    tokenized_ds = LazyCodingDataset(raw_samples, tokenizer, args.max_seq_len)
    print(f"Ready to train on {num_samples} samples.")

    effective_batch = args.batch_size * args.grad_accum
    est_total_steps = max(1, int((num_samples / effective_batch) * args.epochs))
    warmup_steps = max(1, int(0.03 * est_total_steps))

    output_dir = Path(args.output_dir)
    training_args = TrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=warmup_steps,
        bf16=use_bf16,
        fp16=not use_bf16,
        logging_steps=20,
        save_strategy="steps",
        save_steps=500,
        save_total_limit=1,
        optim="adamw_8bit",
        report_to="none",
        seed=42,
    )

    data_collator = TokenCountingCollator(
        tokenizer=tokenizer,
        pad_to_multiple_of=8,
        return_tensors="pt",
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_ds,
        data_collator=data_collator,
    )

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    wall_start = time.perf_counter()
    train_result = trainer.train()
    wall_elapsed = time.perf_counter() - wall_start

    print(f"Saving final Unsloth LoRA adapter and tokenizer to {output_dir}...")
    model.save_pretrained(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))

    metrics = train_result.metrics
    runtime = metrics.get("train_runtime", wall_elapsed)
    total_train_tokens = data_collator.total_tokens
    trainable_params, total_params = model.get_nb_trainable_parameters()

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    vram_total_gb = (
        torch.cuda.get_device_properties(0).total_memory / (1024**3)
        if torch.cuda.is_available()
        else 0.0
    )
    peak_alloc_gb = torch.cuda.max_memory_allocated() / (1024**3) if torch.cuda.is_available() else 0.0
    peak_reserved_gb = torch.cuda.max_memory_reserved() / (1024**3) if torch.cuda.is_available() else 0.0

    loss_history = [
        {"step": entry["step"], "loss": entry["loss"], "learning_rate": entry.get("learning_rate")}
        for entry in trainer.state.log_history
        if "loss" in entry
    ]

    benchmark_stats = {
        "framework": "unsloth",
        "model_path": args.model_path,
        "dataset_path": args.data_path,
        "lang_filter": args.lang,
        "gpu_name": gpu_name,
        "gpu_total_vram_gb": round(vram_total_gb, 2),
        "dtype": str(compute_dtype),
        "load_in_4bit": use_4bit,
        "adapter_type": "LoRA",
        "lora_r": args.lora_r,
        "lora_alpha": args.lora_alpha,
        "trainable_params": trainable_params,
        "total_params": total_params,
        "trainable_percent": round(100 * trainable_params / total_params, 4),
        "num_samples": num_samples,
        "epochs": args.epochs,
        "max_seq_len": args.max_seq_len,
        "per_device_batch_size": args.batch_size,
        "grad_accum": args.grad_accum,
        "effective_batch_size": args.batch_size * args.grad_accum,
        "total_steps": trainer.state.global_step,
        "total_train_tokens": total_train_tokens,
        "train_runtime_sec": round(runtime, 2),
        "wall_time_sec": round(wall_elapsed, 2),
        "samples_per_sec": round(metrics.get("train_samples_per_second", num_samples * args.epochs / runtime), 3),
        "steps_per_sec": round(metrics.get("train_steps_per_second", trainer.state.global_step / runtime), 3),
        "tokens_per_sec": round(total_train_tokens / runtime, 2) if runtime > 0 else 0.0,
        "peak_vram_allocated_gb": round(peak_alloc_gb, 3),
        "peak_vram_reserved_gb": round(peak_reserved_gb, 3),
        "final_train_loss": round(train_result.training_loss, 4),
        "initial_logged_loss": round(loss_history[0]["loss"], 4) if loss_history else None,
        "last_logged_loss": round(loss_history[-1]["loss"], 4) if loss_history else None,
        "loss_history": loss_history,
    }

    stats_path = output_dir / "training_benchmark.json"
    stats_path.write_text(json.dumps(benchmark_stats, indent=2), encoding="utf-8")

    print("\n--- Training Benchmark Summary ---")
    print(f"Framework          : {benchmark_stats['framework']} ({benchmark_stats['adapter_type']})")
    print(f"GPU                : {gpu_name} ({benchmark_stats['gpu_total_vram_gb']} GB)")
    print(f"Precision / 4-bit  : {benchmark_stats['dtype']} / 4-bit={use_4bit}")
    print(f"Trainable Params   : {trainable_params:,} / {total_params:,} ({benchmark_stats['trainable_percent']}%)")
    print(f"Samples / Tokens   : {num_samples:,} samples | {total_train_tokens:,} tokens")
    print(f"Total Steps        : {benchmark_stats['total_steps']}")
    print(f"Training Time      : {benchmark_stats['train_runtime_sec']}s ({runtime / 60:.2f} min)")
    print(f"Throughput         : {benchmark_stats['samples_per_sec']} samples/s | {benchmark_stats['tokens_per_sec']} tok/s")
    print(f"Peak VRAM          : {benchmark_stats['peak_vram_allocated_gb']} GB allocated | {benchmark_stats['peak_vram_reserved_gb']} GB reserved")
    print(f"Train Loss (avg)   : {benchmark_stats['final_train_loss']} (first: {benchmark_stats['initial_logged_loss']} -> last: {benchmark_stats['last_logged_loss']})")
    print(f"Stats saved to     : {stats_path}")


if __name__ == "__main__":
    main()
