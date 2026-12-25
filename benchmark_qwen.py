import argparse
import statistics
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def sync_device(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark Qwen2.5 generation throughput.")
    parser.add_argument("--model-path", default="./Qwen2.5-3B", help="Local path or HF repo ID")
    parser.add_argument(
        "--prompt",
        default="Explain how transformer attention works in detail.",
        help="Input prompt used for each benchmark run",
    )
    parser.add_argument("--max-new-tokens", type=int, default=200, help="Max tokens to generate per sequence")
    parser.add_argument("--batch-size", type=int, default=1, help="Number of prompts per batch")
    parser.add_argument("--warmup", type=int, default=1, help="Number of warmup runs")
    parser.add_argument("--runs", type=int, default=5, help="Number of timed benchmark runs")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    print(f"Loading model from {args.model_path}...")
    tokenizer = AutoTokenizer.from_pretrained(args.model_path)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        torch_dtype="auto",
        device_map="auto",
    )
    model.eval()

    messages = [{"role": "user", "content": args.prompt}]
    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    prompts = [text] * args.batch_size
    inputs = tokenizer(prompts, return_tensors="pt", padding=True).to(model.device)
    input_len = inputs["input_ids"].shape[1]

    print(
        f"Device: {model.device} | Dtype: {model.dtype} | "
        f"Input tokens: {input_len} | Batch size: {args.batch_size} | Max new tokens: {args.max_new_tokens}"
    )

    gen_kwargs = {
        "max_new_tokens": args.max_new_tokens,
        "do_sample": False,
        "pad_token_id": tokenizer.pad_token_id,
    }

    with torch.inference_mode():
        for i in range(args.warmup):
            _ = model.generate(**inputs, **gen_kwargs)
            sync_device(model.device)
            print(f"Warmup {i + 1}/{args.warmup} complete.")

        throughputs = []
        latencies = []
        total_tokens = 0

        for i in range(args.runs):
            sync_device(model.device)
            start = time.perf_counter()
            outputs = model.generate(**inputs, **gen_kwargs)
            sync_device(model.device)
            elapsed = time.perf_counter() - start

            new_tokens_per_seq = outputs.shape[1] - input_len
            generated_tokens = new_tokens_per_seq * args.batch_size
            tok_per_sec = generated_tokens / elapsed

            throughputs.append(tok_per_sec)
            latencies.append(elapsed)
            total_tokens += generated_tokens

            print(
                f"Run {i + 1}/{args.runs}: {generated_tokens} tokens in {elapsed:.3f}s "
                f"({tok_per_sec:.2f} tok/s)"
            )

    mean_tps = statistics.mean(throughputs)
    std_tps = statistics.stdev(throughputs) if len(throughputs) > 1 else 0.0
    mean_lat = statistics.mean(latencies)

    print("\n--- Summary ---")
    print(f"Total generated tokens : {total_tokens}")
    print(f"Mean latency           : {mean_lat:.3f} s")
    print(f"Mean throughput        : {mean_tps:.2f} ± {std_tps:.2f} tok/s")
    print(f"Min / Max throughput   : {min(throughputs):.2f} / {max(throughputs):.2f} tok/s")


if __name__ == "__main__":
    main()
