import argparse
import json
import re
import subprocess
import sys
import time
from pathlib import Path

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer


STOP_SEQUENCES = ["\nclass ", "\ndef ", "\n#", "\nif __name__", "\nprint(", "```"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate Qwen2.5 on HumanEval (pass@1).")
    parser.add_argument("--model-path", default="./Qwen2.5-3B", help="Base model path or HF repo ID")
    parser.add_argument("--peft-path", default=None, help="Optional LoRA adapter path for post-finetune eval")
    parser.add_argument("--chat-template", action="store_true", help="Wrap prompt with tokenizer chat template (for SFT/instruct models)")
    parser.add_argument("--max-new-tokens", type=int, default=256, help="Max tokens to generate per problem")
    parser.add_argument("--limit", type=int, default=None, help="Evaluate only the first N problems (for quick tests)")
    parser.add_argument("--timeout", type=float, default=5.0, help="Per-problem execution timeout in seconds")
    parser.add_argument("--output", default="humaneval_results.jsonl", help="Path to save detailed results")
    return parser.parse_args()


def extract_completion(prompt: str, generated: str, entry_point: str) -> str:
    """Cleanly extract Python function body completion from raw model output."""
    text = generated
    # If the model wrapped code in markdown fences, extract the first code block
    fence_match = re.search(r"```(?:python)?\n(.*?)```", text, flags=re.DOTALL)
    if fence_match:
        block = fence_match.group(1)
        if prompt.strip() in block or re.search(rf"\bdef\s+{re.escape(entry_point)}\s*\(", block):
            return block
        text = block

    for stop in STOP_SEQUENCES:
        idx = text.find(stop)
        if idx != -1:
            text = text[:idx]

    return prompt + text


def run_test(program: str, test_code: str, entry_point: str, timeout: float) -> tuple[bool, str]:
    full_code = f"{program}\n\n{test_code}\n\ncheck({entry_point})\n"
    try:
        proc = subprocess.run(
            [sys.executable, "-c", full_code],
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        if proc.returncode == 0:
            return True, "passed"
        err = (proc.stderr or proc.stdout).strip().splitlines()
        return False, err[-1] if err else f"exit code {proc.returncode}"
    except subprocess.TimeoutExpired:
        return False, "timeout"
    except Exception as exc:
        return False, str(exc)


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

    if args.peft_path:
        from peft import PeftModel

        print(f"Loading LoRA adapter from {args.peft_path}...")
        model = PeftModel.from_pretrained(model, args.peft_path)

    model.eval()

    print("Loading openai/openai_humaneval dataset...")
    dataset = load_dataset("openai/openai_humaneval", split="test")
    if args.limit is not None:
        dataset = dataset.select(range(min(args.limit, len(dataset))))

    passed = 0
    total = len(dataset)
    start_time = time.perf_counter()
    results_path = Path(args.output)

    with results_path.open("w", encoding="utf-8") as f_out, torch.inference_mode():
        for idx, sample in enumerate(dataset, start=1):
            prompt = sample["prompt"]
            if args.chat_template:
                messages = [
                    {
                        "role": "user",
                        "content": f"Complete the following Python function. Return only the Python code.\n```python\n{prompt}```",
                    }
                ]
                model_input = tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                )
            else:
                model_input = prompt

            inputs = tokenizer(model_input, return_tensors="pt").to(model.device)
            input_len = inputs["input_ids"].shape[1]

            outputs = model.generate(
                **inputs,
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
            )
            generated = tokenizer.decode(outputs[0][input_len:], skip_special_tokens=True)
            program = extract_completion(prompt, generated, sample["entry_point"])

            ok, status = run_test(program, sample["test"], sample["entry_point"], args.timeout)
            if ok:
                passed += 1

            record = {
                "task_id": sample["task_id"],
                "passed": ok,
                "status": status,
                "completion": generated,
            }
            f_out.write(json.dumps(record) + "\n")

            if idx % 10 == 0 or idx == total:
                print(f"[{idx}/{total}] Current pass@1: {passed / idx * 100:.2f}% ({passed}/{idx})")

    elapsed = time.perf_counter() - start_time
    print("\n--- HumanEval Summary ---")
    print(f"Model      : {args.model_path}" + (f" + {args.peft_path}" if args.peft_path else ""))
    print(f"Problems   : {total}")
    print(f"Passed     : {passed}")
    print(f"pass@1     : {passed / total * 100:.2f}%")
    print(f"Time       : {elapsed:.1f}s")
    print(f"Saved to   : {results_path}")


if __name__ == "__main__":
    main()
