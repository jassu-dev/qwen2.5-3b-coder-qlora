import argparse

from transformers import AutoModelForCausalLM, AutoTokenizer, TextStreamer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Interactive streaming chat with Qwen2.5.")
    parser.add_argument("--model-path", default="./Qwen2.5-3B", help="Base model path or HF repo ID")
    parser.add_argument("--peft-path", default=None, help="Optional LoRA adapter path")
    parser.add_argument("--max-new-tokens", type=int, default=512, help="Max tokens per reply")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    print(f"Loading model from {args.model_path}...")
    tokenizer = AutoTokenizer.from_pretrained(args.model_path)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        dtype="auto",
        device_map="auto",  # Automatically uses your GPU if available, otherwise CPU
    )

    if args.peft_path:
        from peft import PeftModel

        print(f"Loading LoRA adapter from {args.peft_path}...")
        model = PeftModel.from_pretrained(model, args.peft_path)

    model.eval()
    streamer = TextStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)
    print("Model loaded. Type 'exit' or 'quit' to stop.")

    while True:
        try:
            user_input = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting.")
            break

        if not user_input:
            continue
        if user_input.lower() in {"exit", "quit"}:
            break

        messages = [{"role": "user", "content": user_input}]
        text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        inputs = tokenizer([text], return_tensors="pt").to(model.device)

        print("Qwen: ", end="", flush=True)
        model.generate(**inputs, max_new_tokens=args.max_new_tokens, streamer=streamer)


if __name__ == "__main__":
    main()
