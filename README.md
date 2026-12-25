# Fine-Tuning Qwen2.5-3B for Coding with Unsloth & QLoRA

End-to-end local fine-tuning, throughput benchmarking, and HumanEval evaluation pipeline for **Qwen2.5-3B** on an **8 GB consumer GPU (NVIDIA RTX 4060 Laptop GPU)**.

Using **Unsloth + 4-bit QLoRA** on just **10,000 Python samples** from `ise-uiuc/Magicoder-OSS-Instruct-75K`, HumanEval `pass@1` improved from **37.80% → 58.54%** (**+20.74 percentage points**, +34 problems solved) in **42.4 minutes** while keeping peak VRAM under **4.6 GB**.

---

## Results

### HumanEval (`openai/openai_humaneval`, 164 problems, `pass@1`)

| Model | Passed | `pass@1` | Eval Time | Notes |
| :--- | :---: | :---: | :---: | :--- |
| **Qwen2.5-3B** (Base) | 62 / 164 | **37.80%** | 1079.0s | Greedy decoding, raw completion |
| **Qwen2.5-3B + Unsloth QLoRA** | 96 / 164 | **58.54%** | 1470.4s | Greedy decoding, `--chat-template` |

> **+20.74 percentage points** improvement (~55% relative gain) from 1 epoch on 10,000 Python instruction pairs.

### Training Benchmark (Unsloth QLoRA)

| Metric | Value |
| :--- | :--- |
| **GPU** | NVIDIA GeForce RTX 4060 Laptop GPU (7.6 GB VRAM) |
| **Precision / Quantization** | `bfloat16` / 4-bit QLoRA (`r=16`, `lora_alpha=32`) |
| **Trainable Parameters** | 29,933,568 / 3,115,872,256 (`0.9607%`) |
| **Dataset** | `ise-uiuc/Magicoder-OSS-Instruct-75K` (10,000 Python samples, `max_seq_len=768`) |
| **Total Tokens / Steps** | 5,058,394 tokens / 625 steps (`batch_size=1`, `grad_accum=16`) |
| **Training Time** | 2545.09s (**42.42 min**) |
| **Throughput** | **3.929 samples/s** · **1,987.51 tok/s** |
| **Peak VRAM** | **4.57 GB** allocated · **4.85 GB** reserved |
| **Training Loss** | `0.3811 → 0.3149` (avg `0.332`) |

---

## Key Engineering Optimizations

- **Fitting 3B QLoRA comfortably in 8 GB VRAM:** Standard `transformers + peft` BF16/4-bit runs hit allocator thrashing on Qwen2.5's 151,936-token vocabulary `logits.float()` loss tensor. Switching to Unsloth's fused Triton cross-entropy and smart gradient checkpointing dropped peak allocated VRAM to **4.57 GB**.
- **Zero-disk-cache lazy tokenization:** Implemented `LazyCodingDataset` + `TokenCountingCollator` in `train_unsloth.py` to tokenize JSONL samples on the fly in RAM, avoiding multi-gigabyte Hugging Face `datasets` Arrow cache files on disk.
- **Reproducible benchmarking:** `train_unsloth.py` logs full `training_benchmark.json` metrics (runtime, `tokens/s`, peak VRAM, loss history) for tracking and comparison.

---

## Repository Structure

| File | Description |
| :--- | :--- |
| `run_qwen.py` | Interactive terminal chat with streaming output (`TextStreamer`) |
| `benchmark_qwen.py` | Inference throughput (`tok/s`) and latency benchmark |
| `eval_humaneval.py` | HumanEval (`pass@1`) evaluator with isolated subprocess execution and `--peft-path` / `--chat-template` support |
| `train_unsloth.py` | Unsloth QLoRA training pipeline with zero-disk-cache lazy tokenization and benchmark logging |
| `requirements.txt` | Python dependencies for training, evaluation, and inference |

---

## Quickstart

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Download the Base Model & Dataset
```bash
huggingface-cli download Qwen/Qwen2.5-3B --local-dir ./Qwen2.5-3B
```
Place `data-oss_instruct-decontaminated.jsonl` from `ise-uiuc/Magicoder-OSS-Instruct-75K` inside `./data/`.

### 3. Baseline HumanEval Benchmark
```bash
python eval_humaneval.py --output baseline_humaneval.jsonl
```

### 4. Fine-Tune with Unsloth (10K Python subset)
```bash
python train_unsloth.py --lang python --max-samples 10000 --max-seq-len 768
```

### 5. Post-Training HumanEval Benchmark
```bash
python eval_humaneval.py --peft-path ./qwen2.5-3b-coder-unsloth --chat-template --output unsloth_humaneval.jsonl
```

### 6. Interactive Chat / Inference Throughput
```bash
python run_qwen.py
python run_qwen.py --peft-path ./qwen2.5-3b-coder-unsloth
python benchmark_qwen.py --max-new-tokens 200 --runs 5
```
