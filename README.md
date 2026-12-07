# IvLLM: A Mathematical Reasoning Language Model

## Overview
IvLLM is a **Mathematical Reasoning Language Model** made from scratch, progressing from foundational sequence models to a ~671M parameter, **OLMo-style** architecture. This project tracks the development of a custom language model from scratch. Rather than just calling APIs, the focus is on building and understanding sequential modeling and modern LLM architecture.

Context: This project was developed during my tenure as a researcher at IvLabs, the premier AI & Robotics research lab at VNIT Nagpur. IvLabs is a highly selective research group with alumni currently driving research at Google DeepMind, NASA, and top global institutions.

## Model Architecture Specifications
The core architecture is implemented completely from scratch using highly optimized PyTorch primitives:
*   **Parameter Scale:** ~671M parameters (24 layers, hidden dimension of 1536).
*   **Attention Mechanism:** Grouped Query Attention (GQA) with 24 Query heads and 6 Key-Value groups (4 queries per group) to optimize memory utilization during KV-cache generation.
*   **Positional Embedding:** Rotary Position Encodings (RoPE) applied at each attention block.
*   **Activation & Normalization:** Bias-free SwiGLU blocks combined with Root Mean Square Normalization (RMSNorm).
*   **Weight Tying:** Shared token embedding and final output projection matrix layers.

---

## Three-Phase Training Pipeline

### Phase 1: Base Pre-training Engine
*   **Objective:** Develop core linguistic understanding and contextual understanding of the language.
*   **Dataset:** Scaled streaming of 18B FineWeb-Edu tokens ([`HuggingFaceFW/fineweb-edu`](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu), `sample-100BT`) split into 100M token chunk shards (`uint16`).
*   **Precision:** Distributed Data Parallel (DDP) utilizing BF16 mixed-precision, resulting in 50% memory footprint reduction.
*   **Context Window:** 2048 sequence tokens using legacy GPT-2 tokenizer.

### Phase 2: Mathematical Reasoning & Adaptation
*   **Objective:** Align model capabilities towards formal mathematical expressions, proofs, and syntax structures.
*   **Data Mix Strategy:** Linear sampling from an optimized multi-domain corpus:
    *   Reasoning Instruction Corpus: 35%
    *   Verifiable Math Problems (Prime Intellect) & LaTeX Sets: 30%
    *   Cosmopedia & Technical Replays: 25%
    *   Python Source Code: 10%
*   **Training Setup:** Cosine decay scheduling initialized directly from Phase 1 checkpoints.

### Phase 3: Extended Continuation Pre-training (CPT)
*   **Objective:** Solidify multi-step chain-of-thought mathematical solutions while expanding token scale limits.
*   **Data Mix Strategy:** Upgraded data distribution targeted at a 4B token extended horizon.
    *   OpenWebMath: 38%
    *   FineWeb-Edu Replay: 20%
    *   NuminaMath-CoT: 15%
    *   Cosmopedia Auto-Math & Prime Intellect: 20%
    *   Python Code & OpenThoughts (Filtered to < 1800 token spans): 7%
*   **Hyperparameters:** Configured with an expanded context limit of 2048 sequences and a conservative base learning rate ($2 \times 10^{-5}$) to ensure architectural stability during fine-tuning.

## Hardware & Compute
The model was trained on a distributed compute cluster utilizing **3x NVIDIA RTX 6000 Ada Generation GPUs**. To maximize hardware throughput, the training pipeline heavily leverages Distributed Data Parallel (DDP) and BF16 mixed precision, scaling the global batch size efficiently across the multi-GPU setup.

## Current Training Results
*Note: The model is currently a foundational base model. It excels at continuing mathematical texts and proofs but has not yet been instruction-tuned for Q&A.*

**Phase 3 (Continuation Pre-Training) Metrics:**
*   **Final Training Loss:** ~1.99
*   **Final Evaluation Loss:** 1.82
*   **Gradient Norm Stabilization:** Maintained at ~0.38

## Benchmark Results

All results use [lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness) on the full test sets, in bf16, with the same settings for every model. IvLLM is compared against open base models of similar size.

### General benchmarks (0-shot)

| Model | Params | HellaSwag | ARC-e | ARC-c | PIQA | WinoGrande | SciQ | OBQA | LAMBADA | Avg |
|---|---|---|---|---|---|---|---|---|---|---|
| **IvLLM Phase 3** | 672M | 36.4 | 44.8 | 24.1 | 64.5 | 49.9 | 63.3 | 31.2 | 33.1 | 43.4 |
| GPT-2 medium | 355M | 39.3 | 43.1 | 25.3 | 66.4 | 52.6 | 67.1 | 29.8 | 41.5 | 45.6 |
| Pythia-410M | 410M | 40.1 | 45.7 | 23.5 | 66.9 | 52.6 | 71.4 | 28.4 | 47.3 | 47.0 |
| GPT-2 large | 774M | 45.4 | 46.6 | 25.4 | 69.4 | 54.9 | 69.6 | 31.0 | 47.2 | 48.7 |
| Pythia-1B | 1.0B | 47.2 | 49.2 | 26.9 | 69.7 | 52.7 | 75.8 | 31.4 | 55.8 | 51.1 |

acc_norm for all tasks except WinoGrande and LAMBADA (acc). Details: [`bench_results/comparison.md`](bench_results/comparison.md).

### Maths benchmarks

| Model | Params | GSM8K (5-shot) | MathQA (0-shot) | MMLU HS maths (5-shot) | MMLU maths avg (5-shot) |
|---|---|---|---|---|---|
| **IvLLM Phase 3** | 672M | 2.0 | 23.4 | **34.1** | **28.0** |
| IvLLM Phase 2 | 672M | 1.6 | 23.5 | 33.0 | 26.7 |
| GPT-2 medium | 355M | 1.7 | 22.4 | 23.3 | 26.1 |
| Pythia-410M | 410M | 1.7 | 23.6 | 25.9 | 26.7 |
| GPT-2 large | 774M | 1.6 | 22.4 | 27.0 | 25.5 |
| Pythia-1B | 1.0B | 2.1 | **25.0** | 28.5 | 25.6 |

GSM8K: flexible-extract exact match, greedy decoding. MMLU maths avg = elementary, high-school and college mathematics plus abstract algebra. Random chance: MMLU 25, MathQA 20. Full table, including ASDiv and arithmetic: [`bench_results/maths_comparison.md`](bench_results/maths_comparison.md).

**Takeaways:**
*   The maths-focused training trades some general ability (lowest general average) for a lead on **MMLU high-school mathematics**, where both IvLLM checkpoints score 33–34% against 23–28.5% for every baseline, including the larger Pythia-1B.
*   On GSM8K, ASDiv and arithmetic, every model of this size is at the floor (GSM8K ≈ 1–2%), so these benchmarks do not separate them. Generative maths should improve with instruction tuning (planned Phase 4).
*   Caveats: GPT-2 has a 1,024-token context, so its 5-shot GSM8K prompts are left-truncated; Pythia uses a different tokenizer from GPT-2/IvLLM.

**Reproduce:**
```bash
pip install lm-eval tiktoken
python run_benchmarks.py         # general benchmarks -> bench_results/comparison.md
python run_math_benchmarks.py    # maths benchmarks   -> bench_results/maths_comparison.md
python eval_ivllm.py --tasks gsm8k --num_fewshot 5   # any lm-eval task on IvLLM alone
```

---

## Tracking & Visualization

All training runs are actively instrumented using Weights & Biases for validation telemetry. 

*   **Project Workspace:** [View IvLLM WandB Project Dashboard](https://wandb.ai/mayanksingh-x01-visvesvaraya-national-institute-of-techn/ivllm-phase3)
*   **Core Tracked Metrics:**
    *   `train/loss` & `val/loss` convergence profiles.
    *   Granular per-dataset cross-entropy validation tracking (`val/openwebmath_loss`, etc.).
    *   Hardware throughput parameters (`system/dt`, tokens per second processing speeds).
    *   Autoregressive validation tracking text streams (`benchmark_sample`).

### Training Metrics (Phase 3 CPT)

<p align="center">
  <img src="https://github.com/user-attachments/assets/e67033bf-0786-4d6b-bf05-6206005137ab" alt="Training Loss Curve (with checkpoint recovery)" width="48%">
  &nbsp; &nbsp;
  <img src="https://github.com/user-attachments/assets/041856d4-c410-4aa4-92b2-7263e179371f" alt="OpenThoughts Validation Loss" width="48%">
</p>

*Note: The left graph demonstrates overall training convergence. Due to a cluster hardware fault at step 1k, the initial run (blue) was interrupted, but training was successfully recovered from the optimizer state (red). The right graph demonstrates successful domain adaptation, showing continuous and stable learning on the complex OpenThoughts reasoning dataset.*


## Installation

Clone the repository and install the required dependencies:
```bash
git clone [https://github.com/MayankSinghx01/IvLLM-671M.git](https://github.com/MayankSinghx01/domain-specific-slm.git)
cd domain-specific-slm
pip install -r requirements.txt
# Adjust nproc_per_node based on your hardware (e.g., 3 for 3x RTX 6000 Ada)
torchrun --standalone --nproc_per_node=3 src/training/train_phase2.py
```

## Quick Start

```python
import torch
from transformers import GPT2Tokenizer
from src.model.ivllm import IvLLM

device = "cuda" if torch.cuda.is_available() else "cpu"

# 1. Load the legacy GPT-2 Tokenizer
tokenizer = GPT2Tokenizer.from_pretrained("gpt2")

# 2. Initialize the 671M Architecture
model = IvLLM(
    vocab_size=tokenizer.vocab_size,
    hidden_dim=1536,
    n_layers=24,
    n_heads=24,
    n_kv_groups=6 # GQA configuration
)

# 3. Load Phase 3 Checkpoint Weights
checkpoint = torch.load("checkpoints/phase3_final.pt", map_location=device)
model.load_state_dict(checkpoint['model_state_dict'])
model.to(device)
model.eval()

# 4. Generate Mathematical Output
prompt = """Question: What is the derivative of x^2-3x+5?\nAnswer:"""
input_ids = tokenizer.encode(prompt, return_tensors="pt").to(device)

with torch.no_grad():
    output_ids = model.generate(
        input_ids,
        max_new_tokens=200,
        temperature=0.7,
        top_k=50
    )

print(tokenizer.decode(output_ids[0], skip_special_tokens=True))
```

## Project Repository Map
Refer to the codebase directory configuration below to navigate the implementation steps across the data extraction engines, core model blocks, and execution scripts.

```text
IvLLM/
├── README.md
├── requirements.txt
├── inference.py                 # Load Phase 3 weights and generate text
├── eval_ivllm.py                # lm-evaluation-harness wrapper for IvLLM
├── run_benchmarks.py            # General benchmarks vs GPT-2 / Pythia baselines
├── run_math_benchmarks.py       # Maths benchmarks vs GPT-2 / Pythia baselines
├── bench_results/               # Benchmark result files and comparison tables
├── eval_results/                # Single-model IvLLM evaluation results
└── src/
    ├── data/
    │   ├── extract_fineweb.py       # Phase 1 FineWeb-Edu token extraction engine
    │   ├── preprocess_math.py       # Phase 2 Mathematical data sharding script
    │   └── preprocess_phase3.py     # Phase 3 Advanced data mix streaming script
    ├── model/
    │   ├── __init__.py
    │   └── ivllm.py                 # Full 671M structural model definition & Phase 1 trainer
    └── training/
        ├── train_phase2.py          # Phase 2 Domain Adaptation execution routine
        └── train_phase3.py          # Phase 3 Extended CPT training loop
