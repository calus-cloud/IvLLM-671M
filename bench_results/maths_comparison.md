## Maths benchmarks

| Model | Params | GSM8K strict | GSM8K flex | MathQA | ASDiv | Arith avg | MMLU elem | MMLU HS | MMLU college | MMLU abs-alg | MMLU-math avg |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ivllm-phase3 | 672M | 0.9 | 2.0 | 23.4 | 0.2 | 0.6 | 25.9 | 34.1 | 24.0 | 28.0 | 28.0 |
| ivllm-phase2 | 672M | 1.2 | 1.6 | 23.5 | 0.3 | 0.5 | 24.9 | 33.0 | 23.0 | 26.0 | 26.7 |
| gpt2-medium | 355M | 0.9 | 1.7 | 22.4 | 0.2 | 0.4 | 27.0 | 23.3 | 28.0 | 26.0 | 26.1 |
| pythia-410m | 410M | 1.0 | 1.7 | 23.6 | 0.1 | 0.8 | 22.0 | 25.9 | 32.0 | 27.0 | 26.7 |
| gpt2-large | 774M | 0.9 | 1.6 | 22.4 | 0.2 | 0.5 | 24.9 | 27.0 | 26.0 | 24.0 | 25.5 |
| pythia-1b | 1.0B | 1.4 | 2.1 | 25.0 | 0.4 | 0.8 | 22.8 | 28.5 | 27.0 | 24.0 | 25.6 |

lm-eval-harness 0.4.x, full test sets, bf16, greedy decoding for GSM8K. GSM8K and MMLU 5-shot; MathQA, ASDiv, arithmetic 0-shot. Accuracy (acc) for MathQA, ASDiv, arithmetic and MMLU; exact match for GSM8K. Random chance: MMLU 25, MathQA 20, others ~0.
Caveats: GPT-2 has a 1,024-token context (IvLLM and Pythia: 2,048), so long 5-shot GSM8K prompts are left-truncated for GPT-2. Pythia uses a different tokenizer (GPT-NeoX), which splits numbers differently from GPT-2/IvLLM.
Arithmetic is at floor for every model: the few items scored correct are trivial copies (e.g. '64 times 1', '0 times 50', '88 plus 0'; checked for gpt2-medium on 2dm and 3da), which is why the scores are nearly identical across models.

### Arithmetic subtasks (0-shot, acc)

| Model | 1dc | 2da | 2dm | 2ds | 3da | 3ds | 4da | 4ds | 5da | 5ds |
|---|---|---|---|---|---|---|---|---|---|---|
| ivllm-phase3 | 1.8 | 0.7 | 2.2 | 1.2 | 0.1 | 0.1 | 0.1 | 0.0 | 0.0 | 0.0 |
| ivllm-phase2 | 0.0 | 0.7 | 2.2 | 1.2 | 0.1 | 0.1 | 0.1 | 0.0 | 0.0 | 0.0 |
| gpt2-medium | 0.5 | 0.5 | 2.1 | 1.1 | 0.1 | 0.1 | 0.1 | 0.0 | 0.0 | 0.0 |
| pythia-410m | 3.4 | 0.7 | 2.2 | 1.2 | 0.1 | 0.1 | 0.1 | 0.0 | 0.0 | 0.0 |
| gpt2-large | 0.6 | 0.5 | 2.1 | 1.2 | 0.1 | 0.1 | 0.1 | 0.0 | 0.0 | 0.0 |
| pythia-1b | 3.3 | 0.7 | 2.3 | 1.2 | 0.1 | 0.1 | 0.1 | 0.0 | 0.0 | 0.0 |
