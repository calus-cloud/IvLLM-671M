"""
run_math_benchmarks.py — maths benchmark suite: IvLLM vs reference models, same settings.

Same settings as the IvLLM maths runs in eval_results/:
    gsm8k                                   5-shot  (generative, greedy)
    mmlu elementary / high-school / college maths + abstract algebra   5-shot
    mathqa, asdiv, arithmetic (10 subtasks)  0-shot

Usage (from the repo root):
    python run_math_benchmarks.py                       # everything
    python run_math_benchmarks.py --models gpt2-medium  # one model
    python run_math_benchmarks.py --limit 5             # smoke test (separate out dir, not comparable)
    python run_math_benchmarks.py --table               # just rebuild the table

Safe to stop and restart: each (model, suite) result file is skipped if it already exists.
Suites run outer, models inner, so the fast multiple-choice results for all models arrive before
the slow GSM8K runs.
Results: bench_results/maths/<model>__<suite>.json and bench_results/maths_comparison.md
"""

import argparse
import json
import os
import shutil
import time

import torch
from lm_eval import simple_evaluate

from eval_ivllm import IvLLMEval, REPO_ROOT

CKPT_DIR = os.path.join(REPO_ROOT, "checkpoints")
MMLU_MATH = ["mmlu_elementary_mathematics", "mmlu_high_school_mathematics",
             "mmlu_college_mathematics", "mmlu_abstract_algebra"]
ARITH = ["arithmetic_1dc", "arithmetic_2da", "arithmetic_2dm", "arithmetic_2ds", "arithmetic_3da",
         "arithmetic_3ds", "arithmetic_4da", "arithmetic_4ds", "arithmetic_5da", "arithmetic_5ds"]

# suite -> (lm-eval tasks, num_fewshot). Order = run order (fast first, GSM8K last).
SUITES = {
    "mmlu_math":   (MMLU_MATH, 5),
    "mathqa_asdiv_arith": (["mathqa", "asdiv", "arithmetic"], 0),
    "gsm8k":       (["gsm8k"], 5),
}

# name -> ("ivllm", checkpoint path) or ("hf", repo)
MODELS = {
    "ivllm-phase3": ("ivllm", os.path.join(CKPT_DIR, "ivllm_phase3_final_inference_clean.pt")),
    "ivllm-phase2": ("ivllm", os.path.join(CKPT_DIR, "ivllm_phase2_final_clean.pt")),
    "gpt2-medium":  ("hf", "openai-community/gpt2-medium"),
    "pythia-410m":  ("hf", "EleutherAI/pythia-410m"),
    "gpt2-large":   ("hf", "openai-community/gpt2-large"),
    "pythia-1b":    ("hf", "EleutherAI/pythia-1b"),
}
PARAMS = {"ivllm-phase3": "672M", "ivllm-phase2": "672M", "gpt2-medium": "355M",
          "pythia-410m": "410M", "gpt2-large": "774M", "pythia-1b": "1.0B"}

# Phase 3 was already evaluated with eval_ivllm.py (full test sets, same settings): reuse those files.
EXISTING = {
    ("ivllm-phase3", "gsm8k"): "ivllm_phase3_final_inference_clean__gsm8k__5shot.json",
    ("ivllm-phase3", "mmlu_math"):
        "ivllm_phase3_final_inference_clean__" + "+".join(MMLU_MATH) + "__5shot.json",
    ("ivllm-phase3", "mathqa_asdiv_arith"):
        "ivllm_phase3_final_inference_clean__mathqa+asdiv+arithmetic__0shot.json",
}


def run_suite(name, suite, batch_size, limit):
    kind, target = MODELS[name]
    tasks, shots = SUITES[suite]
    common = dict(tasks=tasks, num_fewshot=shots, limit=limit, log_samples=False)
    if kind == "ivllm":
        lm = IvLLMEval(ckpt=target, batch_size=batch_size)
        res = simple_evaluate(model=lm, **common)
        del lm
    else:
        res = simple_evaluate(model="hf", model_args=f"pretrained={target},dtype=bfloat16",
                              batch_size=batch_size, device="cuda", **common)
    torch.cuda.empty_cache()
    return res["results"]


def load(out_dir, name, suite):
    path = os.path.join(out_dir, f"{name}__{suite}.json")
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def metric(results, task, key):
    v = results.get(task, {}).get(key)
    return None if v is None else float(v) * 100


def fmt(v):
    return "—" if v is None else f"{v:.1f}"


def print_table(out_dir, table_path):
    head = ["Model", "Params", "GSM8K strict", "GSM8K flex", "MathQA", "ASDiv", "Arith avg",
            "MMLU elem", "MMLU HS", "MMLU college", "MMLU abs-alg", "MMLU-math avg"]
    rows = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    arith_rows = ["| Model | " + " | ".join(a.replace("arithmetic_", "") for a in ARITH) + " |",
                  "|" + "---|" * (len(ARITH) + 1)]
    any_rows, any_limit = False, False
    for n in MODELS:
        data = {s: load(out_dir, n, s) for s in SUITES}
        if not any(data.values()):
            continue
        any_rows = True
        any_limit |= any(d and d.get("limit") for d in data.values())
        r = {}
        for d in data.values():
            if d:
                r.update(d["results"])
        mm = [metric(r, t, "acc,none") for t in MMLU_MATH]
        ar = [metric(r, t, "acc,none") for t in ARITH]
        mm_avg = sum(mm) / len(mm) if all(v is not None for v in mm) else None
        ar_avg = sum(ar) / len(ar) if all(v is not None for v in ar) else None
        cells = [n, PARAMS.get(n, "?"),
                 fmt(metric(r, "gsm8k", "exact_match,strict-match")),
                 fmt(metric(r, "gsm8k", "exact_match,flexible-extract")),
                 fmt(metric(r, "mathqa", "acc,none")),
                 fmt(metric(r, "asdiv", "acc,none")),
                 fmt(ar_avg), *[fmt(v) for v in mm], fmt(mm_avg)]
        rows.append("| " + " | ".join(cells) + " |")
        arith_rows.append(f"| {n} | " + " | ".join(fmt(v) for v in ar) + " |")
    if not any_rows:
        print("No results yet.")
        return
    note = (
        "\n\nlm-eval-harness 0.4.x, full test sets, bf16, greedy decoding for GSM8K. "
        "GSM8K and MMLU 5-shot; MathQA, ASDiv, arithmetic 0-shot. Accuracy (acc) for MathQA, ASDiv, "
        "arithmetic and MMLU; exact match for GSM8K. Random chance: MMLU 25, MathQA 20, others ~0.\n"
        "Caveats: GPT-2 has a 1,024-token context (IvLLM and Pythia: 2,048), so long 5-shot GSM8K "
        "prompts are left-truncated for GPT-2. Pythia uses a different tokenizer (GPT-NeoX), which "
        "splits numbers differently from GPT-2/IvLLM.\n"
        "Arithmetic is at floor for every model: the few items scored correct are trivial copies "
        "(e.g. '64 times 1', '0 times 50', '88 plus 0'; checked for gpt2-medium on 2dm and 3da), "
        "which is why the scores are nearly identical across models.\n"
    )
    if any_limit:
        note += "\n**WARNING: some results use --limit (smoke test) and are NOT comparable.**\n"
    text = ("## Maths benchmarks\n\n" + "\n".join(rows) + note +
            "\n### Arithmetic subtasks (0-shot, acc)\n\n" + "\n".join(arith_rows) + "\n")
    print("\n" + text)
    with open(table_path, "w") as f:
        f.write(text)
    print(f"saved {table_path}")


def main():
    p = argparse.ArgumentParser()
    # IvLLM Phase 2 last: its GSM8K run is slowest (IvLLM generation has no KV cache)
    run_order = [m for m in MODELS if m != "ivllm-phase2"] + ["ivllm-phase2"]
    p.add_argument("--models", default=",".join(run_order), help=f"comma list from: {', '.join(MODELS)}")
    p.add_argument("--suites", default=",".join(SUITES), help=f"comma list from: {', '.join(SUITES)}")
    p.add_argument("--batch_size", type=int, default=16, help="lower to 8 or 4 on CUDA OOM")
    p.add_argument("--limit", type=int, default=None, help="ONLY for testing — not comparable")
    p.add_argument("--table", action="store_true", help="only rebuild the table from saved results")
    args = p.parse_args()

    base = os.path.join(REPO_ROOT, "bench_results")
    if args.limit:
        out_dir, table_path = os.path.join(base, "maths_test"), os.path.join(base, "maths_test.md")
    else:
        out_dir, table_path = os.path.join(base, "maths"), os.path.join(base, "maths_comparison.md")
    os.makedirs(out_dir, exist_ok=True)

    # import the existing full-set Phase 3 results
    if not args.limit:
        for (n, s), fname in EXISTING.items():
            src, dst = os.path.join(REPO_ROOT, "eval_results", fname), os.path.join(out_dir, f"{n}__{s}.json")
            if os.path.exists(src) and not os.path.exists(dst):
                shutil.copyfile(src, dst)
                print(f"[import] {n} {s} <- eval_results/{fname}")

    if not args.table:
        for suite in args.suites.split(","):
            for name in args.models.split(","):
                path = os.path.join(out_dir, f"{name}__{suite}.json")
                if os.path.exists(path):
                    print(f"[skip] {name} {suite} already done")
                    continue
                print(f"\n========== {name} / {suite} ==========", flush=True)
                t0 = time.time()
                results = run_suite(name, suite, args.batch_size, args.limit)
                tasks, shots = SUITES[suite]
                with open(path, "w") as f:
                    json.dump({"model": name, "suite": suite, "num_fewshot": shots,
                               "limit": args.limit, "results": results}, f, indent=2, default=str)
                print(f"[done] {name} {suite} in {(time.time() - t0) / 60:.1f} min -> {path}", flush=True)
                print_table(out_dir, table_path)
    print_table(out_dir, table_path)


if __name__ == "__main__":
    main()
