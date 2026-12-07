"""
run_benchmarks.py — full English benchmark suite: IvLLM vs reference models, same settings.

Usage (from the repo root, next to eval_ivllm.py):
    python run_benchmarks.py                    # everything (IvLLM + 4 reference models)
    python run_benchmarks.py --models ivllm     # only IvLLM
    python run_benchmarks.py --table            # just print the comparison table from saved results

Safe to stop and restart: models that already have a results file are skipped.
Results: bench_results/<model>.json  and  bench_results/comparison.md
"""

import argparse
import json
import os
import time

import torch
from lm_eval import simple_evaluate

from eval_ivllm import IvLLMEval, DEFAULT_CKPT, REPO_ROOT

# task -> metric to report (the standard choice for each benchmark)
TASKS = {
    "hellaswag":      "acc_norm",
    "arc_easy":       "acc_norm",
    "arc_challenge":  "acc_norm",
    "piqa":           "acc_norm",
    "winogrande":     "acc",
    "sciq":           "acc_norm",
    "openbookqa":     "acc_norm",
    "lambada_openai": "acc",
}

# name -> Hugging Face repo (None = our own model)
MODELS = {
    "ivllm-phase3": None,
    "gpt2-medium":  "openai-community/gpt2-medium",
    "pythia-410m":  "EleutherAI/pythia-410m",
    "gpt2-large":   "openai-community/gpt2-large",
    "pythia-1b":    "EleutherAI/pythia-1b",
}
PARAMS = {"ivllm-phase3": "672M", "gpt2-medium": "355M", "pythia-410m": "410M",
          "gpt2-large": "774M", "pythia-1b": "1.0B"}

OUT_DIR = os.path.join(REPO_ROOT, "bench_results")


def run_one(name, hf_repo, batch_size, limit):
    common = dict(tasks=list(TASKS), num_fewshot=0, limit=limit, log_samples=False)
    if hf_repo is None:
        lm = IvLLMEval(ckpt=DEFAULT_CKPT, batch_size=batch_size)
        res = simple_evaluate(model=lm, **common)
        del lm
    else:
        res = simple_evaluate(model="hf", model_args=f"pretrained={hf_repo},dtype=bfloat16",
                              batch_size=batch_size, device="cuda", **common)
    torch.cuda.empty_cache()
    return res["results"]


def score(results, task):
    r = results.get(task, {})
    m = TASKS[task]
    v = r.get(f"{m},none")
    se = r.get(f"{m}_stderr,none")
    return v, se


def print_table():
    rows, names = [], [n for n in MODELS if os.path.exists(os.path.join(OUT_DIR, f"{n}.json"))]
    if not names:
        print("No results yet.")
        return
    header = "| Model | Params | " + " | ".join(TASKS) + " | Avg |"
    sep = "|" + "---|" * (len(TASKS) + 3)
    rows += [header, sep]
    for n in names:
        with open(os.path.join(OUT_DIR, f"{n}.json")) as f:
            data = json.load(f)
        vals, cells = [], []
        for t in TASKS:
            v, se = score(data["results"], t)
            if v is None:
                cells.append("—")
            else:
                vals.append(v * 100)
                cells.append(f"{v * 100:.1f}")
        avg = f"{sum(vals) / len(vals):.1f}" if vals else "—"
        flag = " (limit!)" if data.get("limit") else ""
        rows.append(f"| {n}{flag} | {PARAMS.get(n, '?')} | " + " | ".join(cells) + f" | {avg} |")
    table = "\n".join(rows)
    note = ("\n\nAll 0-shot, lm-eval-harness. acc_norm for all tasks except winogrande and "
            "lambada_openai (acc). Random chance: 25 (hellaswag/arc/sciq/openbookqa), 50 (piqa/winogrande).\n")
    print("\n" + table + note)
    with open(os.path.join(OUT_DIR, "comparison.md"), "w") as f:
        f.write(table + note)
    print(f"saved {os.path.join(OUT_DIR, 'comparison.md')}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--models", default=",".join(MODELS), help=f"comma list from: {', '.join(MODELS)}")
    p.add_argument("--batch_size", type=int, default=16, help="lower to 8 or 4 on CUDA OOM")
    p.add_argument("--limit", type=int, default=None, help="ONLY for testing — not comparable")
    p.add_argument("--table", action="store_true", help="only print the table from saved results")
    args = p.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)
    if not args.table:
        for name in args.models.split(","):
            path = os.path.join(OUT_DIR, f"{name}.json")
            if os.path.exists(path):
                print(f"[skip] {name} already done ({path})")
                continue
            print(f"\n========== {name} ==========")
            t0 = time.time()
            results = run_one(name, MODELS[name], args.batch_size, args.limit)
            with open(path, "w") as f:
                json.dump({"model": name, "limit": args.limit, "results": results},
                          f, indent=2, default=str)
            print(f"[done] {name} in {(time.time() - t0) / 60:.1f} min -> {path}")
            print_table()
    print_table()


if __name__ == "__main__":
    main()
