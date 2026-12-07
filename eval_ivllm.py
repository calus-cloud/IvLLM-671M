"""
eval_ivllm.py — run EleutherAI lm-evaluation-harness benchmarks on IvLLM-671M.

Usage (from the repo root):
    python eval_ivllm.py                                   # HellaSwag, 0-shot, Phase 3 weights
    python eval_ivllm.py --tasks hellaswag,arc_easy,arc_challenge,piqa,winogrande
    python eval_ivllm.py --limit 200                       # quick smoke test on 200 examples
    python eval_ivllm.py --ckpt checkpoints/ivllm_phase2_final_clean.pt --tasks hellaswag

Requires:  pip install lm-eval tiktoken
"""

import argparse
import json
import os
import sys
import time

import tiktoken
import torch
import torch.nn.functional as F
from tqdm import tqdm

from lm_eval import simple_evaluate
from lm_eval.api.model import LM
from lm_eval.api.registry import register_model
from lm_eval.utils import get_rolling_token_windows, make_disjoint_window, make_table
# lm-eval only auto-registers its built-in models ("hf", "vllm", ...) when the registry is EMPTY.
# Our @register_model("ivllm") below would make it non-empty, so register the built-ins first.
import lm_eval.models  # noqa: F401

REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, REPO_ROOT)

DEFAULT_CKPT = os.path.join(REPO_ROOT, "checkpoints", "ivllm_phase3_final_inference_clean.pt")
MAX_LEN = 2048       # RoPE buffer length in ivllm.py — never feed more than this
EOT = 50256          # GPT-2 <|endoftext|>


# --------------------------------------------------------------------------------------
# Model loading
# --------------------------------------------------------------------------------------
def load_ivllm(ckpt_path, device):
    from src.model.ivllm import IvLLM   # IvLLM() takes no args; config = module constants

    model = IvLLM()
    try:
        sd = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    except Exception:
        sd = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if isinstance(sd, dict) and "model" in sd and isinstance(sd["model"], dict):
        sd = sd["model"]
    if isinstance(sd, dict) and "model_state_dict" in sd:
        sd = sd["model_state_dict"]
    sd = {k.replace("_orig_mod.", ""): v for k, v in sd.items()}
    model.load_state_dict(sd, strict=True)
    model.to(device).eval()
    print(f"[eval_ivllm] loaded {os.path.basename(ckpt_path)} on {device} "
          f"({sum(p.numel() for p in model.parameters()) / 1e6:.1f}M params)")
    return model


# --------------------------------------------------------------------------------------
# lm-eval wrapper
# --------------------------------------------------------------------------------------
@register_model("ivllm")
class IvLLMEval(LM):
    def __init__(self, model=None, ckpt=DEFAULT_CKPT, device=None, batch_size=16,
                 dtype="bfloat16", max_gen_toks=256):
        super().__init__()
        self._device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model = model if model is not None else load_ivllm(ckpt, self._device)
        self.enc = tiktoken.get_encoding("gpt2")
        self.batch_size = int(batch_size)
        self.max_gen_toks = int(max_gen_toks)
        use_amp = self._device.type == "cuda" and dtype in ("bfloat16", "float16")
        self.amp_dtype = getattr(torch, dtype) if use_amp else None

    # ---- helpers ---------------------------------------------------------------------
    def tok_encode(self, s):
        return self.enc.encode_ordinary(s)

    def tok_decode(self, ids):
        return self.enc.decode(ids)

    @torch.inference_mode()
    def _forward(self, x):
        """x: [B, T] long -> logits [B, T, V] (float32)."""
        if self.amp_dtype is not None:
            with torch.autocast(device_type="cuda", dtype=self.amp_dtype):
                out = self.model(x)
        else:
            out = self.model(x)
        logits = out[0] if isinstance(out, (tuple, list)) else out
        if logits.shape[1] != x.shape[1]:
            raise RuntimeError(
                f"IvLLM forward returned logits for {logits.shape[1]} positions but the input "
                f"has {x.shape[1]}. The model must return logits for EVERY position "
                f"(check for a 'only last token when targets is None' shortcut in forward)."
            )
        return logits

    def _loglik_tokens(self, pairs, desc="loglikelihood"):
        """pairs: list of (context_tokens, continuation_tokens) -> list of (logprob, is_greedy)."""
        results = [None] * len(pairs)
        # longest first: stable memory use, and OOMs show up immediately
        order = sorted(range(len(pairs)), key=lambda i: -(len(pairs[i][0]) + len(pairs[i][1])))

        for b in tqdm(range(0, len(order), self.batch_size), desc=desc):
            idx = order[b:b + self.batch_size]
            inps, cont_lens = [], []
            for i in idx:
                ctx, cont = pairs[i]
                assert len(cont) > 0 and len(cont) <= MAX_LEN
                full = (ctx + cont)[-(MAX_LEN + 1):]     # left-truncate the context if needed
                inps.append(full[:-1])                     # last token is only a target
                cont_lens.append(len(cont))

            T = max(len(s) for s in inps)
            x = torch.zeros((len(inps), T), dtype=torch.long)   # right-pad; causal ⇒ harmless
            for r, s in enumerate(inps):
                x[r, :len(s)] = torch.tensor(s, dtype=torch.long)
            logits = self._forward(x.to(self._device))

            for r, i in enumerate(idx):
                n_inp, n_cont = len(inps[r]), cont_lens[r]
                lp = F.log_softmax(logits[r, n_inp - n_cont:n_inp].float(), dim=-1)  # [n_cont, V]
                target = torch.tensor(pairs[i][1], dtype=torch.long, device=lp.device)
                logprob = lp.gather(-1, target[:, None]).sum().item()
                greedy = bool((lp.argmax(-1) == target).all().item())
                results[i] = (logprob, greedy)
        return results

    # ---- lm-eval API -----------------------------------------------------------------
    def loglikelihood(self, requests):
        pairs = []
        for req in requests:
            context, continuation = req.args
            # move trailing whitespace from context to continuation (same as lm-eval's HFLM),
            # so " ending" tokenizes the way GPT-2 BPE expects
            n = len(context) - len(context.rstrip())
            if n > 0:
                continuation = context[-n:] + continuation
                context = context[:-n]
            if context == "":
                ctx_enc, cont_enc = [EOT], self.tok_encode(continuation)
            else:
                whole = self.tok_encode(context + continuation)
                ctx_enc = self.tok_encode(context)
                cont_enc = whole[len(ctx_enc):]
            pairs.append((ctx_enc, cont_enc))
        return self._loglik_tokens(pairs)

    def loglikelihood_rolling(self, requests):
        out = []
        for req in tqdm(requests, desc="loglikelihood_rolling"):
            (text,) = req.args
            windows = [make_disjoint_window(w) for w in get_rolling_token_windows(
                token_list=self.tok_encode(text), prefix_token=EOT,
                max_seq_len=MAX_LEN, context_len=1)]
            res = self._loglik_tokens(windows, desc="  windows") if windows else []
            out.append(sum(lp for lp, _ in res))
        return out

    def generate_until(self, requests):
        """Simple greedy decoding (no KV cache). Only needed for generative tasks like GSM8K."""
        out = []
        for req in tqdm(requests, desc="generate_until"):
            context, gen_kwargs = req.args
            until = gen_kwargs.get("until", [])
            until = [until] if isinstance(until, str) else list(until)
            max_new = int(gen_kwargs.get("max_gen_toks", self.max_gen_toks))
            ids = self.tok_encode(context)
            gen = []
            for _ in range(max_new):
                x = torch.tensor([(ids + gen)[-MAX_LEN:]], dtype=torch.long, device=self._device)
                nxt = int(self._forward(x)[0, -1].argmax().item())
                if nxt == EOT:
                    break
                gen.append(nxt)
                text = self.tok_decode(gen)
                if any(u in text for u in until):
                    break
            text = self.tok_decode(gen)
            for u in until:
                text = text.split(u)[0]
            out.append(text)
        return out


# --------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser(description="Run lm-eval benchmarks on IvLLM-671M")
    p.add_argument("--ckpt", default=DEFAULT_CKPT)
    p.add_argument("--tasks", default="hellaswag", help="comma-separated lm-eval task names")
    p.add_argument("--num_fewshot", type=int, default=0)
    p.add_argument("--batch_size", type=int, default=16, help="lower to 8/4 if you hit CUDA OOM")
    p.add_argument("--limit", type=float, default=None, help="examples per task (for quick tests)")
    p.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    p.add_argument("--device", default=None)
    p.add_argument("--out_dir", default=os.path.join(REPO_ROOT, "eval_results"))
    args = p.parse_args()

    lm = IvLLMEval(ckpt=args.ckpt, device=args.device, batch_size=args.batch_size, dtype=args.dtype)
    t0 = time.time()
    results = simple_evaluate(
        model=lm,
        tasks=args.tasks.split(","),
        num_fewshot=args.num_fewshot,
        limit=int(args.limit) if args.limit and args.limit >= 1 else args.limit,
        log_samples=False,
    )
    print(make_table(results))
    print(f"[eval_ivllm] done in {(time.time() - t0) / 60:.1f} min")

    os.makedirs(args.out_dir, exist_ok=True)
    tag = os.path.splitext(os.path.basename(args.ckpt))[0]
    path = os.path.join(args.out_dir, f"{tag}__{args.tasks.replace(',', '+')}"
                                      f"__{args.num_fewshot}shot.json")
    with open(path, "w") as f:
        json.dump({"ckpt": args.ckpt, "num_fewshot": args.num_fewshot, "limit": args.limit,
                   "results": results["results"]}, f, indent=2, default=str)
    print(f"[eval_ivllm] saved {path}")


if __name__ == "__main__":
    main()
