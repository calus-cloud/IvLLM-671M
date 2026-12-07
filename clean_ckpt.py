import torch

for name in ["ivllm_phase3_final_inference", "ivllm_phase2_final"]:
    src = f"checkpoints/{name}.pt"
    dst = f"checkpoints/{name}_clean.pt"
    sd = torch.load(src, map_location="cpu", weights_only=True)["model_state_dict"]
    sd = {k.removeprefix("_orig_mod."): v for k, v in sd.items()}
    torch.save({"model_state_dict": sd}, dst)
    print(f"{dst}: {len(sd)} tensors, first keys: {list(sd)[:2]}")
