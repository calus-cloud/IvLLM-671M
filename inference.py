import sys, torch, tiktoken
sys.path.insert(0, "src/model")
from ivllm import IvLLM, SEQ_LENGTH

device = "cuda" if torch.cuda.is_available() else "cpu"

        
model = IvLLM()
sd = torch.load("checkpoints/ivllm_phase3_final_inference_clean.pt", map_location="cpu", weights_only=True)["model_state_dict"]
model.load_state_dict(sd, strict=True)
model.to(device).eval()
print("Weights loaded OK on", device)

enc = tiktoken.get_encoding("gpt2")

@torch.no_grad()
def generate(prompt, max_new_tokens=60, temperature=0.7, top_k=50):
    idx = torch.tensor([enc.encode(prompt)], device=device)
    for _ in range(max_new_tokens):
        logits, _ = model(idx[:, -SEQ_LENGTH:])
        logits = logits[:, -1, :].float()
        logits[:, enc.n_vocab:] = -float("inf")
        logits = logits / temperature
        v, _ = torch.topk(logits, top_k)
        logits[logits < v[:, [-1]]] = -float("inf")
        nxt = torch.multinomial(torch.softmax(logits, -1), 1)
        if nxt.item() == enc.eot_token:
            break
        idx = torch.cat([idx, nxt], dim=1)
    return enc.decode(idx[0].tolist())

print(generate("Question: What is the derivative of x^2-3x+5?\nAnswer:"))