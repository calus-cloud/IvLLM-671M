import torch
sd = torch.load('checkpoints/ivllm_phase3_final_inference.pt', 
map_location='cpu', weights_only=True)['model_state_dict']
print(list(sd)[:5])
