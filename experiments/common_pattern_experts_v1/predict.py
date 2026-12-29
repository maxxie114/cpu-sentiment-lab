"""Standalone inference for either a single-head or routed two-head Transformer."""
import argparse
import json
from pathlib import Path
import torch
from safetensors.torch import load_file
from expert_model import ExpertTransformer, pack
from tokenizer import encode

p = argparse.ArgumentParser()
p.add_argument('--bundle', type=Path, default=Path(__file__).resolve().parent)
p.add_argument('--text', required=True)
p.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
a = p.parse_args()
torch.set_num_threads(2)
torch.backends.mha.set_fastpath_enabled(False)
info = json.loads((a.bundle/'model.json').read_text())
vocab = json.loads((a.bundle/'vocab.json').read_text())
model = ExpertTransformer(info['arch'], info['experts']).to(a.device)
model.load_state_dict(load_file(str(a.bundle/'model.safetensors')))
model.eval()
with torch.inference_mode():
    z, scores, routing = model(pack([encode(a.text, vocab)], a.device), details=True)
print(json.dumps(dict(label='positive' if z.item() > 0 else 'negative', logit=z.item(),
    positive_probability=z.sigmoid().item(), expert_weights=routing.softmax(-1)[0].tolist(),
    teacher_needed=False, dataset_id_needed=False)))
