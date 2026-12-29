"""Standalone inference: only a tokenizer, learned Transformer and its vocabulary."""
import argparse,json
from pathlib import Path
import torch
from safetensors.torch import load_file
from model import PhraseTransformer,pack
from tokenizer import encode

def main():
 p=argparse.ArgumentParser();p.add_argument('--bundle',type=Path,default=Path(__file__).resolve().parent);p.add_argument('--text',required=True);p.add_argument('--device',choices=['cpu','cuda'],default='cpu');a=p.parse_args()
 torch.set_num_threads(2);torch.backends.mha.set_fastpath_enabled(False)
 info=json.loads((a.bundle/'model.json').read_text());vocab=json.loads((a.bundle/'vocab.json').read_text())
 m=PhraseTransformer(**info['arch']).to(a.device);m.load_state_dict(load_file(str(a.bundle/'model.safetensors')));m.eval()
 ids=encode(a.text,vocab)
 with torch.inference_mode():z=m(pack([ids],a.device)).float().item()
 print(json.dumps(dict(label='positive' if z>0 else 'negative',logit=z,positive_probability=float(torch.sigmoid(torch.tensor(z))),known_phrase_ids=len(ids),teacher_needed=False)))
if __name__=='__main__':main()
