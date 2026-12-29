"""Standalone full-review sentiment inference for an exported student bundle."""
import argparse,html,json,re,unicodedata
from pathlib import Path
import torch
from safetensors.torch import load_file
from transformers import BertTokenizerFast
from model import ReviewTransformer,pack

def clean(text):
    text=html.unescape(text);text=re.sub(r'<br\s*/?>',' ',text,flags=re.I)
    text=unicodedata.normalize('NFKC',text).casefold().replace('’',"'")
    return ' '.join(text.split())

def main():
    p=argparse.ArgumentParser();p.add_argument('--bundle',type=Path,default=Path(__file__).resolve().parent);p.add_argument('--text',required=True);p.add_argument('--device',choices=['cpu','cuda'],default='cpu');a=p.parse_args()
    torch.set_num_threads(2);torch.backends.mha.set_fastpath_enabled(False);meta=json.loads((a.bundle/'model.json').read_text())
    tokenizer=BertTokenizerFast(vocab_file=str(a.bundle/'vocab.txt'),do_lower_case=True,model_max_length=1000000)
    ids=tokenizer(clean(a.text),add_special_tokens=False,truncation=False)['input_ids'] or [100]
    model=ReviewTransformer(**meta['arch']).to(a.device);model.load_state_dict(load_file(str(a.bundle/'model.safetensors')),strict=True);model.eval()
    with torch.inference_mode():score=float(model(*pack([ids],a.device)).sigmoid().item())
    print(json.dumps(dict(positive_probability=score,label='positive' if score>.5 else 'negative',content_tokens=len(ids),all_tokens_retained=True)))
if __name__=='__main__':main()
