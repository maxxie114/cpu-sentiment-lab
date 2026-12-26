"""Safety- and resource-bounded independent teacher-signal viability check, SST dev only."""
import argparse
from pathlib import Path
import time

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from .data import sha256
from .kd_cache import ASSETS,load_teacher,teacher_tokens
from .repr_data import inputs
from .research_imdb import metrics
from .util import cpu,get_json,put_json

ALT_FILES=('config.json','tokenizer.json','tokenizer_config.json','special_tokens_map.json','vocab.txt','model.safetensors')
LABELS={0:'Very Negative',1:'Negative',2:'Neutral',3:'Positive',4:'Very Positive'}


@torch.inference_mode()
def score(model,tok,rows,batch,max_len,ordinal):
    seq=teacher_tokens(tok,rows,max_len)
    order=sorted(range(len(seq)),key=lambda i:len(seq[i])); out=np.empty(len(seq),dtype=np.float32)
    for j in range(0,len(order),batch):
        ids=order[j:j+batch]; v=tok.pad({'input_ids':[seq[i] for i in ids]},return_tensors='pt'); p=model(**v).logits
        if ordinal:
            # Marginalize the two positive and two negative classes, conditional on non-neutral.
            out[ids]=(p[:,3:].logsumexp(1)-p[:,:2].logsumexp(1)).numpy()
        else:out[ids]=(p[:,1]-p[:,0]).numpy()
    return out


def examine(rows,a,b,cfg):
    y=np.array([r.label for r in rows]); correct_a=(a>0)==y; correct_b=(b>0)==y
    records=[]
    for f in cfg['ensemble_fractions']:
        # Bounding logit magnitude keeps the five-vs-two-way head scales comparable.
        scores=(1-f)*np.clip(a,-6,6)+f*np.clip(b,-6,6)
        records.append(dict(alt_fraction=f,**metrics(y,scores)))
    return dict(primary=metrics(y,a),alternate=metrics(y,b),primary_only_correct=int(sum(correct_a&~correct_b)),
                alternate_only_correct=int(sum(~correct_a&correct_b)),raw_prediction_disagreements=int(sum((a>0)!=(b>0))),blends=records)


def run(a):
    started=time.monotonic(); cpu(1); c=get_json(a.config); prior=get_json(a.prior_config)
    a.out.mkdir(parents=True,exist_ok=True); output=a.out/'report.json'
    if output.exists():raise ValueError('Pilot was already scored')
    if list(a.sst_data.rglob('*.test')):raise ValueError('Pilot directory must not contain original SST test files')
    actual={n:sha256(a.alternate/n) for n in ALT_FILES}
    if actual['model.safetensors']!=c['model_sha256']:raise ValueError('Wrong safetensors artifact')
    lock=dict(time_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),source=sha256(Path(__file__)),protocol=sha256(a.config),
              prior_protocol=sha256(a.prior_config),original_teacher=ASSETS,alternate_assets=actual)
    p=a.out/'lock.json'
    if p.exists() and any(get_json(p).get(k)!=v for k,v in lock.items() if k!='time_utc'):raise ValueError('Pilot lock changed')
    if not p.exists():put_json(p,lock)
    else:lock=get_json(p)
    _,_,iv,dv,_,_=inputs(a.sst_data,prior); rows=iv+dv
    # Sequential model loading keeps peak resident memory bounded on a 4 GiB CPU sandbox.
    primary,tok=load_teacher(a.primary); t0=time.monotonic(); print('scoring pinned SST binary teacher on train-internal and dev',flush=True)
    u=score(primary,tok,rows,c['batch'],c['max_len'],False); binary_seconds=time.monotonic()-t0; del primary,tok
    t0=time.monotonic(); tok=AutoTokenizer.from_pretrained(a.alternate,local_files_only=True,trust_remote_code=False)
    alternate=AutoModelForSequenceClassification.from_pretrained(a.alternate,local_files_only=True,use_safetensors=True,trust_remote_code=False).eval()
    if alternate.config.id2label!=LABELS:raise ValueError('Unexpected alternate label ordering')
    print('scoring local five-class teacher',flush=True);v=score(alternate,tok,rows,c['batch'],c['max_len'],True)
    internal=examine(iv,u[:len(iv)],v[:len(iv)],c); dev=examine(dv,u[len(iv):],v[len(iv):],c)
    best=min(dev['blends'],key=lambda r:(-r['accuracy'],r['loss'],r['alt_fraction']))
    eligible=dev['alternate']['accuracy']>=c['minimum_alt_dev_accuracy'] and dev['alternate_only_correct']>=c['minimum_alt_only_correct'] and best['correct']-dev['primary']['correct']>=c['minimum_ensemble_gain_examples']
    r=dict(lock=lock,internal=internal,dev=dev,best_dev_blend=best,eligible_for_further_training=eligible,
           primary_score_seconds=binary_seconds,alternate_model_load_score_seconds=time.monotonic()-t0,elapsed_seconds=time.monotonic()-started,original_test_opened=False)
    put_json(output,r); print('teacher pilot',r['eligible_for_further_training'],dev['primary']['accuracy'],dev['alternate']['accuracy'],best['accuracy'],dev['alternate_only_correct'],flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('sst-data','primary','alternate','out'):p.add_argument('--'+n,type=Path,required=True)
    p.add_argument('--config',type=Path,default=Path('configs/research-sst-teacher-pilot-v1.json'));p.add_argument('--prior-config',type=Path,default=Path('configs/repr-prespecified.json'));run(p.parse_args())


if __name__=='__main__':main()
