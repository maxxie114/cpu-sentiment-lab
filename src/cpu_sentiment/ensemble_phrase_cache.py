"""Generate fixed-role equal-probability targets on locked TRAIN phrases only."""
import argparse,hashlib,os
from pathlib import Path

import torch
from safetensors.torch import load_file,save_file
from . import phrase_target_data as phrases
from . import phrase_target_train as prior
from . import instance_transfer as hardened
from .data import sha256
from .kd_cache import teacher_tokens
from .model import load_bundle
from .util import cpu,get_json,put_json

BASE_HASHES={
 'seed201':{'model.json':'dd091810de52da328706db3d1c2b101b9cbb7df338e30c644f75831da0118f3a','model.safetensors':'48098cd2ef048d74265b76009ab8112f480c9df9bf6ba7f56dfd57ebd048207a','vocab.txt':'07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3','freeze.json':'45a12bda1b9cf3ec94c02edb074a6cc9cdec8c19950f05f56ea7fa3fbfc135bd'},
 'incumbent':{'model.json':'133961b58eb388fd16ad38c6cb9b4ce3ef470247ebf381e8465ffe7b3e60859c','model.safetensors':'7de6e5b1b6a578da1de3bd52cd00ab948557301c875bdac82ba6b75d2089a32b','vocab.txt':'07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3','freeze.json':'a07112b0f444fdcc755087dd57245c823b509d6cd175a345a24f045679410ee7'},
 'pretext':{'model.json':'e36601f6d09f793d0cea1d861ffa4f4c87d112e3d2c95e3199f66316a9d25a73','model.safetensors':'b26f37200bac8b58eaec1896ccd4b3dd2552255832cd4ab55590d746d5530dd3','vocab.txt':'07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3'},
}
ARCHIVES={'incumbent':'3ea23c5dfc96b4c095d0496c29d31195c6cec56430efaa361db29644e36a0e0c',
          'pretext':'b48cc71f4e67286e7aebf7a3f9252f7428686b5e2ca41918848cc7ce68f8517c'}


def mixture_logits(sources,temp=2.5,cap=5.0):
    if len(sources)!=4 or temp<=0 or cap<=0:raise ValueError('Exactly four fixed source logits required')
    if any(x.ndim!=2 or x.shape[1]!=2 or x.shape!=sources[0].shape or not torch.isfinite(x).all() for x in sources):raise ValueError('Invalid source logits')
    probs=[torch.sigmoid((z[:,1].double()-z[:,0].double()).clamp(-cap,cap)/temp) for z in sources]
    q=torch.stack(probs).mean(0);m=temp*torch.logit(q);out=torch.stack((-m/2,m/2),dim=1).float()
    if not torch.allclose(torch.softmax(out.double()/temp,dim=1)[:,1],q,atol=1e-7,rtol=0):raise ValueError('Mixture conversion failed')
    return out


def verify_source(folder,expected):
    if folder.is_symlink():raise ValueError('Source directory symlink prohibited')
    for n,h in expected.items():
        if (folder/n).is_symlink() or sha256(folder/n)!=h:raise ValueError('Source hash mismatch: '+n)


def main():
    p=argparse.ArgumentParser()
    for n in ('data','base','tree-a','tree-b','prior','out','incumbent','pretext'):p.add_argument('--'+n,type=Path,required=True)
    a=p.parse_args();cpu(1);a.out.mkdir(parents=True,exist_ok=True)
    with hardened.writer(a.out):
        if (a.out/'ensemble.safetensors').exists() or (a.out/'ensemble.json').exists():raise ValueError('Cache already exists: inspect, do not recompute')
        if sha256(Path('/agent/stored_files/cmy4z9v2g01l107adbr8t251e_cpu-sentiment-repr-continuation-v0.5.0.zip'))!=ARCHIVES['incumbent']:
            raise ValueError('Incumbent source archive changed')
        if sha256(a.pretext/'source-archive.zip')!=ARCHIVES['pretext']:raise ValueError('Pretext source archive changed')
        for folder,name in [(a.base,'seed201'),(a.incumbent,'incumbent'),(a.pretext,'pretext')]:verify_source(folder,BASE_HASHES[name])
        rows,audit=phrases.prepare(a.data,a.base,a.tree_a,a.tree_b,a.prior)
        if audit!=get_json(a.out/'phrase-selection-audit.json') or audit['selected_sha256']!=prior.SELECTION_HASH or len(rows)!=1206:
            raise ValueError('Phrase selection changed')
        if sha256(a.out/'teacher.safetensors')!=prior.TEACHER_HASH or sha256(a.out/'teacher.json')!=prior.TEACHER_META:
            raise ValueError('Original teacher cache changed')
        teacher=load_file(str(a.out/'teacher.safetensors'))['logits'];sources=[teacher];source_info={}
        reference_tokens=None
        for folder,name in [(a.base,'seed201'),(a.incumbent,'incumbent'),(a.pretext,'pretext')]:
            model,tok,_=load_bundle(folder);ids=teacher_tokens(tok,rows,64)
            if reference_tokens is None:reference_tokens=ids
            elif ids!=reference_tokens:raise ValueError('Tokenizer IDs differ between target sources')
            data=list(zip(ids,[r.label for r in rows]));x=hardened.predict(model,data);y=hardened.predict(model,data)
            if not torch.equal(x,y):raise ValueError('Source targets are nondeterministic')
            sources.append(x);source_info[name]=dict(weights=BASE_HASHES[name]['model.safetensors'],tensor_sha256=hashlib.sha256(x.numpy().tobytes()).hexdigest())
            del model
        mix=mixture_logits(sources);p0=mixture_logits(sources)
        if not torch.equal(mix,p0):raise ValueError('Mixture is nondeterministic')
        path=a.out/'ensemble.safetensors';tmp=path.with_suffix('.tmp');save_file({'logits':mix.contiguous()},str(tmp));os.replace(tmp,path)
        labels=torch.tensor([r.label for r in rows]);teacher_pred=teacher.argmax(1);mix_pred=mix.argmax(1)
        info=dict(sha256=sha256(path),tensor_sha256=hashlib.sha256(mix.numpy().tobytes()).hexdigest(),selected_sha256=audit['selected_sha256'],
                  n=len(rows),shape=list(mix.shape),temperature=2.5,margin_cap=5.0,weights=[.25,.25,.25,.25],
                  source_order=['distilbert','seed201','incumbent','pretext'],source_models=source_info,source_archives=ARCHIVES,
                  original_teacher_sha256=prior.TEACHER_HASH,teacher_vs_mixture_direction_disagreements=int((teacher_pred!=mix_pred).sum()),
                  mixture_vs_gold_disagreements=int((mix_pred!=labels).sum()),selection_used_model_scores=False,
                  verification='each student source repeated deterministic training-only forwards exactly; token IDs identical',original_test_opened=False)
        put_json(a.out/'ensemble.json',info)
        print('TRAIN_PHRASES',len(rows),'CACHE',info['sha256'],'MIX_TEACHER_DIRECTION_DIFF',info['teacher_vs_mixture_direction_disagreements'],
              'MIX_GOLD_DIFF',info['mixture_vs_gold_disagreements'],flush=True)

if __name__=='__main__':main()
