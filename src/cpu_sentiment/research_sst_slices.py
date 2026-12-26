"""Descriptive slices on the repeatedly used original SST dev only; never opens a test."""
import argparse
from pathlib import Path
import re

import numpy as np
import torch

from .data import load_split,sha256
from .kd_cache import teacher_tokens
from .model import load_bundle
from .research_evaluate import grouped_delta
from .research_imdb import key,metrics,tokens
from .scratch_plus import batches,hashes,tensor_batch
from .util import cpu,get_json,put_json

PATTERNS={
    'negation':re.compile(r"(?:\b(?:not|never|no|neither|nor|hardly|cannot|without)\b|n\s*['’]\s*t\b)",re.I),
    'contrast':re.compile(r'\b(?:but|however|although|though|despite|yet|while|instead)\b',re.I),
    'superlative_intensity':re.compile(r'\b(?:best|worst|most|least|never|always|completely|utterly|absolutely)\b',re.I),
}


@torch.inference_mode()
def margins(path,rows):
    m,t,meta=load_bundle(path); d=list(zip(teacher_tokens(t,rows,meta['max_len']),[r.label for r in rows]));out=[]
    for ix in batches(d,96):
        ids,mask,_=tensor_batch(d,ix);z=m(ids,mask);out.extend((z[:,1]-z[:,0]).numpy())
    return np.asarray(out)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('sst-data','prior-run','confidence-run','pretext-run','out'):p.add_argument('--'+n,type=Path,required=True)
    a=p.parse_args();cpu(1)
    if list(a.sst_data.rglob('*.test')):raise ValueError('Test files prohibited in dev diagnostics')
    rows=load_split(a.sst_data/'sst','dev'); y=np.array([r.label for r in rows]);_,g=np.unique([key(r.text) for r in rows],return_inverse=True)
    patterns={k:np.array([bool(v.search(r.text)) for r in rows]) for k,v in PATTERNS.items()}
    lengths=np.array([len(tokens(r.text)) for r in rows]); patterns.update(short_to_10=lengths<=10,long_21_plus=lengths>=21,all_rows=np.ones(len(y),bool))
    freeze=get_json(a.prior_run/'refinement-freeze.json'); b=freeze['deployment'];r=get_json(a.confidence_run/'report.json');pre=get_json(a.pretext_run/'report.json')
    paths={'historical_incumbent':(a.prior_run/b['record']['bundle'],b['bundle_sha256'])}
    for q in r['runs']:paths[q['arm']]=(a.confidence_run/q['arm']/'bundle',q['bundle_sha256'])
    for q in pre['runs']:paths[q['arm']]=(a.pretext_run/q['arm']/q['best']['folder'],q['bundle_sha256'])
    predictions={}
    for n,(path,h) in paths.items():
        if hashes(path)!=h:raise ValueError('SST diagnostic checkpoint changed')
        predictions[n]=margins(path,rows)
    ref=predictions['historical_incumbent']; report={}
    for label,ix in patterns.items():
        result={};_, groups=np.unique(g[ix],return_inverse=True)
        if sum(ix)<40:continue
        for n,m in predictions.items():
            result[n]=metrics(y[ix],m[ix])
            if n!='historical_incumbent':result[n]['vs_incumbent']=grouped_delta(y[ix],m[ix],ref[ix],groups,51591,1500)
        report[label]=dict(n=int(sum(ix)),results=result)
    right=np.stack([(m>0)==y for m in predictions.values()])
    pairs=[('stratified-high-margin','stratified-random'),('unlabeled-pretext','no-pretext')]
    comparisons={a1+'_minus_'+b1:grouped_delta(y,predictions[a1],predictions[b1],g,51591,5000) for a1,b1 in pairs}
    out=dict(protocol='Repeated SST dev, predeclared overlapping regex and length slices. Exploratory, no multiple-testing correction or population ceiling claim; no raw texts or per-sentence outputs.',source_sha256=sha256(Path(__file__)),original_test_opened=False,
             all_models_wrong_on=int((~right.any(0)).sum()),models_disagree_on=int((right.any(0)&~right.all(0)).sum()),paired_development_only=comparisons,slices=report)
    put_json(a.out,out);print('descriptive only',out['all_models_wrong_on'],out['models_disagree_on']);print({k:(v['n'],{n:round(100*q['accuracy'],2) for n,q in v['results'].items()}) for k,v in report.items()})


if __name__=='__main__':main()
