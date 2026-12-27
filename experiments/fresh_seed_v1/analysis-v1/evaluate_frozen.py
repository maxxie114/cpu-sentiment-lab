"""One pass on repeatedly reused SST dev, only after the entire study freeze.

All output here is private by default. Do not include the cache in a public
review package. Use only the aggregate report and verified digest metadata.
"""
import argparse
import math
import time
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file
from torch.nn import functional as F

import engine
import frozen_cache as ca
import paired_analysis as pa
import study
from cpu_sentiment.composition_data import exact_entries
from cpu_sentiment.data import load_split, sha256
from cpu_sentiment.instance_transfer import row_digest
from cpu_sentiment.kd_cache import teacher_tokens, digest
from cpu_sentiment.model import batchize
from cpu_sentiment.repr_model import WordPieceTransformer, read_tokenizer
from cpu_sentiment.scratch_data import key
from cpu_sentiment.util import rss_mb
from frozen_cache import check, read, encoded, save_new

PROTOCOL = '7a4a04d28e2d1c830746a6ce47f48756b3245c5d23faa5309dd8078e2f5d7920'
ARCHIVE = 'd749bf33f32dbbeb61be87774f811953ef8a0c7f5ab28b0607df10ee4c8d8b75'
MANIFEST = 'c91b02b08f41fad26327bc4293764f7fddb6d313b93cef4c0b67bb304fea0d5a'
ROWS = 'afdac0539efed194fef3b65cd6e9f62e1b1f2227f92f63bbe4f6ee839bc89b7f'
N = 872
SST_NAMES = {'stsa.'+kind+'.'+split for kind in ('binary','fine') for split in ('train','dev')}


def regular(p):
    check(p.is_file() and p.absolute()==p.resolve() and not p.is_symlink(),'noncanonical input')
    return p


def preflight(a):
    """All nine histories must pass before the first data loader or forward pass."""
    run=a.run
    check(run.is_dir() and run.absolute()==run.resolve(),'noncanonical study path')
    check((run/'freeze.json').is_file(),'all-nine freeze required')
    check(sha256(regular(run/'freeze.json'))==a.freeze_sha,'freeze pin')
    check(sha256(regular(run/'protocol.json'))==PROTOCOL,'protocol pin')
    study.verify_layout(run)
    frozen=read(run/'freeze.json');protocol=read(run/'protocol.json')
    check(set(frozen)=={'arms','protocol','nominee','original_test_opened'} and
          frozen['original_test_opened'] is False and frozen['protocol']==PROTOCOL and
          frozen['nominee']=='unchanged seed201' and set(frozen['arms'])==set(study.NAMES), 'freeze identity')
    check({d.name for d in (run/'arms').iterdir()}==set(study.NAMES),'arm directory inventory')
    check(protocol['arms']==study.NAMES and protocol['original_test_opened'] is False,'protocol split')
    study.verify_public(run/'protocol.json',protocol,regular(a.archive),ARCHIVE,PROTOCOL)
    data,cfg=study.audit_cache(a.cache,MANIFEST,regular(a.config))
    check(protocol==study.protocol(a.cache,MANIFEST,a.config,data,cfg),'source, initialization, plan or runtime')
    del data
    refs={};timing={}
    for seed,arm in study.ORDER:
        name=f'{seed}-{arm}';folder=run/'arms'/name;sid=str(seed)
        binding=study.arm_binding(PROTOCOL,seed,arm,protocol['plans'][sid])
        rec,traces=study.check_done(folder,binding,protocol['initial'][sid],study.LAYOUT)
        check(rec==frozen['arms'][name],'frozen record mismatch')
        check(traces==refs.setdefault(seed,traces),'checkpoint trace mismatch')
        # check_done has already hashed the payload and its ancestors. Restore
        # only the final state, then check all history prefixes against it.
        state=torch.load(folder/'step-5082'/'state.pt',map_location='cpu',weights_only=True)
        m=engine.Engine(cfg,study.LAYOUT,seed,arm);m.restore(state,binding,5082)
        endpoint=load_file(str(folder/'endpoint.safetensors'))
        check(set(endpoint)==set(state['student']) and all(torch.equal(endpoint[k],state['student'][k]) for k in endpoint),
              'endpoint differs from final checkpoint')
        check(engine.tensor_hash(state['rng'])==rec['rng'] and digest(m.trace)==rec['trace'],'final trace/RNG')
        wall=cpu=0.;peak=0
        for step in study.LAYOUT.boundaries:
            r=read(folder/f'step-{step:04d}'/'record.json')
            check(r['trace']==digest(m.trace[:step]) and r['diagnostics']==digest(m.stats[:step]),'history prefix drift')
            wall+=r['seconds'];cpu+=r['process_cpu_s'];peak=max(peak,r['peak_mib'])
        timing[name]=dict(segment_wall_s=wall,segment_cpu_s=cpu,charged_s=rec['charged_s'],peak_mib=peak,
                          clipped_expanded=sum(t[1]>1 for t in m.stats[:4830]),
                          clipped_roots=sum(t[1]>1 for t in m.stats[4830:]),checkpoints=len(traces))
        del m,state,endpoint
    study.validate_pairs(frozen['arms'],protocol['initial'])
    check(sha256(run/'freeze.json')==a.freeze_sha,'freeze changed during verification')
    return frozen,cfg,timing


def inputs(sst,tokenizer):
    check(sst.absolute()==sst.resolve() and tokenizer.absolute()==tokenizer.resolve(),'aliased input')
    exact_entries(sst,SST_NAMES)
    regular(tokenizer/'vocab.txt')
    rows=load_split(sst,'dev')
    check(len(rows)==N and row_digest(rows)==ROWS,'ordered reused-dev rows')
    keys=[key(r.text) for r in rows];gold=[r.label for r in rows];pa.binary(gold,N)
    check(len(set(keys))==N,'unexpected dev grouping')
    tok=read_tokenizer(tokenizer);seq=teacher_tokens(tok,rows,64)
    check(len(seq)==N and all(2<len(s)<=64 and s[0]==101 and s[-1]==102 for s in seq),'tokens')
    return seq,keys,gold


@torch.inference_mode()
def predict(model,seq):
    model.eval();z=[]
    for j in range(0,len(seq),96):
        ids,mask=batchize(seq[j:j+96]);z.append(model(ids,mask))
    out=torch.cat(z)
    check(out.shape==(len(seq),2) and out.dtype==torch.float32 and torch.isfinite(out).all(),'invalid logits')
    return out


def cache_record(name,endpoint,logits,gold,marker_sha):
    check(logits.dtype==torch.float32 and logits.shape==(len(gold),2) and torch.isfinite(logits).all(),'logit shape')
    y=torch.tensor(gold,dtype=torch.long);pred=logits.argmax(1).tolist()
    return dict(name=name,endpoint=endpoint,rows=ROWS,n=len(gold),correct=int((logits.argmax(1)==y).sum()),
                cross_entropy=float(F.cross_entropy(logits,y)),predictions=pred,logits=logits.tolist(),marker=marker_sha)


def verify_cache(raw,name,endpoint,gold,marker_sha):
    n=len(gold);y=pa.binary(gold,n);p=pa.binary(raw['predictions'],n)
    check(type(raw['n']) is int and raw['n']==n and type(raw['correct']) is int and
          raw['correct']==int((p==y).sum()),'prediction counts')
    check(type(raw['logits']) is list and len(raw['logits'])==n and
          all(type(v) is list and len(v)==2 and all(type(w) is float and math.isfinite(w) for w in v) for v in raw['logits']),
          'bad stored logits')
    z=np.asarray(raw['logits'],np.float64)
    check(np.array_equal(z,z.astype(np.float32).astype(np.float64)) and np.array_equal((z[:,1]>z[:,0]).astype(np.int8),p),
          'not the recorded float32 argmax')
    loss=np.logaddexp(0.,z[np.arange(n),1-y]-z[np.arange(n),y]).mean()
    check(type(raw['cross_entropy']) is float and math.isclose(float(loss),raw['cross_entropy'],rel_tol=1e-6,abs_tol=1e-7),
          'independent log loss mismatch')
    check(raw==cache_record(name,endpoint,torch.tensor(z,dtype=torch.float32),gold,marker_sha),'prediction metadata or values')
    return {k:v for k,v in raw.items() if k not in ('logits','marker')}


def evidence_dir(out):
    check(not out.is_symlink() and out.absolute()==out.resolve(),'aliased analysis path')
    check(not out.exists() or not any(out.iterdir()),'existing or interrupted analysis; preserve and verify before any recovery')


def execute(a):
    tic=time.monotonic();proc=time.process_time()
    check((a.run/'freeze.json').is_file(),'all-nine freeze required')
    check(all(p.resolve()!=a.out.resolve() and p.resolve() not in a.out.resolve().parents for p in
              (a.run,a.cache,a.sst,a.tokenizer)),'overlapping evidence')
    with ca.writer(a.run):
        evidence_dir(a.out)
        frozen,cfg,timing=preflight(a)
        seq,keys,gold=inputs(a.sst,a.tokenizer)
        marker=dict(freeze_sha256=a.freeze_sha,protocol_sha256=PROTOCOL,rows=ROWS,tokens=digest(seq),
                    split='repeatedly reused original SST dev',original_test_opened=False,
                    evaluator_sha256=sha256(Path(__file__)),batch=96,max_length=64)
        a.out.mkdir(exist_ok=True);save_new(a.out/'dev-opened.json',encoded(marker));mh=sha256(a.out/'dev-opened.json')
        checks={};cached={}
        for name in study.NAMES:
            f=a.run/'arms'/name/'endpoint.safetensors';h=frozen['arms'][name]['endpoint']
            check(sha256(regular(f))==h,'changed frozen endpoint')
            model=WordPieceTransformer(**cfg['arch']);model.load_state_dict(load_file(str(f)),strict=True)
            logits=predict(model,seq);del model
            raw=cache_record(name,h,logits,gold,mh)
            path=a.out/(name+'.json');save_new(path,encoded(raw));checks[name]=sha256(path)
            cached[name]=verify_cache(read(path),name,h,gold,mh)
        check(all(sha256(a.out/(name+'.json'))==h for name,h in checks.items()),'prediction digest drift')
        check(sha256(a.run/'freeze.json')==a.freeze_sha and sha256(a.out/'dev-opened.json')==mh,'marker or freeze drift')
        report=pa.bound_report(frozen,ROWS,keys,gold,cached)
        report.update(freeze_sha256=a.freeze_sha,protocol_sha256=PROTOCOL,rows=ROWS,source=marker['evaluator_sha256'])
        save_new(a.out/'timing.json',encoded(dict(arms=timing,verify_and_score_wall_s=time.monotonic()-tic,
                 verify_and_score_cpu_s=time.process_time()-proc,peak_mib=rss_mb())))
        save_new(a.out/'report.json',encoded(report))
        save_new(a.out/'receipt.json',encoded(dict(marker=mh,caches=checks,report=sha256(a.out/'report.json'),
                                                  timing=sha256(a.out/'timing.json'))))
        print('report',sha256(a.out/'report.json'),'receipt',sha256(a.out/'receipt.json'))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    for name in ('run','archive','cache','config','sst','tokenizer','out'):
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--freeze-sha',required=True)
    args=parser.parse_args();ca.cpu(2);execute(args)
