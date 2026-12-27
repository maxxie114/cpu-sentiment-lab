"""Evaluate only the new root endpoints after their own complete freeze.

Read the three parent controls from the prior receipt, never re-score them.
The report and audit are aggregates. The working directory remains private.
"""
import math
import statistics
import time
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file

import confidence_root as c
import confidence_metrics as metrics
import evaluate_frozen as ev
import frozen_cache as fc
from frozen_cache import check,sha256,read,digest,save_new,encoded


def verify_final(d,rec,binding,cfg,origin):
    """Recheck the terminal state and all prefixes after payload hash validation."""
    state=torch.load(d/'step-0252'/'state.pt',map_location='cpu',weights_only=True,mmap=True)
    check(state['step']==252 and state['binding']==binding and state['initial']==origin['initial'],'final identity')
    check(c.engine.tensor_hash(state['rng'])==rec['rng']==origin['final_rng'],'terminal RNG')
    weights=load_file(str(d/'endpoint.safetensors'))
    check(set(weights)==set(state['student']) and all(torch.equal(v,state['student'][k]) for k,v in weights.items()),'stored endpoint')
    check(len(state['trace'])==len(state['stats'])==252,'bad state lengths')
    for step in c.LAYOUT.boundaries:
        marker=read(d/f'step-{step:04d}'/'record.json')
        check(digest(state['trace'][:step])==origin['trace'][str(step)]==marker['trace'] and
              digest(state['stats'][:step])==marker['diagnostics'],'trace or diagnostics mismatch')
    for j,row in enumerate(state['stats']):
        check(len(row)==3 and all(math.isfinite(x) for x in row) and row[2]==c.engine.lr_at(cfg,c.LAYOUT,j),'training values')
    model,head=c.engine.rt.init(cfg,503)  # reference shapes/order only; no model predictions
    opt=c.engine.rt.optimizer(model,head,'ce',cfg['root_learning_rate'],cfg)
    c.engine.verify_state_dict(weights,model.state_dict())
    c.engine.validate_optimizer(state['optimizer'],opt,252,c.engine.lr_at(cfg,c.LAYOUT,251))


def verify_study(a):
    check(sha256(ev.regular(a.out/'freeze.json'))==a.branch_freeze_sha,'wrong branch freeze pin')
    spec,data,cfg,targets,plans=c.verify_inputs(a);del data,targets,plans
    c.verify_archive(a.out,a.protocol_sha,a.package,a.package_sha,spec)
    fr=read(a.out/'freeze.json');arms=a.out/'arms'
    check(fr['protocol']==a.protocol_sha and fr['parent_freeze']==a.freeze_sha and fr['parent_receipt']==a.receipt_sha and
          fr['original_test_opened'] is False and fr['nominee']=='unchanged seed201','freeze metadata')
    check(set(fr['arms'])==set(c.NAMES)=={d.name for d in arms.iterdir()},'incomplete study')
    for seed,arm in c.ORDER:
        name=f'{seed}-{arm}';d=arms/name;origin=spec['origin'][str(seed)]
        binding=c.study.arm_binding(a.protocol_sha,seed,arm,origin['plan'])
        rec=c.verify_branch(d,binding,origin);check(rec==fr['arms'][name],'changed branch')
        verify_final(d,rec,binding,cfg,origin)
    check(sha256(a.out/'freeze.json')==a.branch_freeze_sha,'freeze changed during checks')
    return spec,fr,cfg


def old_records(a,spec,gold):
    receipt=read(a.primary/'receipt.json');data={}
    for seed in c.SEEDS:
        name=f'{seed}-replay';path=a.primary/(name+'.json')
        check(sha256(path)==receipt['caches'][name],'parent cache')
        data[name]=ev.verify_cache(read(path),name,spec['origin'][str(seed)]['replay'],gold,receipt['marker'])
    return data


def score(a):
    tic=time.monotonic();proc=time.process_time()
    ev.evidence_dir(a.evidence)
    spec,fr,cfg=verify_study(a)
    seq,keys,gold=ev.inputs(a.sst,a.tokenizer)
    samples=old_records(a,spec,gold)
    check(read(a.primary/'dev-opened.json')['tokens']==digest(seq),'parent input token drift')
    marker=dict(protocol=a.protocol_sha,freeze=a.branch_freeze_sha,parent_receipt=a.receipt_sha,
                rows=ev.ROWS,tokens=digest(seq),original_test_opened=False,evaluator=sha256(Path(__file__)))
    folder=a.evidence;folder.mkdir(exist_ok=True);save_new(folder/'dev-opened.json',encoded(marker));mh=sha256(folder/'dev-opened.json')
    hashes={}
    for name in c.NAMES:
        p=a.out/'arms'/name/'endpoint.safetensors';h=fr['arms'][name]['endpoint']
        check(sha256(p)==h,'changed model before inference')
        model=ev.WordPieceTransformer(**cfg['arch']);model.load_state_dict(load_file(str(p)),strict=True)
        logits=ev.predict(model,seq);del model
        full=ev.cache_record(name,h,logits,gold,mh);dest=folder/(name+'.json')
        save_new(dest,encoded(full));hashes[name]=sha256(dest)
        samples[name]=ev.verify_cache(read(dest),name,h,gold,mh)
    report=metrics.statistics(keys,gold,samples)
    check(sha256(a.out/'freeze.json')==a.branch_freeze_sha and sha256(a.primary/'receipt.json')==a.receipt_sha and
          all(sha256(folder/(n+'.json'))==h for n,h in hashes.items()),'evidence changed')
    report.update(freeze=a.branch_freeze_sha,protocol=a.protocol_sha,parent_receipt=a.receipt_sha,
                  reused_endpoints=[f'{s}-replay' for s in c.SEEDS],new_inferences=len(hashes),
                  wall_including_checks_s=time.monotonic()-tic,cpu_including_checks_s=time.process_time()-proc)
    save_new(folder/'report.json',encoded(report))
    save_new(folder/'receipt.json',encoded(dict(report=sha256(folder/'report.json'),marker=mh,caches=hashes)))
    print('report',sha256(folder/'report.json'),'receipt',sha256(folder/'receipt.json'))


def recalculate(keys,y,rows,report,draws=20000):
    """Separate integer counts and shared iid-key resamples on this unique-key split."""
    check(set(rows)==set(report['endpoints'])==metrics.NAMES,'12 endpoints required')
    check(len(keys)==len(y)==len(set(keys)),'unique group requirement')
    n=len(y);order=sorted(range(n),key=keys.__getitem__);hits={};loss={}
    for name,cache in rows.items():
        p=cache['predictions'];logits=cache['logits']
        check(len(p)==len(logits)==n and all(type(v) is int and v in (0,1) for v in p),'prediction values')
        check(all(len(z)==2 and all(type(v) is float and math.isfinite(v) for v in z) for z in logits),'logit data')
        check(p==[int(b>a) for a,b in logits],'predictions')
        hits[name]=[int(u==v) for u,v in zip(p,y)]
        diff=[z[1-i]-z[i] for z,i in zip(logits,y)]
        loss[name]=math.fsum(max(t,0)+math.log1p(math.exp(-abs(t))) for t in diff)/n
        ep=report['endpoints'][name];check(ep['n']==n and sum(hits[name])==ep['correct']==cache['correct'] and
             ep['accuracy']==sum(hits[name])/n and math.isclose(loss[name],ep['cross_entropy'],rel_tol=1e-6,abs_tol=1e-7),'metrics')
    table=[];expected=[('aligned','rotated'),('aligned','capped'),('capped','replay')]
    check(report['primary']=='aligned_minus_rotated' and report['secondary']==['aligned_minus_capped','capped_minus_replay']
          and set(report['contrasts'])=={f'{u}_minus_{v}' for u,v in expected} and report['groups']==n and
          report['draws']==draws and report['rng']==20261228 and report['original_test_opened'] is False,'report fields')
    for u,v in expected:
        r=report['contrasts'][u+'_minus_'+v];counts=[];ce=[];deltas=[]
        check(len(r['by_seed'])==3,'seed count')
        for s,item in zip((503,509,521),r['by_seed']):
            first=f'{s}-{u}';second=f'{s}-{v}';delta=[a-b for a,b in zip(hits[first],hits[second])]
            counts.append(sum(delta)/n);deltas.append(delta);ce.append(rows[first]['cross_entropy']-rows[second]['cross_entropy'])
            check(item==dict(seed=s,difference=counts[-1],corrected=delta.count(1),newly_wrong=delta.count(-1),ce_change=ce[-1]),'pair')
        check(math.isclose(statistics.mean(counts),r['mean'],abs_tol=1e-14) and
              math.isclose(statistics.stdev(counts),r['seed_sd'],abs_tol=1e-14) and
              math.isclose(statistics.mean(ce),r['mean_ce_change'],abs_tol=1e-14),'seed summaries')
        table.append([sum(d[i] for d in deltas) for i in order])
    a=np.asarray(table,dtype=np.int64);rng=np.random.default_rng(20261228);sample=[]
    for k in range(0,draws,100):
        ix=rng.integers(n,size=(min(100,draws-k),n));sample.append(a[:,ix].sum(axis=2)/(3*n))
    cis=np.percentile(np.concatenate(sample,axis=1),[2.5,97.5],axis=1).T
    for pair,ci in zip(expected,cis):
        check(np.allclose(ci,report['contrasts']['_minus_'.join(pair)]['descriptive_percentile_95'],atol=1e-14,rtol=0),'interval')
    return dict(verified_predictions=12*n,new_predictions=9*n,parent_predictions=3*n,pairs_verified=9,draws=draws,
                scope='Arithmetic audit only, no new inference.')


def audit(a):
    folder=a.evidence
    check(a.branch_receipt_sha and sha256(ev.regular(folder/'receipt.json'))==a.branch_receipt_sha,'receipt pin')
    receipt=read(folder/'receipt.json');report=read(folder/'report.json')
    check(sha256(folder/'report.json')==receipt['report'] and sha256(folder/'dev-opened.json')==receipt['marker'],'report or marker drift')
    check(sha256(a.out/'freeze.json')==report['freeze']==a.branch_freeze_sha and
          sha256(a.primary/'receipt.json')==report['parent_receipt']==a.receipt_sha,'study binding')
    check(sha256(a.run/'freeze.json')==a.freeze_sha and sha256(a.out/'protocol.json')==report['protocol']==a.protocol_sha,'control binding')
    fr=read(a.out/'freeze.json');prior=read(a.run/'freeze.json');old=read(a.primary/'receipt.json')
    samples={}
    for name in sorted(metrics.NAMES):
        control=name.endswith('-replay');path=(a.primary if control else folder)/(name+'.json');rec=old if control else receipt
        check(sha256(ev.regular(path))==rec['caches'][name],'prediction bytes')
        s=read(path);h=(prior if control else fr)['arms'][name]['endpoint']
        check(s['marker']==rec['marker'] and s['endpoint']==h and s['rows']==ev.ROWS and s['name']==name,'prediction binding')
        samples[name]=s
    _,keys,y=ev.inputs(a.sst,a.tokenizer);result=recalculate(keys,y,samples,report)
    result.update(receipt=a.branch_receipt_sha,report=receipt['report'],freeze=a.branch_freeze_sha)
    save_new(folder/'audit.json',encoded(result));print('audit',sha256(folder/'audit.json'))


if __name__=='__main__':
    p=c.common_parser();p.add_argument('stage',choices=['score','audit']);p.add_argument('--branch-freeze-sha',required=True)
    for k in ['sst','tokenizer','evidence']:p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--branch-receipt-sha');a=p.parse_args();fc.cpu(2)
    c.validate_dirs(a)
    check((a.out/'freeze.json').is_file() and (a.run/'freeze.json').is_file(),'two complete freezes required')
    for location in (a.run,a.primary,a.cache,a.sst,a.tokenizer,a.out):
        check(location.resolve()!=a.evidence.resolve() and location.resolve() not in a.evidence.resolve().parents
              and a.evidence.resolve() not in location.resolve().parents,'evidence overlap')
    with fc.writer(a.run),fc.writer(a.out):
        if a.stage=='score':score(a)
        else:audit(a)
