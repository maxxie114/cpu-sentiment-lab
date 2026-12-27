"""One post-freeze pass over the three new context-corrected students; no control inference."""
from collections import Counter
import math
from pathlib import Path
import statistics
import time
import numpy as np
from safetensors.torch import load_file
import context_study as d
from context_study import fc,ev,check,digest,sha256,read,encoded,save_new

CONTROLS=tuple(f'{s}-replay' for s in d.SEEDS)
ALL=set(CONTROLS+d.NAMES)


def effects(keys,gold,records,draws=20000):
    n=len(keys);check(n>0 and len(set(keys))==n and all(type(x) is str and x for x in keys),'distinct keys')
    check(set(records)==ALL and type(draws) is int and draws>0,'inventory')
    y=ev.pa.binary(gold,n);hits={};endpoint={}
    for name,rec in records.items():
        check(rec['n']==n and rec['name']==name,'row identity');p=ev.pa.binary(rec['predictions'],n)
        hits[name]=(p==y).astype(np.int64);count=int(hits[name].sum());loss=rec['cross_entropy']
        check(type(rec['correct']) is int and count==rec['correct'] and type(loss) is float and math.isfinite(loss) and loss>=0,'values')
        endpoint[name]=dict(correct=count,n=n,accuracy=count/n,cross_entropy=loss)
    pairs=[];changes=[]
    for s,t,c in zip(d.SEEDS,d.NAMES,CONTROLS):
        p=hits[t]-hits[c];changes.append(p)
        pairs.append(dict(seed=s,corrected=int((p>0).sum()),newly_wrong=int((p<0).sum()),difference=float(p.mean()),
                          ce_change=endpoint[t]['cross_entropy']-endpoint[c]['cross_entropy']))
    totals=np.asarray(changes).sum(axis=0)[sorted(range(n),key=keys.__getitem__)]
    rng=np.random.default_rng(20261230);sample=[]
    for _ in range(draws):sample.append(totals[rng.integers(n,size=n)].sum()/(3*n))
    return dict(endpoints=endpoint,by_seed=pairs,mean=float(totals.sum()/(3*n)),mean_ce_change=float(np.mean([x['ce_change'] for x in pairs])),
         seed_sd=float(np.std([x['difference'] for x in pairs],ddof=1)),descriptive_percentile_95=np.quantile(sample,[.025,.975]).tolist(),
         groups=n,draws=draws,rng=20261230,primary='context_minus_replay',reused=list(CONTROLS),
         scope='Reused SST dev, three paired seeds. Equal training exposure, target preprocessing differs. Descriptive only.',
         original_test_opened=False,nominee='unchanged seed201')


def score(a):
    tic=time.monotonic();cpu=time.process_time();out=a.evidence;ev.evidence_dir(out)
    check(sha256(ev.regular(a.out/'freeze.json'))==a.context_freeze_sha,'context freeze pin')
    spec,cfg=d.controls(a);d.verify_package(a,spec)
    fr=d.run_queue(a,spec,cfg)
    check(fr==read(a.out/'freeze.json') and sha256(a.out/'freeze.json')==a.context_freeze_sha,'freeze drift')
    seq,keys,gold=ev.inputs(a.sst,a.tokenizer);old=read(a.primary/'receipt.json');records={}
    check(digest(seq)==read(a.primary/'dev-opened.json')['tokens'],'parent token drift')
    for s,c in zip(d.SEEDS,CONTROLS):
        f=a.primary/(c+'.json');check(sha256(f)==old['caches'][c],'control cache')
        records[c]=ev.verify_cache(read(f),c,spec['origin'][str(s)]['control'],gold,old['marker'])
    marker=dict(protocol=a.protocol_sha,freeze=a.context_freeze_sha,controls=d.RECEIPT,rows=ev.ROWS,tokens=digest(seq),
                evaluator=sha256(Path(__file__)),original_test_opened=False)
    out.mkdir(exist_ok=True);save_new(out/'dev-opened.json',encoded(marker));mh=sha256(out/'dev-opened.json');hashes={}
    for name in d.NAMES:
        path=a.out/'arms'/name/'endpoint.safetensors';h=fr['arms'][name]['endpoint'];check(sha256(path)==h,'endpoint drift')
        model=ev.WordPieceTransformer(**spec['arch']);model.load_state_dict(load_file(str(path)),strict=True)
        preds=ev.predict(model,seq);del model
        dest=out/(name+'.json');save_new(dest,encoded(ev.cache_record(name,h,preds,gold,mh)))
        records[name]=ev.verify_cache(read(dest),name,h,gold,mh);hashes[name]=sha256(dest)
    result=effects(keys,gold,records)
    check(sha256(a.out/'freeze.json')==a.context_freeze_sha and sha256(a.primary/'receipt.json')==d.RECEIPT and
          all(sha256(out/(k+'.json'))==h for k,h in hashes.items()),'evidence changed')
    result.update(freeze=a.context_freeze_sha,protocol=a.protocol_sha,parent_receipt=d.RECEIPT,
                  wall_including_checks_s=time.monotonic()-tic,cpu_including_checks_s=time.process_time()-cpu)
    save_new(out/'report.json',encoded(result));save_new(out/'receipt.json',encoded(dict(report=sha256(out/'report.json'),marker=mh,caches=hashes)))
    print('report',sha256(out/'report.json'),'receipt',sha256(out/'receipt.json'))


def recalculate(keys,y,rows,report,draws=20000):
    n=len(y);check(len(set(keys))==len(keys)==n and n>0 and all(type(i) is int and i in (0,1) for i in y),'labels and groups')
    check(set(rows)==set(report['endpoints'])==ALL and report['draws']==draws and report['groups']==n and report['rng']==20261230
          and report['primary']=='context_minus_replay' and report['reused']==list(CONTROLS) and not report['original_test_opened'],'inventory')
    hits={};err=[]
    for name,v in rows.items():
        p,z=v['predictions'],v['logits'];check(len(p)==len(z)==n and all(type(i) is int and i in (0,1) for i in p),'integer predictions')
        check(all(len(r)==2 and all(type(t) is float and math.isfinite(t) for t in r) for r in z) and p==[int(b>a) for a,b in z],'argmax')
        hits[name]=[int(a==b) for a,b in zip(p,y)];r=report['endpoints'][name];k=sum(hits[name]);delta=[t[1-i]-t[i] for t,i in zip(z,y)]
        ce=math.fsum(max(x,0)+math.log1p(math.exp(-abs(x))) for x in delta)/n
        check(r['correct']==v['correct']==k and r['n']==v['n']==n and r['accuracy']==k/n and r['cross_entropy']==v['cross_entropy'] and
              math.isclose(ce,v['cross_entropy'],rel_tol=1e-6,abs_tol=1e-7),'endpoint');err.append(abs(ce-v['cross_entropy']))
    ds=[];changes=[];loss=[];check(len(report['by_seed'])==3,'pair count')
    for s,v in zip((503,509,521),report['by_seed']):
        name=f'{s}-context';ctrl=f'{s}-replay';change=[u-w for u,w in zip(hits[name],hits[ctrl])]
        ds.append(sum(change)/n);changes.append(change);loss.append(rows[name]['cross_entropy']-rows[ctrl]['cross_entropy'])
        check(v==dict(seed=s,corrected=change.count(1),newly_wrong=change.count(-1),difference=ds[-1],ce_change=loss[-1]),'pair')
    for k,want in [('mean',statistics.mean(ds)),('seed_sd',statistics.stdev(ds)),('mean_ce_change',statistics.mean(loss))]:
        check(math.isclose(report[k],want,abs_tol=1e-14),'seed summary')
    order=sorted(range(n),key=keys.__getitem__);deltas=np.array([[z[i] for i in order] for z in changes],dtype=np.int64)
    rand=np.random.default_rng(20261230);b=[]
    for i in range(0,draws,100):
        ix=rand.integers(n,size=(min(draws-i,100),n));b.append(deltas[:,ix].sum(axis=(0,2))/(3*n))
    low,high=np.percentile(np.concatenate(b),[2.5,97.5]);check(np.allclose([low,high],report['descriptive_percentile_95'],rtol=0,atol=1e-14),'paired draws')
    hist=Counter(''.join({0:'0',-1:'-',1:'+'}[x] for x in row) for row in zip(*changes))
    return dict(predictions_verified=6*n,new_predictions=3*n,reused=3*n,max_abs_ce_error=max(err),draws=draws,patterns=dict(hist),seed_order=[503,509,521])


def audit(a):
    out=a.evidence;check(a.receipt_sha and sha256(ev.regular(out/'receipt.json'))==a.receipt_sha,'receipt')
    r=read(out/'receipt.json');report=read(out/'report.json');mark=read(out/'dev-opened.json')
    check(sha256(out/'report.json')==r['report'] and sha256(out/'dev-opened.json')==r['marker'],'audit evidence')
    check(sha256(a.out/'freeze.json')==a.context_freeze_sha==report['freeze']==mark['freeze'] and
          sha256(a.out/'protocol.json')==a.protocol_sha==report['protocol']==mark['protocol'],'audit context binding')
    check(sha256(a.run/'freeze.json')==d.PARENT==a.freeze_sha and sha256(a.primary/'receipt.json')==d.RECEIPT==report['parent_receipt']==mark['controls']
          and sha256(a.primary/'report.json')==d.REPORT and sha256(a.primary_audit)==d.AUDIT,'control binding')
    prior=read(a.run/'freeze.json');fr=read(a.out/'freeze.json');old=read(a.primary/'receipt.json');control_report=read(a.primary/'report.json')
    check(fr['protocol']==a.protocol_sha and fr['parent_freeze']==d.PARENT and fr['parent_receipt']==d.RECEIPT and set(fr['arms'])==set(r['caches'])==set(d.NAMES),'arm binding')
    seq,keys,y=ev.inputs(a.sst,a.tokenizer);check(mark['tokens']==digest(seq) and mark['rows']==ev.ROWS and mark['evaluator']==sha256(Path(__file__)),'audit tokens')
    records={}
    for name in sorted(ALL):
        base=name in CONTROLS;rc=old if base else r;path=(a.primary if base else out)/(name+'.json')
        check(sha256(ev.regular(path))==rc['caches'][name],'cache hash');row=read(path)
        check(row['endpoint']==(prior if base else fr)['arms'][name]['endpoint'] and row['marker']==rc['marker'] and
              row['rows']==ev.ROWS and row['name']==name,'cache binding');records[name]=row
        if base:check(report['endpoints'][name]==control_report['endpoints'][name],'changed control')
    result=recalculate(keys,y,records,report);result.update(freeze=a.context_freeze_sha,report=r['report'],receipt=a.receipt_sha)
    save_new(out/'audit.json',encoded(result));print('audit',sha256(out/'audit.json'))


if __name__=='__main__':
    p=d.parser();p.add_argument('stage',choices=['score','audit']);p.add_argument('--context-freeze-sha',required=True);p.add_argument('--receipt-sha')
    for k in ('evidence','sst','tokenizer'):p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args();fc.cpu(2);d.location(a)
    check((a.run/'freeze.json').is_file() and (a.out/'freeze.json').is_file(),'two freezes required')
    for path in [a.run,a.out,a.primary,a.cache,a.sst,a.tokenizer,d.HERE]:
        q,x=a.evidence.resolve(),path.resolve();check(q!=x and x not in q.parents and q not in x.parents,'evidence overlap')
    with fc.writer(a.run),fc.writer(a.out):
        if a.stage=='score':score(a)
        else:audit(a)
