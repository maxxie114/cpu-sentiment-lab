"""Outcome accounting after complete freeze only. No neural forward calls."""
import itertools,json,math,time
from collections import Counter
from pathlib import Path
import numpy as np
from scipy.special import expit
import nb_trial as st
from nb_trial import SEEDS,METHODS,POL,RNG,DRAWS,p,need,bytes_hash,save,verified

ROLES=('student','ratio','plain','ratio_pool','plain_pool')
PAIRS=(('ratio_pool','student'),('ratio','plain'),('plain_pool','student'),('ratio_pool','plain_pool'),('ratio','student'),('plain','student'))
KEYS=[a+'_minus_'+b for a,b in PAIRS]

def one(z):return np.logaddexp(0.,-z)

def view(lex,student,y):
    y=np.asarray(y);n=len(y);need(y.ndim==1 and set(y.tolist())<={0,1} and y.dtype.kind in 'iu','binary gold');need(student.shape==(n,2) and np.isfinite(student).all(),'student margins')
    hit={};loss={};pred={};sign=2*y[:,None]-1
    hit['student']=(student>0)==y[:,None];loss['student']=one(student*sign);pred['student']=student>0
    for k in METHODS:
        a=lex[k][:,None];need(a.shape==(n,1) and np.isfinite(a).all(),'lexical margin');pred[k]=a>0;hit[k]=(a>0)==y[:,None];loss[k]=one(a*sign)
        group=k+'_pool';pred[group]=(a+student)>0;hit[group]=pred[group]==y[:,None];loss[group]=math.log(2.)-np.logaddexp(-loss[k],-loss['student'])
    return hit,loss,pred

def score(v,z):
    n=v.size;need(v.shape==z.shape and np.isfinite(z).all() and z.min()>=-1e-12,'loss');a=int(v.sum());return dict(n=n,correct=a,accuracy=a/n,loss_sum=float(z.sum()),ce=float(z.mean()))

def paired(delta):
    found=int((delta>0).sum());miss=int((delta<0).sum());return dict(n=delta.size,fixed=found,lost=miss,difference=(found-miss)/delta.size)

def describe(hits,loss):
    methods={};pairs={};patterns={};resample=[]
    for k in ROLES:
        a=hits[k];b=loss[k];m=methods[k]=score(a,b)
        if a.shape[1]==2:m['starts']={str(s):score(a[:,j],b[:,j]) for j,s in enumerate(SEEDS)}
    for name,(l,r) in zip(KEYS,PAIRS):
        delta=hits[l].astype('i8')-hits[r].astype('i8');m=pairs[name]=paired(delta);m['ce_change']=float(loss[l].mean()-loss[r].mean())
        if delta.shape[1]==2:m['starts']={str(s):paired(delta[:,j]) for j,s in enumerate(SEEDS)}
        patterns[name]=dict(Counter(''.join({1:'+',0:'0',-1:'-'}[int(k)] for k in row) for row in delta));resample.append(delta.sum(axis=1)*(2//delta.shape[1]))
    return dict(methods=methods,pairs=pairs),patterns,np.stack(resample,axis=1)

def intervals(changes,draws):
    rg=np.random.default_rng(RNG);n=sum(len(z) for z in changes);val=np.zeros((draws,changes[0].shape[1]),dtype='i8')
    for d in changes:
        for off in range(0,draws,100):
            ix=rg.integers(len(d),size=(min(draws-off,100),len(d)));val[off:off+len(ix)]+=d[ix].sum(axis=1)
    return np.quantile(val/(2*n),[.025,.975],axis=0).T.tolist()

def criteria(reports):
    key=KEYS[0];z=reports[POL[0]];m=z['all']['pairs'][key]
    return dict(net=100*(m['fixed']-m['lost'])>=m['n'],both=all(q['fixed']>q['lost'] for q in m['starts'].values()),folds=sum(f['pairs'][key]['difference']>0 for f in z['folds'])>=4,loss=m['ce_change']<0,beats_plain=z['all']['pairs'][KEYS[3]]['difference']>0,purged_positive=reports[POL[1]]['all']['pairs'][key]['difference']>0)

def make(panels,draws=DRAWS):
    reports={};patterns={};changes={};changed=Counter()
    for pol in POL:
        folds=[];bins=[];ds=[]
        for lexical,s,y in panels:
            hit,loss,pred=view(lexical[pol],s,y);v,b,d=describe(hit,loss);folds.append(v);bins.append(b);ds.append(d)
        y=np.concatenate([e[2] for e in panels]);student=np.concatenate([e[1] for e in panels]);lex={k:np.concatenate([e[0][pol][k] for e in panels]) for k in METHODS}
        h,z,c=view(lex,student,y);allrows,_,_=describe(h,z);reports[pol]=dict(folds=folds,all=allrows);patterns[pol]=bins;changes[pol]=ds
        if pol==POL[0]:old=c
        else:changed={k:int(np.count_nonzero(old[k]!=c[k])) for k in ROLES}
    ci=intervals([np.concatenate([changes[pol][j] for pol in POL],axis=1) for j in range(len(panels))],draws)
    for bound,(pol,k) in zip(ci,itertools.product(POL,KEYS)):reports[pol]['all']['pairs'][k]['interval']=bound
    g=criteria(reports);return dict(primary=KEYS[0],policies=reports,draws=draws,rng=RNG,changed=changed,gate=g,consider_transfer=all(g.values())),patterns

def load_panels(a,s,jobs,y,fr):
    need(fr['protocol']==a.pin and set(fr['fits'])==set(jobs) and len(fr['fits'])==9,'freeze link');computed={};num=0
    for key,(ix,hold,j) in jobs.items():
        computed[key]={};need(set(fr['fits'][key])==set(METHODS),'fit views')
        for method in METHODS:
            r=fr['fits'][key][method];d=a.out/'fits'/key/method;need(p.read(d/'record.json')==r and r['method']==method and r['fit_hash']==key and r['query_hash']==bytes_hash(hold) and r['protocol']==a.pin,'sealed output')
            v,w=[np.load(p.pin(d/(k+'.npy'),r[k]),allow_pickle=False) for k in ('score','check')];need(v.shape==w.shape==(len(hold),) and np.isfinite(v).all() and np.isfinite(w).all() and np.array_equal(v>0,w>0) and np.max(abs(v-w))==r['numerics']['max_margin_gap']<1e-4,'comparison solvers');computed[key][method]=v;num+=len(v)
    result=[];prior=verified(a.previous/'report.json',s['pins']['report']);control_count=0
    for j,f in enumerate(s['folds']):
        fit=f['methods'];hold=jobs[fit[POL[0]]['fit_hash']][1];y0=y[hold];old=[]
        for seed in SEEDS:
            name=f'{j}-{seed}-matched_block';ctrl=s['controls'][name];r=verified(a.controls/(name+'.json'),ctrl['cache']);need(r['marker']==s['pins']['marker'] and r['indices']==f['indices'] and r['arm']==name and r['model']==ctrl['model'],'cached student identity')
            scores=np.asarray(r['logits'],dtype='f8');need(scores.shape==(len(hold),2) and np.isfinite(scores).all() and all(type(v) is int and v in (0,1) for v in r['predictions']) and np.array_equal(scores.argmax(1),r['predictions']),'cache values');m=scores[:,1]-scores[:,0];ref=prior['models'][name]
            need(sum((m>0)==y0)==ref['correct']==r['correct'] and len(hold)==ref['n']==r['n'] and abs(float(one(m*(2*y0-1)).mean())-ref['cross_entropy'])<1.e-6,'student totals');old.append(m);control_count+=len(m)
        result.append(({pol:computed[fit[pol]['fit_hash']] for pol in POL},np.stack(old,axis=1),y0))
    need(num==21838 and control_count==12094,'prediction inventory');return result

def audit(panels,q,patterns,draws=DRAWS):
    # Separate scalar implementation: average probabilities directly; note a binary equal-pool tie when margins cancel.
    allnet=[];errors=[];direct={pol:[] for pol in POL};flips=Counter();ntotal=0
    for j,(lex,teacherfree,targets) in enumerate(panels):
        n=len(targets);ntotal+=n;columns=[];preds={}
        for pol in POL:
            group=q['policies'][pol]['folds'][j];real={};preds[pol]={};summary={}
            for k in ROLES:
                dual=k not in METHODS;values=[];hit=[];ce=[]
                for i,t in enumerate(targets):
                    z=[];cost=[]
                    for v in range(2 if dual else 1):
                        terms=[float(teacherfree[i,v])] if k=='student' else [float(lex[pol][k.split('_')[0]][i])]
                        if k.endswith('_pool'):terms.append(float(teacherfree[i,v]))
                        positive=sum(1/(1+math.exp(-u)) for u in terms)/len(terms);truth=sum(1/(1+math.exp((1-2*int(t))*u)) for u in terms)/len(terms)
                        if abs(positive-.5)<1e-13:need(math.fsum(terms)==0.,'ambiguous probability tie')
                        z.append(int(positive>.5) if math.fsum(terms)!=0 else 0);cost.append(-math.log(truth))
                    values.append(z);hit.append([int(x==t) for x in z]);ce.append(cost)
                real[k]=np.array(hit,dtype='i8');preds[pol][k]=np.array(values);rows=group['methods'][k];summary[k]=(real[k],np.array(ce));cnt=int(real[k].sum());need(rows['correct']==cnt and rows['n']==real[k].size and rows['accuracy']==cnt/rows['n'],'fold accuracy');errors.append(abs(rows['ce']-sum(map(sum,ce))/rows['n']))
                if dual:
                    for u,seed in enumerate(SEEDS):
                        part=rows['starts'][str(seed)];need(part['correct']==real[k][:,u].sum() and part['n']==n,'start count');errors.append(abs(part['ce']-math.fsum(row[u] for row in ce)/n))
            direct[pol].append(summary)
            for key,(l,r) in zip(KEYS,PAIRS):
                d=real[l]-real[r];v=group['pairs'][key];need(v['fixed']==np.count_nonzero(d>0) and v['lost']==np.count_nonzero(d<0) and v['n']==d.size and v['difference']==d.mean(),'fold switches');a=Counter(''.join('-0+'[int(t+1)] for t in row) for row in d);need(a==patterns[pol][j][key],'patterns');columns.append(d.sum(axis=1)*(2//d.shape[1]))
        allnet.append(columns)
        for k in ROLES:flips[k]+=int(np.count_nonzero(preds[POL[0]][k]!=preds[POL[1]][k]))
    need(dict(flips)==q['changed'] and q['rng']==20270108 and q['draws']==draws and q['primary']==KEYS[0],'sensitivity')
    # Same seed, flat 73-draw chunks and bin counts for each original root.
    gen=np.random.default_rng(20270108);tot=np.zeros((len(POL)*len(KEYS),draws),dtype='i8')
    for mat in allnet:
        m=len(mat[0]);net=np.array(mat).astype('f8')
        for off in range(0,draws,73):
            width=min(draws-off,73);ix=gen.integers(m,size=m*width).reshape(width,m);counts=np.bincount((ix+m*np.arange(width)[:,None]).ravel(),minlength=width*m).reshape(width,m);tot[:,off:off+width]+=(net@counts.T).astype('i8')
    for ix,(pol,key) in enumerate(itertools.product(POL,KEYS)):
        b=q['policies'][pol]['all']['pairs'][key];need(np.allclose(np.percentile(tot[ix]/(2*ntotal),[2.5,97.5]),b['interval'],atol=1e-14,rtol=0),'bootstrap')
        l,r=key.split('_minus_');z=q['policies'][pol]['all'];
        for name in (l,r):
            record=z['methods'][name];hits=np.concatenate([v[name][0] for v in direct[pol]]);cost=np.concatenate([v[name][1] for v in direct[pol]]);need(record['n']==hits.size and record['correct']==hits.sum() and record['accuracy']==hits.mean(),'method totals');errors.append(abs(record['ce']-cost.mean()))
        d=np.concatenate([v[l][0]-v[r][0] for v in direct[pol]]);need(b['fixed']==(d==1).sum() and b['lost']==(d==-1).sum() and b['difference']==d.mean() and b['n']==d.size,'total switches')
        if d.shape[1]==2:
            for j,seed in enumerate(SEEDS):need(b['starts'][str(seed)]==dict(n=ntotal,fixed=int((d[:,j]>0).sum()),lost=int((d[:,j]<0).sum()),difference=float(d[:,j].mean())),'seed switches')
    m=direct['matched_block'];v=[z['ratio_pool'][0]-z['student'][0] for z in m];z=np.concatenate(v);g=dict(net=int(z.sum())>=math.ceil(z.size/100),both=bool((z.sum(0)>0).all()),folds=sum(int(t.sum()>0) for t in v)>=4,loss=bool(sum((t['ratio_pool'][1]-t['student'][1]).sum() for t in m)<0),beats_plain=bool(sum((t['ratio_pool'][0]-t['plain_pool'][0]).sum() for t in m)>0),purged_positive=bool(sum((t['ratio_pool'][0]-t['student'][0]).sum() for t in direct['purged'])>0))
    need(g==q['gate'] and all(g.values()) is q['consider_transfer'] and max(errors)<1e-12,'gate or CE');return dict(roots=ntotal,student_decisions=2*ntotal,unique_lexical_decisions=2*(2*ntotal-len(panels[0][2])),draws=draws,intervals=12,max_ce_error=float(max(errors)),gate=g)

if __name__=='__main__':
    u=st.parser();u.add_argument('stage',choices=('score','audit'));u.add_argument('--controls',type=Path,required=True);u.add_argument('--freeze',required=True);u.add_argument('--receipt');a=u.parse_args()
    with st.guard(a):
        d=a.out/'analysis';fr=verified(a.out/'freeze.json',a.freeze);s,jobs,_,y=st.prepare(a);st.bound(a,s);panels=load_panels(a,s,jobs,y,fr);mark=dict(protocol=a.pin,freeze=a.freeze,scope='Training-only. Fixed pools are diagnostics, not standalone Transformer accuracy or release evidence.',original_dev_opened=False,original_test_opened=False)
        if a.stage=='score':
            d.mkdir();save(d/'marker.json',mark);q,h=make(panels);save(d/'report.json',q);save(d/'patterns.json',h);save(d/'receipt.json',{k:p.h(d/(k+'.json')) for k in ('report','patterns','marker')});print('receipt',p.h(d/'receipt.json'))
        else:
            need(a.receipt and not (d/'audit.json').exists(),'audit status');rc=verified(d/'receipt.json',a.receipt);need(verified(d/'marker.json',rc['marker'])==mark,'scope');proof=audit(panels,verified(d/'report.json',rc['report']),verified(d/'patterns.json',rc['patterns']));proof.update(protocol=a.pin,freeze=a.freeze,receipt=a.receipt);save(d/'audit.json',proof);print('audit',p.h(d/'audit.json'))
