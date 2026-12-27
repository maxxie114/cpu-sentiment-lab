"""Aggregate the cached changes. Every query is paired across starts, policies and proxies."""
import argparse,hashlib,math,os,sys
from pathlib import Path
from collections import Counter
import numpy as np
from anchors import (FOLDS,VIEWS,SEEDS,METHODS,CONTROLS,TESTS,PLAN,PINS,ROOT,
                     need,pin,h,enc,near)
from cached_inputs import inputs


def signs(v):
    return dict(Counter(''.join('-0+'[1+int(z)] for z in row) for row in v))


def norm(x):
    a=np.linalg.norm(x);need(0<a<math.inf,'margin norm');return x/a


def direction(xs,proxies):
    """This entire step has no access to the references."""
    a=xs['aligned']>0
    matches={q:{m:((xs[m]>0)==(proxies[q]>0)[:,None]).astype('i8') for m in METHODS} for q in VIEWS}
    agree=(proxies['ratio']>0)==(proxies['plain']>0)
    contrast={}
    for m in CONTROLS:
        changes={q:matches[q]['aligned']-matches[q][m] for q in VIEWS}
        changes['specificity']=np.where(agree[:,None],0,changes['ratio'])
        need(np.array_equal(2*changes['specificity'],changes['ratio']-changes['plain']),'binary specificity')
        need(np.array_equal(np.abs(changes['ratio']),a!=(xs[m]>0)),'switched predictions')
        contrast[m]={kind:signs(z) for kind,z in changes.items()}
    return dict(disagree=int((~agree).sum()),patterns=contrast,
                agreement={q:{m:z.sum(0).tolist() for m,z in a1.items()} for q,a1 in matches.items()})


def magnitude(xs,proxies,secondary):
    out={}
    for m,z in xs.items():
        out[m]={}
        for j,seed in enumerate(SEEDS):
            x=z[:,j];unit=norm(x)
            out[m][seed]=dict(mean_abs=float(np.abs(x).mean()),
                cosine={q:float(unit@norm(proxies[q])) for q in VIEWS},
                alternate={q:float(unit@norm(secondary[q])) for q in VIEWS})
    return out


def accounting(xs,proxies,y):
    costs={m:np.logaddexp(0,(1-2*y[:,None])*v) for m,v in xs.items()}
    hits={m:((v>0)==y[:,None]).astype('i8') for m,v in xs.items()}
    splits={}
    for q,x in proxies.items():
        right=(x>0)==y;splits[q]={}
        for label,mask in [('right',right),('wrong',~right)]:
            n=int(mask.sum());need(n>0,'empty proxy cell')
            changes={}
            for m in CONTROLS:
                d=hits['aligned'][mask]-hits[m][mask]
                changes[m]=dict(fixes=(d>0).sum(0).tolist(),losses=(d<0).sum(0).tolist())
            splits[q][label]=dict(roots=n,changes=changes,correct={m:a[mask].sum(0).tolist() for m,a in hits.items()},
                loss_sums={m:v[mask].sum(0).tolist() for m,v in costs.items()})
    return splits


def spectrum(groups):
    # Exact bootstrap law up to roundoff, in units of single agreement changes.
    n=sum(sum(t.values()) for t in groups);size=1<<(4*n).bit_length();prod=np.ones(size//2+1,dtype='complex128')
    for group in groups:
        z=np.zeros(5);roots=sum(group.values())
        for key,m in group.items():z[2+key.count('+')-key.count('-')]+=m/roots
        prod*=np.fft.rfft(z,n=size)**roots
    law=np.fft.irfft(prod,n=size);need(abs(law.sum()-1)<1e-9 and min(law)>-1e-11 and np.sum(np.abs(law[4*n+1:]))<1e-9,'probability mass')
    cdf=np.cumsum(law[:4*n+1]);return [int(np.searchsorted(cdf,v))-2*n for v in (.025,.975)]


def collect(panels):
    out={}
    for k,(primary,other,x,y) in panels.items():
        blind=direction(x,primary);continuous=magnitude(x,primary,other)
        out[k]=dict(roots=len(y),**blind,margins=continuous,by_truth=accounting(x,primary,y))
    ci={m:{q:spectrum([v['patterns'][m][q] for v in out.values()]) for q in TESTS} for m in CONTROLS}
    return out,ci


def scalar_check(panels,folds,net):
    # Use scalar arithmetic and direct comparisons instead of the vectorized hit matrices.
    errors=[];cos_errors=[];joint=0;checked=0
    for k,(px,second,x,gold) in panels.items():
        f=folds[k];n=len(gold);need(f['roots']==n,'roots')
        guesses={m:[[int(x[m][i,j]>0) for j in range(2)] for i in range(n)] for m in METHODS}
        rules={q:[int(z>0) for z in px[q]] for q in VIEWS}
        diff=[a!=b for a,b in zip(rules['ratio'],rules['plain'])];need(f['disagree']==sum(diff),'proxy discordance')
        for m in CONTROLS:
            bins={t:Counter() for t in TESTS};switch=Counter()
            for i,g in enumerate(gold):
                strings={t:'' for t in TESTS};p=''
                for j in range(2):
                    a,b=guesses['aligned'][i][j],guesses[m][i][j]
                    for q in VIEWS:strings[q]+='0' if a==b else ('+' if a==rules[q][i] else '-')
                    strings['specificity']+=strings['ratio'][-1] if diff[i] else '0'
                    p+='0' if a==b else ('+' if a==g else '-')
                for q in TESTS:bins[q][strings[q]]+=1
                switch[p]+=1;joint+=1
            need(bins==f['patterns'][m] and switch==net['a']['patterns'][k]['aligned_minus_'+m],'switch counts')
        for j,seed in enumerate(SEEDS):
            for m in METHODS:
                v=[float(u) for u in x[m][:,j]];info=f['margins'][m][seed]
                need(near(info['mean_abs'],math.fsum(abs(t) for t in v)/n),'absolute margin')
                for q in VIEWS:
                    need(sum(b[j]==r for b,r in zip(guesses[m],rules[q]))==f['agreement'][q][m][j],'agreement count')
                    for field,raw in [('cosine',px[q]),('alternate',second[q])]:
                        u=[float(t) for t in raw];cc=math.fsum(a*b for a,b in zip(v,u))/math.sqrt(math.fsum(a*a for a in v)*math.fsum(b*b for b in u))
                        cos_errors.append(abs(cc-info[field][q]))
                    for status,flag in [('right',True),('wrong',False)]:
                        include=[i for i,t in enumerate(rules[q]) if bool(t==gold[i])==flag]
                        w=f['by_truth'][q][status];cnt=sum(int(guesses[m][i][j]==gold[i]) for i in include)
                        need(cnt==w['correct'][m][j] and len(include)==w['roots'],'conditional accuracy')
                        logits=[v[i] if gold[i] else -v[i] for i in include];cost=math.fsum(math.log1p(math.exp(-abs(t)))+max(-t,0.) for t in logits)
                        errors.append(abs(cost-w['loss_sums'][m][j])/len(include))
                        if m in CONTROLS:
                            t=w['changes'][m];gain=sum(guesses['aligned'][i][j]!=guesses[m][i][j] and guesses['aligned'][i][j]==gold[i] for i in include)
                            loss=sum(guesses['aligned'][i][j]!=guesses[m][i][j] and guesses[m][i][j]==gold[i] for i in include)
                            need([gain,loss]==[t['fixes'][j],t['losses'][j]],'conditional switches')
                checked+=n
    need(checked==29232 and joint==9744 and max(errors)<1e-12 and max(cos_errors)<1e-12,'scalar verification')
    return dict(student_decisions=checked,proxy_decisions=joint,solver_arrays=16,max_mean_loss_gap=max(errors),max_cosine_gap=max(cos_errors))


def produce(a):
    pin(ROOT/'PLAN.md',PLAN);need(not a.output.exists(),'output already exists')
    for f in [ROOT,a.lexical,a.students,a.cache]:need(f.resolve() not in a.output.resolve().parents,'separate output')
    data,rosters,gap,lex,net=inputs(a.cache,a.lexical,a.students)
    folds,intervals=collect(data);audit=scalar_check(data,folds,net)
    r=dict(name='lexical_proxy_alignment_v1',plan=PLAN,parents=PINS,cohorts=rosters,folds=folds,
           net_intervals=intervals,audit=dict(**audit,max_solver_margin_gap=gap),
           scope='Post hoc; training folds 1-4 only; no new prediction, training or selection.',
           source={n:h(ROOT/n) for n in ('anchors.py','cached_inputs.py','measure.py','summaries.py','test_proxy.py','test_operator.py')})
    from summaries import check
    report=check(r,lex,net)
    with a.output.open('xb') as fp:fp.write(enc(r));fp.flush();os.fsync(fp.fileno())
    print('All four purged rosters and both original audits matched. 24 student caches; 8 pairs of solver arrays.')
    print('Scalar checks:',audit)
    print('Aggregate SHA-256',h(a.output))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for key in ('cache','lexical','students','output'):p.add_argument('--'+key,type=Path,required=True)
    produce(p.parse_args())
