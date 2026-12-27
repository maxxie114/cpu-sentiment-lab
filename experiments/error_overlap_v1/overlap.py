"""Offline cache audit. No neural network, training loop or model invocation."""
import argparse,hashlib,json,itertools,math,statistics
from pathlib import Path
import numpy as np
from frozen_cache import read,sha256,digest,check,encoded,save_new
import evaluate_frozen as ev

HERE=Path(__file__).resolve().parent
PIN='9ae1815623a22dc40a4135835145c9c62c4776799ac1cf68d2009a3553c8b05e'
ROW='afdac0539efed194fef3b65cd6e9f62e1b1f2227f92f63bbe4f6ee839bc89b7f'
INPUT='37f0ba260ddf9de6945fa76fa6c4bf1298a2783ce1d751c0ae670985f36ad4a8'
SEEDS=(503,509,521)
RECIPES=('replay','edit','anneal','aligned','capped','rotated','depth6','context','prime')
PARENTS=tuple(f'{i}-l2sp-{j}' for j in (461,467) for i in ('old','broad'))
SHAMS=tuple(i.replace('l2sp','sham') for i in PARENTS)
TWELVE=PARENTS+tuple(k+'-'+m for k in PARENTS for m in ('leading','full'))
OLD=TWELVE+SHAMS
FRESH=tuple(str(s)+'-'+m for s in SEEDS for m in RECIPES)
ALL=OLD+FRESH
STUDIES={'fresh':('prospective-v1','primary-dev-v1'),'confidence':('confidence-run-v1','confidence-dev-v1'),'depth':('depth-run-v1','depth-dev-v1'),
         'context':('type-context-run-v1','type-context-dev-v1'),'prime':('lexical-prime-run-v1','lexical-prime-dev-v1'),'transport':('transport-run-v1','transport-run-v1/dev')}

def pinned(p,key):
    check(p.is_file() and p.absolute()==p.resolve() and sha256(p)==key,'pin '+p.name);return read(p)

def binary(x,n):
    check(type(x) is list and len(x)==n and all(type(i) is int and i in (0,1) for i in x),'strict binary');return np.asarray(x,dtype='i8')

def load(root):
    spec=pinned(HERE/'bindings.json',PIN);check(sha256(HERE/'DESIGN.md')==spec['design'],'design');check(sha256(Path(ev.__file__))=='04eb318d0c8535d643280fe0f773fd07ba31dcf6c1ccf3cbf775b56cec7ccb9a','row reader')
    seq,keys,gold=ev.inputs(root/'recovery/data/sst',root/'recovery/teacher');check(len(set(keys))==len(gold)==872 and ev.ROWS==ROW and digest(seq)==INPUT,'ordered inputs')
    y=binary(gold,872);errors={};models=set();r=spec['historic'];p=root/'recovery/fullroot-run-v1';fr=pinned(p/'freeze.json',r['freeze']);mark=pinned(p/'dev-opened.json',r['marker']);report=pinned(p/'report.json',r['report'])
    check(all(q['original_test_opened'] is False for q in [report,fr,mark]) and mark['freeze_sha256']==report['freeze_sha256']==r['freeze'] and mark['dev_rows_sha256']==ROW,'full-root')
    refs={q['arm']+'-'+str(q['seed']):q['bundle_sha256']['model.safetensors'] for q in fr['arms']}
    check(set(refs)==set(r['caches'])==set(PARENTS+SHAMS),'historic inventory')
    for k,ph in r['caches'].items():
        f=p/'dev'/k/'prediction.json';v=pinned(f,ph);check((f.parent/'sha256.txt').read_text().strip()==ph and v['name']==k and v['dev_rows_sha256']==ROW,'old row')
        check(v['model_sha256']==refs[k] and {j:x for j,x in v.items() if j!='predictions'}==report['results'][k],'old metrics')
        err=binary(v['predictions'],872)!=y;check(v['n']==872 and type(v['correct']) is int and v['correct']==872-err.sum() and v['accuracy']==v['correct']/872,'old counts');errors[k]=err;models.add(refs[k])
    for name,(run,dev) in STUDIES.items():
        pins=spec['studies'][name];a=root/run;b=root/dev;transport=name=='transport';primary=name=='fresh'
        f=pinned(a/'freeze.json',pins['freeze']);pinned(a/'protocol.json',pins['protocol']);rc=pinned(b/'receipt.json',pins['receipt']);m=pinned(b/('marker.json' if transport else 'dev-opened.json'),pins['marker']);q=pinned(b/'report.json',pins['report']);audit=pinned((root/'primary-audit.json' if primary else b/'audit.json'),pins['audit'])
        check(f['protocol']==pins['protocol'] and not any(x['original_test_opened'] for x in [f,m,q]),'study lock');check(m['rows']==ROW and m['input_digest' if transport else 'tokens']==INPUT,'row order')
        check(rc['report']==pins['report'] and rc['marker']==pins['marker'],'bindings')
        for title in ('freeze','protocol'):check(q[title+('_sha256' if primary else '')]==m[title+('_sha256' if primary else '')]==pins[title],'marker study')
        for title in ('receipt','report','freeze'):check(audit[title+('_sha256' if primary else '')]==pins[title],'audit')
        if not primary and not transport:check(q['parent_receipt']==spec['studies']['fresh']['receipt'],'parent link')
        if transport:check(f['parent']==spec['historic']['freeze'] and q['parent_report']==spec['historic']['report'],'family')
        arms=f['models' if transport else 'arms'];check(set(arms)==set(rc['caches']),'unique cache set')
        for k,hh in rc['caches'].items():
            z=pinned(b/(k+'.json'),hh);identity=arms[k]['endpoint'];check(identity not in models and k not in errors,'duplicate')
            check(z['endpoint']==identity and z['name']==k and z['marker']==pins['marker'] and z['rows']==ROW and z['n']==872,'model or row')
            pred=binary(z['predictions'],872);logits=np.array(z['logits']);check(logits.shape==(872,2) and np.isfinite(logits).all() and np.array_equal(pred,(logits[:,1]>logits[:,0]).astype(int)),'argmax')
            err=pred!=y;c=int(872-err.sum());check(c==z['correct'] and q['endpoints'][k]==dict(n=872,correct=c,accuracy=c/872,cross_entropy=z['cross_entropy']),'counts')
            errors[k]=err;models.add(identity)
    check(len(models)==len(ALL)==43 and set(errors)==set(ALL),'incomplete inventory');return errors


def counts(e,names):return np.sum([e[k] for k in names],axis=0).astype('i8')
def triad(e,names):
    check(len(names)==3 and len(set(names))==3,'triad');return np.bincount(counts(e,names),minlength=4).tolist()
def bucket(x,k):return np.where(x==0,0,np.where(x==k,2,1))

def cross(e):
    n=len(e[ALL[0]]);first=counts(e,OLD);second=counts(e,FRESH);x=bucket(first,len(OLD));y=bucket(second,len(FRESH))
    grid=np.bincount(3*x+y,minlength=9).reshape(3,3).tolist();known=counts(e,TWELVE)==12
    by={}
    for tag in RECIPES:
        k=3-counts(e,[f'{s}-{tag}' for s in SEEDS]);by[tag]=np.bincount(k[known],minlength=4).tolist()
    groups={'within_related':[],'within_seed':[],'between_seeds':[],'cross_lineage':[]}
    data=np.array([e[k] for k in ALL],dtype='i8');inter=data@data.T;tot=data.sum(1)
    for i,j in itertools.combinations(range(len(ALL)),2):
        group='within_related' if j<16 else 'cross_lineage' if i<16 else 'within_seed' if ALL[i][:3]==ALL[j][:3] else 'between_seeds'
        a,b,both=map(int,(tot[i],tot[j],inter[i,j]));check(a+b-both>0,'no error union');groups[group].append([a+b-2*both,both,both/(a+b-both),a*b/n])
    pairs={k:dict(pairs=len(v),disagreements=sum(a[0] for a in v),both_wrong=sum(a[1] for a in v),mean_jaccard=statistics.mean(a[2] for a in v),expected_mean_common=statistics.mean(a[3] for a in v)) for k,v in groups.items()}
    return dict(n=n,decisions=len(e)*n,wrong={k:int(sum(e[k])) for k in ALL},grid=grid,persistent=int(sum(known)),recipe_recovery=by,
                persistent_none_fresh=int(sum(known & (second==27))),persistent_any_unanimous=int(sum(known & np.logical_or.reduce([counts(e,[f'{s}-{m}' for s in SEEDS])==0 for m in RECIPES]))),
                l2sp_triples=[triad(e,t) for t in itertools.combinations(PARENTS,3)],replay_triple=triad(e,tuple(str(s)+'-replay' for s in SEEDS)),pairs=pairs)


def independent(e):
    # Convert to unordered error sets, not the numeric products or count vectors above.
    sets={k:{i for i,b in enumerate(v) if b} for k,v in e.items()};n=len(e[ALL[0]]);univ=set(range(n))
    any_wrong=lambda ns:set.union(*(sets[k] for k in ns));all_wrong=lambda ns:set.intersection(*(sets[k] for k in ns))
    def status(ns):return [univ-any_wrong(ns),any_wrong(ns)-all_wrong(ns),all_wrong(ns)]
    grid=[[len(x&y) for y in status(FRESH)] for x in status(OLD)];persist=all_wrong(TWELVE);by={};unanim=set()
    for m in RECIPES:
        ns=[str(s)+'-'+m for s in SEEDS];unanim.update(persist-any_wrong(ns));by[m]=[sum(sum(j not in sets[k] for k in ns)==count for j in persist) for count in range(4)]
    def tri(ns):return [sum(sum(j in sets[k] for k in ns)==count for j in univ) for count in range(4)]
    groups={'within_related':list(itertools.combinations(OLD,2)),'cross_lineage':list(itertools.product(OLD,FRESH)),'within_seed':[],'between_seeds':[]}
    for s in SEEDS:groups['within_seed']+=list(itertools.combinations([f'{s}-{m}' for m in RECIPES],2))
    for s,t in itertools.combinations(SEEDS,2):groups['between_seeds']+=list(itertools.product([f'{s}-{m}' for m in RECIPES],[f'{t}-{m}' for m in RECIPES]))
    stats={}
    for tag,group in groups.items():
        z=[(sets[k],sets[j]) for k,j in group];stats[tag]=dict(pairs=len(z),disagreements=sum(len(i^j) for i,j in z),both_wrong=sum(len(i&j) for i,j in z),mean_jaccard=statistics.mean(len(i&j)/len(i|j) for i,j in z),expected_mean_common=statistics.mean(len(i)*len(j)/n for i,j in z))
    return dict(n=n,decisions=len(sets)*n,wrong={k:len(s) for k,s in sets.items()},grid=grid,persistent=len(persist),recipe_recovery=by,
                persistent_none_fresh=len(persist&all_wrong(FRESH)),persistent_any_unanimous=len(unanim),l2sp_triples=[tri(t) for t in itertools.combinations(PARENTS,3)],replay_triple=tri([f'{s}-replay' for s in SEEDS]),pairs=stats)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--workspace',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();fcpu=ev.ca.cpu;fcpu(2)
    e=load(a.workspace);m=cross(e);other=independent(e);check(m==other and m['persistent']==119 and m['decisions']==37496,'cross-check')
    r=dict(method=sha256(Path(__file__)),bindings=PIN,rows=ROW,inputs=INPUT,reused=True,original_test_opened=False,checked_by_sets=True,results=m)
    save_new(a.out,encoded(r));print('sha256',sha256(a.out));print({k:v for k,v in m.items() if k!='wrong'})
