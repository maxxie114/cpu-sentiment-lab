"""Lock and fit sparse lexical models; no scoring of old students or tabulation of held labels."""
import json,sys,os,hashlib,math,shutil,time,argparse,resource,fcntl
from pathlib import Path
from zipfile import ZipFile
import numpy as np,scipy
import span_probe as p
from linear import bytes_hash,need,build,raw,maps,fit,METHODS,ALPHA

HERE=Path(__file__).resolve().parent
DESIGN='b1483c98cfc80725eedf31c31b405489540a2b77db7fdc3400ab6bac2a4e81da'
PRIOR='0473f604b89b8972b08ddff0a65a468be4aefcdd027ef8e3f7f077d6062741fe';DEPEND='67414c962d04e527b5f75ac0a6f37e7d68ff82769a9533360741826b6ba3a6d6'
OLD='cd0acf480589b10564763c0d53e100ff96ad81e80a9b409f5155f494068a69ab'
CODE=('DESIGN.md','linear.py','nb_trial.py','analyze.py','test_screen.py');POL=('matched_block','purged');SEEDS=(601,607);RNG=20270108;DRAWS=20000

def enc(v):return (json.dumps(v,indent=2,sort_keys=True,allow_nan=False)+'\n').encode()
def sha(v):return hashlib.sha256(enc(v)).hexdigest()
def verified(path,t):return p.read(p.pin(path,t))
def save(f,obj):
    with f.open('xb') as z:z.write(enc(obj));z.flush();os.fsync(z.fileno())

def parent(folder):
    a=verified(folder/'audit.json',OLD);s=verified(folder/'protocol.json',a['protocol']);q=verified(folder/'report.json',a['report']);rc=verified(folder/'receipt.json',a['receipt']);fr=verified(folder/'freeze.json',a['freeze']);m=verified(folder/'marker.json',rc['marker']);need(rc['report']==a['report'] and s['prior']==PRIOR and s['prior_source']==DEPEND and s['no_teacher'] is True and s['seeds']==list(SEEDS) and s['manifest']==p.MANIFEST,'earlier links')
    need(all(t['original_test_opened'] is False and t['original_dev_opened'] is False for t in [s,q,fr,m]) and all(t['protocol']==a['protocol'] for t in [q,fr,m]) and m['freeze']==q['freeze']==a['freeze'],'prior scope');pins={k:a[k] for k in ('protocol','report','receipt','freeze')};pins.update(audit=OLD,marker=rc['marker']);return pins,s,q,fr,rc

def prepare(a):
    p.pin(HERE/'DESIGN.md',DESIGN);p.pin(Path(p.__file__),DEPEND);ref=verified(p.HERE/'aggregate.json',PRIOR);pins,s,q,fr,rc=parent(a.previous)
    roots,ry,folds,words,labels=p.load(a.cache);n=len(roots);need(len(words)==60163 and n==6047,'roster');rows=roots+words;target=np.r_[ry,labels];records=[];jobs={};seen=set();controls={}
    for j in range(5):
        ix=np.flatnonzero(folds==j);keep=np.flatnonzero(folds!=j);queries=[roots[i] for i in ix];ex,hit=p.exposed(queries,words);need((ex,hit)==p.trie_check(queries,words),'exposures');drop=p.choose(words,labels,ex);need((drop['matched_block'],drop['placebo'])==p.independent_choice(words,labels,ex),'exclusions')
        old=ref['folds'][j];net=s['folds'][j];need(old['n_query']==net['query_count']==len(ix) and bytes_hash(ix)==net['query_indices'] and not set(ix)&seen and old['n_exposed']==len(ex) and old['roots_with_span']==hit and old['n_matched']==len(drop['matched_block']),'fold alignment');seen.update(ix)
        for seed in SEEDS:
            name=f'{j}-{seed}-matched_block';controls[name]=dict(cache=rc['caches'][name],model=fr['arms'][name]['model'],earlier=q['models'][name])
        methods={}
        for key in POL:
            gone=drop[key];fit_ix=np.r_[keep,np.fromiter((i+n for i in range(len(words)) if i not in gone),dtype=np.int64)];tag=bytes_hash(fit_ix);z=old['methods'][key]
            need(z['fit_hash']==tag and z['n_fit']==len(fit_ix)==len(set(fit_ix)) and not set(ix).intersection(fit_ix) and gone<=ex and sum(i-n in ex for i in fit_ix if i>=n)==len(ex-gone),'historical fit')
            if key=='matched_block':need(tag==net['methods'][key]['fit_hash'] and len(ex-gone)==net['methods'][key]['exposed_phrases_left'],'student match')
            else:need(gone==ex,'complete purge')
            methods[key]=dict(fit_hash=tag,n_fit=len(fit_ix),residual=len(ex-gone),excluded=len(gone))
            if tag in jobs:need(np.array_equal(jobs[tag][0],fit_ix) and np.array_equal(jobs[tag][1],ix),'same hash')
            else:jobs[tag]=(fit_ix,ix,j)
        records.append(dict(fold=j,n=len(ix),indices=bytes_hash(ix),methods=methods))
    need(seen==set(range(n)) and [v['methods'][POL[0]]['residual'] for v in records]==[0,2,2,1,1] and len(jobs)==9,'panel coverage')
    spec=dict(name='teacher-free-complement-v1',base=s['base'],prior=PRIOR,dependency=DEPEND,manifest=p.MANIFEST,pins=pins,controls=controls,folds=records,views=list(METHODS),penalty=ALPHA,unique_fits=len(jobs)*2,seed_order=list(SEEDS),draws=DRAWS,rng=RNG,primary='ratio_pool_minus_student',gate_net=121,source={k:p.h(HERE/k) for k in CODE},runtime=dict(python=sys.version.split()[0],numpy=np.__version__,scipy=scipy.__version__),original_dev_opened=False,original_test_opened=False,teacher_outputs=False)
    return spec,jobs,rows,target

def bound(a,s):
    need(a.pin and a.package and a.package_sha,'archive');need(p.pin(a.out/'protocol.json',a.pin).read_bytes()==enc(s),'lock')
    with ZipFile(p.pin(a.package,a.package_sha)) as z:
        need(z.read('protocol.json')==enc(s) and len(set(z.namelist()))==len(z.namelist()),'package')
        for k in CODE:need(z.read('nb-complement/'+k)==(HERE/k).read_bytes(),'source identity')

def runfits(root,jobs,rows,target,lock):
    root.mkdir(exist_ok=True);keys,ptr=raw(rows);sealed={};need({k.name for k in root.iterdir()}<=set(jobs),'fit set inventory')
    for tag,(ix,hold,j) in jobs.items():
        base=root/tag;base.mkdir(exist_ok=True);need({z.name for z in base.iterdir()}<=set(METHODS),'partial run in progress');vocab,x,bad=build(keys,ptr,ix);_,z,miss=build(keys,ptr,hold,vocab);need(bad==0 and len(ix)==x.shape[0],'training features');y=target[ix]
        common=dict(fold=j,fit_hash=tag,query_hash=bytes_hash(hold),n=len(hold),n_fit=len(ix),width=len(vocab),vocab=bytes_hash(vocab),unknown_features=miss,empty_queries=int((np.diff(z.indptr)==0).sum()),protocol=lock)
        sealed[tag]={}
        for method in METHODS:
            d=base/method
            if not d.exists():
                start=time.monotonic();cpu=time.process_time();tmp=base/('.pending-'+method);tmp.mkdir();a,b,scales=maps(x,z,y,method);out,replay,proof=fit(a,b,y)
                for name,arr in [('score',out),('check',replay)]:
                    with (tmp/(name+'.npy')).open('xb') as f:np.save(f,arr,allow_pickle=False);f.flush();os.fsync(f.fileno())
                rec=dict(**common,method=method,scale= scales,numerics=proof,score=p.h(tmp/'score.npy'),check=p.h(tmp/'check.npy'),elapsed_s=time.monotonic()-start,cpu_s=time.process_time()-cpu,peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
                save(tmp/'record.json',rec);tmp.rename(d);del a,b,out,replay
                print('sealed',j,method,tag[:12],len(ix),len(hold),round(rec['elapsed_s'],3),flush=True)
            rec=p.read(d/'record.json');need(set(k.name for k in d.iterdir())=={'record.json','score.npy','check.npy'} and all(rec[k]==v for k,v in common.items()) and rec['method']==method,'fit record')
            for name in ('score','check'):p.pin(d/(name+'.npy'),rec[name])
            sealed[tag][method]=rec
        del x,z
    return dict(protocol=lock,fits=sealed)

def parser():
    u=argparse.ArgumentParser()
    for k in ('cache','previous','out'):u.add_argument('--'+k,type=Path,required=True)
    u.add_argument('--package',type=Path);u.add_argument('--package-sha');u.add_argument('--pin');return u

def guard(a):
    root=a.out;need(root.absolute()==root.resolve() and all(root!=v.resolve() and root not in v.resolve().parents and v.resolve() not in root.parents for v in [a.previous,a.cache,HERE,p.HERE]),'overlap')
    need(shutil.disk_usage(root.parent).free>1020000000,'disk admission');need(not root.exists() or not any(t.is_symlink() for t in root.rglob('*')),'symlink')
    if a.stage=='lock':root.mkdir()
    f=(root/'.writer').open('a');fcntl.flock(f.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB);return f

if __name__=='__main__':
    u=parser();u.add_argument('stage',choices=('lock','fit'));a=u.parse_args()
    with guard(a):
        need(not (a.out/'freeze.json').exists() and not (a.out/'analysis').exists(),'already frozen');s,jobs,rows,y=prepare(a)
        if a.stage=='lock':save(a.out/'protocol.json',s);print('lock',p.h(a.out/'protocol.json'))
        else:
            bound(a,s);panel=runfits(a.out/'fits',jobs,rows,y,a.pin);need(sum(map(len,panel['fits'].values()))==18,'incomplete panel');save(a.out/'freeze.json',panel);print('freeze',p.h(a.out/'freeze.json'))
