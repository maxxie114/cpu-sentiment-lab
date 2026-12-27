"""Training-only grouping, pre-fit lock and deterministic solver worker."""
import os,time,sys,shutil,resource,fcntl,io,json,zipfile,argparse,importlib.util
from collections import Counter
from pathlib import Path
import numpy as np,scipy
import verify_design as d
from verify_design import need,sha,pin,load,write,HERE,ROOTS,ROWS,BLOCKS,OLD,VIEWS
import linear as lin

def disk(root):
    need(shutil.disk_usage(root.parent).free>=d.MINIMUM,'free space')
    if root.exists():
        need(not any(f.is_symlink() for f in root.rglob('*')),'symlink')
        need(sum(f.stat().st_blocks*512 for f in root.rglob('*') if f.is_file())<=d.CAP,'operator output budget')

def isolate(a):
    root=a.out;need(root.absolute()==root.resolve() and all(root!=p.resolve() and root not in p.resolve().parents and p.resolve() not in root.parents for p in [HERE,a.cache,a.lexical,a.reader,a.structural,a.sparse,a.components.parent,a.membership.parent]),'input overlap');disk(root)
    if a.stage=='lock':root.mkdir()
    f=(root/'.writer').open('a');fcntl.flock(f.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB);return f

def indices(block,root_count,j):
    need(block.ndim==1 and 0<root_count<=len(block) and set(block.tolist())==set(range(5)),'block ids')
    q=np.flatnonzero(block[:root_count]==j);fit=np.flatnonzero(block!=j)
    need(len(q)>0 and len(fit)>0 and not set(fit).intersection(q) and len(fit)+np.count_nonzero(block==j)==len(block),'membership');return fit,q

def prepare(a):
    pin(HERE/'linear.py',d.LINEAR);pin(HERE/'PLAN.md',d.DESIGN);ref=d.parents(a.lexical,a.structural,a.membership);g,m,s,*_=ref
    for name,v in d.TOOLS.items():
        path={'components.py':a.components,'span_probe.py':a.sparse/'span_probe.py','anchors.py':a.reader/'anchors.py','cohorts.py':a.reader/'cohorts.py'}.get(name,a.structural/name);pin(path,v)
    sys.path[:0]=[str(a.structural.resolve()),str(a.sparse.resolve())];import census,span_probe as reader
    co,cc=census.dependencies(a.reader,a.components);roots,words,old,origin=co.contents(a.cache);rows=roots+words;old=np.asarray(old)
    need(len(roots)==ROOTS and len(set(rows))==len(rows)==ROWS,'row inventory')
    edges,bags=cc.relations(rows);parts=sorted(cc.groups(ROWS,edges|bags));gt=census.g
    need(len(edges)==g['graph']['contained_pairs'] and len(bags)==g['graph']['bag_star_edges']==g['graph']['bag_clique_edges'] and len(parts)==19102,'component inventory')
    allocation=gt.assign(parts,ROOTS,ROWS);need(allocation==census.independent_order(parts,ROOTS,ROWS),'assignment reconstruction')
    split=gt.split_summary(allocation,parts,ROOTS,edges,bags);need(split==g['proposed'],'assignment evidence');lanes=np.array(allocation,dtype='i4');jobs={}
    for k in BLOCKS:
        b=split['blocks'][k];fit,q=indices(lanes,ROOTS,int(k));need(lin.bytes_hash(q)==b['query_hash'] and lin.bytes_hash(fit)==b['fit_hash'] and len(fit)==d.FIT,'new order');jobs[k]=(fit,q)
    chosen=[p for p in parts if any(i<ROOTS and old[i]!=0 for i in p)];lookup={i:j for j,p in enumerate(chosen) for i in p if i<ROOTS and old[i]!=0}
    matrix=np.asarray([(int(k),i,int(origin[i]),lookup[i]) for k in OLD for i in np.flatnonzero(old==int(k))],dtype='<i4');tmp=io.BytesIO();np.save(tmp,matrix,allow_pickle=False)
    need(d.digest(tmp.getvalue())==m['group_map'] and len(chosen)==d.G and len(lookup)==d.N,'paired group order')
    hist={}
    for k in OLD:
        q=matrix[matrix[:,0]==int(k),1];prior=g['history'][k];need(lin.bytes_hash(q)==prior['query_hash'],'old queries');hist[k]={v:prior[v] for v in ('queries','fit','fit_hash','query_hash')}
    spec=dict(**d.constants(),split=split,comparators=hist,group_map=m['group_map'],source={f:sha(HERE/f) for f in d.CODE},runtime=dict(numpy=np.__version__,scipy=scipy.__version__,python=sys.version.split()[0]))
    d.validate(spec,ref)
    if a.stage=='lock':return spec
    need(a.pin and a.package and a.package_sha and pin(a.out/'protocol.json',a.pin).read_bytes()==d.encode(spec),'locked plan')
    with zipfile.ZipFile(pin(a.package,a.package_sha)) as z:
        need(len(z.namelist())==len(set(z.namelist())) and z.read('protocol.json')==d.encode(spec) and all(z.read(n)==(HERE/n).read_bytes() for n in d.CODE),'prefit source')
    # Only now, after assignment and pre-fit identity checks, open the original train references.
    r,y,f,w,b=reader.load(a.cache);need(r==roots and w==words and np.array_equal(f,old),'independent roster')
    return spec,rows,np.r_[y,np.asarray(b,dtype='i8')],jobs,matrix,ref

def independent(rows,ix,q,train_y):
    def codes(seq):return set(seq)|{(a+1)*30522+b for a,b in zip(seq,seq[1:])}
    counts=[Counter(),Counter()];need(len(ix)==len(train_y) and set(train_y)=={0,1},'fit labels')
    for i,t in zip(ix,train_y):counts[int(t)].update(codes(rows[i]))
    voc=sorted(set(counts[0])|set(counts[1]));dictionary=set(voc);a,b=[np.asarray([1+t[w] for w in voc],dtype='f8') for t in counts]
    weights=np.log(b/b.sum())-np.log(a/a.sum());unknown=sum(len(codes(rows[i])-dictionary) for i in q);empty=sum(not (codes(rows[i])&dictionary) for i in q)
    return dict(width=len(voc),vocab=lin.bytes_hash(voc),unknown=unknown,empty=empty,scale={'ratio':lin.bytes_hash(weights,'<f8'),'plain':lin.bytes_hash(np.ones(len(voc)),'<f8')})

def margin_pair(directory,rec):
    need(set(p.name for p in directory.iterdir())=={'score.npy','check.npy','record.json'} and json.loads((directory/'record.json').read_bytes())==rec,'fit receipt')
    a,b=[np.load(pin(directory/(n+'.npy'),rec[n]),allow_pickle=False) for n in ('score','check')];proof=rec['numerics']
    need(a.shape==b.shape==(rec['n'],) and a.dtype==b.dtype==np.float64 and np.isfinite(a).all() and np.isfinite(b).all(),'margins')
    need(np.array_equal(a>0,b>0) and float(np.max(abs(a-b)))==proof['max_margin_gap']<1e-4 and float(np.min(abs(a)))==proof['min_abs_margin']>proof['margin_bound'],'solver agreement')
    need(proof['newton']['gradient']<1e-7 and abs(proof['newton']['objective']-proof['lbfgs']['objective'])<1e-6,'optimality');return a,b

def train(a,data):
    spec,rows,y,jobs,_,_=data;keys,ptr=lin.raw(rows);sealed={};out=a.out;fits=out/'fits';fits.mkdir(exist_ok=True)
    need(set(k.name for k in fits.iterdir())<=set(spec['cells']),'interrupted arm');need(not (out/'freeze.json').exists(),'already frozen')
    for k in BLOCKS:
        ix,q=jobs[k];train_y=y[ix];vocab,x,bad=lin.build(keys,ptr,ix);_,z,miss=lin.build(keys,ptr,q,vocab);audit=independent(rows,ix,q,train_y)
        need(bad==0 and len(vocab)==audit['width'] and lin.bytes_hash(vocab)==audit['vocab'] and miss==audit['unknown'] and int(np.count_nonzero(np.diff(z.indptr)==0))==audit['empty'],'independent vocabulary')
        for view in VIEWS:
            disk(out);key=k+'-'+view;dest=fits/key;started=out/(key+'.open');finished=out/(key+'.closed')
            common=dict(protocol=a.pin,block=k,method=view,fit_hash=lin.bytes_hash(ix),query_hash=lin.bytes_hash(q),n=len(q),n_fit=len(ix),width=len(vocab),vocab=audit['vocab'],unknown=miss,empty=audit['empty'],scale=audit['scale'][view])
            if not dest.exists():
                write(started,dict(started_ns=time.time_ns(),cell=key,design=a.pin));tic=time.monotonic();cpu=time.process_time();tmp=fits/('.pending-'+key);tmp.mkdir()
                feed,query,scale=lin.maps(x,z,train_y,view);need(scale==common['scale'],'independent scaling');score,check,proof=lin.fit(feed,query,train_y)
                for n,array in [('score',score),('check',check)]:
                    with (tmp/(n+'.npy')).open('xb') as f:np.save(f,array,allow_pickle=False);f.flush();os.fsync(f.fileno())
                rec=dict(**common,numerics=proof,score=sha(tmp/'score.npy'),check=sha(tmp/'check.npy'),cpu_s=time.process_time()-cpu,elapsed_s=time.monotonic()-tic,peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
                write(tmp/'record.json',rec);tmp.rename(dest);write(finished,dict(start=sha(started),record=sha(dest/'record.json')));del feed,query,score,check
                print('Closed',key,'wall_s',round(rec['elapsed_s'],3),flush=True)
            receipt=json.loads(finished.read_bytes());need(receipt['start']==sha(started),'ledger');rec=load(dest/'record.json',receipt['record']);need(all(rec[f]==v for f,v in common.items()),'cell identity');margin_pair(dest,rec);sealed[key]=rec
        del x,z
    need(list(sealed)==spec['cells'],'all ten cells');disk(out);write(out/'freeze.json',dict(protocol=a.pin,package=a.package_sha,records=sealed,ledger={k:sha(out/(k+'.closed')) for k in sealed}))
    print('All ten sealed before comparison:',sha(out/'freeze.json'))

def parser():
    u=argparse.ArgumentParser()
    for k in ('cache','lexical','structural','membership','sparse','reader','components','out'):u.add_argument('--'+k,type=Path,required=True)
    u.add_argument('--package',type=Path);u.add_argument('--package-sha');u.add_argument('--pin');return u
if __name__=='__main__':
    u=parser();u.add_argument('stage',choices=['lock','fit']);a=u.parse_args()
    with isolate(a):
        need(not (a.out/'freeze.json').exists(),'already frozen')
        if a.stage=='lock':write(a.out/'protocol.json',prepare(a));print('Outcome-blind protocol',sha(a.out/'protocol.json'))
        else:train(a,prepare(a))
