"""Private, read-only joins. Does not import earlier training, fitting or scoring programs."""
import hashlib, struct, json
from pathlib import Path
import numpy as np
from anchors import (SEEDS,FOLDS,METHODS,VIEWS,MANIFEST,ASSIGN,need,near,h,load,
                     pin,chain,link,name)


def query_indices(cache,rosters):
    # Reconstruct the shared index without reading any model outputs or using labels.
    mf=load(cache/'manifest.json',MANIFEST)
    root=cache/'base'
    keys=load(root/'record.json',mf['base'])['arrays']
    def array(key):
        return np.load(pin(root/(key+'.npy'),keys[key]),mmap_mode='r',allow_pickle=False)
    ids=array('root_ix');x=array('tokens');length=array('lengths')
    need(ids.shape==(6047,) and len(set(ids.tolist()))==6047 and min(ids)>=0 and max(ids)<66215,'root roster')
    folds=[]
    for ii in ids:
        n=int(length[ii]);need(2<n<=64 and x[ii,0]==101 and x[ii,n-1]==102,'root shape')
        w=sorted(x[ii,1:n-1].tolist());blob=struct.pack('<'+'i'*len(w),*w)
        dig=hashlib.sha256(b'lexical-readout-v1:'+blob).digest()
        folds.append(int.from_bytes(dig[:8],'big')%5)
    need(hashlib.sha256(bytes(folds)).hexdigest()==ASSIGN,'shared fold membership')
    seen=set();ordered={}
    for k in FOLDS:
        ix=[i for i,fold in enumerate(folds) if fold==int(k)]
        tag=hashlib.sha256(np.asarray(ix,dtype='<i4').tobytes()).hexdigest()
        need(tag==rosters[k]['query_hash'] and len(ix)==rosters[k]['queries'] and seen.isdisjoint(ix),'ordered indices')
        seen.update(ix);ordered[k]=ids[ix]
    need(len(seen)==4872 and all(folds[i]!=0 for i in seen),'pilot exclusion')
    # Hash entire committed file as opaque bytes; index only targets in the selected four folds.
    gold=array('gold');need(len(gold)==66215,'training inventory')
    selected={k:np.asarray(gold[ix],dtype='i8') for k,ix in ordered.items()}
    need(all(set(y.tolist())=={0,1} for y in selected.values()),'binary training reference')
    return selected


def validate_solver(v,w,record,y,expected):
    n=len(y);num=record['numerics']
    need(v.shape==w.shape==(n,) and v.dtype==w.dtype==np.dtype('f8') and np.isfinite(v).all() and np.isfinite(w).all(),'solver arrays')
    need(np.array_equal(v>0,w>0) and float(np.max(np.abs(v-w)))==num['max_margin_gap']<1e-4 and float(min(abs(v)))==num['min_abs_margin']>num['margin_bound']>=0,'solver agreement')
    need(expected['n']==n and int(np.count_nonzero((v>0)==y))==expected['correct'] and near(float(np.logaddexp(0,(1-2*y)*v).mean()),expected['ce']),'lexical reference')


def validate_student(row,arm,query_hash,ref,y,expected):
    n=len(y);pred=row['predictions'];logits=row['logits']
    need(row['arm']==arm and row['indices']==query_hash and row['marker']==ref['rc']['marker'] and row['model']==ref['fr']['models'][arm],'student binding')
    need(row['n']==n==len(pred)==len(logits) and all(type(t) is int and t in (0,1) for t in pred) and all(len(t)==2 and all(type(x) is float for x in t) for t in logits),'student format')
    values=np.asarray(logits,dtype='f8');m=values[:,1]-values[:,0]
    need(np.isfinite(values).all() and np.isfinite(m).all() and np.array_equal(values.argmax(1),pred) and np.array_equal(m>0,pred),'decision or tie')
    cost=float(np.logaddexp(0,(1-2*y)*m).mean())
    need(expected['n']==n and expected['correct']==row['correct']==int(np.count_nonzero((m>0)==y)) and near(expected['ce'],cost) and abs(cost-row['cross_entropy'])<1.e-6,'prior student arithmetic')
    return m


def inputs(cache,lexical,students):
    lex=chain(lexical,'lexical');net=chain(students,'students');rosters=link(lex,net)
    reference=query_indices(cache,rosters);data={};unique=set();gaps=[]
    for k in FOLDS:
        r=rosters[k];tag=r['fit_hash'];y=reference[k];primary={};other={};margins={}
        for key in VIEWS:
            frozen=lex['fr']['fits'][tag][key];folder=lexical/'fits'/tag/key
            need(json.loads((folder/'record.json').read_bytes())==frozen and (folder/'record.json').resolve()==(folder/'record.json').absolute(),'fit receipt')
            v,w=[np.load(pin(folder/(kind+'.npy'),frozen[kind]),allow_pickle=False) for kind in ('score','check')]
            earlier=lex['q']['policies']['purged']['folds'][int(k)]['methods'][key]
            validate_solver(v,w,frozen,y,earlier)
            primary[key]=v;other[key]=w;gaps.append(float(np.max(abs(v-w))))
            unique.update([frozen['score'],frozen['check']])
        for m in METHODS:
            columns=[]
            for seed in SEEDS:
                arm=name(k,seed,m);row=load(students/'scores'/(arm+'.json'),net['rc']['caches'][arm]);unique.add(net['rc']['caches'][arm])
                earlier=net['q']['folds'][k]['methods'][m]['seeds'][seed]
                columns.append(validate_student(row,arm,r['query_hash'],net,y,earlier))
            margins[m]=np.stack(columns,axis=1)
        data[k]=(primary,other,margins,y)
    need(len(unique)==40 and len(gaps)==8,'cache inventory')
    return data,rosters,max(gaps),lex,net
