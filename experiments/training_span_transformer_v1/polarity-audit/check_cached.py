"""Separate operator check against the original PR53 functions. No trained-model dependency."""
import argparse,hashlib,json,struct,sys
from pathlib import Path
from collections import defaultdict
from math import isclose

AGG='b213defdad387376f819bff53cc369b0222e18e229995c55f8ee6ccb3ed27dc6'
PR53='67414c962d04e527b5f75ac0a6f37e7d68ff82769a9533360741826b6ba3a6d6'
AUDIT='cd0acf480589b10564763c0d53e100ff96ad81e80a9b409f5155f494068a69ab'

def ok(b):
    if not b:raise ValueError('independent cache check failed')

def sha(path):
    ok(path.absolute()==path.resolve() and path.is_file());return hashlib.sha256(path.read_bytes()).hexdigest()

def bound(p,h):ok(sha(p)==h);return json.loads(p.read_bytes())

def resolve(root,lexicon):
    # Lexicon maps complete retained-only phrases to their non-root labels.
    for m in range(len(root),3,-1):
        offered={root[start:start+m] for start in range(len(root)-m+1)}.intersection(lexicon)
        if offered:
            ranks=[(hashlib.sha256(b'span-polarity-v1:'+struct.pack('<'+'i'*len(w),*w)).hexdigest(),w) for w in offered]
            labels=[lexicon[w] for w in offered];band='at_least_90' if 10*m>=9*len(root) else 'half_to_90' if 2*m>=len(root) else 'below_half'
            return (min(labels)==max(labels),lexicon[min(ranks)[1]],band)
    return None,None,'none'

def main(cache,run,aggregate):
    import numpy as np
    from scipy.special import softmax
    import span_probe as earlier
    ok(sha(Path(earlier.__file__))==PR53)
    out=bound(aggregate,AGG);audit=bound(run/'scores/audit.json',AUDIT);receipt=bound(run/'scores/receipt.json',audit['receipt']);s=bound(run/'protocol.json',audit['protocol']);fr=bound(run/'freeze.json',audit['freeze'])
    roots,y,folds,words,labels=earlier.load(cache);n=len(roots);ok(n==6047)
    # Columns: policies blocked then retained. Start is a separate axis.
    pred=np.full((n,2,2),-1,dtype=np.int8);p1=np.full_like(pred,np.nan,dtype=float);tag=np.full(n,-1,dtype=np.int8);strict=np.zeros(n,dtype=bool);band=np.full(n,'',dtype=object);seen=set();indices=0
    for k in range(5):
        ix=np.flatnonzero(folds==k);a=[roots[i] for i in ix];exp,_=earlier.trie_check(a,words);removed=earlier.choose(words,labels,exp);keep={name:set(range(len(words)))-removed[name] for name in ['placebo','matched_block']}
        # Reconstruct A from the fit-set difference, rather than selecting by label agreement.
        lexicon={words[j]:labels[j] for j in keep['placebo']-keep['matched_block']};ok(len(lexicon)==s['folds'][k]['matched'] and not seen.intersection(ix));seen.update(ix)
        for i in ix:
            unanimous,phrase_label,band[i]=resolve(roots[i],lexicon)
            if phrase_label is not None:tag[i]=phrase_label;strict[i]=unanimous
        for j,policy in enumerate(['matched_block','placebo']):
            array=np.r_[np.flatnonzero(folds!=k),n+np.array(sorted(keep[policy]))];ok(hashlib.sha256(earlier.code(array)).hexdigest()==s['folds'][k]['methods'][policy]['fit_hash']);indices+=1
            for m,seed in enumerate([601,607]):
                name=f'{k}-{seed}-{policy}';r=bound(run/'scores'/(name+'.json'),receipt['caches'][name]);ok(r['model']==fr['arms'][name]['model'] and r['indices']==hashlib.sha256(earlier.code(ix)).hexdigest() and r['marker']==receipt['marker'])
                v=np.array(r['logits'],dtype=np.float64);ok(v.shape==(len(ix),2) and np.isfinite(v).all() and np.array_equal(np.argmax(v,axis=1),r['predictions']));pred[ix,m,j]=np.argmax(v,axis=1);p1[ix,m,j]=softmax(v,axis=1)[:,1]
    ok(len(seen)==n and indices==10 and (pred>=0).all() and np.isfinite(p1).all());has=tag>=0
    err=[]
    def verify(v,mask,reference=y):
        count=int(mask.sum());ok(count==v['roots'] and count>=30);correct=(pred[mask]==reference[mask,None,None]);p=np.where(reference[mask,None,None]==1,p1[mask],1-p1[mask])
        for j,seed in enumerate(['601','607']):
            t=v['seeds'][seed];b,e=correct[:,j,:].T;ok(t['blocked']==b.sum() and t['retained']==e.sum() and t['fixed']==(e&~b).sum() and t['lost']==(b&~e).sum())
            for z,f in enumerate(['blocked_score','retained_score']):err.append(abs(p[:,j,z].mean() - t[f]/count))
    verify(out['all_roots'],np.ones(n,dtype=bool));verify(out['none'],~has);verify(out['phrase_reference'],has,tag)
    signs={'same':tag==y,'opposite':has&(tag!=y)}
    for g,m in signs.items():verify(out['tie_resolved'][g],m)
    for k,gr in out['by_coverage'].items():
        if gr:
            for g,m in signs.items():verify(gr[g],m&(band==k))
        else:ok(any((m&(band==k)).sum()<30 for m in signs.values()))
    strict_masks={g:strict&m for g,m in signs.items()};strict_masks['mixed']=has&~strict
    ok((out['strict']['mode']=='coarsened')==any(0<m.sum()<30 for m in strict_masks.values()))
    for k,m in strict_masks.items():
        v=out['strict']['groups'].get(k)
        if m.sum()<30:ok(v is None)
        elif out['strict']['mode']=='complete':verify(v,m)
        else:
            hits=(pred[m]==y[m,None,None]).astype(float);p=np.where(y[m,None,None],p1[m],1-p1[m]);ok(v==dict(roots_nearest_100=round(int(m.sum())/100)*100,effect_whole_pp=round(float(np.diff(hits,axis=2).mean())*100),score_change_whole_pp=round(float(np.diff(p,axis=2).mean())*100)))
    ok(max(err)<1.e-12)
    return dict(aggregate=AGG,audit=AUDIT,pr53_source=PR53,fit_index_sets=indices,roots=n,decisions=pred.size,score_means_checked=len(err),max_mean_discrepancy=max(err),strict_disclosure_checked=True,source=sha(Path(__file__)))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('cache','run','aggregate','output'):p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args();ok(not a.output.exists());q=main(a.cache,a.run,a.aggregate)
    with a.output.open('x') as f:json.dump(q,f,allow_nan=False,sort_keys=True,indent=2);f.write('\n')
    print(q)
