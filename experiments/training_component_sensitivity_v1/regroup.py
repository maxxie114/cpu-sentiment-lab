"""Recover PR72 component identities only. Do not redo its census or read row outcomes."""
import sys,hashlib,argparse,os,shutil
from pathlib import Path
from collections import Counter
import numpy as np
from identities import ROOT,PLAN,ALLOCATION,GRAPH,PROTOCOL,AUDIT,ROOTS,GROUPS,GIANT,FOLDS,need,parents,sha,pin,emit

SOURCES={'census.py':'ff8b2c4a4fc29931711ab7e6cf9a9be4fd9d8e1cd5d2b602d6f4f289f1f65561','graph_tools.py':'67d9b1533389ab6142fac5a96d6d45b6ca155dda4858a4fe4512f761753b59ea','verify_structure.py':'a97be7b8daba706dd46f1ba46fdd220f0a9d4c846738b2f961725bbe4383b98c'}

def commit(arr):return hashlib.sha256(np.ascontiguousarray(arr,dtype='<i4').tobytes()).hexdigest()

def checks(matrix,g,s):
    need(matrix.shape==(ROOTS,4) and matrix.dtype==np.dtype('<i4'),'group map')
    fold,ix,original,groups=matrix.T
    need(set(fold.tolist())==set(range(1,5)) and np.all(np.diff(fold)>=0) and len(set(ix.tolist()))==len(set(original.tolist()))==ROOTS and min(ix)>=0 and max(ix)<6047 and 0<=min(original)<=max(original)<66215,'root index')
    for k in FOLDS:
        values=ix[fold==int(k)];need(len(values)==s['folds'][k]['queries'] and np.all(np.diff(values)>0) and commit(values)==s['folds'][k]['query_hash'],'query order')
    need(set(groups.tolist())==set(range(GROUPS)),'dense component IDs');size=np.bincount(groups);q=g['profiles']['replication'];hist={str(int(k)):v for k,v in Counter(size.tolist()).items()}
    need(hist==q['components_by_root_count'] and len(size)==GROUPS and max(size)==GIANT and list(size).count(GIANT)==1,'component sizes')
    cross=np.zeros((GROUPS,4),dtype='i8');np.add.at(cross,(groups,fold-1),1);same=(cross*(cross-1)//2).sum();total=(size*(size-1)//2).sum();multi=(cross>0).sum(axis=1)>1
    need(int(same)==q['within_pairs'] and int(total-same)==q['between_pairs'] and int(multi.sum())==q['cross_components'] and int(size[multi].sum())==q['cross_roots'],'cross-fold structure')
    return hist


def main(a):
    pin(ROOT/'PLAN.md',PLAN);need(not a.out.exists() and shutil.disk_usage(a.out.parent).free>1010000000,'new output and reserve')
    for folder in (a.cache,a.students,a.structural,a.reader,a.components.parent,ROOT):need(folder.resolve() not in a.out.resolve().parents,'separate output')
    g,s,*_=parents(a.students,a.structural)
    for f,z in SOURCES.items():pin(a.structural/f,z)
    sys.path.insert(0,str(a.structural.resolve()));import census
    co,cc=census.dependencies(a.reader,a.components);roots,words,fold,origin=co.contents(a.cache);rows=roots+words
    # Only regenerate the historical PR64 representation and match the previously audited full partition.
    spans,star=cc.relations(rows);parts=sorted(cc.groups(len(rows),spans|star));gt=census.g
    need(all(g['graph'][k]==v for k,v in gt.describe(parts).items()) and len(spans)==g['graph']['contained_pairs'] and len(star)==g['graph']['bag_star_edges'],'component inventory')
    for k,f in [('all',range(5)),('replication',range(1,5))]:need(gt.profile(parts,len(roots),fold,f)==g['profiles'][k],'root profile')
    allocation=gt.assign(parts,len(roots),len(rows));need(commit(allocation)==ALLOCATION and all(len({allocation[i] for i in block})==1 for block in parts),'block agreement')
    eligible=[p for p in parts if any(i<len(roots) and fold[i]!=0 for i in p)]
    need(len(eligible)==GROUPS and all(min(a)<min(b) for a,b in zip(eligible,eligible[1:])),'group ordering')
    lookup={i:j for j,p in enumerate(eligible) for i in p if i<len(roots) and fold[i]!=0}
    matrix=np.array([(j,i,int(origin[i]),lookup[i]) for j in range(1,5) for i,f in enumerate(fold) if f==j],dtype='<i4');hist=checks(matrix,g,s)
    a.out.mkdir();p=a.out/'private-map.npy'
    with p.open('xb') as file:np.save(file,matrix,allow_pickle=False);file.flush();os.fsync(file.fileno())
    record=dict(plan=PLAN,source=sha(ROOT/'regroup.py'),graph=GRAPH,protocol=PROTOCOL,audit=AUDIT,block_commitment=ALLOCATION,roots=ROOTS,groups=GROUPS,largest=GIANT,root_histogram=hist,
                queries={k:s['folds'][k]['query_hash'] for k in FOLDS},group_map=sha(p))
    emit(a.out/'membership.json',record);print('Verified four original orders, two historical component profiles and the five-block digest.')
    print('Represented groups:',GROUPS,'query roots:',ROOTS,'unique largest:',GIANT,'membership receipt',sha(a.out/'membership.json'))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('cache','students','structural','reader','components','out'):p.add_argument('--'+k,required=True,type=Path)
    main(p.parse_args())
