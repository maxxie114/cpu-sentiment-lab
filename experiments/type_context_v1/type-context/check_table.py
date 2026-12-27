"""Independent reconstruction of the treatment table, training material only.

Does not import the diagnostic, PyTorch, the runner or a split loader. No
WordPiece text, human labels or teacher class scores are used in this check.
"""
import argparse
from pathlib import Path
import json
import hashlib
import numpy as np

PIN='c91b02b08f41fad26327bc4293764f7fddb6d313b93cef4c0b67bb304fea0d5a'
AUDIT='f6db452c811d3fc54cc83323b6df5bd7c457005400ed3879e0915c3fa9e98665'


def ok(b,why):
    if not b:raise ValueError(why)


def verified(path,expected):
    ok(path.is_file() and not path.is_symlink() and hashlib.sha256(path.read_bytes()).hexdigest()==expected,'digest drift')
    return path


def check_table(cache):
    def obj(p,h):return json.loads(verified(p,h).read_bytes())
    def arr(d,m,k):return np.load(verified(d/(k+'.npy'),m['arrays'][k]),allow_pickle=False,mmap_mode='r')
    expected=obj(Path(__file__).with_name('context-audit.json'),AUDIT)
    manifest=obj(cache/'manifest.json',PIN);db=cache/'base';record=obj(db/'record.json',manifest['base'])
    ids=arr(db,record,'tokens')[:66215];length=arr(db,record,'lengths')[:66215]
    ok(ids.shape==(66215,64) and len(length)==66215 and np.array_equal((ids>0).sum(1),length),'shape')
    sums=np.zeros((30522,96),dtype=np.float64);counts=np.zeros(30522,dtype=np.int64);start=0
    for j,h in enumerate(manifest['parts']):
        if start==66215:break
        d=cache/f'part-{j:03d}';q=obj(d/'record.json',h);stop=min(q['identity']['end'],66215)
        ok(q['identity']['begin']==start and start<stop,'row order')
        values=arr(d,q,'features');n=int(length[start:stop].sum());x=ids[start:stop];flat=x[x!=0].astype('i8')
        ok(len(flat)==n,'packed rows');use=(flat!=101)&(flat!=102);w=flat[use]
        z=np.asarray(values[:n,0,:][use],dtype=np.float32);ok(z.shape==(len(w),96),'feature shape')
        norm=(z*z).sum(1,dtype=np.float32)**np.float32(.5)
        ok(np.isfinite(z).all() and np.all(norm>0),'nonfinite or zero vector')
        # Independent accumulation in original order (not sorted reduceat).
        np.add.at(sums,w,z/norm[:,None]);np.add.at(counts,w,1);start=stop
    ok(start==66215 and counts.sum()==745920 and np.count_nonzero(counts)==11545,'coverage')
    table=np.asarray(.9*sums/(counts+16)[:,None],dtype='<f4');h1=hashlib.sha256(table.tobytes()).hexdigest()
    h2=hashlib.sha256(counts.astype('<i8').tobytes()).hexdigest()
    ok(h1==expected['table_sha256'] and h2==expected['counts_sha256'],'table reconstruction')
    return dict(counts_sha256=h2,table_sha256=h1,content_positions=int(counts.sum()),types=int(np.count_nonzero(counts)),
                source=PIN,scope='Independent training-only table arithmetic; no neural inference, logits or labels.')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--cache',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    result=check_table(a.cache)
    with a.out.open('x') as f:json.dump(result,f,indent=2,sort_keys=True);f.write('\n')
    print(result)
