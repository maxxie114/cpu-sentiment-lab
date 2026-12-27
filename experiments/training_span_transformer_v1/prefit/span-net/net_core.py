"""Training-only matched rosters and compact student. No development/test reader or teacher targets."""
import hashlib,math,random
from pathlib import Path
from collections import Counter,defaultdict
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from cpu_sentiment.util import seed_all
from cpu_sentiment.model import batchize
from cpu_sentiment.repr_model import WordPieceTransformer
import frozen_cache as fc
from frozen_cache import digest,read,sha256,check
import span_probe as prior

AUDIT='0473f604b89b8972b08ddff0a65a468be4aefcdd027ef8e3f7f077d6062741fe'
SOURCE='67414c962d04e527b5f75ac0a6f37e7d68ff82769a9533360741826b6ba3a6d6'
CACHE_LOCK='a8fa2f4cd5b30a852e9576d0392b0498b1bbd1b7adedb007cc2a727be8457b3d'
SEEDS=(601,607);FOLDS=tuple(range(5));EPOCHS=4;BATCH=192;RATE=.002;DECAY=.02;SMOOTH=.035
ARCH=dict(vocab_size=30522,width=64,layers=2,heads=4,max_len=64,dropout=.12,lexical=32)
POLICIES=('matched_block','placebo');NAMES=tuple(f'{k}-{s}-{v}' for k in FOLDS for j,s in enumerate(SEEDS) for v in (POLICIES if (k+j)%2==0 else POLICIES[::-1]))


def arrayhash(values):return hashlib.sha256(prior.code(values)).hexdigest()

def tensorhash(x):
    t=x.detach().cpu().contiguous();h=hashlib.sha256(str((str(t.dtype),list(t.shape))).encode());h.update(memoryview(t.numpy()).cast('B'));return h.hexdigest()

def weights(state):return digest({n:tensorhash(t) for n,t in state.items()})

def split(name):
    check(name in NAMES,'arm');k,s,v=name.split('-',2);return int(k),int(s),v

def slots(words,labels,drops,kept,n):
    """Common examples share slots. Only the prespecified matched rows are exchanged."""
    a,b=[drops[k] for k in POLICIES];check(len(a)==len(b) and a.isdisjoint(b) and len(set(kept))==len(kept) and all(0<=i<n for i in kept),'disjoint IDs')
    common=list(kept)+[n+i for i in range(len(words)) if i not in a and i not in b]
    def key(i):return len(words[i]),labels[i],hashlib.sha256(b'span-slot-v1:'+prior.code(words[i])).digest(),i
    swap=[sorted(v,key=key) for v in (b,a)] # blocked drops A, so it keeps B; placebo vice versa
    check(all(len(words[i])==len(words[j]) and labels[i]==labels[j] and words[i]!=words[j] for i,j in zip(*swap)),'mismatch')
    return {v:common+[n+i for i in ids] for v,ids in zip(POLICIES,swap)}

def make_fold(roots,ry,folds,words,labels,k,ref):
    n=len(roots);hold=np.flatnonzero(folds==k).tolist();keep=np.flatnonzero(folds!=k).tolist();queries=[roots[i] for i in hold]
    exp,hits=prior.exposed(queries,words);check((exp,hits)==prior.trie_check(queries,words),'span audit')
    drops=prior.choose(words,labels,exp);check(prior.independent_choice(words,labels,exp)==tuple(drops[x] for x in POLICIES),'independent matching')
    check(ref['fold']==k and (len(hold),len(exp),hits,len(drops[POLICIES[0]]))==(ref['n_query'],ref['n_exposed'],ref['roots_with_span'],ref['n_matched']),'prior roster')
    pair=slots(words,labels,drops,keep,n);m={};shapes=[]
    for v,ix in pair.items():
        ids=sorted(ix);r=ref['methods'][v];check(len(ids)==len(set(ids))==r['n_fit'] and set(ids).isdisjoint(hold) and arrayhash(ids)==r['fit_hash'],'prior training indices')
        check(ids[:len(keep)]==keep and sum(i-n in exp for i in ids if i>=n)==len(exp)-(len(drops[v]) if v=='matched_block' else 0),'exposures')
        # No omitted-root target is read here; y is indexed only for included rows.
        lab=[int(ry[i]) if i<n else labels[i-n] for i in ix];lens=[len(roots[i] if i<n else words[i-n])+2 for i in ix];shapes.append((lab,lens))
        m[v]=dict(fit_hash=arrayhash(ids),ordered_hash=arrayhash(ix),n=len(ids),positive=sum(lab),positions=sum(lens),exposed_phrases_left=len(exp)-len(drops[v]&exp))
    check(shapes[0]==shapes[1],'slot-wise label or length');check(sum(i!=j for i,j in zip(*pair.values()))==ref['n_matched'],'exchange count')
    y,lens=shapes[0];check(min(lens)>=3 and max(lens)<=64,'length')
    proof=dict(fold=k,query_count=len(hold),query_indices=arrayhash(hold),matched=ref['n_matched'],overlap_roots=hits,methods=m,labels_digest=arrayhash(y),lengths_digest=arrayhash(lens))
    return dict(pair=pair,query=hold,labels=y,lengths=lens,proof=proof)

def roster(cache):
    prior.pin(Path(prior.__file__),SOURCE);known=read(prior.pin(prior.HERE/'aggregate.json',AUDIT));check(known['source']==SOURCE and known['manifest']==prior.MANIFEST,'prior audit')
    roots,ry,folds,words,labels=prior.load(cache);check(len(roots)==6047 and len(words)==60163,'inventory')
    parts=[make_fold(roots,ry,folds,words,labels,k,known['folds'][k]) for k in FOLDS];check(sorted(i for z in parts for i in z['query'])==list(range(len(roots))),'OOF coverage')
    return parts,[[101,*w,102] for w in roots+words],ry.tolist()

def batches(lens,k,s,e,batch=BATCH):
    check(k in FOLDS and s in SEEDS and 0<=e<EPOCHS and batch>0,'pass');ids=list(range(len(lens)));g=random.Random(100000*s+100*k+e);g.shuffle(ids);out=[]
    for start in range(0,len(ids),batch*16):
        pool=sorted(ids[start:start+16*batch],key=lens.__getitem__);out.extend(pool[j:j+batch] for j in range(0,len(pool),batch))
    g.shuffle(out);check(sorted(i for a in out for i in a)==list(range(len(lens))) and len(out)==math.ceil(len(lens)/batch),'batch plan');return out

def rate(j,total):
    check(0<=j<total,'rate bounds');warm=max(1,round(.08*total));return RATE*((j+1)/warm if j<warm else .2+.4*(1+math.cos(math.pi*(j-warm)/max(1,total-warm-1))))

class Student(WordPieceTransformer):
    def __init__(self,lexical,**arch):
        super().__init__(**arch)
        embed=nn.Embedding(arch['vocab_size'],lexical,padding_idx=0);nn.init.normal_(embed.weight,std=.055)
        with torch.no_grad():embed.weight[0].zero_()
        self.tokens=nn.Sequential(embed,nn.Linear(lexical,arch['width'],bias=False))

def construct(s,arch=ARCH):
    seed_all(s);model=Student(**arch);opt=torch.optim.AdamW(model.parameters(),lr=RATE,weight_decay=DECAY,fused=True);return model,opt

def step(m,opt,seq,y,j,total):
    ids,mask=batchize(seq);t=torch.tensor(y,dtype=torch.long);lr=rate(j,total);opt.param_groups[0]['lr']=lr;opt.zero_grad(set_to_none=True);pre=tensorhash(torch.get_rng_state())
    loss=F.cross_entropy(m(ids,mask),t,label_smoothing=SMOOTH);check(torch.isfinite(loss),'loss');loss.backward();norm=torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True);opt.step()
    post=tensorhash(torch.get_rng_state());check(pre!=post,'dropout');return digest([pre,post,j,lr,tensorhash(t),tensorhash(mask)]),[float(loss.detach()),float(norm),lr]

def epoch_seed(k,s,e):seed_all(10_000_000+100000*s+100*k+e)
