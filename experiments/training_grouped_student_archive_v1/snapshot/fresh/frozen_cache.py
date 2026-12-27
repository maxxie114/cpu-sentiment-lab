"""Offline SST teacher pass. No student, dev inference, network or test reader.

The cache is private: token arrays, labels, type targets and feature tensors
must NOT be placed in the public review bundle. Only summary.json is aggregate.
"""
import argparse
import contextlib
import fcntl
import hashlib
import json
import math
import os
import platform
import re
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch

from cpu_sentiment import repr_data as rd
from cpu_sentiment.data import sha256
from cpu_sentiment.kd_cache import ASSETS, REVISION, TEACHER, digest, load_teacher, token_spec
from cpu_sentiment.repr_model import read_tokenizer
from cpu_sentiment.scratch_data import key
from cpu_sentiment.util import cpu, rss_mb
import edit_screen as es

HERE = Path(__file__).resolve().parent
PIN = {'edit_screen.py': '2362922ab5569046ceb13379a14e76da1559dcb40dc306bc0ff57847b655893a',
       'paired_core.py': 'f5629c376ae76d7cdba46fe80cd67b9591a7695c6bf4f2640bcc61dedf3c11bc',
       'edit-screen.json': 'df9157e194276dba1981f2656e7590f7d358996730d17413b0c044ac580dd6cc',
       'paired-probe.json': '49aff9e63d73a6639feda79749a9b2a6c25528d3a3e3c1bd6b25079359b9a9bd'}
GOLD, EDIT, ROOTS, STEP, RANK = 66215, 8534, 6047, 2048, 96
N = GOLD+EDIT
BUDGET = 2000


def check(ok, why):
    if not ok:
        raise ValueError(why)


def read(p):
    return json.loads(p.read_text(encoding='utf8'))


def encoded(data):
    return (json.dumps(data,sort_keys=True,indent=2,allow_nan=False)+'\n').encode()


def fsync_dir(p):
    fd=os.open(p,os.O_DIRECTORY)
    try: os.fsync(fd)
    finally: os.close(fd)


def save_new(p, data):
    """Atomic publication without replacement, even for an interrupted writer."""
    tmp=p.with_name('.pending-'+p.name+'-'+str(time.time_ns()))
    with tmp.open('xb') as f:
        f.write(data);f.flush();os.fsync(f.fileno())
    os.link(tmp,p);tmp.unlink();fsync_dir(p.parent)


def bind(p, data):
    check(not p.is_symlink(),'symlinked binding')
    if p.exists():check(p.read_bytes()==encoded(data),'changed binding: '+p.name)
    else:save_new(p,encoded(data))


@contextlib.contextmanager
def writer(path):
    check(path.absolute()==path.resolve(),'noncanonical output')
    path.mkdir(exist_ok=True,parents=True)
    fd=os.open(path/'.writer',os.O_CREAT|os.O_RDWR|os.O_NOFOLLOW,0o600)
    try:
        fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        check(not any(p.is_symlink() for p in path.rglob('*')),'symlink in output')
        yield
    finally:os.close(fd)


def runtime():
    check(torch.get_num_threads()==2 and torch.get_num_interop_threads()==1 and
          torch.are_deterministic_algorithms_enabled() and torch.version.cuda is None,'expected deterministic two-thread CPU')
    env={n:os.environ.get(n) for n in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS')}
    check(set(env.values())=={'2'} and os.environ.get('HF_HUB_OFFLINE')=='1' and
          os.environ.get('TRANSFORMERS_OFFLINE')=='1','thread or offline settings changed')
    return dict(python=platform.python_version(),packages={n:version(n) for n in
                ('numpy','torch','transformers','tokenizers','safetensors','scipy','pyarrow','scikit-learn')},
                cpu=next(l.split(':',1)[1].strip() for l in Path('/proc/cpuinfo').read_text().splitlines() if l.startswith('model name')),
                kernel=platform.release(),machine=platform.machine(),env=env,
                torch_build=hashlib.sha256(torch.__config__.show().encode()).hexdigest(),
                numpy_build=digest(json.dumps(np.__config__.show(mode='dicts'),sort_keys=True,default=str)))


def sources():
    for n,h in PIN.items():check(sha256(HERE/n)==h,'feasibility source changed')
    base=Path(rd.__file__).parent
    return {**PIN,'frozen_cache.py':sha256(Path(__file__)),
            'pr27_source':{p.name:sha256(p) for p in sorted(base.glob('*.py'))}}


def sequences(tok,texts):
    check(tok.padding_side=='right' and tok.truncation_side=='right','unexpected tokenizer padding/truncation')
    return tok(texts,truncation=True,max_length=64,padding=False,return_attention_mask=False)['input_ids']


def make_roster(root,config,teacher_tok):
    pairs,stats=es.screen(root,config)
    expected=read(HERE/'edit-screen.json')
    # JSON serializes numeric source-label keys as strings.
    stats=json.loads(json.dumps(stats));stats.pop('peak_mib');expected.pop('peak_mib')
    check(stats==expected,'edit roster changed')
    clean,roots,held,_,_,_=rd.inputs(root/'data',read(config))
    by_id={r.id:i for i,r in enumerate(clean)}
    check(len(clean)==len(by_id)==GOLD and len(pairs)==EDIT and len(roots)==ROOTS and len(held)==864,'wrong split')
    check(all(r.id.startswith(('train:','glue-train:')) and type(r.label) is int and r.label in (0,1) for r in clean),'training IDs')
    check(all(r==clean[by_id[r.id]] for r in roots),'root binding')
    source=[by_id[e.source_id] for e in pairs];root_ix=[by_id[r.id] for r in roots]
    check(all(e.clean==clean[i].text for i,e in zip(source,pairs)),'clean edit source drift')
    texts=[r.text for r in clean]+[e.edited for e in pairs]
    student_tok=read_tokenizer(root/'teacher')
    seq=sequences(student_tok,texts)
    check(seq==sequences(teacher_tok,texts),'teacher/student tokenization mismatch')
    blocked=[r.text for r in held]
    for form in ('fine','binary'):
        blocked.extend(line.split(maxsplit=1)[1] for line in (root/'data'/'sst'/('stsa.'+form+'.dev')).read_text().splitlines())
    held_keys={key(t) for t in blocked};held_tokens=set(map(tuple,sequences(student_tok,blocked)))
    check(not any(key(t) in held_keys or tuple(s) in held_tokens for t,s in zip(texts,seq)),'held input overlap')
    check(len({key(t) for t in texts})==N,'duplicate normalized train/edit key')
    check(all(es.one_piece(seq[i],seq[GOLD+j]) for j,i in enumerate(source)),'edit not a single WordPiece')
    binding=dict(clean_rows=digest([[r.id,hashlib.sha256(r.text.encode()).hexdigest(),r.label] for r in clean]),
                 root_order=digest(root_ix),source_order=digest(source),pairs=stats['selected_pairs_sha256'],
                 token_ids=digest(seq),student=token_spec(student_tok,64),teacher=token_spec(teacher_tok,64),
                 n_clean=GOLD,n_edit=EDIT,n_roots=ROOTS,held_key_hits=0,held_token_hits=0,
                 clean_token_collisions=GOLD-len(set(map(tuple,seq[:GOLD]))),edited_human_labels=0)
    arrays={'tokens':np.asarray([s+[0]*(64-len(s)) for s in seq],dtype='<i4'),
            'lengths':np.asarray(list(map(len,seq)),dtype='u1'),'root_ix':np.asarray(root_ix,dtype='<i4'),
            'source_ix':np.asarray(source,dtype='<i4'),'gold':np.asarray([r.label for r in clean],dtype='u1')}
    validate_roster(arrays,binding)
    return seq,arrays,binding


def validate_roster(a,b):
    shapes={'tokens':((N,64),'<i4'),'lengths':((N,),'u1'),'gold':((GOLD,),'u1'),
            'root_ix':((ROOTS,),'<i4'),'source_ix':((EDIT,),'<i4')}
    check(set(a)==set(shapes),'roster entries')
    for k,(shape,dt) in shapes.items():check(a[k].shape==shape and a[k].dtype==dt,'bad roster array: '+k)
    for k,field in [('root_ix','root_order'),('source_ix','source_order')]:
        v=a[k];check(len(set(v))==len(v) and v.min()>=0 and v.max()<GOLD and digest(v.tolist())==b[field],'invalid index mapping')
    check(a['gold'].max()<=1,'nonbinary gold')
    t=a['tokens'];lens=a['lengths'];valid=np.arange(64)<lens[:,None]
    check(lens.min()>=3 and lens.max()<=64 and np.all(t[:,0]==101) and np.all(t[np.arange(N),lens-1]==102)
          and np.all(t[~valid]==0) and t[valid].min()>0 and t.max()<30522,'token bounds/padding')
    seq=[x[:n].tolist() for x,n in zip(t,lens)]
    check(digest(seq)==b['token_ids'],'token digest')
    check(all(es.one_piece(seq[i],seq[GOLD+j]) for j,i in enumerate(a['source_ix'])),'paired input drift')
    check(len(set(map(tuple,seq[GOLD:])))==EDIT and not set(map(tuple,seq[:GOLD])).intersection(map(tuple,seq[GOLD:])),'duplicate edit')
    return seq


def check_array(a,shape,dtype):
    check(a.shape==shape and a.dtype==dtype and np.isfinite(a).all(),'target layout or finiteness')


def shard_record(root, identity, shapes, values=None):
    """Each completed directory is an atomic unit. Never replace a completed shard."""
    check(not root.is_symlink(),'symlinked shard')
    if not root.exists():
        check(values is not None,'missing shard')
        data=values();check(set(data)==set(shapes),'unexpected scorer output')
        tmp=root.with_name('.pending-'+root.name+'-'+str(time.time_ns()));tmp.mkdir()
        hashes={}
        for k,(shape,dt) in shapes.items():
            check_array(data[k],shape,dt)
            p=tmp/(k+'.npy')
            with p.open('xb') as f:
                np.save(f,data[k],allow_pickle=False);f.flush();os.fsync(f.fileno())
            hashes[k]=sha256(p)
        bind(tmp/'record.json',dict(identity=identity,arrays=hashes))
        check(not root.exists(),'concurrent writer');tmp.rename(root);fsync_dir(root.parent)
    check({p.name for p in root.iterdir()}=={'record.json'}|{k+'.npy' for k in shapes}
          and all(not p.is_symlink() and p.is_file() for p in root.iterdir()),'shard inventory')
    rec=read(root/'record.json')
    check(rec['identity']==identity and set(rec['arrays'])==set(shapes),'wrong shard identity')
    result={}
    for k,(shape,dt) in shapes.items():
        p=root/(k+'.npy');check(sha256(p)==rec['arrays'][k],'changed tensor')
        result[k]=np.load(p,mmap_mode='r',allow_pickle=False);check_array(result[k],shape,dt)
    return result,sha256(root/'record.json')


def chunk(folder,j,seq,lock_hash,score=None):
    start=j*STEP;rows=seq[start:start+STEP];check(0<len(rows)<=STEP,'invalid shard position')
    identity=dict(cache=lock_hash,begin=start,end=start+len(rows),sequences=digest(rows))
    offsets=np.cumsum([0]+list(map(len,rows)))
    shapes={'features':((offsets[-1],2,RANK),'<f2'),'logits':((len(rows),2),'<f4')}
    def calculate():
        f,y=score(rows);return dict(features=f,logits=y)
    values,hash_=shard_record(folder/f'part-{j:03d}',identity,shapes,calculate if score else None)
    return (offsets,values['features'],values['logits']),hash_


BASE_SHAPES={'tokens':((N,64),'<i4'),'lengths':((N,),'u1'),'gold':((GOLD,),'u1'),
             'root_ix':((ROOTS,),'<i4'),'source_ix':((EDIT,),'<i4'),'types':((30522,256),'<f2')}


def diagnostics(logits,source_ix,gold):
    check_array(logits,(N,2),'<f4')
    base=logits[source_ix];edited=logits[GOLD:];pred=base.argmax(1);other=edited.argmax(1)
    margin=lambda a:a[:,1].astype(np.float64)-a[:,0]
    shift=margin(edited)-margin(base)
    return dict(pairs=EDIT,clean_teacher_positive=int(pred.sum()),edit_teacher_positive=int(other.sum()),
                neg_to_pos=int(((pred==0)&(other==1)).sum()),pos_to_neg=int(((pred==1)&(other==0)).sum()),
                changed=int((pred!=other).sum()),mean_signed_margin_change=float(shift.mean()),
                mean_absolute_margin_change=float(abs(shift).mean()),median_absolute_margin_change=float(np.median(abs(shift))),
                clean_teacher_vs_source_gold_disagreements=int((pred!=gold[source_ix]).sum()),
                edited_gold_labels=0,selection_by_teacher=False)


def read_cache(folder,pin):
    check(not folder.is_symlink() and sha256(folder/'manifest.json')==pin,'manifest pin mismatch')
    m=read(folder/'manifest.json');lh=sha256(folder/'lock.json');lock=read(folder/'lock.json')
    check(m['lock']==lh and lock['sources']==sources() and lock['runtime']==runtime(),'cache provenance drift')
    check(lock['assets']==ASSETS and lock['revision']==REVISION and lock['teacher']==TEACHER,'teacher identity')
    base,h=shard_record(folder/'base',{'cache':lh},BASE_SHAPES)
    check(h==m['base'],'base mismatch');types=base.pop('types')
    seq=validate_roster(base,lock['roster']);parts=[];hashes=[]
    for j in range(math.ceil(N/STEP)):
        part,h=chunk(folder,j,seq,lh);parts.append(part);hashes.append(h)
    check(hashes==m['parts'],'shard inventory mismatch')
    return base,seq,rd.Targets(parts,STEP,RANK),torch.from_numpy(types.copy())


def build(root,config,out):
    tic=time.monotonic();t_cpu=time.process_time();source=sources();rt=runtime()
    check(root.resolve()==root.absolute() and root.resolve() not in out.resolve().parents,'noncanonical or nested output')
    with writer(out):
        check(not (out/'manifest.json').exists(),'already complete; use read_cache')
        check(all(re.fullmatch(r'\.writer|\.pending-.*|attempt-\d+.json|base|part-\d{3}|lock.json|summary.json',p.name)
                  for p in out.iterdir()),'unexpected cache entry')
        # A restart charges the full elapsed gap since the first attempt, never resets the timer.
        starts=[read(p)['started_ns'] for p in out.glob('attempt-*.json')]
        now=time.time_ns();start=min(starts) if starts else now
        check(now>=start,'clock moved backwards');deadline=tic+BUDGET-(now-start)/1e9
        check(deadline>tic,'cache budget exhausted')
        save_new(out/f'attempt-{now}.json',encoded(dict(started_ns=now)))
        bound=es.check_files(root,config);model,tok=load_teacher(root/'teacher')
        check(not model.training and not any(p.requires_grad for p in model.parameters()),'teacher not frozen')
        seq,arrays,roster=make_roster(root,config,tok)
        proj=rd.project_matrix(model.config.dim,RANK,75220)
        lock=dict(study='sst-fresh-seed-teacher-v1',sources=source,inputs=bound,runtime=rt,
                  teacher=TEACHER,revision=REVISION,assets=ASSETS,labels=['negative','positive'],
                  roster=roster,projection_sha256=digest(proj.tolist()),layers=[3,6],projection_seed=75220,
                  batch=32,shard_rows=STEP,cache_budget_seconds=BUDGET,original_test_opened=False)
        bind(out/'lock.json',lock);lh=sha256(out/'lock.json')
        print('roster locked',lh,'clean',GOLD,'edited',EDIT,flush=True)
        base,bh=shard_record(out/'base',{'cache':lh},BASE_SHAPES,lambda:{**arrays,'types':rd.type_targets(model,256)})
        check(all(np.array_equal(base[k],v) for k,v in arrays.items()),'base alignment')
        check(time.monotonic()<deadline,'cache budget')
        hashes=[];pred=[];audited=0
        score=lambda rows:rd.score(model,tok,rows,proj,32,deadline)
        for j in range(math.ceil(N/STEP)):
            check(time.monotonic()<deadline,'cache budget')
            part,h=chunk(out,j,seq,lh,score);hashes.append(h);off,feat,y=part;pred.append(y)
            # Recompute an entire original padded batch from every shard. Same sorted order and endpoints.
            rows=seq[j*STEP:(j+1)*STEP];idx=sorted(range(len(rows)),key=lambda i:len(rows[i]))
            pos=32*((17*j+5)%math.ceil(len(rows)/32));idx=idx[pos:pos+32]
            f2,y2=score([rows[i] for i in idx]);actual=np.concatenate([feat[off[i]:off[i+1]] for i in idx])
            check(np.array_equal(y2,y[idx]) and np.array_equal(f2,actual),'sample replay mismatch')
            audited+=len(idx)
            print(f'part {j+1}/{math.ceil(N/STEP)} rows {min((j+1)*STEP,N)} elapsed {time.monotonic()-tic:.2f}s peak {rss_mb():.2f}MiB',flush=True)
        check(sources()==source and runtime()==rt and es.check_files(root,config)==bound,'source/input drift')
        check(all(sha256(root/'teacher'/n)==h for n,h in ASSETS.items()),'teacher drift')
        manifest=dict(lock=lh,base=bh,parts=hashes)
        summary=dict(study=lock['study'],manifest_sha256=hashlib.sha256(encoded(manifest)).hexdigest(),lock_sha256=lh,
                     training_rows=GOLD,edits=EDIT,root_rows=ROOTS,shards=len(hashes),sample_replay_exact_rows=audited,
                     shift=diagnostics(np.concatenate(pred),base['source_ix'],base['gold']),
                     teacher=TEACHER,teacher_revision=REVISION,peak_mib=rss_mb(),
                     array_bytes=sum(p.stat().st_size for p in out.glob('*/*.npy') if not p.parent.name.startswith('.')),
                     wall_s=time.monotonic()-tic,cpu_s=time.process_time()-t_cpu,attempts=len(starts)+1,
                     charged_wall_s=BUDGET-(deadline-time.monotonic()),original_test_opened=False)
        check(time.monotonic()<deadline,'cache budget')
        if (out/'summary.json').exists():
            old=read(out/'summary.json');check(old['manifest_sha256']==summary['manifest_sha256'] and old['shift']==summary['shift'],'existing summary changed')
        else:bind(out/'summary.json',summary)
        bind(out/'manifest.json',manifest)
        print('complete',sha256(out/'manifest.json'),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    for n in ('root','config','out'):parser.add_argument('--'+n,type=Path,required=True)
    args=parser.parse_args();cpu(2);build(args.root,args.config,args.out)
