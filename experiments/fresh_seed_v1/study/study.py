"""Protocol, training and freeze commands. No dev/test evaluation or network client.

The fit entry point requires the operator's verified external archive+protocol
pins and matching bytes. The operator owns the publication and sequencing.
"""
import argparse
import contextlib
import math
import os
from pathlib import Path
import re
import time
from zipfile import ZipFile

import numpy as np
import torch
from safetensors.torch import load_file, save_file

import engine as en
import frozen_cache as ca
from frozen_cache import check, digest, read, sha256, bind, encoded, save_new, HERE
from paired_core import ARMS, SEEDS

LAYOUT=en.Layout()
ARM_CAP=1500.
ORDER=[(seed,ARMS[(j+i)%3]) for i,seed in enumerate(SEEDS) for j in range(3)]
NAMES=[f'{seed}-{arm}' for seed,arm in ORDER]
COMMIT='8300039993b851443c2954937e7c1fd6b98653f7'
CACHE_LOCK='a8fa2f4cd5b30a852e9576d0392b0498b1bbd1b7adedb007cc2a727be8457b3d'
CODE=['audit_derived.py','engine.py','study.py','frozen_cache.py','paired_core.py','edit_screen.py',
      'edit-screen.json','paired-probe.json','test_edit_screen.py','test_paired_core.py',
      'test_engine.py','test_frozen_cache.py','test_study.py','paired_analysis.py','test_paired_analysis.py','DESIGN.md']


def audit_cache(folder,pin,config):
    check(not folder.is_symlink() and folder.absolute()==folder.resolve(),'cache path')
    check(sha256(folder/'lock.json')==CACHE_LOCK,'cache input pin')
    meta=read(folder/'lock.json');summary=read(folder/'summary.json')
    check(sha256(config)==meta['inputs']['repr-prespecified.json'],'configuration drift')
    check(summary['manifest_sha256']==pin and summary['lock_sha256']==CACHE_LOCK
          and summary['charged_wall_s']<=ca.BUDGET and summary['original_test_opened'] is False,'cache summary')
    check(not any(p.is_symlink() for p in folder.rglob('*')),'linked cache entry')
    want={f'part-{j:03d}' for j in range(math.ceil(ca.N/ca.STEP))}
    check({p.name for p in folder.iterdir() if p.name.startswith('part-')}==want,'shard inventory')
    base,seq,targets,types=ca.read_cache(folder,pin)
    data=en.Corpus(seq,base['gold'],base['source_ix'].tolist(),base['root_ix'].tolist(),targets,types)
    cfg=read(config);data.validate(cfg)
    all_logits=np.concatenate([part[2] for part in targets.arrays])
    check(summary['shift']==ca.diagnostics(all_logits,base['source_ix'],data.gold),'cache statistics changed')
    return data,cfg


def protocol(folder,pin,config,data,cfg):
    expected=read(HERE/'paired-probe.json')['digests'];plans={};init={}
    for seed in SEEDS:
        p=en.plan(data,seed,expected[str(seed)])
        plans[str(seed)]=digest(p)
        # Initialization hashes are calculated with no forward/backward or optimizer update.
        model,head=en.rt.init(cfg,seed)
        init[str(seed)]=digest([en.module_hash(model.state_dict()),en.module_hash(head.state_dict())])
        del model,head,p
    check(len(set(init.values()))==3,'initialization collision')
    return dict(name='sst-fresh-seed-v1',base_commit=COMMIT,cache_manifest=pin,cache_inputs=CACHE_LOCK,
                teacher_summary=sha256(folder/'summary.json'),source={n:sha256(HERE/n) for n in CODE},
                config=sha256(config),runtime=ca.runtime(),plans=plans,per_pass=expected,initial=init,
                arms=NAMES,checkpoints=LAYOUT.boundaries,steps=LAYOUT.total,expanded=LAYOUT.expanded,
                optimizer='two fresh fused AdamW phases; 7% warmup, cosine to 19%; global clip 1',
                common_root='gold-only smoothed CE, no auxiliary head or teacher loss',
                cap_wall_seconds_per_arm=ARM_CAP,shared_cache_cap_s=ca.BUDGET,nominee='unchanged seed201',
                primary='arithmetic mean of three matched edit minus replay binary accuracy differences',
                secondary='mean anneal minus edit, conditional on augmentation',
                split='repeatedly reused original SST dev, after complete nine-endpoint freeze only',
                interval='20000 paired normalized-sentence bootstrap draws; RNG seed 20261227; descriptive only',
                original_test_opened=False,blind_preregistration=False)


def verify_public(protocol_path,expected,archive,archive_sha,protocol_sha):
    check(sha256(protocol_path)==protocol_sha and protocol_path.read_bytes()==encoded(expected),'protocol pin mismatch')
    check(sha256(archive)==archive_sha,'review archive pin mismatch')
    with ZipFile(archive) as z:
        check(len(z.namelist())==len(set(z.namelist())),'duplicate archive path')
        check(z.read('protocol.json')==encoded(expected),'protocol archive mismatch')
        for name,h in expected['source'].items():
            check(z.read('study/'+name)==(HERE/name).read_bytes() and sha256(HERE/name)==h,'archived source mismatch')


def verify_layout(out):
    allowed={'protocol.json','.writer','arms','freeze.json'}
    check(not any(x.name.startswith(('dev','report','freeze.json.tmp')) for x in out.iterdir()),'evaluation or freeze marker')
    check(all(x.name in allowed or x.name.startswith('.pending-') for x in out.iterdir()),'unknown study output')
    if (out/'arms').exists():
        check(all(x.name in NAMES and x.is_dir() for x in (out/'arms').iterdir()),'unknown arm')


def verify_arm(folder):
    check(all(re.fullmatch(r'step-\d{4}|clock|done.json|endpoint.safetensors|\.pending-.*',p.name)
              for p in folder.iterdir()),'unknown arm entry')


def arm_binding(ph,seed,arm,plan_hash):
    return digest({'protocol':ph,'seed':seed,'arm':arm,'plan':plan_hash})


def accounted(folder,binding):
    """A process killed before its receipt is charged its entire outstanding reservation."""
    if not folder.exists():return 0.,0
    names={p.name for p in folder.iterdir() if not p.name.startswith('.pending-')}
    count=sum(n.endswith('.open') for n in names);spent=0.
    for j in range(count):
        name=f'{j:05d}'
        check(name+'.open' in names,'missing clock entry');names.remove(name+'.open')
        marker=read(folder/(name+'.open'));reserve=marker['reserve']
        check(marker['binding']==binding and marker['prior']==spent and 0<reserve<=ARM_CAP-spent,'invalid reservation')
        if name+'.closed' in names:
            names.remove(name+'.closed');r=read(folder/(name+'.closed'))
            check(r['opening']==sha256(folder/(name+'.open')) and 0<=r['elapsed']<=reserve and
                  math.isfinite(r['elapsed']),'time receipt invalid or exceeded')
            spent+=r['elapsed']
        else:spent+=reserve
    check(not names and spent<=ARM_CAP,'budget exceeded or clock gap')
    return spent,count


@contextlib.contextmanager
def reserve(folder,binding,limit=180.):
    clock=folder/'clock';clock.mkdir(exist_ok=True)
    used,j=accounted(clock,binding);amount=min(limit,ARM_CAP-used)
    check(amount>0,'arm time exhausted')
    tic=time.monotonic();p=clock/f'{j:05d}.open'
    save_new(p,encoded(dict(binding=binding,prior=used,reserve=amount)))
    try:yield tic+amount
    finally:
        elapsed=time.monotonic()-tic
        save_new(p.with_suffix('.closed'),encoded(dict(opening=sha256(p),elapsed=elapsed)))
        check(elapsed<=amount,'time budget exceeded; preserve and stop')


def fit_segments(folder,binding,model,data,plan,limit,reference=None):
    layout=model.layout
    check(type(limit) is int and 1<=limit<=len(layout.boundaries),'invalid segment limit')
    check(len(plan)==layout.total,'plan length')
    verify_arm(folder)
    check(not (folder/'done.json').exists(),'completed arm')
    # History reads/verification run before any model update.
    with reserve(folder,binding):
        prev=en.resume(folder,model,binding)
    todo=[n for n in layout.boundaries if n>model.step][:limit]
    for end in todo:
        with reserve(folder,binding) as deadline:
            tic=time.monotonic();c=time.process_time()
            while model.step<end:
                check(time.monotonic()<deadline-2.,'budget reserve reached')
                model.update(data,plan[model.step])
            if reference is not None:
                check(digest(model.trace)==reference[end],'paired trace mismatch')
            prev=en.write_checkpoint(folder,model,binding,prev,lambda:time.monotonic()-tic,lambda:time.process_time()-c)
        print('committed',model.seed,model.arm,end,'charged_s',round(accounted(folder/'clock',binding)[0],2),flush=True)
    if model.step==layout.total:
        with reserve(folder,binding):
            p=folder/'endpoint.safetensors';state=model.student.state_dict()
            if not p.exists():
                tmp=folder/('.pending-endpoint-'+str(time.time_ns()))
                save_file({k:v.detach().contiguous() for k,v in state.items()},str(tmp))
                with tmp.open('rb') as f:os.fsync(f.fileno())
                os.link(tmp,p);tmp.unlink();ca.fsync_dir(folder)
            check(en.module_hash(load_file(str(p)))==en.module_hash(state),'endpoint differs')
        spent,_=accounted(folder/'clock',binding)
        rec=dict(binding=binding,steps=model.step,initial=model.start,endpoint=sha256(p),history=prev,
                 trace=digest(model.trace),rng=en.tensor_hash(torch.get_rng_state()),charged_s=spent)
        bind(folder/'done.json',rec)
    return model.step


def check_done(folder,binding,initial,layout):
    verify_arm(folder)
    prev,history=en.history(folder,binding,layout)
    check(len(history)==len(layout.boundaries),'incomplete history')
    done=read(folder/'done.json');p=folder/'endpoint.safetensors';spent,_=accounted(folder/'clock',binding)
    check(done==dict(binding=binding,steps=layout.total,initial=initial,endpoint=sha256(p),history=prev,
                     trace=history[-1]['trace'],rng=history[-1]['rng'],charged_s=spent),'done binding')
    check(all(v['initial']==initial for v in history) and en.module_hash(load_file(str(p)))==history[-1]['student'],
          'endpoint or initialization changed')
    return done,{r['step']:r['trace'] for r in history}


def validate_pairs(results,expected):
    check(set(results)==set(NAMES),'incomplete nine-arm inventory')
    for seed in SEEDS:
        rows=[results[f'{seed}-{a}'] for a in ARMS]
        for k in ('initial','trace','rng'):
            check(len({v[k] for v in rows})==1,'unpaired '+k)
        check(rows[0]['initial']==expected[str(seed)],'initialization')


def execute(args):
    out=args.out;cache=args.cache
    check(out.resolve()!=cache.resolve() and cache.resolve() not in out.resolve().parents
          and out.resolve() not in cache.resolve().parents,'overlapping study directories')
    if args.stage!='protocol':
        check(out.is_dir() and (out/'protocol.json').is_file(),'missing original protocol')
        check(all([args.archive,args.archive_sha,args.protocol_sha]),'independent download and SHA pins required')
    with ca.writer(out):
        verify_layout(out);p=out/'protocol.json'
        check(not (out/'freeze.json').exists(),'frozen; no more fitting')
        if args.stage=='protocol':check(not p.exists() and not (out/'arms').exists(),'already initialized')
        data,cfg=audit_cache(cache,args.manifest_sha,args.config)
        expected=protocol(cache,args.manifest_sha,args.config,data,cfg)
        if args.stage=='protocol':
            bind(p,expected);print('protocol',sha256(p));return
        verify_public(p,expected,args.archive,args.archive_sha,args.protocol_sha)
        ph=sha256(p);arms=out/'arms';arms.mkdir(exist_ok=True)
        results={};reference={}
        for i,(seed,arm) in enumerate(ORDER):
            name=NAMES[i];here=arms/name;sid=str(seed)
            binding=arm_binding(ph,seed,arm,expected['plans'][sid])
            if (here/'done.json').exists():
                done,traces=check_done(here,binding,expected['initial'][sid],LAYOUT)
                if seed in reference:check(reference[seed]==traces,'paired traces differ')
                reference[seed]=traces;results[name]=done;continue
            check(args.stage=='fit' and args.arm==name,'missing arm or out-of-order attempt: '+name)
            check(not any((arms/n).exists() for n in NAMES[i+1:]),'later arm already started')
            here.mkdir(exist_ok=True)
            with reserve(here,binding):
                batches=en.plan(data,seed,expected['per_pass'][sid]);check(digest(batches)==expected['plans'][sid],'plan changed')
                m=en.Engine(cfg,LAYOUT,seed,arm);check(m.start==expected['initial'][sid],'initial state mismatch')
            fit_segments(here,binding,m,data,batches,args.segments,reference.get(seed));return
        check(args.stage=='freeze','all arms already complete')
        validate_pairs(results,expected['initial'])
        bind(out/'freeze.json',dict(protocol=ph,arms=results,original_test_opened=False,nominee='unchanged seed201'))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['protocol','fit','freeze'])
    for n in ('cache','config','out'):parser.add_argument('--'+n,type=Path,required=True)
    parser.add_argument('--manifest-sha',required=True);parser.add_argument('--archive',type=Path)
    parser.add_argument('--archive-sha');parser.add_argument('--protocol-sha');parser.add_argument('--arm',choices=NAMES)
    parser.add_argument('--segments',type=int,default=1)
    args=parser.parse_args();ca.cpu(2);execute(args)
