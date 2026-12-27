"""Independent CPU lexical-prime study. No split loader or inference in any stage here."""
import argparse
import contextlib
import math
import os
from pathlib import Path
import time
from zipfile import ZipFile

import torch
from safetensors.torch import load_file,save_file
import engine as en
import study
import evaluate_frozen as ev
import frozen_cache as fc
from frozen_cache import check,sha256,digest,read,encoded,save_new
from prime_engine import PrimeEngine,PrimeLayout,DIAG,START,UPDATES,RATE

HERE=Path(__file__).resolve().parent
SEEDS=(503,509,521)
NAMES=tuple(f'{seed}-prime' for seed in SEEDS)
LAYOUT=PrimeLayout()
CAP=1500.
PARENT='39ee9553a4c8c1fe9592e0542aa49afd9e9035e53d0799db3d5b7cb4b49eee08'
RECEIPT='40dcdc328d4c9b16bb904276ca50fdb1411b9f065da16e5ca8903bf9f784e7d2'
REPORT='504f4ff03b2f62d00c71c86697bb8661284706c36607d15b9f04e42d3116a144'
AUDIT='21ea6435b0300589ab2c4e66ceb0f239491eda7aabe5bc0d8451ab7b29fa478c'
EVALUATOR='04eb318d0c8535d643280fe0f773fd07ba31dcf6c1ccf3cbf775b56cec7ccb9a'
SOURCES=('DESIGN.md','prime_engine.py','prime_study.py','prime_eval.py','test_prime_engine.py','test_prime_study.py',
         'diagnostic.json','prime_probe.py','timing.json')
RESERVE=270.


def location(a):
    root=a.out.resolve();check(a.out.absolute()==root,'canonical output required')
    for p in [a.run,a.primary,a.cache,a.config.parent,HERE]:
        x=p.resolve();check(x!=root and x not in root.parents and root not in x.parents,'study overlap')
    if root.exists():
        check({x.name for x in root.iterdir()}<={'.writer','protocol.json','arms','freeze.json'},'output inventory')
        if (root/'arms').exists():
            check(all(x.is_dir() and not x.is_symlink() and x.name in NAMES for x in (root/'arms').iterdir()),'arm inventory')


def controls(a):
    check(a.freeze_sha==PARENT and sha256(ev.regular(a.run/'freeze.json'))==PARENT,'parent freeze')
    check(sha256(ev.regular(a.primary/'receipt.json'))==RECEIPT and sha256(ev.regular(a.primary_audit))==AUDIT,'parent receipt')
    audit=read(a.primary_audit);r=read(a.primary/'receipt.json')
    check(sha256(ev.regular(a.primary/'report.json'))==REPORT==audit['report_sha256']==r['report'] and
          audit['freeze_sha256']==PARENT and audit['receipt_sha256']==RECEIPT and audit['strict_predictions']==7848,'parent evidence')
    check(sha256(ev.regular(a.primary/'dev-opened.json'))==r['marker'],'parent marker')
    for name in study.NAMES:check(sha256(ev.regular(a.primary/(name+'.json')))==r['caches'][name],'parent cache')
    check(sha256(Path(ev.__file__))==EVALUATOR,'evaluator dependency')
    check(sha256(HERE/'diagnostic.json')==DIAG,'training audit identity')
    info=read(HERE/'diagnostic.json');check(info['manifest']==ev.MANIFEST and info['rows']==66215,'training cache')
    pilot=read(HERE/'timing.json')
    check(sha256(HERE/'timing.json')=='aa4484f3fb5135af7e7f3be8baa80e781647a5e20f8db9664322f3e48904e31e' and pilot['screen_pass'] and pilot['projected_update_s']*1.1+50<=CAP==pilot['ceiling_s']
          and pilot['peak_mib']<=2500 and pilot['longest_projected_segment_s']*1.2+10<=RESERVE,'time screen')
    # Revalidates original source, all checkpoint bytes, final optimizer and prefix histories. No inference.
    frozen,cfg,_=ev.preflight(a)
    target=en.tensor_hash(torch.from_numpy(fc.np.load(a.cache/'base'/'types.npy',allow_pickle=False)))
    spec=read(a.run/'protocol.json');origin={}
    for s in SEEDS:
        sid=str(s);name=sid+'-replay';parent=frozen['arms'][name];folder=a.run/'arms'/name
        traces={str(k):read(folder/f'step-{k:04d}'/'record.json')['trace'] for k in study.LAYOUT.boundaries}
        m=PrimeEngine(cfg,LAYOUT,s,parent['initial']);n=sum(x.numel() for x in m.student.parameters())
        check(n==9610754 and m.start==m.base_start and parent['trace']==traces['5082'],'new initialization or trace')
        origin[sid]=dict(target=target,tokens_start=en.tensor_hash(m.student.tokens.weight),shared=m.base_start,initial=m.start,control=parent['endpoint'],plan=spec['plans'][sid],
                         final_rng=parent['rng'],trace=traces);del m
    check(len({d['initial'] for d in origin.values()})==3,'initial collision')
    record=dict(name='sst-replay-lexical-prime-v1',parent_protocol=ev.PROTOCOL,parent_freeze=PARENT,parent_report=REPORT,
                parent_receipt=RECEIPT,parent_audit=AUDIT,cache=ev.MANIFEST,base=study.COMMIT,evaluator=EVALUATOR,
                sources={k:sha256(HERE/k) for k in SOURCES},runtime=fc.runtime(),arms=list(NAMES),origin=origin,
                arch=cfg['arch'],diagnostic=DIAG,lexical_sgd_steps=UPDATES,lexical_rate=RATE,first_id=START,rows=30522-START,
                treatment='12 additional SGD steps on sum of lexical cosine distances before unchanged clean replay',
                reservation_s=RESERVE,
                checked_prefixes=study.LAYOUT.boundaries,
                checkpoints=LAYOUT.boundaries,updates=LAYOUT.total,per_seed_cap_s=CAP,
                primary='prime_minus_replay',draws=20000,rng=20261231,original_test_opened=False,
                nominee='unchanged seed201',scope='Equal task inputs, task steps and random starts; additional pre-task embedding training, unequal total compute. Reused SST dev; no selection or independent validation.')
    return record,cfg


def verify_package(a,spec):
    check(a.protocol_sha and a.package and a.package_sha,'missing protocol pins')
    path=ev.regular(a.out/'protocol.json')
    check(sha256(path)==a.protocol_sha and path.read_bytes()==encoded(spec),'prime lock')
    check(sha256(ev.regular(a.package))==a.package_sha,'package hash')
    with ZipFile(a.package) as z:
        check(len(set(z.namelist()))==len(z.namelist()) and z.read('protocol.json')==encoded(spec),'published protocol')
        for k in SOURCES:check(z.read('lexical-prime/'+k)==(HERE/k).read_bytes(),'source package')


def charged(clock,binding):
    if not clock.exists():return 0.,0
    files={x.name for x in clock.iterdir() if not x.name.startswith('.pending-')}
    used=0.;n=sum(f.endswith('.open') for f in files)
    for j in range(n):
        src=clock/f'{j:04d}.open';dst=src.with_suffix('.closed')
        check(src.name in files,'clock gap');files.remove(src.name);m=read(src)
        check(m['binding']==binding and m['prior']==used and 0<m['max_s']<=min(RESERVE,CAP-used),'reservation')
        if dst.name in files:
            files.remove(dst.name);receipt=read(dst);sec=receipt['elapsed']
            check(receipt['opening']==sha256(src) and math.isfinite(sec) and 0<=sec<=m['max_s'],'invalid or late receipt')
        else:sec=m['max_s']
        used+=sec
    check(not files and used<=CAP,'budget or clock')
    return used,n


@contextlib.contextmanager
def reserve(d,binding):
    folder=d/'clock';folder.mkdir(exist_ok=True);used,j=charged(folder,binding);amount=min(RESERVE,CAP-used)
    check(amount>3.,'time budget exhausted');file=folder/f'{j:04d}.open';tic=time.monotonic()
    save_new(file,encoded(dict(binding=binding,prior=used,max_s=amount)))
    try:yield tic+amount
    finally:
        elapsed=time.monotonic()-tic
        save_new(file.with_suffix('.closed'),encoded(dict(opening=sha256(file),elapsed=elapsed)))
        check(elapsed<=amount,'over budget; preserve and stop')


def train(d,binding,make,input_plan,orig,limit):
    """Single named seed; never resume across a mismatching replay prefix."""
    check(type(limit) is int and 1<=limit<=len(LAYOUT.boundaries),'segment count')
    d.mkdir(exist_ok=True);study.verify_arm(d);check(not (d/'done.json').exists(),'already complete')
    with reserve(d,binding):
        model=make();check(model.start==orig['initial'] and model.base_start==orig['shared'] and en.tensor_hash(model.student.tokens.weight)==orig['tokens_start'],'student origin')
        data,plan=input_plan();check(en.tensor_hash(data.types)==orig['target'],'lexical target identity');check(len(plan)==LAYOUT.total and digest(plan)==orig['plan'],'batch plan')
        prev=en.resume(d,model,binding)
        if model.step:check(model.priming['target']==en.tensor_hash(data.types),'priming target')
        check(not (d/'endpoint.safetensors').exists() or model.step==LAYOUT.total,'early endpoint')
        for key,ref in orig['trace'].items():
            if int(key)<=model.step:check(digest(model.trace[:int(key)])==ref,'resumed trace')
    for end in [n for n in LAYOUT.boundaries if n>model.step][:limit]:
        with reserve(d,binding) as deadline:
            start=time.monotonic();proc=time.process_time()
            while model.step<end:
                check(time.monotonic()+3<deadline,'time reserve low');model.update(data,plan[model.step])
                if model.step==1:
                    check(model.priming['target']==en.tensor_hash(data.types),'priming target')
                    print('lexical SGD',model.seed,'steps',UPDATES,'cosine',model.priming['mean_cosine'][0],model.priming['mean_cosine'][-1],flush=True)
                if str(model.step) in orig['trace']:
                    check(digest(model.trace)==orig['trace'][str(model.step)],'mismatched control stream')
            check(digest(model.trace)==orig['trace'][str(end)],'mismatched control stream')
            prev=en.write_checkpoint(d,model,binding,prev,lambda:time.monotonic()-start,lambda:time.process_time()-proc)
        print('committed',model.seed,'prime',end,'charged_s',round(charged(d/'clock',binding)[0],2),flush=True)
    if model.step==LAYOUT.total:
        with reserve(d,binding):
            f=d/'endpoint.safetensors';state=model.student.state_dict()
            if not f.exists():
                tmp=d/('.pending-endpoint-'+str(time.time_ns()))
                save_file({k:t.detach().contiguous() for k,t in state.items()},str(tmp))
                with tmp.open('rb') as handle:os.fsync(handle.fileno())
                os.link(tmp,f);tmp.unlink();fc.fsync_dir(d)
            check(en.module_hash(load_file(str(f)))==en.module_hash(state),'endpoint drift')
            rng=en.tensor_hash(torch.get_rng_state());check(rng==orig['final_rng'],'terminal RNG')
        fc.bind(d/'done.json',dict(binding=binding,steps=model.step,history=prev,initial=model.start,
             priming=model.priming,charged_s=charged(d/'clock',binding)[0],endpoint=sha256(f),trace=digest(model.trace),rng=rng))
    return model.step


def verify_final(d,binding,make,origin):
    study.verify_arm(d);check((d/'done.json').is_file(),'incomplete seed')
    model=make();prev=en.resume(d,model,binding)
    check(model.step==LAYOUT.total and model.start==origin['initial'] and
                 model.base_start==origin['shared'],'terminal identity')
    for k,expected in origin['trace'].items():check(digest(model.trace[:int(k)])==expected,'terminal prefix')
    check(model.priming['before']==origin['tokens_start'] and model.priming['target']==origin['target'],'token identity')
    path=d/'endpoint.safetensors';weights=load_file(str(path));actual=model.student.state_dict()
    check(set(actual)==set(weights) and all(torch.equal(actual[k],t) for k,t in weights.items()),'terminal weights')
    done=read(d/'done.json');rng=en.tensor_hash(torch.get_rng_state());cost=charged(d/'clock',binding)[0]
    check(0<cost<=CAP and rng==origin['final_rng'] and done==dict(binding=binding,steps=LAYOUT.total,history=prev,
            initial=model.start,priming=model.priming,charged_s=cost,endpoint=sha256(path),trace=digest(model.trace),rng=rng),'terminal binding')
    return done


def marker(pin,done):
    return dict(protocol=pin,arms=done,parent_freeze=PARENT,parent_receipt=RECEIPT,
                original_test_opened=False,nominee='unchanged seed201')


def run_queue(a,spec,cfg):
    root=a.out/'arms';root.mkdir(exist_ok=True);done={}
    if a.stage=='fit':check(a.seed in SEEDS and a.segments,'one named seed and bounded segments required')
    for i,s in enumerate(SEEDS):
        name=NAMES[i];d=root/name;orig=spec['origin'][str(s)]
        binding=study.arm_binding(a.protocol_sha,s,'prime',orig['plan'])
        def make():return PrimeEngine(cfg,LAYOUT,s,orig['shared'])
        if (d/'done.json').exists():
            check(a.stage!='fit' or s!=a.seed,'completed seed; do not repeat')
            done[name]=verify_final(d,binding,make,orig);continue
        check(a.stage=='fit' and a.seed==s and not any((root/n).exists() for n in NAMES[i+1:]),'missing or reordered seed')
        def input_plan():
            data,config=study.audit_cache(a.cache,ev.MANIFEST,a.config);check(config==cfg,'config drift')
            return data,en.plan(data,s,read(a.run/'protocol.json')['per_pass'][str(s)])
        reached=train(d,binding,make,input_plan,orig,a.segments)
        if reached==LAYOUT.total:verify_final(d,binding,make,orig)
        return
    check(a.stage in ('freeze','score') and set(done)==set(NAMES)=={d.name for d in root.iterdir()},'inventory')
    check(len({v['priming']['target'] for v in done.values()})==1 and len({v['priming']['after'] for v in done.values()})==3,'priming identities')
    freeze=marker(a.protocol_sha,done)
    if a.stage=='freeze':
        fc.bind(a.out/'freeze.json',freeze);print('prime freeze',sha256(a.out/'freeze.json'))
    return freeze


def execute(a):
    check((a.run/'freeze.json').is_file() and a.primary_audit.is_file(),'missing audited parent')
    location(a)
    with fc.writer(a.run),fc.writer(a.out):
        location(a);check(not (a.out/'freeze.json').exists(),'already frozen')
        if a.stage=='protocol':check(not (a.out/'protocol.json').exists() and not (a.out/'arms').exists(),'existing study')
        else:check(a.stage in ('fit','freeze') and (a.out/'protocol.json').is_file(),'protocol first')
        spec,cfg=controls(a)
        if a.stage=='protocol':
            fc.bind(a.out/'protocol.json',spec);print('prime protocol',sha256(a.out/'protocol.json'));return
        verify_package(a,spec);run_queue(a,spec,cfg)


def parser():
    p=argparse.ArgumentParser()
    for k in ('run','archive','primary','primary-audit','config','cache','out'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--freeze-sha',required=True);p.add_argument('--protocol-sha');p.add_argument('--package',type=Path);p.add_argument('--package-sha')
    return p


if __name__=='__main__':
    p=parser();p.add_argument('stage',choices=['protocol','fit','freeze']);p.add_argument('--seed',type=int);p.add_argument('--segments',type=int)
    args=p.parse_args();fc.cpu(2);execute(args)
