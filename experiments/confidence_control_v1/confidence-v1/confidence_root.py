"""Separate terminal-phase ablation after the original nine-arm report.

This module has no scoring command. The pre-existing replay trajectories are
immutable controls; every new arm starts at that seed's step 4830.
"""
from argparse import ArgumentParser
from dataclasses import dataclass
from pathlib import Path
import hashlib
import time
from zipfile import ZipFile

import numpy as np
import torch
from torch.nn import functional as F

from cpu_sentiment.model import batchize
from cpu_sentiment.scratch_plus import batches
from cpu_sentiment.util import seed_all
import audit_predictions as independent
import engine
import evaluate_frozen as ev
import frozen_cache as fc
from frozen_cache import check, read, digest, sha256, encoded, bind
import root_contrast as design
import signal_audit
import study

HERE=Path(__file__).resolve().parent
SEEDS=(503,509,521)
VARIANTS=('capped','aligned','rotated')
ORDER=[(seed,VARIANTS[(i+j)%3]) for i,seed in enumerate(SEEDS) for j in range(3)]
NAMES=[f'{s}-{v}' for s,v in ORDER]
ORIGIN=4830
ARM_SECONDS=240.
SOURCES=('confidence_root.py','test_confidence_root.py','confidence_metrics.py','confidence_eval.py','DESIGN.md')
DEPENDENCIES={
    'root_contrast.py':'b87d19eb6f3463fc735ee31fc6362871ecc2c0d50064c06de01a2ebcd53fe1e4',
    'signal_audit.py':'f2e9c7b37cec87ef651118bd6f0ef2102b07c8b1cdcaeb679ab11a4f9926c333',
    'contrast.json':'1d94cabb8a62bea080b60c7c73f87e99c5895957dbcab48785ef4bf36266f03e',
    'evaluate_frozen.py':'04eb318d0c8535d643280fe0f773fd07ba31dcf6c1ccf3cbf775b56cec7ccb9a',
    'audit_predictions.py':'e15e12a2c8539708c129fb13223cd22fa2a43683f24dc612d5f8282cfb8141d9'}


@dataclass(frozen=True)
class RootLayout:
    expanded:int=0
    roots:int=252
    root_pass:int=63

    @property
    def boundaries(self):return list(range(self.root_pass,self.roots+1,self.root_pass))

    @property
    def total(self):return self.roots


LAYOUT=RootLayout()


def target_hash(a):return hashlib.sha256(np.asarray(a,dtype='<f4').tobytes()).hexdigest()


def get_targets(data,reference):
    """Index the same unique clean-root roster, never auxiliary or edited inputs."""
    idx=np.asarray(data.roots,dtype=np.int64)
    check(len(idx)==len(set(idx.tolist()))==6047 and idx.min()>=0 and idx.max()<len(data.gold),'root indices')
    logits,_=data.targets.pick(idx.tolist(),64,False)
    m=(logits[:,1]-logits[:,0]).numpy()
    values,perm,_=design.schedule(m,data.gold[idx],[len(data.seq[i]) for i in idx])
    check([target_hash(q) for q in values]==reference['arrays_float32_sha256'],'target identity')
    check(hashlib.sha256(perm.astype('<i8').tobytes()).hexdigest()==reference['permutation_int64_sha256'],'rotation')
    out={}
    for label,values_i in zip(VARIANTS,values):
        q=np.asarray(values_i,dtype=np.float32)
        check(np.all(np.isfinite(q)) and np.all((q>0)&(q<1)) and np.array_equal(q>.5,m>0),'teacher sign or range')
        table=torch.full((len(data.gold),),float('nan'))
        table[torch.from_numpy(idx)]=torch.from_numpy(q);out[label]=table
    check(torch.all(out['aligned'][idx]!=out['rotated'][idx]),'identical target rows')
    return out


def mixture(logits,labels,q):
    """q is already a T=2.5 positive-class probability; never clip/soften it again."""
    check(q.ndim==1 and q.shape==labels.shape and len(labels)>0 and logits.shape==(len(q),2),'shape')
    check(not q.requires_grad and q.dtype==torch.float32 and torch.isfinite(q).all() and ((q>0)&(q<1)).all(),'teacher signal')
    check(labels.dtype==torch.long and ((labels==0)|(labels==1)).all() and torch.isfinite(logits).all(),'label or logit')
    probs=torch.stack((1.-q,q),dim=1)
    kl=F.kl_div(F.log_softmax(logits/2.5,dim=1),probs,reduction='batchmean')*(2.5**2)
    ce=F.cross_entropy(logits,labels,label_smoothing=.035)
    return .58*ce+.42*kl


class RootEngine(engine.Engine):
    def __init__(self,cfg,seed,variant,weights,head,targets,layout=LAYOUT,origin=ORIGIN):
        check(variant in VARIANTS,'target variant')
        check(layout.expanded==0 and layout.roots==4*layout.root_pass,'root schedule')
        check(cfg['temperature']==2.5 and cfg['smoothing']==.035 and cfg['logit_weight']==.42,'loss configuration')
        super().__init__(cfg,layout,seed,'replay')
        self.arm=variant;self.origin=origin;self.targets=targets
        self.student.load_state_dict(weights,strict=True);self.head.load_state_dict(head,strict=True)
        self.start=digest([engine.module_hash(weights),engine.module_hash(head)])
        self.set_phase(False);self.deadline=None

    def update(self,data,batch):
        if self.deadline is not None:check(time.monotonic()<self.deadline,'branch budget reached')
        main,aux=batch;j=self.step
        check(0<=j<self.layout.total and not aux and 0<len(main)<=96 and len(set(main))==len(main) and
              all(type(i) is int and 0<=i<len(data.gold) for i in main),'non-root batch or step')
        if j%self.layout.root_pass==0:seed_all(self.seed*10000+j//self.layout.root_pass+1001)
        rate=engine.lr_at(self.cfg,self.layout,j);self.opt.param_groups[0]['lr']=rate
        self.opt.zero_grad(set_to_none=True)
        ids,mask=batchize([data.seq[i] for i in main]);labels=torch.tensor(data.gold[main],dtype=torch.long)
        before=engine.tensor_hash(torch.get_rng_state())
        loss=mixture(self.student(ids,mask),labels,self.targets[main])
        check(torch.isfinite(loss),'nonfinite objective');loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(self.opt.param_groups[0]['params'],1.,error_if_nonfinite=True)
        self.opt.step();after=engine.tensor_hash(torch.get_rng_state())
        self.trace.append(digest([self.origin+j,before,after,None,list(ids.shape),engine.tensor_hash(mask),digest(batch)]))
        self.stats.append([float(loss.detach()),float(norm),rate]);self.step+=1


def root_plan(data,seed,expected):
    examples=[(data.seq[i],int(data.gold[i])) for i in data.roots];result=[]
    for epoch in range(1,5):
        plan=batches(examples,96,seed*10000+epoch)
        check(digest(plan)==expected[epoch-1] and len(plan)==63 and
              sorted(i for batch in plan for i in batch)==list(range(6047)),'root pass identity')
        result.extend(([data.roots[i] for i in batch],[]) for batch in plan)
    return result


def verify_inputs(a):
    """A read-only prerequisite check; never trigger the original analysis here."""
    check((a.run/'freeze.json').is_file() and (a.primary/'receipt.json').is_file() and a.primary_audit.is_file(),
          'requires completed parent freeze, report, and independent audit')
    check(sha256(ev.regular(a.primary/'receipt.json'))==a.receipt_sha and
          sha256(ev.regular(a.primary_audit))==a.audit_sha,'audit pin')
    receipt=read(a.primary/'receipt.json');audit=read(a.primary_audit)
    check(audit['freeze_sha256']==a.freeze_sha and audit['receipt_sha256']==a.receipt_sha and
          audit['report_sha256']==receipt['report']==sha256(ev.regular(a.primary/'report.json')) and
          audit['strict_predictions']==7848 and audit['grouped_draws']==20000,'parent audit linkage')
    for name in study.NAMES:
        check(sha256(ev.regular(a.primary/(name+'.json')))==receipt['caches'][name],'prior cache drift')
    check(sha256(ev.regular(a.primary/'dev-opened.json'))==receipt['marker'],'parent marker drift')
    meta=Path(design.__file__).with_name('contrast.json')
    for source in [Path(q.__file__) for q in (design,signal_audit,ev,independent)]+[meta]:
        check(sha256(source)==DEPENDENCIES[source.name],'dependency drift')
    frozen,cfg,_=ev.preflight(a)
    data,_=study.audit_cache(a.cache,ev.MANIFEST,a.config)
    control=read(a.run/'protocol.json');targets=get_targets(data,read(meta));plans={};org={}
    for seed in SEEDS:
        name=f'{seed}-replay';d=a.run/'arms'/name;sid=str(seed)
        main=root_plan(data,seed,control['per_pass'][sid]['root']);plans[seed]=main
        # preflight checked the original chain, terminal optimizer and prefix digests.
        earlier=d/'step-4830';last=d/'step-5082';start=read(earlier/'record.json');end=read(last/'record.json')
        full=torch.load(last/'state.pt',map_location='cpu',weights_only=True,mmap=True)
        trace=full['trace'][ORIGIN:]
        check(len(trace)==252 and digest(full['trace'][:ORIGIN])==start['trace'] and digest(full['trace'])==end['trace'],'parent trace')
        org[sid]=dict(replay=frozen['arms'][name]['endpoint'],state=start['payload'],record=sha256(earlier/'record.json'),
                      initial=digest([start['student'],start['head']]),plan=digest(main),
                      final_rng=end['rng'],trace={str(k):digest(trace[:k]) for k in LAYOUT.boundaries})
        del full
    spec=dict(study='root-confidence-v1',parent_protocol=ev.PROTOCOL,parent_freeze=a.freeze_sha,
              parent_receipt=a.receipt_sha,parent_audit=a.audit_sha,manifest=ev.MANIFEST,
              sources={k:sha256(HERE/k) for k in SOURCES},dependencies=DEPENDENCIES,pretrained_teacher=fc.REVISION,
              runtime=fc.runtime(),origin=org,targets=read(meta)['arrays_float32_sha256'],arms=NAMES,
              starting_step=ORIGIN,steps_per_branch=252,boundaries=LAYOUT.boundaries,arm_cap_seconds=ARM_SECONDS,
              primary='aligned_minus_rotated',secondary=['aligned_minus_capped','capped_minus_replay'],
              bootstrap_seed=20261228,draws=20000,nominee='unchanged seed201',original_test_opened=False,
              scope='Post-parent validation only; repeated SST dev; no selection, new test or independent-evidence claim.')
    return spec,data,cfg,targets,plans


def verify_archive(folder,pin,archive,archive_pin,spec):
    path=folder/'protocol.json'
    check(sha256(ev.regular(path))==pin and path.read_bytes()==encoded(spec),'branch protocol mismatch')
    check(sha256(ev.regular(archive))==archive_pin,'branch package pin mismatch')
    with ZipFile(archive) as z:
        check(len(set(z.namelist()))==len(z.namelist()) and z.read('protocol.json')==encoded(spec),'branch archive')
        for n in SOURCES:check(z.read('confidence-v1/'+n)==(HERE/n).read_bytes(),'source archive mismatch')


def fit_branch(directory,ph,cfg,data,seed,arm,spec,targets,plan,run):
    parent=spec['origin'][str(seed)];binding=study.arm_binding(ph,seed,arm,parent['plan'])
    if (directory/'done.json').exists():return verify_branch(directory,binding,parent)
    directory.mkdir(exist_ok=True);start=run/'arms'/f'{seed}-replay'/'step-4830'
    check(sha256(start/'record.json')==parent['record'] and sha256(start/'state.pt')==parent['state'],'branch origin drift')
    used,_=study.accounted(directory/'clock',binding);check(used<ARM_SECONDS-2,'branch time exhausted')
    deadline=time.monotonic()+ARM_SECONDS-used-2
    with study.reserve(directory,binding,limit=60.):
        raw=torch.load(start/'state.pt',map_location='cpu',weights_only=True,mmap=True)
        model=RootEngine(cfg,seed,arm,raw['student'],raw['head'],targets[arm]);del raw
        check(model.start==parent['initial'] and digest(plan)==parent['plan'],'starting tensors or plan')
    model.deadline=deadline
    reference={int(k):v for k,v in parent['trace'].items()}
    study.fit_segments(directory,binding,model,data,plan,4,reference)
    return verify_branch(directory,binding,parent)


def verify_branch(d,binding,parent):
    record,traces=study.check_done(d,binding,parent['initial'],LAYOUT)
    check(traces=={int(k):v for k,v in parent['trace'].items()} and record['rng']==parent['final_rng'],'unpaired arm')
    check(record['charged_s']<=ARM_SECONDS and record['steps']==LAYOUT.total,'incomplete or over budget')
    return record


def validate_dirs(a):
    root=a.out.resolve();check(a.out.absolute()==root,'noncanonical branch directory')
    for p in [a.run,a.primary,a.cache,a.config.parent,HERE]:
        x=p.resolve();check(root!=x and x not in root.parents and root not in x.parents,'overlapping branch location')
    if a.out.exists():
        allowed={'.writer','protocol.json','arms','freeze.json'}
        check(all(p.name in allowed for p in a.out.iterdir()),'unknown files or prior scoring')
        if (a.out/'arms').exists():
            check(all(p.name in NAMES and p.is_dir() for p in (a.out/'arms').iterdir()),'unrecognized branch')


def execute(a):
    check((a.run/'freeze.json').is_file() and (a.primary/'receipt.json').is_file(),'original study not finished')
    validate_dirs(a)
    with fc.writer(a.run),fc.writer(a.out):
        validate_dirs(a)
        check(not (a.out/'freeze.json').exists(),'frozen; do not refit')
        if a.stage=='protocol':check(not (a.out/'protocol.json').exists() and not (a.out/'arms').exists(),'existing study')
        else:check(a.protocol_sha and a.package and a.package_sha and (a.out/'protocol.json').is_file(),'branch pins required')
        spec,data,cfg,targets,plans=verify_inputs(a)
        if a.stage=='protocol':
            bind(a.out/'protocol.json',spec);print('branch protocol',sha256(a.out/'protocol.json'));return
        verify_archive(a.out,a.protocol_sha,a.package,a.package_sha,spec)
        arms=a.out/'arms';arms.mkdir(exist_ok=True);done={}
        for i,(seed,v) in enumerate(ORDER):
            name=f'{seed}-{v}';d=arms/name
            if not (d/'done.json').exists():
                check(a.stage=='fit' and not any((arms/n).exists() for n in NAMES[i+1:]),'missing or reordered branch')
            done[name]=fit_branch(d,a.protocol_sha,cfg,data,seed,v,spec,targets,plans[seed],a.run)
        if a.stage=='freeze':
            check(set(done)==set(NAMES) and len(done)==9,'missing branch')
            bind(a.out/'freeze.json',dict(arms=done,protocol=a.protocol_sha,parent_freeze=a.freeze_sha,
                 parent_receipt=a.receipt_sha,original_test_opened=False,nominee='unchanged seed201'))
            print('branch freeze',sha256(a.out/'freeze.json'))


def common_parser():
    p=ArgumentParser()
    for k in ['run','primary','primary-audit','archive','cache','config','out']:p.add_argument('--'+k,type=Path,required=True)
    for k in ['freeze-sha','receipt-sha','audit-sha']:p.add_argument('--'+k,required=True)
    p.add_argument('--protocol-sha');p.add_argument('--package',type=Path);p.add_argument('--package-sha')
    return p


if __name__=='__main__':
    parser=common_parser();parser.add_argument('stage',choices=['protocol','fit','freeze'])
    args=parser.parse_args();fc.cpu(2);execute(args)
