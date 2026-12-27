"""Only novel matched synthetic train-side inputs can reach a forward call."""
import time,argparse,math,shutil
from pathlib import Path
import torch,numpy as np
from safetensors.torch import load_file
import frozen_cache as fc
from frozen_cache import check,read,sha256,encoded,save_new,digest
from cpu_sentiment.kd_cache import ASSETS,REVISION,load_teacher,verify_assets
from cpu_sentiment.repr_model import WordPieceTransformer
from cpu_sentiment.model import batchize
from cpu_sentiment.util import rss_mb
from clause_data import pin,build
from clause_metrics import results,audit
HERE=Path(__file__).resolve().parent
PARENT='cf19e88b8bddef919e9cbb70838b33e93ea5e7a064074f1a906d35d61b7a303b'
MODEL='old-l2sp-461'
FILES=('DESIGN.md','clause_data.py','clause_run.py','clause_metrics.py','test_clause.py')

def origin(a):
    fr=read(pin(a.parent/'freeze.json',PARENT));rec,=[v for v in fr['arms'] if v['arm']+'-'+str(v['seed'])==MODEL];d=a.parent/'arms'/MODEL/'bundle'
    for n,h in rec['bundle_sha256'].items():pin(d/n,h)
    m=read(d/'model.json');check(m['kind']=='wordpiece_repr_v1' and m['research']['arm']=='old-l2sp' and m['research']['seed']==461 and rec['bundle_sha256']['vocab.txt']==ASSETS['vocab.txt'],'control model')
    return d,m['arch'],rec['bundle_sha256']

def prepare(a):
    import cpu_sentiment.repr_model as rm
    verify_assets(a.teacher);d,arch,refs=origin(a);seq,targets=build(a);check(len(seq)==4532 and digest(seq)==targets['training_digest'],'training rows')
    check(targets['training_digest']=='2d3d324b62a253e2cab7d1be48c49cf6b4593a4866df4de876bac868a7a11cb4' and targets['reserved_digest']=='92d46e3950512b682601edc55a692f771161c7822a8548117b96105894aaad52','roster drift')
    code=read(a.cache/'lock.json')['sources'];check({x.name:sha256(x) for x in Path(rm.__file__).parent.glob('*.py')}==code['pr27_source'] and sha256(Path(fc.__file__))==code['frozen_cache.py'],'dependencies')
    return seq,dict(name='clause-interaction-screen-v1',student=MODEL,parent=PARENT,student_assets=refs,arch=arch,teacher_revision=REVISION,teacher_assets=ASSETS,
        source={k:sha256(HERE/k) for k in FILES},runtime=fc.runtime(),roster=targets,batch=32,cap_s=450,temperature=2.5,original_test_opened=False,nominee='unchanged seed201',
        criteria=dict(teacher_mean=.10,teacher_positive=.70,headroom=.05),scope='Artificial training combinations; no human labels on new examples; no SST dev scores or evaluation file inference.')

@torch.inference_mode()
def infer(seq,model,mode,deadline):
    check(mode in ('teacher','student') and not model.training and not any(p.requires_grad for p in model.parameters()),'model mode')
    order=sorted(range(len(seq)),key=lambda j:len(seq[j]));out=torch.full((len(seq),2),float('nan'));check(len(seq)%4==0,'four matched rows')
    for i in range(0,len(order),32):
        check(time.monotonic()<deadline,'budget');ix=order[i:i+32];ids,mask=batchize([seq[j] for j in ix]);z=model(input_ids=ids,attention_mask=mask.long()).logits if mode=='teacher' else model(ids,mask)
        check(z.shape==(len(ix),2) and z.dtype==torch.float32 and torch.isfinite(z).all(),'response');out[ix]=z
        if (i+32)%1024==0:print(mode,'scored',i+32,flush=True)
    check(torch.isfinite(out).all(),'missing response');return out.reshape(-1,4,2).numpy()

def screen(a,spec,seq):
    d=a.out/'private';check(not d.exists() and not (a.out/'receipt.json').exists() and not (a.out/'audit.json').exists(),'no repeat')
    check(len(seq)==4*spec['roster']['training_pairs'] and digest(seq)==spec['roster']['training_digest'],'roster');d.mkdir();t0=time.monotonic();c0=time.process_time();limit=t0+spec['cap_s']
    save_new(d/'started.json',encoded(dict(protocol=a.pin,inputs=spec['roster']['training_digest'],count=len(seq))))
    z={};durations={};hs={}
    for tag in ('teacher','student'):
        start=time.monotonic()
        if tag=='teacher':model,_=load_teacher(a.teacher)
        else:
            path,arch,_=origin(a);model=WordPieceTransformer(**arch);model.load_state_dict(load_file(str(path/'model.safetensors')),strict=True);model.eval().requires_grad_(False)
        z[tag]=infer(seq,model,tag,limit);del model
        file=d/(tag+'.npy')
        with file.open('xb') as f:np.save(f,z[tag],allow_pickle=False)
        hs[tag]=sha256(file);durations[tag]=time.monotonic()-start;print('stored',tag,len(seq),'vectors',round(durations[tag],3),'s',flush=True)
    summary=results(z['teacher'],z['student']);wall=time.monotonic()-t0;check(wall<=spec['cap_s'],'budget')
    report=dict(protocol=a.pin,summary=summary,wall_s=wall,cpu_s=time.process_time()-c0,elapsed_by_model=durations,peak_mib=rss_mb(),reserved_scored=0,original_test_opened=False)
    save_new(a.out/'report.json',encoded(report));save_new(a.out/'receipt.json',encoded(dict(protocol=a.pin,marker=sha256(d/'started.json'),report=sha256(a.out/'report.json'),arrays=hs)))
    print('stored receipt',sha256(a.out/'receipt.json'))

def validate(a,spec):
    check(a.receipt and not (a.out/'audit.json').exists(),'need receipt or already audited');d=a.out/'private';rc=read(pin(a.out/'receipt.json',a.receipt));r=read(pin(a.out/'report.json',rc['report']));m=read(pin(d/'started.json',rc['marker']))
    check(r['protocol']==rc['protocol']==m['protocol']==a.pin and m['inputs']==spec['roster']['training_digest'] and m['count']==4532 and r['reserved_scored']==0 and r['original_test_opened'] is False,'identity')
    z=[np.load(pin(d/(t+'.npy'),rc['arrays'][t]),allow_pickle=False) for t in ('teacher','student')];check(all(x.shape==(1133,4,2) and x.dtype==np.float32 and np.isfinite(x).all() for x in z),'arrays')
    q=audit(*z,r['summary']);q.update(receipt=a.receipt,report=rc['report'],protocol=a.pin);save_new(a.out/'audit.json',encoded(q));print('audited',sha256(a.out/'audit.json'))

def main(a):
    check(a.out.resolve()==a.out.absolute(),'output alias');x=a.out.resolve()
    for p in (a.cache,a.parent,a.teacher,a.sst,HERE):
        f=p.resolve();check(x!=f and f not in x.parents and x not in f.parents,'overlap')
    if a.stage=='lock':check(not a.out.exists(),'existing lock')
    else:check((a.out/'protocol.json').is_file() and a.pin,'lock needed')
    with fc.writer(a.out):
        seq,spec=prepare(a);file=a.out/'protocol.json'
        if a.stage=='lock':save_new(file,encoded(spec));print('protocol',sha256(file));return
        check(pin(file,a.pin).read_bytes()==encoded(spec),'spec mismatch')
        if a.stage=='screen':screen(a,spec,seq)
        elif a.stage=='audit':validate(a,spec)
        else:raise ValueError('stage')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['lock','screen','audit']);p.add_argument('--pin');p.add_argument('--receipt')
    for k in ('cache','parent','teacher','sst','out'):p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args();fc.cpu(2);main(a)
