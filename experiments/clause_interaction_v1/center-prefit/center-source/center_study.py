"""Separate one-shot parent-centering experiment. No optimizer, training or prior-model inference."""
from pathlib import Path
import argparse,json,time,shutil,os
from zipfile import ZipFile
import numpy as np
import torch
from safetensors.torch import save_file,load_file
import frozen_cache as fc
import evaluate_frozen as ev
import clause_data as cd
import clause_metrics as cm
import clause_run as cr
import center_math as geom
import center_metrics as paired
from frozen_cache import encoded,save_new,digest,sha256,read,check
from clause_data import pin
from cpu_sentiment.util import rss_mb

HERE=Path(__file__).resolve().parent
PRIOR={'protocol':'15fac3c773c01132a048ddd880e8c17944cdcc8de568df82835ac831a5fc80f4',
 'freeze':'6a8c87cb5c156b8316998b362a75cfac7c33bf49d29ce364cd975d2e7e69d592',
 'audit':'7ab14fe7588b8908aa7d0068f40ca15a6c9286df53eb03e74c4acbd918269832',
 'report':'9943329127b5725a6ed5d5425134703dacdb38ea3afaa095f8d44c2348d0d07d',
 'receipt':'e626cfe4c6a44eb0de69c6c6010383a5814f98ca72b788cb20460377d23fe05f'}
GEOM='f562a841f215c4f3d35831bafe6154ce648ba7c5f0deb510f29d4140a1c0e401'
DIST='2dc48010345418f489f3cf1d1751bd275d149a59a29aefdba6bb0958319ef83f'
SCREEN='21c75f111dca16ae0a0d107872da2ffef4985bb884b18c3534d79e35759f8a15'
FILES=('DESIGN.md','center_study.py','center_math.py','center_metrics.py','test_center.py')

def file(a,name):return a.parent/'arms'/cr.MODEL/'bundle/model.safetensors' if name=='parent' else a.prior/'arms'/name/'endpoint.safetensors'

def old(a):
    return {k:read(pin((a.prior if k in ('protocol','freeze') else a.prior/'dev')/(k+'.json'),v)) for k,v in PRIOR.items()}

def prepare(a):
    q=old(a);sp=q['protocol'];fr=q['freeze'];rc=q['receipt'];check(q['audit']['receipt']==PRIOR['receipt'] and q['audit']['report']==rc['report']==PRIOR['report'] and fr['protocol']==PRIOR['protocol'] and q['audit']['freeze']==PRIOR['freeze'],'prior links')
    check(set(fr['arms'])==set(sp['order'])==set(paired.OLD) and sp['steps']==284 and sp['anchor']==cr.MODEL=='old-l2sp-461' and q['audit']['checked']==4360 and all(q[k]['original_test_opened'] is False for k in ('protocol','freeze','report')),'prior study')
    s=read(pin(a.screen/'protocol.json',SCREEN));check(s['student_assets']['model.safetensors']==sp['parent_model'] and sp['screen']==SCREEN and s['roster']['reserved_digest']==sp['reserved_digest'],'synthetic provenance')
    for m in (cd,cm,cr):check(sha256(Path(m.__file__))==s['source'][Path(m.__file__).name],'screen source')
    lock=read(pin(a.cache/'lock.json',cd.LOCK));pin(a.cache/'manifest.json',cd.MANIFEST)
    import cpu_sentiment.repr_model as rm
    check({p.name:sha256(p) for p in Path(rm.__file__).parent.glob('*.py')}==lock['sources']['pr27_source'] and sha256(Path(fc.__file__))==lock['sources']['frozen_cache.py'],'execution base')
    check(sha256(Path(ev.__file__))==sp['evaluator'] and sha256(Path(ev.pa.__file__))==sp['metric_helper'],'evaluator')
    geometry=read(pin(a.geometry/'geometry.json',GEOM));dist=read(pin(a.geometry/'distances.json',DIST));check(dist['aggregate']==GEOM and geometry['pins']['freeze']==PRIOR['freeze'] and geometry['arm_order']==list(paired.OLD),'geometry')
    g=geometry['geometry']['284']['all'];check(geometry['terminal_rule']['eligible'] is True and g['differential_cos']>=.5 and g['fractions']['G']>=.25 and g['retained']>=.75,'measurement rule')
    pins={k:fr['arms'][k]['endpoint'] for k in paired.OLD};pins['parent']=sp['parent_model'];check(pins['parent']==geometry['pins']['parent'],'parent')
    for name,h in pins.items():pin(file(a,name),h)
    check(len(set(pins.values()))==5 and all(v['steps']==284 for v in fr['arms'].values()),'source identity')
    pin(a.parent/'report.json',sp['parent_report']);pin(a.parent/'dev'/cr.MODEL/'prediction.json',sp['parent_prediction']);pin(a.prior/'dev/marker.json',rc['marker'])
    for name,h in rc['caches'].items():pin(a.prior/'dev'/(name+'.json'),h)
    for name,h in rc['responses'].items():pin(a.prior/'dev'/(name+'.npy'),h)
    return dict(name='clause-parent-center-v1',parent=cr.MODEL,inputs=pins,source={k:sha256(HERE/k) for k in FILES},runtime=fc.runtime(),base='8300039993b851443c2954937e7c1fd6b98653f7',
      prior=PRIOR,screen=SCREEN,geometry=GEOM,distances=DIST,original_squared={str(seed):dist['distances_squared']['284']['all'][j] for seed,j in [(557,4),(563,9)]},
      parent_prediction=sp['parent_prediction'],parent_report=sp['parent_report'],arch=sp['arch'],step=284,scale=.5,seeds=list(paired.SEEDS),endpoints=list(paired.NEW),
      rows=sp['rows'],ordered_inputs=sp['ordered_inputs'],reserved_digest=sp['reserved_digest'],reserved_pairs=284,build_cap_s=120,score_cap_s=180,
      contrasts=[x+'_minus_'+y for x,y in paired.COMPARISONS],primary='plus_minus_parent',draws=paired.DRAWS,rng=paired.RNG,original_test_opened=False,nominee='unchanged seed201',
      scope='Reused binary SST development and synthetic diagnostics only. Two shuffles of one trained parent; prior results known.')


def package(a,spec):
    check(a.pin and a.archive and a.archive_sha,'archive pins');check(pin(a.out/'protocol.json',a.pin).read_bytes()==encoded(spec),'lock drift')
    with ZipFile(pin(a.archive,a.archive_sha)) as z:
        check(len(set(z.namelist()))==len(z.namelist()) and z.read('protocol.json')==encoded(spec),'archive')
        for k in FILES:check(z.read('center-source/'+k)==(HERE/k).read_bytes(),'source')

def build(a,spec):
    t=time.monotonic();c=time.process_time();d=a.out/'arms';check(not any((a.out/k).exists() for k in ('arms','freeze.json','dev')),'no repeat')
    check(shutil.disk_usage(a.out).free>1_200_000_000,'storage');d.mkdir()
    def load(k):return load_file(str(pin(file(a,k),spec['inputs'][k])))
    parent=load('parent');ev.WordPieceTransformer(**spec['arch']).load_state_dict(parent,strict=True);models={};geometry={}
    for seed in paired.SEEDS:
        k=str(seed);true=load(k+'-true');null=load(k+'-null');plus,minus=geom.construct(parent,true,null)
        for name,z in [(k+'-plus',plus),(k+'-minus',minus)]:
            f=d/(name+'.safetensors');check(not f.exists(),'output exists');save_file(z,str(f));models[name]=sha256(f)
        del plus,minus
        plus,minus=[load_file(str(d/(k+'-'+arm+'.safetensors'))) for arm in ('plus','minus')]
        g=geom.independent(parent,true,null,plus,minus,spec['original_squared'][k]);check(g['coordinates']==1797122 and g['token_coordinates']==7813632,'tensors');geometry[k]=g
        print('verified pair',k,'coordinates',g['coordinates'],'max difference residual',g['contrast_max_error'],flush=True);del true,null,plus,minus
    check(len(set(models.values())|set(spec['inputs'].values()))==9 and set(models)==set(paired.NEW),'collision')
    wall=time.monotonic()-t;check(wall<=spec['build_cap_s'],'time limit');frozen=dict(protocol=a.pin,models=models,geometry=geometry,wall_s=wall,cpu_s=time.process_time()-c,peak_mib=rss_mb(),nominee=spec['nominee'],original_test_opened=False)
    save_new(a.out/'freeze.json',encoded(frozen));print('joint freeze',sha256(a.out/'freeze.json'))

def frozen(a,spec):
    check(a.freeze,'require joint freeze');f=read(pin(a.out/'freeze.json',a.freeze));names=set(paired.NEW)
    check(f['protocol']==a.pin and not f['original_test_opened'] and set(f['models'])==names and len(set(f['models'].values()))==4 and f['wall_s']<=spec['build_cap_s'],'frozen set')
    d=a.out/'arms';check({p.name for p in d.iterdir()}=={k+'.safetensors' for k in names},'model inventory')
    for k,h in f['models'].items():pin(d/(k+'.safetensors'),h)
    return f

def reserve(a,spec):
    root=a.cache/'base';m=read(pin(a.cache/'manifest.json',cd.MANIFEST));rec=read(pin(root/'record.json',m['base']))
    def array(k):return np.load(pin(root/(k+'.npy'),rec['arrays'][k]),mmap_mode='r',allow_pickle=False)
    rows=array('root_ix');x=array('tokens');n=array('lengths');y=array('gold');pairs,_=cd.make_pairs((int(i),x[i,:n[i]].tolist(),int(y[i])) for i in rows)
    seq=[s for p in pairs[:cd.HOLD] for s in cd.stimuli(p[3],p[4])];check(len(seq)==1136 and digest(seq)==spec['reserved_digest'],'synthetic inputs');return seq

def prior_entries(a,spec,y):
    q=old(a);d=a.prior/'dev';rc=q['receipt'];marker=read(pin(d/'marker.json',rc['marker']));check(marker['ordered_inputs']==spec['ordered_inputs'] and marker['rows']==spec['rows'] and marker['reserved']==spec['reserved_digest'],'prior marker')
    base=read(pin(a.parent/'dev'/cr.MODEL/'prediction.json',spec['parent_prediction']));ref=read(pin(a.parent/'report.json',spec['parent_report']))['results'][cr.MODEL];check({k:x for k,x in base.items() if k!='predictions'}==ref and base['dev_rows_sha256']==spec['rows'] and ref['model_sha256']==spec['inputs']['parent'],'parent cache');data={'parent':base}
    for k in paired.OLD:
        v=read(pin(d/(k+'.json'),rc['caches'][k]));ev.verify_cache(v,k,spec['inputs'][k],y,rc['marker']);data[k]=v
    for k,m in data.items():
        hits=int((paired.bits(m['predictions'],len(y))==np.array(y)).sum());check(q['report']['endpoints'][k]==dict(n=len(y),correct=hits,accuracy=hits/len(y),cross_entropy=m['cross_entropy']),'prior summary')
    syn={}
    for k,h in rc['responses'].items():
        z=np.load(pin(d/(k+'.npy'),h),allow_pickle=False);check(z.shape==(284,4,2) and z.dtype==np.float32 and np.isfinite(z).all(),'prior responses');syn[k]=z
    for k in data:check(cm.results(syn['teacher'],syn[k])==q['report']['diagnostic'][k],'prior arithmetic')
    return data,syn

def evaluate(a,spec):
    d=a.out/'dev';fr=frozen(a,spec);score=a.stage=='score'
    if score:check(not d.exists(),'do not repeat scoring')
    else:check(a.stage=='audit' and a.receipt and not (d/'audit.json').exists(),'audit conditions')
    tic=time.monotonic();c=time.process_time();seq,keys,y=ev.inputs(a.sst,a.teacher);check(ev.ROWS==spec['rows'] and digest(seq)==spec['ordered_inputs'] and len(y)==872,'development identity')
    probe=reserve(a,spec);data,syn=prior_entries(a,spec,y);marker=dict(protocol=a.pin,freeze=a.freeze,previous=PRIOR['receipt'],rows=spec['rows'],ordered_inputs=spec['ordered_inputs'],reserved=spec['reserved_digest'],original_test_opened=False)
    if score:
        d.mkdir();save_new(d/'marker.json',encoded(marker));mh=sha256(d/'marker.json');caches={};responses={};limit=tic+spec['score_cap_s']
        for k in paired.NEW:
            hp=fr['models'][k];p=pin(a.out/'arms'/(k+'.safetensors'),hp);m=ev.WordPieceTransformer(**spec['arch']);m.load_state_dict(load_file(str(p)),strict=True);m.eval().requires_grad_(False)
            z=cr.infer(probe,m,'student',limit);syn[k]=z;f=d/(k+'.npy')
            with f.open('xb') as stream:np.save(stream,z,allow_pickle=False)
            responses[k]=sha256(f);v=ev.cache_record(k,hp,ev.predict(m,seq),y,mh);ev.verify_cache(v,k,hp,y,mh);data[k]=v
            save_new(d/(k+'.json'),encoded(v));caches[k]=sha256(d/(k+'.json'));del m;check(time.monotonic()<=limit,'score cap')
        diag={k:cm.results(syn['teacher'],syn[k]) for k in paired.ALL};r=paired.scores(keys,y,data,diag)
        r.update(protocol=a.pin,freeze=a.freeze,previous=PRIOR['report'],original_test_opened=False,scope=spec['scope'],nominee=spec['nominee'],cpu_s=time.process_time()-c,wall_s=time.monotonic()-tic)
        check(r['wall_s']<=spec['score_cap_s'],'score cap');save_new(d/'report.json',encoded(r));save_new(d/'receipt.json',encoded(dict(marker=mh,report=sha256(d/'report.json'),caches=caches,responses=responses)));print('receipt',sha256(d/'receipt.json'));return
    rc=read(pin(d/'receipt.json',a.receipt));r=read(pin(d/'report.json',rc['report']));check(read(pin(d/'marker.json',rc['marker']))==marker and r['protocol']==a.pin and r['freeze']==a.freeze and r['previous']==PRIOR['report'],'report')
    check(set(rc['caches'])==set(rc['responses'])==set(paired.NEW),'new inventory')
    for k in paired.NEW:
        v=read(pin(d/(k+'.json'),rc['caches'][k]));check(v['name']==k and v['endpoint']==fr['models'][k] and v['marker']==rc['marker'] and v['rows']==spec['rows'],'prediction');data[k]=v
        z=np.load(pin(d/(k+'.npy'),rc['responses'][k]),allow_pickle=False);check(z.dtype==np.float32 and z.shape==(284,4,2) and np.isfinite(z).all(),'responses');syn[k]=z
    audit=paired.audit(keys,y,data,r);checks={k:cm.audit(syn['teacher'],syn[k],r['diagnostic'][k]) for k in paired.ALL}
    audit.update(freeze=a.freeze,protocol=a.pin,report=rc['report'],receipt=a.receipt,synthetic=checks,new_vectors=4544,reused_vectors=6816)
    save_new(d/'audit.json',encoded(audit));print('audit',sha256(d/'audit.json'))

def execute(a):
    x=a.out.resolve();check(a.out.absolute()==x,'output path')
    for p in [a.cache,a.screen,a.prior,a.parent,a.teacher,a.sst,a.geometry,HERE]:
        q=p.resolve();check(x!=q and x not in q.parents and q not in x.parents,'overlap')
    if a.stage=='lock':check(not x.exists(),'lock exists')
    else:check((x/'protocol.json').is_file(),'lock required')
    with fc.writer(a.out):
        spec=prepare(a)
        if a.stage=='lock':save_new(x/'protocol.json',encoded(spec));print('protocol',sha256(x/'protocol.json'));return
        package(a,spec)
        if a.stage=='build':build(a,spec)
        else:evaluate(a,spec)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=('lock','build','score','audit'))
    for k in ('cache','parent','teacher','sst','screen','prior','geometry','out','archive'):p.add_argument('--'+k,type=Path,required=k!='archive')
    for k in ('pin','archive-sha','receipt','freeze'):p.add_argument('--'+k)
    a=p.parse_args();fc.cpu(2);execute(a)
