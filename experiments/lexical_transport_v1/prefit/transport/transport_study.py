"""Single writer. Protocol, train-only construction with independent reconstruction, all-eight freeze, score and audit."""
import argparse,hashlib,math,os,shutil,time
from pathlib import Path
from zipfile import ZipFile
import numpy as np
import torch
from safetensors.torch import load_file, save_file
import paired_transport as pair
import directions as g
import evaluate_frozen as ev
import frozen_cache as fc
from frozen_cache import check,digest,read,sha256,encoded,save_new
HERE=Path(__file__).resolve().parent
PARENT='cf19e88b8bddef919e9cbb70838b33e93ea5e7a064074f1a906d35d61b7a303b'
REPORT='6850f66248e53ead27c069faef0510b8f5cf836fe0cfc9efb1f6a54af65373bc'
MARK='2df46c5d5cc879fab519c50e3b4702e606c4156b0566196aa3b308df1f4c841e'
TOK='37f0ba260ddf9de6945fa76fa6c4bf1298a2783ce1d751c0ae670985f36ad4a8'
READOUT='2c9992278ecf50838f034327806b11e006e2584587e811677f92b6c265f3d584'
CODE=('DESIGN.md','directions.py','transport_study.py','paired_transport.py','test_transport.py','readout.json')
ARCH=dict(vocab_size=30522,width=256,layers=3,heads=4,max_len=64,dropout=.12)
KEY='tokens.weight'


def prior_path(a,k):return a.parent/'arms'/k/'bundle'/'model.safetensors'
def pred_path(a,k):return a.parent/'dev'/k/'prediction.json'

def check_controls(a):
    f=read(g.pinned(a.parent/'freeze.json',PARENT));r=read(g.pinned(a.parent/'report.json',REPORT));m=read(g.pinned(a.parent/'dev-opened.json',MARK))
    check(m['freeze_sha256']==r['freeze_sha256']==PARENT and m['dev_rows_sha256']==ev.ROWS and all(i['original_test_opened'] is False for i in (m,r,f)),'parent identities')
    orig={}
    for k in pair.BASES:
        v,=[x for x in f['arms'] if x['arm']+'-'+str(x['seed'])==k];h=v['bundle_sha256'];p=prior_path(a,k)
        for name in ('model.json','model.safetensors','vocab.txt'):g.pinned(p.parent/name,h[name])
        config=read(p.parent/'model.json');check(config['arch']==ARCH and config['kind']=='wordpiece_repr_v1' and config['research']['reference_sha256']=='48098cd2ef048d74265b76009ab8112f480c9df9bf6ba7f56dfd57ebd048207a','lineage')
        ep=r['results'][k];check(ep['model_sha256']==h['model.safetensors'] and ep['dev_rows_sha256']==ev.ROWS and ep['n']==872,'parent endpoint')
        old=pred_path(a,k);ph=sha256(ev.regular(old));check(ph==ev.regular(old.parent/'sha256.txt').read_text().strip(),'historical receipt')
        orig[k]=dict(model=h['model.safetensors'],config=h['model.json'],prediction=ph)
    return orig


def protocol(a):
    check(sha256(Path(ev.__file__))=='04eb318d0c8535d643280fe0f773fd07ba31dcf6c1ccf3cbf775b56cec7ccb9a','evaluator revision')
    cfg=read(g.pinned(a.cache/'lock.json','a8fa2f4cd5b30a852e9576d0392b0498b1bbd1b7adedb007cc2a727be8457b3d'))
    import cpu_sentiment.repr_model as cm
    src=Path(cm.__file__).parent;check({p.name:sha256(p) for p in src.glob('*.py')}==cfg['sources']['pr27_source'],'PR27')
    parent=read(g.pinned(a.fresh/'protocol.json',ev.PROTOCOL));fresh=Path(fc.__file__).parent
    check(all(sha256(ev.regular(fresh/k))==v for k,v in parent['source'].items()),'parent source')
    check(sha256(ev.regular(a.teacher))==g.TEACHER and sha256(ev.regular(a.cache/'manifest.json'))==g.MANIFEST,'train data')
    g.pinned(HERE/'readout.json',READOUT)
    return dict(name='sst-lexical-transport-v1',parent=PARENT,parent_report=REPORT,parent_marker=MARK,parent_protocol=ev.PROTOCOL,prior=check_controls(a),
                teacher=g.TEACHER,cache=g.MANIFEST,root_count=6047,readout=READOUT,alpha=g.ALPHA,divisor=g.DIVISOR,first_id=g.START,
                architecture=ARCH,trained_parameter=KEY,source={n:sha256(HERE/n) for n in CODE},runtime=fc.runtime(),evaluator=sha256(Path(ev.__file__)),
                controls=list(pair.BASES),endpoints=list(pair.NEW),ordered_rows=ev.ROWS,input_digest=TOK,draws=pair.DRAWS,rng=pair.RNG,
                contrasts=[x+'_minus_'+y for x,y in pair.CONTRASTS],primary='full_minus_base',scope='Reused development; four correlated descendants of seed201.',
                original_test_opened=False,nominee='unchanged seed201',fit_cap_s=360)


def package(a,spec):
    check(a.pin and a.archive and a.archive_sha,'pins required');g.pinned(a.out/'protocol.json',a.pin);check((a.out/'protocol.json').read_bytes()==encoded(spec),'protocol changed')
    with ZipFile(g.pinned(a.archive,a.archive_sha)) as z:
        check(len(z.namelist())==len(set(z.namelist())) and z.read('protocol.json')==encoded(spec),'archive lock')
        for n in CODE:check(z.read('transport/'+n)==(HERE/n).read_bytes(),'locked files')


def verify_tensors(src,dst,desired):
    check(set(src)==set(dst) and KEY in src,'inventory')
    for name,val in src.items():
        t=dst[name];check(t.shape==val.shape and t.dtype==val.dtype==torch.float32 and torch.isfinite(t).all(),'layout')
        if name!=KEY:check(torch.equal(val,t),'changed non-lexical tensor')
    check(torch.equal(dst[KEY][:104],src[KEY][:104]) and not torch.equal(dst[KEY],src[KEY]) and np.array_equal(dst[KEY].numpy(),desired),'embedding identity')


def fit(a,spec):
    tic=time.monotonic();cpu=time.process_time();root=a.out/'arms';check(not root.exists() and not (a.out/'freeze.json').exists() and not (a.out/'dev').exists(),'refuse repeated construction')
    check(shutil.disk_usage(a.out).free>2_100_000_000,'insufficient disk');root.mkdir();X,y=g.root_design(a.cache);teacher={}
    for mode,table in g.teacher_views(a.teacher,a.cache).items():
        _,z,reg=g.direction(table,X,y);_,z2,_=g.direction(table,X,y,True);teacher[mode]=(z,z2,reg)
    del table;models={}
    for base in pair.BASES:
        p=g.pinned(prior_path(a,base),spec['prior'][base]['model']);old=load_file(str(p));ev.WordPieceTransformer(**ARCH).load_state_dict(old,strict=True)
        raw=old[KEY].numpy();beta,u,sreg=g.direction(raw,X,y);b2,u2,_=g.direction(raw,X,y,True)
        for mode in ('leading','full'):
            name=base+'-'+mode;path=root/(name+'.safetensors');check(not path.exists(),'duplicate endpoint')
            t,t2,treg=teacher[mode];new,measure=g.move(raw,beta,u,t);err=g.cross_check(raw,new,b2,t2,u2)
            check(measure['rows_changed']>0,'zero change');bundle=dict(old);bundle[KEY]=torch.from_numpy(new)
            save_file(bundle,str(path));loaded=load_file(str(path));verify_tensors(old,loaded,new)
            models[name]=dict(parent=base,view=mode,origin=spec['prior'][base]['model'],endpoint=sha256(path),student_penalty=sreg,teacher_penalty=treg,geometry=measure,svd_max_abs_error=err)
            save_new(root/(name+'.json'),encoded(models[name]));print('verified',name,models[name]['endpoint'],'SVD max error',err,flush=True)
            del bundle,loaded,new;check(time.monotonic()-tic<spec['fit_cap_s'],'construction cap')
        del old,raw
    check(len({t['endpoint'] for t in models.values()})==len(models)==len(pair.NEW)==8,'duplicate models')
    frozen=dict(protocol=a.pin,parent=PARENT,models=models,original_test_opened=False,nominee='unchanged seed201',fit_wall_s=time.monotonic()-tic,fit_cpu_s=time.process_time()-cpu,peak_mib=ev.rss_mb())
    check(frozen['fit_wall_s']<=spec['fit_cap_s'],'construction cap');save_new(a.out/'freeze.json',encoded(frozen));print('freeze',sha256(a.out/'freeze.json'))


def frozen(a,spec):
    check(a.freeze,'joint freeze required');f=read(g.pinned(a.out/'freeze.json',a.freeze));arms=a.out/'arms'
    check(f['parent']==PARENT and f['protocol']==a.pin and f['original_test_opened'] is False and 0<f['fit_wall_s']<=spec['fit_cap_s'] and set(f['models'])==set(pair.NEW),'frozen scope')
    check({p.name for p in arms.iterdir()}=={k+s for k in pair.NEW for s in ('.json','.safetensors')},'model inventory')
    for k,v in f['models'].items():
        check(k==v['parent']+'-'+v['view'] and v['origin']==spec['prior'][v['parent']]['model'] and read(arms/(k+'.json'))==v,'frozen reference')
        g.pinned(arms/(k+'.safetensors'),v['endpoint'])
    return f


def controls(a,spec,y):
    out={};r=read(g.pinned(a.parent/'report.json',REPORT))
    for name in pair.BASES:
        v=read(g.pinned(pred_path(a,name),spec['prior'][name]['prediction']));p=pair.binary(v['predictions'],len(y));hit=int(np.sum(p==np.array(y)))
        check({k:x for k,x in v.items() if k!='predictions'}==r['results'][name] and v['correct']==hit and v['accuracy']==hit/len(y),'control counts');out[name+'-base']=v
    return out


def evaluate(a,spec):
    tic=time.monotonic();cpu=time.process_time();dest=a.out/'dev';fr=frozen(a,spec)
    if a.stage=='score':check(not dest.exists(),'refuse repeated score')
    else:check(a.stage=='audit' and not (dest/'audit.json').exists() and a.receipt,'receipt required')
    seq,keys,y=ev.inputs(a.sst,a.tokenizer);check(digest(seq)==TOK and len(y)==872,'input drift');values=controls(a,spec,y)
    marker=dict(protocol=a.pin,freeze=a.freeze,prior=REPORT,input_digest=TOK,rows=ev.ROWS,original_test_opened=False,scoring='original reused development only')
    if a.stage=='score':
        dest.mkdir();save_new(dest/'marker.json',encoded(marker));mh=sha256(dest/'marker.json');cache={}
        for name in pair.NEW:
            h=fr['models'][name]['endpoint'];p=g.pinned(a.out/'arms'/(name+'.safetensors'),h);model=ev.WordPieceTransformer(**ARCH);model.load_state_dict(load_file(str(p)),strict=True)
            z=ev.predict(model,seq);entry=ev.cache_record(name,h,z,y,mh);ev.verify_cache(entry,name,h,y,mh);values[name]=entry
            path=dest/(name+'.json');save_new(path,encoded(entry));cache[name]=sha256(path);del model,z
        report=pair.effects(keys,y,values);report.update(protocol=a.pin,freeze=a.freeze,parent_report=REPORT,wall_s=time.monotonic()-tic,cpu_s=time.process_time()-cpu)
        save_new(dest/'report.json',encoded(report));save_new(dest/'receipt.json',encoded(dict(marker=mh,caches=cache,report=sha256(dest/'report.json'))));print('receipt',sha256(dest/'receipt.json'));return
    rc=read(g.pinned(dest/'receipt.json',a.receipt));check(read(g.pinned(dest/'marker.json',rc['marker']))==marker and set(rc['caches'])==set(pair.NEW),'marker or caches')
    report=read(g.pinned(dest/'report.json',rc['report']));check(report['freeze']==a.freeze and report['protocol']==a.pin and report['parent_report']==REPORT,'report pin')
    for k in pair.NEW:
        v=read(g.pinned(dest/(k+'.json'),rc['caches'][k]));check(v['endpoint']==fr['models'][k]['endpoint'] and v['name']==k and v['marker']==rc['marker'] and v['rows']==ev.ROWS,'cache identity');values[k]=v
    result=pair.arithmetic(keys,y,values,report);result.update(receipt=a.receipt,report=rc['report'],freeze=a.freeze,protocol=a.pin);save_new(dest/'audit.json',encoded(result));print('audit',sha256(dest/'audit.json'))


def execute(a):
    path=a.out.resolve();check(path==a.out.absolute(),'output location')
    for p in [a.parent,a.cache,a.teacher.parent,a.fresh,HERE,a.sst,a.tokenizer]:
        if p is None:continue
        x=p.resolve();check(path!=x and path not in x.parents and x not in path.parents,'overlapping output')
    if a.stage=='lock':check(not a.out.exists(),'existing lock')
    else:check((a.out/'protocol.json').is_file(),'protocol required')
    with fc.writer(a.out):
        spec=protocol(a)
        if a.stage=='lock':save_new(a.out/'protocol.json',encoded(spec));print('protocol',sha256(a.out/'protocol.json'));return
        package(a,spec)
        if a.stage=='fit':fit(a,spec)
        else:evaluate(a,spec)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['lock','fit','score','audit'])
    for k in ('parent','cache','teacher','fresh','out','archive','sst','tokenizer'):p.add_argument('--'+k,type=Path,required=k in ('parent','cache','teacher','fresh','out'))
    for k in ('pin','archive-sha','freeze','receipt'):p.add_argument('--'+k)
    a=p.parse_args();fc.cpu(2);execute(a)
