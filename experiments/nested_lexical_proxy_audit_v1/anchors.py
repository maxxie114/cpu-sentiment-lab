"""Only public records here. No model, dataset or inference imports."""
import hashlib,json,math
from pathlib import Path
ROOT=Path(__file__).resolve().parent
PLAN='b189a22069389edeb67a75c3d042e8494564dadaa572997997c6e59c32e03b1f'
BASE='8300039993b851443c2954937e7c1fd6b98653f7'
PRIOR='0473f604b89b8972b08ddff0a65a468be4aefcdd027ef8e3f7f077d6062741fe'
MANIFEST='c91b02b08f41fad26327bc4293764f7fddb6d313b93cef4c0b67bb304fea0d5a'
ASSIGN='e10a2db85533e47961340da8d7ff4c0e933a70afe58c77c416b04e1bc94c8488'
PINS={
 'lexical':dict(protocol='fcfa8483d10b61a1a5f4c8441092a66e14759283421f2ecf26b3860d14ac50ba',audit='b656b81f93c838c978d88b00e6e8c0583cdfead72a765fc675a7126e50cefcad',freeze='3c40e6d4ed1a2b565f81e28b617675e5b4d5783eb117bc6f632cc241b146ccfc',report='8f6685e484272344b9611c01e0f5d579674b5bbb4500e302bdeefff03c11e3e3'),
 'students':dict(protocol='bc9a2cf4ea53541438ac6e68b215b675f31bb201618dc1bd537a4cc33b2cc89f',audit='35c3e4ee44fdac4a5e299acbb1c041b8ebf5f72f1d0b6de75f7420d416b524f9',freeze='fb9475b4da08dc02851858b1604bdd59930086545aadff81c4015857ade9f5f6',report='fc761152d7ef6cdc0f7f84c9cb181fcd545fe83d4326dbecc40d8a0b243593c7')}
FOLDS=('1','2','3','4');SEEDS=('601','607');VIEWS=('ratio','plain');METHODS=('aligned','rotated','uniform');CONTROLS=METHODS[1:];TESTS=(*VIEWS,'specificity');SIZES=dict(zip(FOLDS,(1244,1205,1209,1214)))

def need(ok,why):
    if not ok:raise ValueError(why)

def enc(obj):return (json.dumps(obj,sort_keys=True,indent=2,allow_nan=False)+'\n').encode()
def h(f):
    need(f.is_file() and f.resolve()==f.absolute(),'expected regular file: '+f.name);d=hashlib.sha256()
    with f.open('rb') as z:
        for part in iter(lambda:z.read(131072),b''):d.update(part)
    return d.hexdigest()

def pin(f,t):need(h(f)==t,'hash mismatch: '+f.name);return f
def load(f,t):return json.loads(pin(f,t).read_bytes())
def near(x,y,tol=1e-11):return math.isclose(x,y,rel_tol=tol,abs_tol=tol)
def name(k,seed,m):return '-'.join([k,seed,m])

def chain(path,kind,public=False):
    need(kind in PINS,'lineage');lex=(kind=='lexical');ref=PINS[kind];d=path/('evidence' if public else ('analysis' if lex else 'scores'))
    root=d if public else path
    s=load(path/'protocol.json',ref['protocol']);fr=load(root/'freeze.json',ref['freeze']);a=load(d/'audit.json',ref['audit']);rc=load(d/'receipt.json',a['receipt']);q=load(d/'report.json',ref['report']);m=load(d/'marker.json',rc['marker'])
    need(a['protocol']==fr['protocol']==m['protocol']==ref['protocol'] and a['freeze']==m['freeze']==ref['freeze'] and rc['report']==ref['report'] and s['base']==BASE,'prior lineage')
    need(all(x['original_test_opened'] is False and x['original_dev_opened'] is False for x in (s,m)),'prior scope')
    if lex:
        need(s['manifest']==MANIFEST and s['prior']==PRIOR and s['views']==list(VIEWS) and s['teacher_outputs'] is False and s['penalty']==.25 and len(fr['fits'])==9,'lexical setup')
    else:
        need(s['lexical']==PINS['lexical']['protocol'] and s['sparse']==PRIOR and s['seeds']==[601,607] and s['pretrained_teacher'] is False and s['lexical_supervision'] is True,'student setup')
        need(q['protocol']==ref['protocol'] and q['freeze']==ref['freeze'] and q['targets']==m['targets']==a['targets']==fr['targets'] and q['pilot_included'] is False and m['pilot_included'] is False and a['roots']==4872 and a['decisions']==29232,'replication scope')
        inventory={name(k,z,b) for k in FOLDS for z in SEEDS for b in METHODS}
        need(set(rc['caches'])==set(fr['models'])==set(s['order'])==inventory and len(set(rc['caches'].values()))==24 and set(s['folds'])==set(m['indices'])==set(q['folds'])==set(FOLDS),'student inventory')
    return dict(s=s,fr=fr,a=a,rc=rc,m=m,q=q)

def same_cohort(lex,net,k):
    need(k in FOLDS,'exclude pilot');z=net['s']['folds'][k];old=lex['s']['folds'][int(k)];m=old['methods'];n=SIZES[k];tag=m['purged']['fit_hash'];key=z['query_hash'];checkfold=int(k)
    need(z['fold']==old['fold']==checkfold and z['queries']==old['n']==net['q']['folds'][k]['roots']==n and net['m']['indices'][k]==key==old['indices'],'ordered cohort')
    need(tag==z['fit_hash']!=m['matched_block']['fit_hash'] and z['fit']==m['purged']['n_fit'] and m['purged']['residual']==0 and m['matched_block']['residual']==z['extra_drops']==(2,2,1,1)[checkfold-1] and m['matched_block']['n_fit']==z['fit']+z['extra_drops'],'full purge')
    frozen=lex['fr']['fits'][tag];need(set(frozen)==set(VIEWS),'lexical views')
    for method,r in frozen.items():
        need(r['fit_hash']==tag and r['protocol']==PINS['lexical']['protocol'] and r['method']==method and r['query_hash']==key and r['n']==n and r['n_fit']==z['fit'] and r['fold']==checkfold,'lexical order')
    return dict(queries=n,fit=z['fit'],fit_hash=tag,query_hash=key,additional_exclusions=z['extra_drops'])

def link(lex,net):
    z={k:same_cohort(lex,net,k) for k in FOLDS};need(len({v['fit_hash'] for v in z.values()})==len({v['query_hash'] for v in z.values()})==4,'repeated roster');return z
