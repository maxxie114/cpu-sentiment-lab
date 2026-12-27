"""Pinned, public evidence and write-once helpers. No model imports."""
import hashlib,os,json,math
from pathlib import Path
ROOT=Path(__file__).resolve().parent
PLAN='547f0e6c3e58aa61d65697566400bf0a11b3ebb4e8783db41ace139b07a0d9ef'
BASE='8300039993b851443c2954937e7c1fd6b98653f7'
MANIFEST='c91b02b08f41fad26327bc4293764f7fddb6d313b93cef4c0b67bb304fea0d5a'
GRAPH='88bbefc23018352a0944485b7a9d9e6c05f7b5a3880e107df03825f99b0a5a52'
ALLOCATION='905760384e52d209b34e33024d5f70e416de27bfccfa4b2d2a04c9b47676b101'
PROTOCOL='bc9a2cf4ea53541438ac6e68b215b675f31bb201618dc1bd537a4cc33b2cc89f'
AUDIT='35c3e4ee44fdac4a5e299acbb1c041b8ebf5f72f1d0b6de75f7420d416b524f9'
REPORT='fc761152d7ef6cdc0f7f84c9cb181fcd545fe83d4326dbecc40d8a0b243593c7'
FREEZE='fb9475b4da08dc02851858b1604bdd59930086545aadff81c4015857ade9f5f6'
DRAWS=20000;RNG=20270111;FOLDS=('1','2','3','4');STARTS=('601','607');POLICIES=('aligned','rotated','uniform');CONTROLS=POLICIES[1:]
ROOTS=4872;GROUPS=4232;GIANT=368

def need(ok,why):
    if not ok:raise ValueError(why)

def emit(path,val,compact=False):
    options={'separators':(',',':')} if compact else {'indent':2}
    with path.open('x') as out:
        json.dump(val,out,sort_keys=True,allow_nan=False,**options);out.write('\n');out.flush();os.fsync(out.fileno())

def sha(p):
    need(p.is_file() and p.resolve()==Path(os.path.abspath(p)),'invalid path: '+p.name)
    return hashlib.sha256(p.read_bytes()).hexdigest()

def pin(p,key):need(sha(p)==key,'digest: '+p.name);return p
def load(p,key):return json.loads(pin(p,key).read_bytes())
def tag(x):return type(x) is str and len(x)==64 and set(x)<=set('0123456789abcdef')
def near(a,b):return math.isclose(a,b,rel_tol=1e-12,abs_tol=1e-12)
def arm(k,seed,m):return '-'.join([k,seed,m])

def parents(study,structural):
    g=load(structural/'aggregate.json',GRAPH);s=load(study/'protocol.json',PROTOCOL);d=study/'evidence'
    a=load(d/'audit.json',AUDIT);fr=load(d/'freeze.json',FREEZE);q=load(d/'report.json',REPORT);rc=load(d/'receipt.json',a['receipt']);m=load(d/'marker.json',rc['marker'])
    need(a['protocol']==fr['protocol']==m['protocol']==q['protocol']==PROTOCOL and a['freeze']==m['freeze']==q['freeze']==FREEZE and rc['report']==REPORT and s['base']==BASE,'lineage')
    need(g['proposed']['assignment']==ALLOCATION and g['graph']['rows']==66210 and g['profiles']['replication']['root_components']==GROUPS,'graph')
    need(a['roots']==q['pooled']['roots']==ROOTS and a['decisions']==6*ROOTS and m['pilot_included'] is False and q['pilot_included'] is False and s['seeds']==[601,607] and set(s['folds'])==set(FOLDS),'query universe')
    need(all(z['original_test_opened'] is False and z['original_dev_opened'] is False for z in (s,q,fr,m)) and s['pretrained_teacher'] is False and s['lexical_supervision'] is True,'scope')
    needed={arm(k,j,p) for k in FOLDS for j in STARTS for p in POLICIES}
    need(set(rc['caches'])==set(s['order'])==set(fr['models'])==needed and len(set(rc['caches'].values()))==24,'prior endpoints')
    for k in FOLDS:
        old=g['history'][k];v=s['folds'][k]
        need(old['query_hash']==v['query_hash']==m['indices'][k] and old['queries']==v['queries']==q['folds'][k]['roots'] and old['fit_hash']==v['fit_hash'] and old['fit']==v['fit'],'prior fold')
    return g,s,a,fr,q,rc
