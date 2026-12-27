"""Portable design and parent-chain checks; no private arrays or numerical dependencies."""
import json,hashlib,argparse,os,math
from pathlib import Path
HERE=Path(__file__).resolve().parent
BASE='8300039993b851443c2954937e7c1fd6b98653f7'
DESIGN='32cbedff961eb12a087606d50351631a82c440576c3aeda8487956357341e704'
GRAPH='88bbefc23018352a0944485b7a9d9e6c05f7b5a3880e107df03825f99b0a5a52'
SPLIT='905760384e52d209b34e33024d5f70e416de27bfccfa4b2d2a04c9b47676b101'
SEAL='0df93edfe6846b2b6c41a0f1e2ee69101b689630ecf0386e4926d42ade1d1c8d'
LEX='fcfa8483d10b61a1a5f4c8441092a66e14759283421f2ecf26b3860d14ac50ba'
FROZEN='3c40e6d4ed1a2b565f81e28b617675e5b4d5783eb117bc6f632cc241b146ccfc'
AUDIT='b656b81f93c838c978d88b00e6e8c0583cdfead72a765fc675a7126e50cefcad'
REPORT='8f6685e484272344b9611c01e0f5d579674b5bbb4500e302bdeefff03c11e3e3'
LINEAR='fdb2d7bf72952a36ac2110f7ce6558f1576fefcf0bea641ef2ce9c2bd0d594b4'
TOOLS={'census.py':'ff8b2c4a4fc29931711ab7e6cf9a9be4fd9d8e1cd5d2b602d6f4f289f1f65561','graph_tools.py':'67d9b1533389ab6142fac5a96d6d45b6ca155dda4858a4fe4512f761753b59ea','verify_structure.py':'a97be7b8daba706dd46f1ba46fdd220f0a9d4c846738b2f961725bbe4383b98c','span_probe.py':'67414c962d04e527b5f75ac0a6f37e7d68ff82769a9533360741826b6ba3a6d6','components.py':'2d8c4c012752dd64043a048d86c5d21711d9bdedcba59bc8eabf4d4eaa0550d2','cohorts.py':'c2e8b111119bf97aa43bd7f8b8dc8b3a6bbbb7f7050a15f8066ac3f82e67db80','anchors.py':'5592050c3e590299916ac89121566379fb2d2d6f060bf913e4b68f655a517892'}
CODE='PLAN.md verify_design.py grouped.py compare.py linear.py test_grouped.py'.split()
VIEWS=('ratio','plain');BLOCKS=tuple('01234');OLD=BLOCKS[1:];SIZES=[1210,1209,1210,1209,1209];SAMPLES=[1244,1205,1209,1214];ROWS=66210;ROOTS=6047;FIT=52968;N=4872;G=4232;RNG=20270112;DRAWS=20000;FLOOR=1000000000;MINIMUM=1040000000;CAP=16000000

def need(v,msg):
    if not v:raise ValueError(msg)
def sha(p):
    need(p.is_file() and p.resolve()==Path(os.path.abspath(p)),'not a regular file: '+p.name)
    z=hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda:f.read(131072),b''):z.update(chunk)
    return z.hexdigest()
def digest(data):return hashlib.sha256(data).hexdigest()
def pin(p,v):need(sha(p)==v,'mismatch: '+p.name);return p
def load(p,v):return json.loads(pin(p,v).read_bytes())
def encode(z):return (json.dumps(z,allow_nan=False,sort_keys=True,indent=2)+'\n').encode()
def write(p,z):
    with p.open('xb') as f:f.write(encode(z));f.flush();os.fsync(f.fileno())
def valid(t):return type(t) is str and len(t)==64 and set(t)<=set('0123456789abcdef')
def near(a,b):return math.isclose(a,b,abs_tol=1e-12,rel_tol=1e-12)

def parents(lexical,structural,membership):
    d=lexical/'evidence';s=load(lexical/'protocol.json',LEX);a=load(d/'audit.json',AUDIT);fr=load(d/'freeze.json',FROZEN);rc=load(d/'receipt.json',a['receipt']);r=load(d/'report.json',REPORT)
    graph=load(structural/'aggregate.json',GRAPH);m=load(membership,SEAL)
    need(a['protocol']==fr['protocol']==LEX and a['freeze']==FROZEN and rc['report']==REPORT and s['base']==BASE and s['source']['linear.py']==LINEAR and s['penalty']==.25 and s['views']==list(VIEWS),'lexical lineage')
    need(s['teacher_outputs'] is False and s['original_dev_opened'] is False and s['original_test_opened'] is False and len(fr['fits'])==9,'prior scope')
    need(graph['proposed']['assignment']==m['block_commitment']==SPLIT and m['graph']==GRAPH and m['groups']==G and m['roots']==N and m['largest']==368,'group lineage')
    for k in OLD:
        old=s['folds'][int(k)];ref=graph['history'][k];fit=old['methods']['purged'];key=fit['fit_hash']
        need(old['indices']==m['queries'][k]==ref['query_hash'] and key==ref['fit_hash'] and fit['residual']==0 and fit['n_fit']==ref['fit'] and old['n']==ref['queries'],'purged alignment')
        for view in VIEWS:
            e=fr['fits'][key][view];need(e['fold']==int(k) and e['query_hash']==old['indices'] and e['method']==view and e['protocol']==LEX and e['fit_hash']==key and e['n']==old['n'] and e['n_fit']==fit['n_fit'],'old margin lineage')
    return graph,m,s,fr,r['policies']['purged']['folds']

def constants():
    return dict(name='grouped-lexical-v1',base=BASE,plan=DESIGN,graph=GRAPH,membership=SEAL,lexical=LEX,earlier_freeze=FROZEN,earlier_report=REPORT,earlier_audit=AUDIT,
        helpers=TOOLS,views=list(VIEWS),penalty=.25,old=list(OLD),primary='ratio_grouped_minus_purged',material_net_at_most=-49,draws=DRAWS,rng=RNG,
        bootstrap='whole components; one vote per sampled root',cells=[k+'-'+v for k in BLOCKS for v in VIEWS],reserve=FLOOR,admission=MINIMUM,cap=CAP,
        new_neural_models=0,teacher_outputs=False,original_test_opened=False,original_dev_opened=False)

def validate(p,refs=None):
    need(all(encode(p[k])==encode(v) for k,v in constants().items()),'design constants');need(set(p['source'])==set(CODE) and p['source']['linear.py']==LINEAR and p['source']['PLAN.md']==DESIGN,'sources')
    part=p['split'];b=part['blocks'];need(part['assignment']==SPLIT and part['crossing_components']==part['crossing_edges']==0 and part['structurally_feasible'] is True,'partition')
    need(set(b)==set(BLOCKS) and [b[k]['queries'] for k in BLOCKS]==SIZES and all(v['rows']==ROWS-FIT and v['fit']==FIT and v['fit_roots']==ROOTS-v['queries'] for v in b.values()),'block margins')
    need(sum(x['components'] for x in b.values())==19102 and sum(x['rootless_withheld'] for x in b.values())==18075,'component census')
    z=p['comparators'];need(set(z)==set(OLD) and [z[k]['queries'] for k in OLD]==SAMPLES and [z[k]['fit'] for k in OLD]==[56718,57225,56964,56863],'comparator population')
    cells=[*b.values(),*z.values()]
    for key in ['query_hash','fit_hash']:need(len(set(x[key] for x in cells))==9 and all(valid(x[key]) for x in cells),'distinct sets')
    if refs:
        d,m,*_=refs;need(part==d['proposed'] and p['group_map']==m['group_map'],'prior assignment')
        for k in OLD:need(all(d['history'][k][n]==z[k][n] for n in ('queries','fit','fit_hash','query_hash')),'old assignment')

def run(lexical=None,structural=None,membership=None,root=HERE):
    need(len({p is None for p in (lexical,structural,membership)})==1,'all three inputs together');p=json.loads((root/'protocol.json').read_bytes());validate(p,parents(lexical,structural,membership) if lexical else None)
    for n,v in p['source'].items():pin(root/n,v)
    print('Checked five identical PR72 block commitments, four distinct old comparators and ten fixed cells.' if lexical else 'Checked fixed design, split margins and source commitments.');return p
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('lexical','structural','membership'):p.add_argument('--'+k,type=Path)
    run(**vars(p.parse_args()))
