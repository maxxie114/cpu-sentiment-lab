"""Standard-library verifier for aggregate results only. No model or corpus access."""
from pathlib import Path
from collections import Counter
import hashlib,math,statistics,argparse,json
from sharing import ORDER,PARENTS,AUDIT,summarize

BASE=Path(__file__).resolve().parent/'evidence'
LOCK='22e54a5d6e9fc667f9f08756a714b9b4529bd701a90e792859f11a3c5026052f'
N=872

def h(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_bytes())
def need(c,msg):
    if not c:raise ValueError(msg)
def close(x,y):return math.isclose(x,y,rel_tol=0,abs_tol=1e-13)

def pairs(contrast,effects,patterns,joint,ends):
    high,low=contrast.split('_minus_');pos,neg=ORDER.index(high),ORDER.index(low);signed=Counter();from_joint=Counter()
    need(len(effects['pairs'])==4 and sum(patterns.values())==N,'size')
    for k,c in patterns.items():
        need(len(k)==4 and set(k)<=set('+-0') and type(c) is int and c>0,'patterns')
        signed[k.count('+')-k.count('-')]+=c
    for k,c in joint.items():from_joint[int(k[pos])-int(k[neg])]+=c
    need(signed==from_joint,'joint histogram')
    ds=[];ce=[]
    for i,key in enumerate(PARENTS):
        x=ends[key+'-'+high];y=ends[key+'-'+low];fixed=sum(v for k,v in patterns.items() if k[i]=='+');lost=sum(v for k,v in patterns.items() if k[i]=='-')
        need(fixed-lost==x['correct']-y['correct'] and fixed<=min(x['correct'],N-y['correct']) and lost<=min(y['correct'],N-x['correct']),'paired totals')
        ds.append((fixed-lost)/N);ce.append(x['cross_entropy']-y['cross_entropy'])
        need(effects['pairs'][i]==dict(parent=key,fixed=fixed,lost=lost,difference=ds[-1],ce_change=ce[-1]),'counts')
    need(close(effects['mean'],statistics.mean(ds)) and close(effects['sample_sd'],statistics.stdev(ds)) and close(effects['mean_ce_change'],statistics.mean(ce)),'arithmetic')
    l,u=effects['interval'];need(-1<=l<=u<=1,'interval')
    return signed


def quantiles(counts):
    # Distribution of the net count in N iid empirical sentence draws; not the locked finite seeded draw sequence.
    n=sum(counts.values());need(n>0 and all(type(k) is int and abs(k)<=4 and type(c) is int and c>0 for k,c in counts.items()),'support')
    low=min(counts);width=max(counts)-low;mass=[1.];probs=[(k-low,v/n) for k,v in counts.items()]
    for _ in range(n):
        nxt=[0.]*(len(mass)+width)
        for off,p in probs:
            for i,v in enumerate(mass):nxt[i+off]+=v*p
        mass=nxt
    need(abs(math.fsum(mass)-1)<1.e-10,'mass');res=[];total=0.
    for j,q in enumerate(mass):
        total+=q
        for p in [.025,.975][len(res):]:
            if total>=p:res.append((j+n*low)/(4*n))
    need(len(res)==2,'quantiles');return res


def verify(base=BASE,protocol=None,parent_freeze=None):
    folder=base/'transport';old=base/'parent';f=lambda k:folder/(k+'.json');s,fr,m,r,rc,a=[read(f(k)) for k in ('protocol','freeze','marker','report','receipt','audit')]
    need(h(f('protocol'))==s_hash(s)==LOCK==fr['protocol']==m['protocol']==r['protocol']==a['protocol'],'protocol')
    if protocol:need(h(protocol)==LOCK,'external protocol')
    need(h(f('freeze'))==m['freeze']==r['freeze']==a['freeze'] and h(f('report'))==rc['report']==a['report'] and h(f('receipt'))==a['receipt'] and h(f('marker'))==rc['marker'] and h(f('audit'))==AUDIT,'scoring pins')
    pr=read(old/'report.json');pm=read(old/'dev-opened.json');need(h(old/'report.json')==s['parent_report']==r['parent_report']==m['prior'] and h(old/'dev-opened.json')==s['parent_marker'],'old records')
    need(pr['freeze_sha256']==pm['freeze_sha256']==s['parent']==fr['parent'] and s['ordered_rows']==m['rows']==pm['dev_rows_sha256'] and m['input_digest']==s['input_digest'],'scope')
    need(all(x['original_test_opened'] is False for x in (s,pr,pm,fr,m,r)) and fr['nominee']==r['nominee']==s['nominee']=='unchanged seed201','sealed')
    need(s['controls']==list(PARENTS)==a['ordered_parents'] and s['draws']==r['draws']==a['draws']==20000 and s['rng']==r['rng']==20270102 and r['primary']==s['primary']=='full_minus_base','design')
    need(r['n']==N and a['new']==8*N and a['reused']==4*N and a['checked']==12*N and 0<=a['max_new_ce_error']<1e-6,'audit count')
    need(set(fr['models'])==set(s['endpoints'])==set(rc['caches']) and len({x['endpoint'] for x in fr['models'].values()})==8 and 0<fr['fit_wall_s']<=s['fit_cap_s'],'eight endpoints')
    if parent_freeze:
        need(h(parent_freeze)==s['parent'],'external parent');entries=read(parent_freeze)['arms'];original={v['arm']+'-'+str(v['seed']):v['bundle_sha256'] for v in entries}
        need(all(original[k]['model.safetensors']==v['model'] and original[k]['model.json']==v['config'] for k,v in s['prior'].items()),'external weights')
    e=r['endpoints'];need(set(e)=={k+'-'+b for k in PARENTS for b in ORDER},'endpoint inventory')
    for k in PARENTS:
        v=pr['results'][k];need(v['model_sha256']==s['prior'][k]['model'] and v['dev_rows_sha256']==s['ordered_rows'] and e[k+'-base']=={n:v[n] for n in ('accuracy','correct','n','cross_entropy')},'baseline')
        for b in ORDER:
            name=k+'-'+b;q=e[name];need(q['n']==N and type(q['correct']) is int and 0<=q['correct']<=N and q['accuracy']==q['correct']/N and 0<=q['cross_entropy']<math.inf,'endpoint')
            if b=='base':continue
            w=fr['models'][name];g=w['geometry'];need(w['parent']==k and w['view']==b and w['origin']==v['model_sha256']!=w['endpoint'],'model')
            need(0<w['student_penalty']<math.inf and 0<w['teacher_penalty']<math.inf and 0<=w['svd_max_abs_error']<1e-6 and 0<g['relative_change']<.35 and 0<g['rows_changed']<=30418 and 0<=g['max_score_error']<=1e-5,'geometry')
    joint=read(base/'sharing.json');summary=summarize(joint['counts']);need(joint['audit']==AUDIT and joint['order']==list(ORDER) and summary==joint['summary'] and summary['n']==N,'shared errors')
    for b,v in summary['totals'].items():need(v==sum(e[k+'-'+b]['correct'] for k in PARENTS),'shared counts')
    need(set(r['contrasts'])==set(s['contrasts'])==set(a['patterns']),'contrast inventory')
    laws={k:pairs(k,r['contrasts'][k],a['patterns'][k],joint['counts'],e) for k in s['contrasts']}
    return r,laws,summary


def s_hash(s):return hashlib.sha256((json.dumps(s,sort_keys=True,indent=2,allow_nan=False)+'\n').encode()).hexdigest()

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--protocol',type=Path);p.add_argument('--parent-freeze',type=Path);result,laws,summary=verify(**vars(p.parse_args()))
    print('Verified 8 endpoint records, 4 cached controls, 10,464 summarized decisions, 3 contrasts and shared counts.')
    for k,v in laws.items():
        q=result['contrasts'][k];print(k,'pp',round(q['mean']*100,4),'seeded',[round(i*100,4) for i in q['interval']],'supplemental empirical inverse CDF',[round(i*100,4) for i in quantiles(v)])
    print('Missed by all 12:',summary['all_wrong'],'of',N,'reused development sentences.')
