"""Check this additive package and optional parent records, without data or ML dependencies."""
import argparse,hashlib,json,math
from pathlib import Path
ROOT=Path(__file__).resolve().parent
PIN='7325816fd3b85b58c963db764bf154c45079937760ecf97ed8175a731ded6753'

def h(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def r(p):return json.loads(p.read_bytes())
def check(ok,why):
    if not ok:raise ValueError(why)

def verify(parent=None):
    f=ROOT/'protocol.json';d=ROOT/'lexical-prime';check(h(f)==PIN,'protocol');s=r(f)
    check(len(s['sources'])==9 and all(h(d/k)==v for k,v in s['sources'].items()),'source')
    check(s['diagnostic']==h(d/'diagnostic.json') and r(d/'diagnostic.json')['manifest']==s['cache'],'diagnostic')
    check(s['primary']=='prime_minus_replay' and s['rng']==20261231 and s['draws']==20000 and s['original_test_opened'] is False and s['nominee']=='unchanged seed201','analysis')
    check(s['lexical_sgd_steps']==12 and s['lexical_rate']==.06 and s['first_id']==104 and s['rows']==30418,'intervention')
    check(s['updates']==5082 and s['checkpoints']==[*range(690,4831,690),5082] and s['checked_prefixes']==[*range(230,4831,230),4893,4956,5019,5082],'schedule')
    check(s['arms']==[str(z)+'-prime' for z in [503,509,521]] and set(s['origin'])=={'503','509','521'} and s['arch']['layers']==3,'plan')
    ori=s['origin'];check(len({x['initial'] for x in ori.values()})==len({x['tokens_start'] for x in ori.values()})==3 and len({x['target'] for x in ori.values()})==1,'starts and targets')
    for x in ori.values():check(x['shared']==x['initial'] and set(x['trace'])==set(map(str,s['checked_prefixes'])),'prefixes')
    t=r(d/'timing.json');check(t['screen_pass'] and t['threads']==2 and len(t['seconds'])==2 and [len(x) for x in t['seconds']]==[48,12],'screen')
    check(all(math.isfinite(x) and x>0 for p in t['seconds'] for x in p) and 0<t['peak_mib']<=2500 and 0<t['prime_plus_first_s']<270,'timings')
    e,b=[sum(x)/len(x) for x in t['seconds']];u=e*4830+b*252+t['prime_plus_first_s'];largest=max(690*e+t['prime_plus_first_s'],252*b)
    check(math.isclose(t['projected_update_s'],u,rel_tol=1e-12) and math.isclose(t['longest_projected_segment_s'],largest,rel_tol=1e-12),'timing math')
    check(u*1.1+50<=s['per_seed_cap_s']==t['ceiling_s']==1500 and largest*1.2+10<=s['reservation_s']==270,'budgets')
    if parent:
        for k,f in [('parent_protocol','protocol'),('parent_freeze','freeze'),('parent_report','report'),('parent_receipt','receipt'),('parent_audit','primary-audit')]:check(h(parent/(f+'.json'))==s[k],'parent '+k)
        p=r(parent/'protocol.json');freeze=r(parent/'freeze.json')
        for seed,x in ori.items():
            q=freeze['arms'][seed+'-replay'];check(x['initial']==q['initial'] and x['control']==q['endpoint'] and x['plan']==p['plans'][seed] and x['final_rng']==q['rng'] and x['trace']['5082']==q['trace'],'pair')
        print('Bound the three controls to the earlier aggregate evidence.')
    print('Verified 9 locked files, 3 starts, 36 additional lexical steps, 15,246 task updates, 24 planned checkpoints and 75 prefix checks. Pre-fit only.')
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--parent-evidence',type=Path);verify(ap.parse_args().parent_evidence)
