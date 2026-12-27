"""Offline public check of the execution lock. No inference or private assets."""
import argparse,hashlib,json,math
from pathlib import Path

ROOT=Path(__file__).resolve().parent
PIN='0797810f9223f9051acb62d4b7987ea12702ce7931b751e3ccf11b1cae4497be'


def check(b,msg):
    if not b:raise ValueError(msg)


def h(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def read(p):return json.loads(p.read_bytes())


def verify(parent=None):
    file=ROOT/'protocol.json';src=ROOT/'type-context';spec=read(file);check(h(file)==PIN,'protocol')
    check(len(spec['sources'])==12 and all(h(src/k)==v for k,v in spec['sources'].items()),'source bytes')
    check(spec['primary']=='context_minus_replay' and spec['draws']==20000 and spec['rng']==20261230,'analysis')
    check(spec['per_seed_cap_s']==1500 and spec['updates']==5082 and spec['arch']['layers']==3 and
          spec['nominee']=='unchanged seed201' and spec['original_test_opened'] is False,'scope')
    check(spec['arms']==['503-context','509-context','521-context'],'treatments')
    full=[*range(230,4831,230),4893,4956,5019,5082];saved=[k for k in full if k>4830 or k%690 in (0,230)]
    check(spec['checkpoints']==saved and spec['checked_prefixes']==full and len(saved)==18,'schedule')
    a,b,t=[read(src/k) for k in ('context-audit.json','table-check.json','timing.json')]
    check(spec['shift_sha256']==a['table_sha256']==b['table_sha256'] and spec['counts_sha256']==a['counts_sha256']==b['counts_sha256'],'independent reconstruction')
    check(a['manifest']==b['source']==spec['cache'] and a['rows']==sum(a['fold_rows'])==66215 and len(a['fold_rows'])==5,'data')
    check(a['type_count']==b['types']==11545 and a['token_count']==b['content_positions']==745920 and 0<a['max_shift_norm']<.9,'type inventory')
    check(a['metrics']['content']['original_vs_proposed'][1]==1. and a['metrics']['cls']['original_vs_proposed']==[1.,1.],'unaffected taps')
    check([len(x) for x in t['seconds']]==[48,12] and all(math.isfinite(s) and s>0 for v in t['seconds'] for s in v),'timing measurements')
    seconds=sum(sum(x)/len(x)*n for x,n in zip(t['seconds'],(4830,252)))
    check(math.isclose(seconds,t['projected_update_s'],rel_tol=1e-12) and seconds*1.1+50<=1500 and t['peak_mib']<=2500 and t['screen_pass'],'screen')
    check(len({x['initial'] for x in spec['origin'].values()})==3,'starts')
    for seed in ('503','509','521'):
        x=spec['origin'][seed];check(x['shared']==x['initial'] and set(x['trace'])==set(map(str,full)),'trace plan')
    if parent:
        for key,name in [('parent_protocol','protocol'),('parent_freeze','freeze'),('parent_report','report'),('parent_receipt','receipt'),('parent_audit','primary-audit')]:
            check(h(parent/(name+'.json'))==spec[key],'control '+key)
        original=read(parent/'freeze.json');protocol=read(parent/'protocol.json')
        for s,x in spec['origin'].items():
            y=original['arms'][s+'-replay']
            check(x['initial']==y['initial'] and x['control']==y['endpoint'] and x['trace']['5082']==y['trace'] and
                  x['final_rng']==y['rng'] and x['plan']==protocol['plans'][s],'control endpoint')
        print('Parent evidence and three paired identities match.')
    print('12 locked files, 3 paired starts, 54 planned snapshots, 75 trace references. No accuracy result.')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--parent-evidence',type=Path);verify(p.parse_args().parent_evidence)
