"""Standard-library verification of paired lexical-prime training metadata."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re

BASE = Path(__file__).resolve().parent / 'evidence'
PIN = '7325816fd3b85b58c963db764bf154c45079937760ecf97ed8175a731ded6753'
STEPS = [*range(230,4831,230),4893,4956,5019,5082]
SAVED = [*range(690,4831,690),5082]


def require(test,message):
    if not test:raise ValueError(message)


def sha(blob):return hashlib.sha256(blob).hexdigest()


def encoded(obj):return (json.dumps(obj,indent=2,sort_keys=True,allow_nan=False)+'\n').encode()


def read(p):return json.loads(p.read_bytes())


def schedule(spec):
    require(sha(encoded(spec))==PIN,'protocol changed')
    require(spec['checked_prefixes']==STEPS and spec['checkpoints']==SAVED and len(SAVED)==8,'schedule')
    require(spec['per_seed_cap_s']==1500. and spec['updates']==5082 and spec['primary']=='prime_minus_replay','budget or estimand')
    require(spec['nominee']=='unchanged seed201' and spec['original_test_opened'] is False,'scope')
    require(spec['reservation_s']==270 and spec['lexical_sgd_steps']==12 and spec['lexical_rate']==.06 and spec['rows']==30418 and spec['first_id']==104,'priming design')
    return spec


def ledger(entries,binding,setup_indices):
    # For these particular completed windows every opening has an authentic close.
    n=8+len(setup_indices)+1;expected=set();used=0.;steps=[]
    for j in range(n):
        opening=f'{j:04d}.open';closing=f'{j:04d}.closed';expected.update((opening,closing))
        require(opening in entries and closing in entries,'incomplete ledger')
        a,b=entries[opening],entries[closing];duration=b['elapsed']
        require(a==dict(prior=used,binding=binding,max_s=min(270.,1500.-used)) and a['max_s']>3.,'invalid carry or binding')
        require(b['opening']==sha(encoded(a)) and math.isfinite(duration) and 0<=duration<=a['max_s'],'bad receipt')
        used+=duration
        if j not in setup_indices and j!=n-1:steps.append((duration,used))
    require(expected==set(entries) and used<=1500.,'unexpected receipt or cap')
    return steps,used


def verify_arm(spec,row,seed,logs,done_hash):
    require(row['seed']==seed and row['protocol']==PIN,'seed or lock')
    origin=spec['origin'][str(seed)]
    key=dict(protocol=PIN,seed=seed,plan=origin['plan'],arm='prime')
    binding=sha(json.dumps(key,sort_keys=True,separators=(',',':')).encode())
    require(row['recorded_prefixes']==origin['trace'] and set(origin['trace'])==set(map(str,STEPS)),'paired traces')
    require(origin['initial']==origin['shared'] and origin['control']!=row['done']['endpoint'],'control identity')
    n_per_window=(8,)
    require(len(logs)==len(n_per_window),'window count')
    intervals,total=ledger(row['clock'],binding,(0,))
    records=row['records'];require([r['step'] for r in records]==SAVED,'checkpoint inventory')
    prev=None;expected=[]
    for r,(elapsed,spent) in zip(records,intervals):
        require(r['previous']==prev and r['binding']==binding and r['initial']==origin['initial'],'broken chain')
        require(r['trace']==origin['trace'][str(r['step'])],'stored trace')
        require(0<r['seconds']<=elapsed and all(math.isfinite(r[k]) and r[k]>0 for k in ('process_cpu_s','peak_mib')),'timing')
        require(all(re.fullmatch('[0-9a-f]{64}',r[k]) for k in ('payload','diagnostics','student','head','rng')),'digest')
        prev=sha(encoded(r));expected.append((r['step'],round(spent,2)))
    done=row['done']
    require(done['history']==prev and done['binding']==binding and done['steps']==5082 and done['initial']==origin['initial'],'terminal state')
    require(done['rng']==origin['final_rng']==records[-1]['rng'] and done['trace']==origin['trace']['5082'],'final RNG')
    require(done['charged_s']==total and sha(encoded(done))==row['done_sha256']==done_hash,'terminal hash or charge')
    meta=done['priming'];path=meta['mean_cosine']
    require(meta['steps']==12 and meta['rate']==.06 and meta['first_id']==104 and meta['rows']==30418,'lexical schedule')
    require(meta['before']==origin['tokens_start'] and meta['target']==origin['target'] and meta['after'] not in (meta['before'],meta['target']),'lexical hash')
    require(len(path)==13 and all(-1.<=x<=1. for x in path) and all(y>=x-1e-6 for x,y in zip(path,path[1:])) and path[-1]>path[0],'lexical progress')
    require(logs[0].splitlines().count(f'lexical SGD {seed} steps 12 cosine {path[0]} {path[-1]}')==1,'priming record')
    alignment=row['lexical_alignment'];require(set(alignment)=={'690','4830','5082'},'alignment inventory')
    for q in alignment.values():
        require(-1<=q['prime']<=1 and -1<=q['replay']<=1 and q['delta']==q['prime']-q['replay'],'alignment arithmetic')
    actual=[]
    for count,log in zip(n_per_window,logs):
        marks=[(int(k),float(t)) for k,t in re.findall(rf'^committed {seed} prime (\d+) charged_s ([\d.]+)$',log,re.M)]
        require(len(marks)==count and log.count(f'END ')==1 and f'lexical-prime seed={seed}' in log,'window log')
        actual.extend(marks)
    require(expected==actual and logs[-1].splitlines()[-1].split()[0]==done_hash,'reported progression')
    m=row['measurements']
    for target,col in [('segment_wall_s','seconds'),('segment_cpu_s','process_cpu_s')]:
        require(math.isclose(m[target],sum(r[col] for r in records),abs_tol=1e-10,rel_tol=0),'segment totals')
    require(m['peak_mib']==max(r['peak_mib'] for r in records) and m['charged_s']==total,'process totals')
    require(0<=m['clipped_expanded']<=4830 and 0<=m['clipped_roots']<=252,'clip counts')
    require(row['checks']==dict(compared_raw_trace_entries=5082,identical_rates=5082,optimizer_payload_hashes=8,
                                final_tensor_match=True,final_tensors_differ_from_control=True),'private check inventory')
    return total


def load_arm(seed):
    r=read(BASE/f'seed-{seed}.json');logs=[(BASE/f'prime-fit-{j:02d}.log').read_text() for j in ((1,) if seed==503 else (2,))]
    return r,logs


def main(external=None,diagnostic=None):
    path=BASE/'protocol.json';require(sha(path.read_bytes())==PIN,'protocol bytes')
    if external is not None:require(path.read_bytes()==external.read_bytes(),'external protocol mismatch')
    spec=schedule(read(path));pins=read(BASE/'completions.json');require(set(pins)=={'503','509'},'completion set')
    for seed in (503,509):
        r,logs=load_arm(seed);used=verify_arm(spec,r,seed,logs,pins[str(seed)])
        if diagnostic:
            require(sha(diagnostic.read_bytes())==spec['diagnostic'],'audit digest')
            q=read(diagnostic);v=q['arms'][str(seed)+'-replay']['alignment']
            for step,rec in r['lexical_alignment'].items():
                ref=sum(i['occurrences']*v[step][k]['by_position'] for k,i in q['inventory'].items() if i['occurrences'])/745920.
                require(abs(ref-rec['replay'])<1e-6,'reference cosine')
        print(f'{seed}: 12 extra lexical SGD steps, 5,082 task updates, 8 linked records, 25 matched trace hashes; {used:.6f} s charged')
    print('2 of 3 seeds. This verifies public metadata, not private payloads or accuracy.')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--protocol',type=Path);p.add_argument('--diagnostic',type=Path);a=p.parse_args();main(a.protocol,a.diagnostic)
