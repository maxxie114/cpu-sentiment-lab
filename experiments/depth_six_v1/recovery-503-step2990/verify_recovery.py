"""Verify the step-2990 public snapshot using only the Python standard library."""
from pathlib import Path
import hashlib
import json
import math
import re

HERE=Path(__file__).resolve().parent
PIN='867dafff986f89998faf34a57c022cdff3ec79951dee4588abd72601840ff599'
TIP='2304a5430c8c50b1652e3edafe5643f7c6e80f67ec42ff639c88570ea4509492'


def require(condition,why):
    if not condition:raise ValueError(why)


def sha(blob):return hashlib.sha256(blob).hexdigest()


def canonical(obj):return (json.dumps(obj,sort_keys=True,indent=2,allow_nan=False)+'\n').encode()


def ledger(entries,binding):
    total=0.;missing=[];allowed=set();started=[]
    for j in range(18):
        op=f'{j:04d}.open';cl=f'{j:04d}.closed';allowed.add(op)
        require(op in entries,'missing opening');record=entries[op]
        require(record=={'prior':total,'binding':binding,'max_s':min(180.,2400.-total)},'opening or carry drift')
        if cl in entries:
            allowed.add(cl);r=entries[cl];charge=r['elapsed']
            require(r['opening']==sha(canonical(record)) and math.isfinite(charge) and 0<=charge<=record['max_s'],'bad close')
        else:
            missing.append(j);charge=record['max_s']
        total+=charge;started.append(total)
    require(set(entries)==allowed and missing==[2,4],'unexpected gap or extra record')
    return total,started


def verify_records(spec,hist,clock,obs):
    require(sha(canonical(spec))==PIN==obs['protocol_sha256'],'wrong lock')
    origin=spec['origin']['503']
    binding=sha(json.dumps(dict(protocol=PIN,seed=503,arm='depth6',plan=origin['plan']),sort_keys=True,separators=(',',':')).encode())
    require(len(hist)==13 and [r['step'] for r in hist]==spec['checkpoints'][:13],'history boundary')
    prev=None;linked=[1,*range(6,18)]
    for j,row in zip(linked,hist):
        require(row['binding']==binding and row['previous']==prev and row['initial']==origin['initial'],'link')
        require(row['trace']==origin['trace'][str(row['step'])],'replay prefix')
        require(all(re.fullmatch('[a-f0-9]{64}',row[k]) for k in ('payload','rng','head','student','diagnostics')),'hash shape')
        require(0<row['seconds']<=clock[f'{j:04d}.closed']['elapsed'],'timing')
        prev=sha(canonical(row))
    require(prev==TIP==obs['terminal_record_sha256'],'changed final record')
    spent,charges=ledger(clock,binding)
    require(spent==obs['charged_s']==1573.608988926997 and spec['per_seed_cap_s']-spent==obs['remaining_s'],'charge')
    require(obs['seed']==503 and obs['through_step']==hist[-1]['step']==2990 and obs['full_steps']==spec['updates']==5082
            and obs['completed_seeds']==0 and obs['frozen'] is False and obs['scored'] is False,'not a result')
    return spent,charges


def verify(root=HERE):
    p=root/'evidence';load=lambda k:json.loads((p/(k+'.json')).read_bytes())
    require(sha((p/'protocol.json').read_bytes())==PIN,'lock bytes')
    spent,charges=verify_records(load('protocol'),load('history'),load('clock'),load('observation'))
    logs=[]
    for n in (1,2,3):
        for s,t in re.findall(r'^committed 503 depth6 (\d+) charged_s ([\d.]+)$',(p/f'depth-{n:02d}.log').read_text(),re.M):
            logs.append((int(s),float(t)))
    require(logs==[(r['step'],round(charges[j],2)) for r,j in zip(load('history'),[1,*range(6,18)])],'log/ledger discrepancy')
    for case in ('baseline','profile','middle','trimmed','je','je2'):
        first=(p/f'depth-mem-{case}.log').read_text().splitlines()[0]
        require(first=='synthetic identity '+load('observation')['synthetic_identity'],'diagnostic trace')
    require('synthetic state check passed' in (p/'depth-mem-stress.log').read_text(),'stress test status')
    print('13 linked records and replay prefixes. Two unclosed reservations charged at 180 seconds each.')
    print(f'Partial seed 503: 2990/5082, charged {spent:.6f}s, remaining {2400-spent:.6f}s. No score.')
    return spent


if __name__=='__main__':verify()
