"""Offline metadata check, standalone or attached to the PR37 recovery snapshot."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
PROTOCOL = '867dafff986f89998faf34a57c022cdff3ec79951dee4588abd72601840ff599'
TIP = '2304a5430c8c50b1652e3edafe5643f7c6e80f67ec42ff639c88570ea4509492'
DONE = 'e62d0eea8e04cc3da41f233f581e4ff5e5482807fd60d22ee4b4d82b55aee4b6'
TRACE = '83a24dc8f0d0daff90a38c0d47fbd3d6b3be992e02ed9b1f02052d653ae40c96'
CARRY = 1573.608988926997
BUDGET = 2400.
STEPS = [*range(3220,4831,230),4893,4956,5019,5082]


def need(test, why):
    if not test:
        raise ValueError(why)


def sha(b):
    return hashlib.sha256(b).hexdigest()


def encode(obj):
    return (json.dumps(obj,indent=2,sort_keys=True,allow_nan=False)+'\n').encode()


def read(p):
    return json.loads(p.read_bytes())


def ledger(c,binding,begin,end,spent,unclosed=()):
    expected=set();after={}
    for j in range(begin,end):
        op=f'{j:04d}.open';cl=f'{j:04d}.closed';expected.add(op)
        need(op in c,'missing opening');m=c[op];budget=min(180.,BUDGET-spent)
        need(m==dict(binding=binding,prior=spent,max_s=budget) and budget>3.,'bad carry or opening')
        if j in unclosed:
            need(cl not in c,'undocumented refund');elapsed=budget
        else:
            expected.add(cl);need(cl in c,'missing closing receipt');v=c[cl];elapsed=v['elapsed']
            need(v['opening']==sha(encode(m)) and math.isfinite(elapsed) and 0<=elapsed<=budget,'invalid close')
        spent+=elapsed;after[j]=spent
    need(set(c)==expected and spent<=BUDGET,'ledger inventory or excess')
    return after


def verify_delta(history,clock,traces,done,log):
    need([v['step'] for v in history]==STEPS,'twelve scheduled boundaries')
    need(sha(encode(traces))==TRACE and set(traces)=={str(j) for j in STEPS},'paired trace pins')
    after=ledger(clock,done['binding'],18,32,CARRY);prev=TIP
    for j,row in enumerate(history,19):
        need(row['previous']==prev and row['initial']==done['initial'] and row['binding']==done['binding'],'broken chain')
        need(row['trace']==traces[str(row['step'])],'unpaired trace')
        need(0<=row['seconds']<=clock[f'{j:04d}.closed']['elapsed'] and row['process_cpu_s']>=0,'timing mismatch')
        prev=sha(encode(row))
    need(prev==done['history'] and done['steps']==5082 and done['trace']==history[-1]['trace'] and done['rng']==history[-1]['rng'],'terminal history')
    need(done['charged_s']==after[31] and sha(encode(done))==DONE,'terminal receipt')
    commits=[(int(x),float(y)) for x,y in re.findall(r'^committed 503 depth6 (\d+) charged_s ([\d.]+)$',log,re.M)]
    need(commits==[(k,round(after[j],2)) for j,k in enumerate(STEPS,19)] and log.splitlines()[-1].split()[0]==DONE,'log')
    return after[31]


def verify_prefix(prior,hist,clock,traces,done):
    base=prior/'evidence';spec=read(base/'protocol.json');old=read(base/'history.json');c=read(base/'clock.json')
    need(sha((base/'protocol.json').read_bytes())==PROTOCOL,'PR36 protocol')
    need(sha((base/'clock.json').read_bytes())=='630aa4d07f3da62f734d1c29f41042251a6ec06be2ef0db87e77a054c43054b6','PR37 ledger')
    need(sha((base/'history.json').read_bytes())=='c795988a5eafdf914b7238f93c46077b2636cef0a412680e27431032fad5ee69','PR37 history')
    origin=spec['origin']['503'];meta=dict(protocol=PROTOCOL,seed=503,arm='depth6',plan=origin['plan'])
    need(sha(json.dumps(meta,sort_keys=True,separators=(',',':')).encode())==done['binding'],'plan')
    need(ledger(c,done['binding'],0,18,0.,(2,4))[17]==CARRY and clock['0018.open']['prior']==CARRY,'continuity')
    need(sha(encode(old[-1]))==TIP and traces=={str(i):origin['trace'][str(i)] for i in STEPS},'anchor')
    need([r['step'] for r in old+hist]==spec['checkpoints'] and origin['final_rng']==done['rng'],'schedule')
    prev=None
    for row in old+hist:
        need(row['previous']==prev and row['initial']==origin['initial'] and row['binding']==done['binding'] and
             row['trace']==origin['trace'][str(row['step'])],'full history')
        prev=sha(encode(row))
    need(prev==done['history'],'full terminal chain')


def verify(prior=None):
    p=HERE/'evidence';hist=read(p/'new-records.json');clock=read(p/'new-time-receipts.json');traces=read(p/'trace-suffix.json')
    done=read(p/'done.json');need(sha((p/'done.json').read_bytes())==DONE,'done bytes')
    spent=verify_delta(hist,clock,traces,done,(p/'depth-04.log').read_text())
    if prior is not None:
        verify_prefix(prior,hist,clock,traces,done)
        print('Cross-checked 25 records, three-block control traces and all 32 openings including 2 unclosed against PR37.')
    print(f'Seed 503: 5082/5082, charged {spent:.6f} s, left {BUDGET-spent:.6f} s. No accuracy result.')
    return spent


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--prior',type=Path,help='PR37 recovery directory containing evidence/');verify(p.parse_args().prior)
