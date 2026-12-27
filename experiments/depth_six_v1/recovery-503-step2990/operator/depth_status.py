from pathlib import Path
import hashlib,json,sys,datetime

def sha(f):
    h=hashlib.sha256()
    with f.open('rb') as handle:
        for chunk in iter(lambda:handle.read(1<<20),b''):h.update(chunk)
    return h.hexdigest()

read=lambda p:json.loads(p.read_bytes());run=Path('depth-run-v1');pin='867dafff986f89998faf34a57c022cdff3ec79951dee4588abd72601840ff599';assert sha(run/'protocol.json')==pin
spec=read(run/'protocol.json');steps=spec['checkpoints']

def check_arm(seed,kind='latest'):
    name=f'{seed}-depth6';d=run/'arms'/name;o=spec['origin'][str(seed)];assert name in spec['arms']
    binding=hashlib.sha256(json.dumps(dict(protocol=pin,seed=int(seed),arm='depth6',plan=o['plan']),sort_keys=True,separators=(',',':')).encode()).hexdigest()
    prev=None;paths=sorted(d.glob('step-*/record.json'));assert [p.parent.name for p in paths]==[f'step-{s:04d}' for s in steps[:len(paths)]]
    current=0;peak=0;last=None
    for p,j in zip(paths,steps):
        row=read(p);assert row['step']==j and row['previous']==prev and row['binding']==binding and row['initial']==o['initial'] and row['trace']==o['trace'][str(j)]
        if kind=='all' or p==paths[-1]:assert sha(p.parent/'state.pt')==row['payload']
        prev=sha(p);current=j;peak=max(peak,row['peak_mib']);last=datetime.datetime.fromtimestamp(p.stat().st_mtime,datetime.timezone.utc).isoformat(timespec='seconds')
    if (d/'done.json').exists():
        done=read(d/'done.json');assert done['steps']==current==5082 and done['initial']==o['initial'] and done['rng']==o['final_rng'] and done['history']==prev and done['endpoint']==sha(d/'endpoint.safetensors') and done['charged_s']<=spec['per_seed_cap_s']
    return dict(seed=seed,step=current,last_commit_utc=last,peak_mib=peak,checkpoints=len(paths),complete=(d/'done.json').exists())

if __name__=='__main__':
    status=[check_arm(s,'all' if '--all' in sys.argv else 'latest') for s in (503,509,521)]
    for q in status:print(q)
    print('total committed',sum(q['step'] for q in status),'remaining',15246-sum(q['step'] for q in status),'freeze',(run/'freeze.json').exists(),'scoring',Path('depth-dev-v1').exists())
