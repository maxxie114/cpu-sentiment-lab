"""No-model storage probe. Only accepts the declared invented payload and an isolated new fixture."""
import argparse,hashlib,json,os,sys,stat,shutil,time
from pathlib import Path
from return_stream import digest,require,input_url,relay,fetch,denial,safe_call,CHUNK,LIMIT

PIN='3d5e91994ad96f56d6d9d73a2a30179b10b68f5de0d366d804169b6d103fc08e'
FILES={'guard.py':'6e5020eca5317bf35e495833fab2872b985d90e9748db1719503890263177562','contracts.py':'e66a7108e58ea0e55ffd6d94110e0fcc699c33337fe81f17f83d4ef397b5c881','execute.py':'dfe758eb4934a26b6b5b9df385860f18be96794a280e77af2ef76869fa1de0e7','protocol.json':PIN}
ARM='0-601-uniform';STEP=1104

def make_bytes():
    header=b'ARTIFICIAL RECOVERY TRANSPORT FIXTURE ONLY. NOT A MODEL. NO DATASET.\n'
    return (header+b''.join(hashlib.sha256(b'invented-probe-v1|'+str(j).encode()).hexdigest().encode()+b'\n' for j in range(130)))[:8193]

def module(folder):
    for f,tag in FILES.items():require(digest((folder/f).read_bytes())==tag,'PR77 binding')
    sys.path.insert(0,str(folder));import guard
    require(Path(guard.__file__).resolve().parent==folder and guard.c.TRANSFER==LIMIT and ARM==guard.names()[0],'guard origin');return guard

def toy_record(root,gd):
    arm=root/'arms'/ARM;step=arm/f'step-{STEP:04d}';p=step/'state.pt';done=arm/'done.json';data=make_bytes()
    terminal=dict(payload=digest(data),step=STEP,bytes=len(data));obj={'kind':'invented-non-model','terminal':terminal,'arm':ARM}
    require(gd.read(done)==obj and gd.filehash(p)==terminal['payload'] and p.stat().st_size==len(data),'fixture mismatch');return dict(terminal=terminal,done_hash=gd.filehash(done))

def make(root,gd):
    require(not any(root.iterdir()),'fresh area only');arm=root/'arms'/ARM;step=arm/f'step-{STEP:04d}';step.mkdir(parents=True);(root/'witnesses').mkdir();data=make_bytes()
    with (step/'state.pt').open('xb') as f:f.write(data);f.flush();os.fsync(f.fileno())
    gd.save(arm/'done.json',{'kind':'invented-non-model','terminal':dict(payload=digest(data),step=STEP,bytes=len(data)),'arm':ARM});print('Created artificial bytes',len(data),'SHA-256',digest(data))

def mapping(root,gd,source_id):
    r=toy_record(root,gd);require(source_id and source_id==source_id.strip() and source_id.isalnum() and len(source_id)>12,'full private identity required')
    v=dict(kind='private source map / artificial not a checkpoint',source_id=source_id,reference=digest(source_id.encode('utf-8')),arm=ARM,protocol=PIN,record=r)
    gd.save(root/'source-map.json',v);print('Private ID bound as SHA-256 of UTF-8, no newline. No URL recorded.')

def mapped(root,gd):
    m=gd.read(root/'source-map.json');r=toy_record(root,gd);require(r==m['record'] and m['protocol']==PIN and m['arm']==ARM and digest(m['source_id'].encode('utf-8'))==m['reference'],'metadata mismatch');return r,m

def witness(root,gd):
    r,m=mapped(root,gd);path=root/'witnesses'/(ARM+'.json');require(stat.S_ISFIFO(os.fstat(0).st_mode),'stdin must be pipe')
    gd.receipt(path,root,ARM,r,sys.stdin.buffer,m['reference']);verified=gd.witnesses(root,{ARM:r},False)
    require(set(verified)=={ARM} and verified[ARM]==gd.filehash(path),'receipt verification')
    try:gd.witnesses(root,{k:r for k in gd.names()},True)
    except ValueError as e:require(str(e)=='recovery receipts','unexpected failure')
    else:raise ValueError('one receipt must never freeze the full panel')
    print('PR77 receipt() and witnesses() accepted pipe; complete thirty-arm gate correctly remains closed.',flush=True)

def send(root,gd,adapter,kind):
    r,m=mapped(root,gd);url=input_url();key='object' if kind=='relay' else 'metadata'
    if kind=='relay':
        t=r['terminal'];cmd=[sys.executable,'-B',str(Path(__file__).resolve()),'witness','--root',str(root),'--adapter',str(adapter)]
        result=relay(cmd,t['bytes'],t['payload'],url);gd.witnesses(root,{ARM:r},False)
    else:
        f=root/'custody.json';data=bytearray();result=fetch(url,f.stat().st_size,gd.filehash(f),data.extend)
        require(len(data)<8192 and json.loads(data)==gd.read(f) and json.loads(data)['source_map']==m,'metadata readback');result['metadata_matches']=True
    gd.save(root/(key+'-transport.json'),result);print(key,'verified:',result['bytes'],'bytes,',result['data_chunks'],'chunks, max',result['max_chunk'],'HTTP',result['http'],flush=True)
    # A one-time bounded wait in this ephemeral process for the operator's positive revocation receipt.
    if not (root/(key+'-revoke-ok')).exists():
        deadline=time.monotonic()+95
        while not (root/(key+'-revoke-ok')).exists() and time.monotonic()<deadline:time.sleep(.4)
    require((root/(key+'-revoke-ok')).read_text().strip()=='revoked','missing revoke signal')
    status=denial(url);gd.save(root/(key+'-denied.json'),dict(http=status,served_payload=False));print(key,'post-revocation HTTP status',status)

def index(root,gd):
    r,m=mapped(root,gd);path=root/'witnesses'/(ARM+'.json');w=gd.read(path);proof=gd.witnesses(root,{ARM:r},False)
    transport=gd.read(root/'object-transport.json');require(w['payload']==transport['sha256']==r['terminal']['payload'] and w['bytes']==transport['bytes'] and w['private_reference_digest']==m['reference'],'custody identity')
    v=dict(kind='private durable index: invented proof only',source_map=m,witness=w,witness_digest=proof[ARM],transfer=transport,revoked_http=gd.read(root/'object-denied.json')['http'],done=gd.read(root/'arms'/ARM/'done.json'))
    require(len(gd.encode(v))<8192,'metadata bound');gd.save(root/'custody.json',v);print('Custody index prepared, no URI or release reference included.')

def main():
    ap=argparse.ArgumentParser();ap.add_argument('stage',choices=['make','map','relay','witness','index','metadata']);ap.add_argument('--root',required=True,type=Path);ap.add_argument('--adapter',required=True,type=Path);a=ap.parse_args();root=a.root;os.umask(0o077)
    require(root.name.startswith('tiny-custody-') and root==root.resolve() and root.is_dir() and root!=a.adapter and root not in a.adapter.parents and a.adapter not in root.parents and a.adapter==a.adapter.resolve(),'isolated fixture only');require(shutil.disk_usage(root).free>1010000000,'reserve');gd=module(a.adapter);gd.clean_tree(root)
    if a.stage=='make':make(root,gd)
    elif a.stage=='map':mapping(root,gd,sys.stdin.readline().strip())
    elif a.stage=='witness':witness(root,gd)
    elif a.stage=='index':index(root,gd)
    else:send(root,gd,a.adapter,a.stage)
if __name__=='__main__':safe_call(main)
