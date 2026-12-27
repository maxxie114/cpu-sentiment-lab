"""Later availability probe using only previously anchored private metadata, not a local source file."""
from pathlib import Path
import argparse,hashlib,json,os,time
from return_stream import fetch,denial,digest,input_url,require,safe_call,LIMIT

def verify_index(data,expected):
    require(len(data)<8192 and digest(data)==expected,'custody anchor mismatch')
    v=json.loads(data);m=v['source_map'];w=v['witness'];t=m['record']['terminal'];link=digest(m['source_id'].encode('utf-8'))
    require(link==m['reference']==w['private_reference_digest'] and m['arm']==w['arm'],'reference mismatch')
    require(m['record']['done_hash']==w['done']==digest((json.dumps(v['done'],sort_keys=True,indent=2)+'\n').encode()),'completion mismatch')
    require(v['witness_digest']==digest((json.dumps(w,sort_keys=True,indent=2)+'\n').encode()),'witness mismatch')
    require(v['done']['terminal']==t and t['payload']==w['payload']==v['transfer']['sha256'] and 0<t['bytes']==w['bytes']==v['transfer']['bytes']<=LIMIT,'payload metadata mismatch')
    require(v['revoked_http'] in (401,403,404,410),'prior capability still open');return t

def main():
    p=argparse.ArgumentParser();p.add_argument('--index',type=Path,required=True);p.add_argument('--anchor',required=True);p.add_argument('--evidence',type=Path,required=True);a=p.parse_args();os.umask(0o077)
    require(a.index.is_file() and a.index.stat().st_size<8192 and not a.evidence.exists(),'tiny record only');t=verify_index(a.index.read_bytes(),a.anchor)
    require(t['bytes']==8193 and t['payload']=='e67729de31cb2abbbc6b852ac5be2391cbe887a2ba6e502273dad7400cc03e0f','invented artifact only')
    h=hashlib.sha256();link=input_url();result=fetch(link,t['bytes'],t['payload'],h.update);require(h.hexdigest()==t['payload'],'restored data mismatch');print('New retrieval validated solely against anchored custody index:',result['bytes'],'bytes. No local source read.',flush=True)
    marker=a.evidence.parent/'recheck-revoke-ok';deadline=time.monotonic()+95
    while not marker.exists() and time.monotonic()<deadline:time.sleep(.4)
    require(marker.read_text().strip()=='revoked','missing revoke confirmation');result['denial_status']=denial(link);result['source_opened']=False
    with a.evidence.open('x') as f:json.dump(result,f,sort_keys=True);f.write('\n')
    print('New capability post-revocation HTTP status',result['denial_status'])
if __name__=='__main__':safe_call(main)
