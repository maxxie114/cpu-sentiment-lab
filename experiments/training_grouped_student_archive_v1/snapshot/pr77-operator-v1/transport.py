"""One ephemeral return at a time. No raw link, tensor bytes, or remote identifier printed or persisted by this program."""
import sys,time,os,re,hashlib,subprocess,fcntl,signal
from panel import *
sys.path.insert(0,str(W/'custody-kit'));import return_stream as t

def main():
 os.umask(0o077);fd=os.open('study-dispatch.lock',os.O_RDWR|os.O_NOFOLLOW);fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
 freeze_barrier();i=int(sys.argv[1]);assert 0<=i<30;seq=f'{i:02d}';folder=P/'custody';assert not (folder/(seq+'.json')).exists() and not (R/'witnesses'/(names[i]+'.json')).exists();assert len(list((R/'witnesses').glob('*.json')))==i
 v=rd(P/'storage-index.json',(P/'index.pin').read_text().strip());row=v['rows'][i];assert row['arm']==names[i] and row['number']==i and row['run']==run and g.hx(row['stored_id'].encode())==row['reference'];assert row==rd(P/'ids'/(seq+'.json'))
 assert 0<row['bytes']<=g.c.TRANSFER==t.LIMIT and H(R/'arms'/names[i]/'step-1104/state.pt')==row['payload'] and H(R/'arms'/names[i]/'done.json')==row['done'];g.stage_guard(R,30)
 assert len(sys.argv)==2 and not (P/('witness-'+seq+'.log')).exists();start=time.monotonic();entry=t.input_url();marker=folder/(seq+'.revoked');assert not marker.exists()
 # Buffer just this single verified response in RAM, never a second persisted download. This lets the issuer revoke before the CPU receiver finishes revalidating its roster.
 payload=bytearray(row['bytes']);count=0
 def write(b):
  nonlocal count
  end=count+len(b);assert end<=len(payload);payload[count:end]=b;count=end
 z=t.fetch(entry,row['bytes'],row['payload'],write);assert count==len(payload) and hashlib.sha256(payload).hexdigest()==row['payload'] and z['max_chunk']<=4096
 g.save(folder/(seq+'.transfer.json'),dict(arm=names[i],reference=row['reference'],checked_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),**z));print('Authenticated by precommitted size and SHA; buffered in memory only.',seq,count,flush=True)
 stop=time.monotonic()+120
 while not marker.exists() and time.monotonic()<stop:time.sleep(.25)
 assert marker.exists() and marker.read_text().strip()==row['reference'];status=t.denial(entry);del entry;assert status in (401,403,404,410)
 print('Revocation confirmed',status,flush=True);g.save(folder/(seq+'.denial.json'),dict(arm=names[i],reference=row['reference'],status=status))
 # This command is the unchanged PR77 CLI, not an override or a shortcut around inspection.
 with subprocess.Popen(['bash',str(P/'receive-one.sh'),seq,names[i],row['reference']],stdin=subprocess.PIPE) as job:
  with job.stdin as sink:
   data=memoryview(payload)
   for offset in range(0,len(data),65536):
    block=data[offset:offset+65536];assert sink.write(block)==len(block)
  assert job.wait()==0
 assert (P/('witness-'+seq+'.status')).read_text().strip()=='0';f=R/'witnesses'/(names[i]+'.json');w=rd(f);assert w==dict(arm=names[i],bytes=count,done=row['done'],payload=row['payload'],private_reference_digest=row['reference']);assert 'witness '+H(f) in (P/('witness-'+seq+'.log')).read_text().splitlines();g.stage_guard(R,30)
 g.save(folder/(seq+'.json'),dict(name=names[i],number=i,witness=H(f),reference=row['reference'],state_hash=row['payload'],bytes=count,private_return_sha=H(folder/(seq+'.transfer.json')),revocation_receipt=H(folder/(seq+'.denial.json')),receiver=H(P/('witness-'+seq+'.log')),elapsed=time.monotonic()-start));print('Verified return',i+1,'of 30.',flush=True)
if __name__=='__main__':t.safe_call(main)
