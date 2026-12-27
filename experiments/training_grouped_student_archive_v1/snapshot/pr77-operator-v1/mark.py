"""Only record a positive external revocation acknowledgment, never request or regenerate a URL."""
from panel import *
os.umask(0o077);n=int(sys.argv[1]);expected=sys.argv[2];x=rd(P/'storage-index.json','f559e93cf82c5f78d168ba58d5144ebf46b8413f76e50dfa2af0b18216e0d56e')['rows'][n];assert x['number']==n and x['stored_id']==expected;d=P/'custody';p=d/f'{n:02d}.transfer.json';y=rd(p);assert x['arm']==y['arm'] and x['payload']==y['sha256'] and x['bytes']==y['bytes'] and x['reference']==y['reference'] and y['http']==200 and y['verified_before_final_byte'];f=d/f'{n:02d}.revoked'
with f.open('x') as t:t.write(x['reference']+'\n');t.flush();os.fsync(t.fileno())
g.sync(d)
