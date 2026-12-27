"""Link 30 confirmed fresh stored-file IDs to the exact recorded terminals. No remote access."""
from panel import *
from collections import Counter
import argparse

def entries():
 freeze_barrier();v=rd(P/'terminal-inventory.json');assert v['run']==run and v['targets']==tg and v['package']==pkg and v['protocol']==pin;rows=v['entries'];assert [z['arm'] for z in rows]==names and len(set(z['payload'] for z in rows))==30;return rows

def register(t):
 i=t['n'];rows=entries();assert i in range(30);z=rows[i];a=z['arm'];p=R/'arms'/a/'step-1104/state.pt';assert str(p)==t['path'] and t['filename']==p.name and t['fileId']==t['artifactId'] and re.fullmatch(r'[a-z0-9]{25}',t['fileId'])
 assert (p.stat().st_size,H(p))==(z['bytes'],z['payload']);assert H(p.parent.parent/'done.json')==z['done']
 folder=P/'ids';f=folder/f'{i:02d}.json';assert not f.exists() and all(rd(y)['stored_id']!=t['fileId'] for y in folder.glob('*.json'));g.save(f,dict(**z,stored_id=t['fileId'],reference=g.hx(t['fileId'].encode('utf8')),number=i,run=run));return True

def combine():
 rows=entries();g.exact(P/'ids',{f'{i:02d}.json' for i in range(30)});lookup=[rd(P/'ids'/f'{i:02d}.json') for i in range(30)]
 for i,(x,y) in enumerate(zip(rows,lookup)):
  assert all(x[k]==y[k] for k in x) and y['reference']==g.hx(y['stored_id'].encode('utf8')) and y['number']==i and y['run']==run
 assert len({y['stored_id'] for y in lookup})==len({y['reference'] for y in lookup})==30
 k=g.save(P/'storage-index.json',dict(source_manifest=H(P/'terminal-inventory.json'),teacher_backup={'id':os.environ['PRIVATE_TEACHER_BACKUP_ID'],'sha256':H(P/'private-pr77-teachers.zip')},rows=lookup));print('Registered 30 distinct private object IDs. Index SHA',k)

if __name__=='__main__':
 if sys.argv[1]=='add':assert register(json.load(sys.stdin))
 elif sys.argv[1]=='combine':combine()
 elif sys.argv[1]=='list':print(json.dumps([str(R/'arms'/z['arm']/'step-1104/state.pt') for z in entries()]))
 else:raise ValueError('bad action')
