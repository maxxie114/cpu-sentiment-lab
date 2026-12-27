from pathlib import Path
import sys,os,hashlib,math,zipfile,shutil,json
sys.path.insert(0,str(Path('gs-adapter-download').resolve()));import guard as g
R=Path('grouped-student-run-v1').resolve();P=Path('pr77-operator-v1');run='03b02fe6832e6b46c9d1c0de701c04901100de64eeed5c4a4279f607b7b38feb'
assert g.filehash(R/'lock.json')==run;assert not (R/'freeze.json').exists() and not (R/'scores').exists() and not (R/'execution.json').exists();assert not list((R/'arms').iterdir());assert (P/'targets-01.status').read_text().strip()=='0'
z=g.read(R/'targets.json');seal=g.filehash(R/'targets.json');assert (P/'targets-01.log').read_text().splitlines()[-1]=='targets '+seal;assert z['run']==run and z['receiving_slots']==264840 and z['teachers']==25;roster=g.read(R/'roster.json',g.read(R/'lock.json')['roster']);stats=[];digests=[];blocks=[];assert set(z['blocks'])==set(map(str,range(5)))
for i,b in sorted(z['blocks'].items()):
 m=roster['blocks'][i];v=b['summary'];assert m['n']==v['n']==52968 and v['pass_variation'] and v['changed']>=42375 and v['mean_abs_change']>.03 and b['probability_error']<1e-13;assert len(b['parts'])==5 and len(set(v['digests'].values()))==2;assert [r['query'] for r in b['parts']]==[10594,10594,10594,10593,10593];assert b['protocol']==g.digest(dict(run=run,block=int(i),order=m['fit'],inner=m['inner']['assignment']))
 for j,r in enumerate(b['parts']):
  p=R/'teachers'/i/str(j);g.exact(p,{'primary.npy','alternate.npy','record.json'});assert g.read(p/'record.json')==r and r['fold']==j and r['protocol']==b['protocol'];n=r['numerics'];assert r['fit']+r['query']==52968 and n['max_margin_gap']<1e-4 and n['newton']['gradient']<1e-7 and n['min_abs_margin']>n['margin_bound'];assert all(r[k]==m['inner']['folds'][j][k] for k in ('fold','fit','query','fit_hash','query_hash'))
  for k in ('primary','alternate'):
   fh=g.filehash(p/(k+'.npy'));assert fh==r[k];digests.append(fh)
  stats.append(r)
 blocks.append(dict(block=int(i),n=v['n'],changed=v['changed'],mean_absolute_shift=v['mean_abs_change']))
assert len(set(digests))==len(digests)==50;observed=g.stage_guard(R,0);print('All 25 fresh teachers and 50 distinct outputs rehashed; total',sum(x['query'] for x in stats));print('variation',blocks);print('max margin discrepancy',max(r['numerics']['max_margin_gap'] for r in stats));print('prestudent free',observed,'required',g.c.space(),'staged',g.allocated(R));key=g.save(P/'verified-teachers.json',dict(run=run,seal=seal,teachers=len(stats),arrays=len(digests),receiving_slots=sum(r['query'] for r in stats),blocks=blocks,free_at_check=observed));print('target seal',seal,'check hash',key)
