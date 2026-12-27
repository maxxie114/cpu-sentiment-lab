"""Public pre-fit lock validation, standard library only."""
from pathlib import Path
import json,hashlib,argparse
ROOT=Path(__file__).resolve().parent
PIN='22e54a5d6e9fc667f9f08756a714b9b4529bd701a90e792859f11a3c5026052f'
def h(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_bytes())
def check(b,msg):
    if not b:raise ValueError(msg)
def verify(folder=ROOT,report=None,freeze=None,readout=None):
    f=folder/'protocol.json';check(h(f)==PIN,'protocol');s=read(f);p=folder/'transport'
    check(len(s['source'])==6 and all(h(p/k)==v for k,v in s['source'].items()),'source')
    check(s['trained_parameter']=='tokens.weight' and s['first_id']==104 and s['alpha']==.5 and s['divisor']==1024 and s['fit_cap_s']==360,'rule')
    check(s['architecture']['width']==256 and s['architecture']['layers']==3 and s['original_test_opened'] is False and s['nominee']=='unchanged seed201','model and scope')
    check(s['primary']=='full_minus_base' and s['contrasts']==['full_minus_base','full_minus_leading','leading_minus_base'] and s['rng']==20270102 and s['draws']==20000,'analysis')
    check(s['controls']==[m+'-l2sp-'+k for k in ['461','467'] for m in ['old','broad']] and set(s['prior'])==set(s['controls']),'parents')
    check(s['endpoints']==[k+'-'+v for k in s['controls'] for v in ('leading','full')] and len(set(i['model'] for i in s['prior'].values()))==4,'new endpoints')
    a=read(p/'readout.json');check(h(p/'readout.json')==s['readout'] and a['rows']==s['root_count']==6047 and a['manifest']==s['cache'] and a['teacher']==s['teacher'],'probe')
    if readout:check(h(readout)==s['readout'],'external readout')
    if report:
        check(h(report)==s['parent_report'],'external report');r=read(report);check(all(r['results'][k]['model_sha256']==v['model'] for k,v in s['prior'].items()),'prior endpoints')
    if freeze:
        check(h(freeze)==s['parent'],'external freeze');q={i['arm']+'-'+str(i['seed']):i['bundle_sha256'] for i in read(freeze)['arms']}
        check(all(q[k]['model.safetensors']==v['model'] and q[k]['model.json']==v['config'] for k,v in s['prior'].items()),'prior records')
    return s
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for n in ('report','freeze','readout'):p.add_argument('--'+n,type=Path)
    verify(**vars(p.parse_args()));print('Verified six locked files, four previous models, eight planned endpoints and three contrasts. Pre-fit only.')
