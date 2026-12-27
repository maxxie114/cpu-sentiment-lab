"""Offline aggregate pin and design checks. Private controls are not required."""
import hashlib
import json
from pathlib import Path


def require(condition, why):
    if not condition:
        raise ValueError(why)


def check(folder):
    p=folder/'protocol.json';spec=json.loads(p.read_bytes());source=folder/'depth-v1'
    require(hashlib.sha256(p.read_bytes()).hexdigest()=='867dafff986f89998faf34a57c022cdff3ec79951dee4588abd72601840ff599','lock pin')
    require(spec['arms']==[f'{s}-depth6' for s in [503,509,521]] and spec['primary']=='depth6_minus_replay','arms')
    require(spec['arch']['layers']==6 and spec['shared_blocks_zero_based']==[0,2,5],'depth')
    require(spec['updates']==5082 and len(spec['checkpoints'])==25 and spec['checkpoints'][-1]==5082,'endpoint')
    require(spec['original_test_opened'] is False and spec['nominee']=='unchanged seed201','split')
    for k,h in spec['sources'].items():
        require(hashlib.sha256((source/k).read_bytes()).hexdigest()==h,'source: '+k)
    for field in ('initial','shared','control','plan','final_rng'):
        require(len({s[field] for s in spec['origin'].values()})==3,field)
    for r in spec['origin'].values():
        require(r['shared']!=r['initial'] and set(r['trace'])==set(map(str,spec['checkpoints'])),'trace inventory')
    pilot=json.loads((source/'probe.json').read_bytes())
    require(pilot['chosen_depth']==6 and spec['per_seed_cap_s']==pilot['per_seed_ceiling']==2400,'screen')
    require(pilot['probes']['6']['peak_process_mib']<=2800 and pilot['probes']['6']['projected_per_seed_s']*1.2+45<=2400,'feasibility')
    require(pilot['probes']['6']['blocks']==2*pilot['probes']['3']['blocks'],'blocks')
    print('Pre-fit pins, three paired starts, six-block screen and 75 trace references verified.')


if __name__=='__main__':check(Path(__file__).resolve().parent)
