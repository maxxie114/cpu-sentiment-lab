"""Public-only lock check, no ML dependencies."""
import argparse,hashlib,json
from pathlib import Path
BASE=Path(__file__).resolve().parent
PIN='15fac3c773c01132a048ddd880e8c17944cdcc8de568df82835ac831a5fc80f4'

def h(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def r(p):return json.loads(p.read_bytes())
def need(v,why):
    if not v:raise ValueError(why)
def verify(screen=None,parent=None):
    src=BASE/'clause-transfer';lock=BASE/'protocol.json';need(h(lock)==PIN,'protocol');s=r(lock);need(len(s['source'])==7 and all(h(src/k)==v for k,v in s['source'].items()),'source')
    a=r(src/'screen-audit.json');need(h(src/'screen-audit.json')==s['screen_audit'] and h(src/'screen-report.json')==a['report'] and a['gate'] is True and a['protocol']==s['screen'] and a['receipt']==s['screen_receipt'],'screen audit')
    need(s['order']==['557-null','557-true','563-true','563-null'] and s['seeds']==[557,563] and len(set(s['schedules'].values()))==2,'pairing')
    need(s['training_pairs']==1133 and s['reserved_pairs']==284 and s['n_roots']==6047-2*284 and s['checkpoints']==[71,142,213,284] and s['steps']==284,'roster')
    need(s['epochs']==4 and s['lr']==.00018 and s['decay']==.02 and s['ce_weight']==.75 and s['synthetic_weight']==1 and s['smoothing']==.035 and s['budget_s']==360 and s['reservation_s']==105,'training rules')
    need(s['contrasts']==['true_minus_null','true_minus_parent','null_minus_parent'] and s['primary']==s['contrasts'][0] and s['draws']==20000 and s['rng']==20270103,'analysis')
    need(s['original_test_opened'] is False and s['anchor']=='old-l2sp-461' and s['nominee']=='unchanged seed201','scope')
    if screen:
        for k in ('protocol','report','audit','receipt'):
            f=screen/(k+'.json');expected={'protocol':s['screen'],'report':a['report'],'audit':s['screen_audit'],'receipt':s['screen_receipt']}[k];need(h(f)==expected,'earlier '+k)
        p=r(screen/'protocol.json');need(p['student_assets']['model.safetensors']==s['parent_model'] and p['roster']['training_digest']==s['train_digest'] and p['roster']['reserved_digest']==s['reserved_digest'],'model or inputs')
    if parent:need(h(parent)==s['parent_report'] and r(parent)['results'][s['anchor']]['model_sha256']==s['parent_model'],'parent')
    print('Verified 7 locked files, 2 paired seeds, 4 fixed endpoints, 1,136 task updates and 16 planned checkpoints. No new accuracy claim.')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--screen',type=Path);p.add_argument('--parent',type=Path);verify(**vars(p.parse_args()))
