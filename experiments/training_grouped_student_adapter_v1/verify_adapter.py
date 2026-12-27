"""Check protocol and artificial results offline. No data, light model or scheduler dependency."""
import argparse,json,math,sys,ast
from pathlib import Path
import guard as g,contracts as c
from guard import check,ROOT,read,pin,filehash
FAULTS={'overdue reservation','altered payload','altered rng','altered ledger','wrong optimizer step','repeated training','early freeze','unverified backup','same-inode backup','wrong backup bytes','concurrent writer','outcome before seal',*('blocked repeat '+s for s in ('score','audit','fit','targets','freeze'))}

def validate_protocol(p):
    check(g.encode(p)==g.encode(g.specification()),'protocol identity');x=p['plan'];check(x['arms']==30 and len(set(x['order']))==30 and x['seeds']==[601,607] and x['targets']==264840 and x['inner_fits']==25,'grid')
    check(x['stops']==[276,552,828,1104] and x['updates']==33120 and x['decisions']==36282 and x['per_method']==12094 and x['analysis']['net_min']==121 and x['analysis']['positive_blocks']==4,'training or gate')
    check(p['initial_bytes']==1458500000 and p['prestudent_bytes']==1450500000 and p['floor']==1000000000 and x['reservations']==90,'full reserve')
    for name in ('execute.py','runtime.py','students.py','analysis.py','independent.py'):
        src=ast.parse((ROOT/name).read_text());mods={n.module for n in ast.walk(src) if isinstance(n,ast.ImportFrom)}|{alias.name for n in ast.walk(src) if isinstance(n,ast.Import) for alias in n.names}
        check('synthetic' not in mods and not any(str(t).startswith('test_') for t in mods),'fixture dependency')
        if name=='independent.py':check('analysis' not in mods,'evaluator dependency')

def validate_synthetic(d):
    t=d['toy'];z=d['evaluation_shape'];check(t['real_fits']==t['real_predictions']==0 and t['kind']=='artificial fixture only; no SST outcomes' and d['initial_draft_models_reproduced'] is True,'synthetic boundary')
    check(t['architecture']==dict(vocab_size=176,width=8,layers=2,heads=2,max_len=16,dropout=.12,lexical=4) and t['queries']==300 and t['training_rows']==600,'fixture size')
    check(t['outer_blocks']==5 and t['inner_models']==25 and t['dual_solver_arrays']==50 and t['students']==t['terminal_states']==t['verified_copies']==30 and t['starts']==2 and t['policies']==3,'fixture coverage')
    check(t['verified_prefix']==5 and t['closed_reservations']==90 and t['optimizer_steps']==360 and t['decisions_checked']==1800 and t['groups']==298 and t['draws']==20000,'synthetic accounting')
    check(t['model_runtime_matched'] is True and t['real_architecture_initializations']==2 and t['independent_evaluation'] is True and 0<t['synthetic_bytes']<16000000,'initialization and audit')
    check(set(t['rejected_faults'])==FAULTS and len(t['rejected_faults'])==len(FAULTS)==17,'fault coverage')
    check(z['artificial_only'] is True and z['draw_totals_agree'] is True and z['decisions']==36282 and z['groups']==z['omissions_per_control']==5213 and z['largest']==436 and z['paired_draws']==20000,'full-size arithmetic')

def validate_snapshot(a):
    check(g.encode(a)==g.encode(c.disk(a['free'])) and a['enough_for_staging'] is False and a['enough_for_students'] is False,'recorded admission')

def run(preflight=None,**parents):
    check(not parents or set(parents)==set(c.PINS),'parent folders');check(len({p is None for p in parents.values()})<=1,'all parent folders together')
    p=read(ROOT/'protocol.json');validate_protocol(p);validate_synthetic(read(ROOT/'synthetic.json'));validate_snapshot(read(ROOT/'admission.json'))
    if preflight:
        z=c.load(preflight/'preflight.json',g.PREFLIGHT);pin(preflight/'contracts.py',g.PLANLIB);pin(preflight/'verify_preflight.py',g.VERIFIER)
        for n,h in z['sources'].items():pin(preflight/n,h)
        check(z['configuration']==p['plan'] and z['parents']==p['parents'] and z['plan']==c.PLAN,'preflight linkage');print('PR76 evidence and source bindings match.')
    if parents.get('student'):
        a,b,r,l,graph,t=c.parents(**parents);check(c.timing(t)['passes'] and graph['proposed']['assignment']==p['plan']['assignment'],'parent commitments')
        if preflight:check(c.digest(a['initial'])==z['runtime']['pristine_reference_commitment'] and c.digest(a['runtime'])==z['runtime']['runtime_commitment'],'runtime linkage')
        print('Verified PR54/63/64/66/72 sources and contracts.')
    print('Full grid implementation: 25 planned teachers, 30 planned students. Synthetic: 30 tiny models, 17 rejection scenarios, 36,282 generated decisions in the separate scale test. No SST fits or results.')
    print('Recorded admission: BLOCKED. Check present space separately. Protocol SHA-256:',filehash(ROOT/'protocol.json'));return p
if __name__=='__main__':
    u=argparse.ArgumentParser()
    for name in ('preflight',*c.PINS):u.add_argument('--'+name,type=Path)
    run(**vars(u.parse_args()))
