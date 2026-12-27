"""Bridge the public source and measurements to three optional, prior public archives."""
import argparse,os
from pathlib import Path
from anchors import (FOLDS,ROOT,PRIOR,PINS,pin,load,chain,h,need,enc,SEEDS)
from aggregates import (PLAN,SEAL,SETS,HALVES,CONTROLS,verify,memberships,reduce_group)
OUT='dbeab331f5ddce284cf03e12e40070e03c883b051db36d234913a38b82b0f1fa'
CODES={'aggregates.py','anchors.py','cohorts.py','join.py','test_census.py','test_operator.py'}
GROUP={'higher':'Less familiar','lower':'More familiar'};CTL={'rotated':'Rotation','uniform':'Ordinary'}

def stamp(path):
    p=Path(os.path.abspath(path));need(path.resolve(strict=True)==p==p.resolve(strict=True),'noncanonical input');return p

def fmt_pair(z):return ' / '.join(f'{i:+d}' if i else '0' for i in z)

def display(cov,r,result):
    lines=[]
    for scope in SETS:
        for g in HALVES:
            t=result[scope][g];tag=scope.title();label=GROUP[g];values=t['methods']
            lines.append(f"| {tag} | {label} | {t['roots']:,} | {100*t['mean_novelty']:.2f}% | {t['mean_length']:.2f} | {t['unseen_unigram_roots']:,} |")
            scores=[f"{values[m]['correct']:,} ({100*values[m]['accuracy']:.3f}%)" for m in ['aligned','uniform','rotated']]
            lines.append(f"| {tag} | {label} | {t['decisions']:,} | "+' | '.join(scores)+' |')
            ce=' | '.join(f"{values[m]['ce']:.5f}" for m in ['aligned','uniform','rotated'])
            lines.append(f"| {tag} | {label} | {ce} |")
        for m in CONTROLS:
            for g in [*HALVES,'interaction']:
                t=result[scope][g]['changes'][m] if g!='interaction' else result[scope][g][m]
                label=GROUP.get(g,'Difference');net=f"{t['net']:+d}";counts=f"{t['fixed']} / {t['lost']}" if g!='interaction' else '—'
                bound='—'
                if 'interval' in t:
                    a,b=t['interval'];bound=f'[{100*a:+.3f}, {100*b:+.3f}]'
                lines.append(f"| {scope.title()} | {CTL[m]} | {label} | {counts} | {net} | {t['delta']*100:+.3f} | {bound} | {t['loss_delta']:+.5f} |")
        for k in FOLDS:
            groups={g:reduce_group(cov,r['folds'],scope,g,[k]) for g in HALVES}
            pairs=' | '.join(fmt_pair(groups[g]['changes'][m]['seed_net']) for m in CONTROLS for g in HALVES)
            lines.append(f"| {scope.title()} | {k} | {groups['higher']['roots']} / {groups['lower']['roots']} | {pairs} |")
    for k,z in cov['folds'].items():
        t=z['tie'];need(t['last_higher']==t['first_lower'],'reported boundary')
        lines.append(f"| {k} | {z['roster']['fit']:,} | {z['pairs']:,} | {t['last_higher']} | {t['higher_at_edge']} / {t['lower_at_edge']} |")
    return lines

def run(sparse=None,lexical=None,students=None):
    pin(ROOT/'PLAN.md',PLAN);cov=load(ROOT/'membership.json',SEAL);r=load(ROOT/'outcomes.json',OUT)
    need(cov['source']==r['sources']['cohorts.py'] and set(r['sources'])==CODES,'sources')
    for f,tag in r['sources'].items():pin(ROOT/f,tag)
    need(len({v is None for v in (sparse,lexical,students)})==1,'supply all three reference inputs or none')
    lex=net=prior=None
    if students:
        prior=load(stamp(sparse),PRIOR);lex=chain(stamp(lexical),'lexical',True);net=chain(stamp(students),'students',True)
    memberships(cov,lex,net,prior);q=verify(cov,r,net);need((ROOT/'summary.json').read_bytes()==enc(q),'summary')
    lines=display(cov,r,q);doc=(ROOT/'README.md').read_text().splitlines();need(len(set(lines))==len(lines)==36 and all(doc.count(line)==1 for line in lines),'displayed values')
    print('Verified 4,872 distinct roots, 24 endpoints, 29,232 cached decisions, six paired intervals and all 36 public numerical rows.')
    if net:print('PR53 purges, PR63 lexical dictionary commitments and PR67 student counts, losses and paired switches agree.')
    for m in CONTROLS:
        v=q['full']['interaction'][m];print(CTL[m], 'net changes (less / more familiar)',*[q['full'][g]['changes'][m]['net'] for g in HALVES], 'difference (pp)',round(100*v['delta'],4),[round(100*b,4) for b in v['interval']])
    print('Matched sensitivity per half:',q['balanced']['higher']['roots'],'roots; no new training or prediction.')
    return q
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('sparse','lexical','students'):p.add_argument('--'+k,type=Path)
    run(**vars(p.parse_args()))
