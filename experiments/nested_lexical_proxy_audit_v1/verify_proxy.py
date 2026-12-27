"""Portable record and independent distribution checks. Standard library only."""
import argparse,json,os
from pathlib import Path
from anchors import (ROOT,PLAN,FOLDS,SEEDS,VIEWS,METHODS,CONTROLS,TESTS,
                     chain,h,pin,load,need,enc)
from summaries import check,summarize

AGG='c7db3f96483f8aa7be6ef24e3e9e8fb6879f0c8883161f43e9ca1af4fc477eda'
LABEL={'aligned':'Aligned','uniform':'Ordinary','rotated':'Rotated','ratio':'Ratio','plain':'Plain'}

def table_rows(r,result):
    cells=r['folds'];out=[];n=result['decisions']
    for m in METHODS:
        z=result['policies'][m];t=z['agreement'];cos=z['cosine']
        out.append(f"| {LABEL[m]} | {z['correct']:,} | {100*z['correct']/n:.3f}% | {z['ce']:.5f} | {100*t['ratio']/n:.3f}% | {100*t['plain']/n:.3f}% |")
    for m in CONTROLS:
        for view in VIEWS:
            z=result['contrasts'][m][view];lo,hi=z['interval_pp']
            out.append(f"| {LABEL[m]} | {LABEL[view]} | {z['toward']} | {z['away']} | {z['net']:+d} | {z['pp']:+.3f} | [{lo:+.3f}, {hi:+.3f}] |")
    for m in CONTROLS:
        z=result['contrasts'][m]['specificity'];lo,hi=z['interval_pp'];u,v=z['per_seed_net']
        out.append(f"| {LABEL[m]} | {z['toward']} | {z['away']} | {u:+d} / {v:+d} | {z['pp']:+.3f} | [{lo:+.3f}, {hi:+.3f}] |")
    for k in FOLDS:
        f=cells[k];c=summarize({k:f})['contrasts'];pairs=[c[m][q]['per_seed_net'] for m in CONTROLS for q in VIEWS]
        out.append(f"| {k} | {f['roots']:,} | {f['disagree']} | "+' | '.join(f'{u:+d} / {v:+d}' for u,v in pairs)+' |')
    for m in METHODS:
        z=result['policies'][m];cos=z['cosine']
        out.append(f"| {LABEL[m]} | {z['mean_abs']:.4f} | {cos['ratio']:.5f} | {cos['plain']:.5f} |")
    for m in CONTROLS:
        for view in VIEWS:
            z=result['contrasts'][m][view];a,b=z['per_seed_net']
            out.append(f"| {LABEL[m]} | {LABEL[view]} | {a:+d} / {b:+d} | {z['both_toward']} | {z['both_away']} | {z['opposite']} |")
    for m in CONTROLS:
        for view in VIEWS:
            for flag in ('right','wrong'):
                z=result['contrasts'][m][view]['by_truth'][flag]
                out.append(f"| {LABEL[m]} | {LABEL[view]} {flag} | {z['decisions']:,} | {z['fixes']} | {z['losses']} | {z['net']:+d} | {z['delta_ce']:+.5f} |")
    return out


def parent_folder(path):
    # Normalize parent components in CLI arguments, without accepting symlinked inputs.
    base=Path(os.path.abspath(path));need(base.is_dir() and base==path.resolve(strict=True)==base.resolve(strict=True),'parent folder')
    return base

def run(lexical=None,students=None):
    pin(ROOT/'PLAN.md',PLAN);r=load(ROOT/'aggregate.json',AGG)
    need(set(r['source'])==set('anchors.py cached_inputs.py measure.py summaries.py test_operator.py test_proxy.py'.split()),'code list')
    for name,z in r['source'].items():pin(ROOT/name,z)
    need((lexical is None)==(students is None),'supply both extracted results folders or neither')
    lex=net=None
    if lexical is not None:
        lex=chain(parent_folder(lexical),'lexical',True);net=chain(parent_folder(students),'students',True)
    q=check(r,lex,net);rows=table_rows(r,q);text=(ROOT/'README.md').read_text().splitlines()
    need(len(set(rows))==len(rows)==28 and all(text.count(t)==1 for t in rows),'reported numerical rows')
    need((ROOT/'summary.json').read_bytes()==enc(q),'pooled output')
    need(all(z['margins']['aligned'][seed]['cosine'][v]>z['margins'][m][seed]['cosine'][v] for z in r['folds'].values() for seed in SEEDS for v in VIEWS for m in CONTROLS),'direction over eight comparisons')
    print('Verified 4 folds, 4,872 roots, 9,744 paired decisions, six intervals, 28 table rows.')
    if net:print('Original lexical and student freezes, purged inputs, query order, counts, CE and repair/regression totals agree.')
    for m in CONTROLS:
        z=q['contrasts'][m];a,b,c=[z[test] for test in TESTS]
        print(LABEL[m], 'ratio agreement net',a['net'],'plain net',b['net'],'ratio-only contrast (pp)',round(c['pp'],4),'bounds',[round(t,4) for t in c['interval_pp']])
    return q
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--lexical',type=Path);p.add_argument('--students',type=Path);run(**vars(p.parse_args()))
