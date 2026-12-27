"""Portable verifier. Standard library only, including exact rational quantile selection."""
from pathlib import Path
from fractions import Fraction
from collections import Counter
import argparse,math,json
from identities import (ROOT,PLAN,GRAPH,PROTOCOL,AUDIT,REPORT,ALLOCATION,ROOTS,GROUPS,GIANT,DRAWS,RNG,
    FOLDS,STARTS,POLICIES,CONTROLS,sha,pin,load,tag,near,need,parents)
SEAL='0df93edfe6846b2b6c41a0f1e2ee69101b689630ecf0386e4926d42ade1d1c8d'
RESULT='6e94851026d56edac861294f07cd23d76073e6139021f763496565fb52a7813b'
PANELS={'all':'All roots','largest':'Largest group','remaining':'Remainder'}
METHOD={'rotated':'Rotation','uniform':'Ordinary','aligned':'Aligned'}

def count(x,n):return type(x) is int and 0<=x<=n

def membership(p,ref=None):
    need(p['graph']==GRAPH and p['block_commitment']==ALLOCATION and p['plan']==PLAN and p['protocol']==PROTOCOL and p['audit']==AUDIT,'membership commitments')
    need(tag(p['group_map']) and set(p['queries'])==set(FOLDS) and all(tag(t) for t in p['queries'].values()),'query map')
    hist={int(k):t for k,t in p['root_histogram'].items()};need(min(hist)>=1 and min(hist.values())>=1 and max(hist)==p['largest']==GIANT and hist[GIANT]==1,'unique largest')
    need(sum(hist.values())==p['groups']==GROUPS and sum(n*t for n,t in hist.items())==p['roots']==ROOTS,'group counts')
    if ref:
        g,s=ref[:2];need(g['profiles']['replication']['components_by_root_count']==p['root_histogram'],'prior groups')
        need(all(g['history'][k]['query_hash']==s['folds'][k]['query_hash']==p['queries'][k] for k in FOLDS),'external order')

def check_panel(p,n):
    methods=p['methods'];changes=p['changes'];need(p['roots']==n and p['decisions']==2*n and set(methods)==set(POLICIES) and set(changes)==set(CONTROLS),'panel structure')
    for z in methods.values():
        starts=z['starts'];need(set(starts)==set(STARTS) and all(count(t['correct'],n) and 0<=t['ce']<math.inf and (n-t['correct'])*math.log(2)<=n*t['ce']+1e-9 for t in starts.values()),'start values')
        need(z['correct']==sum(t['correct'] for t in starts.values()) and z['accuracy']==z['correct']/(2*n) and near(z['ce'],math.fsum(t['ce'] for t in starts.values())/2),'method totals')
    for m,z in changes.items():
        need(set(z['starts'])==set(STARTS),'paired starts');a,b=methods['aligned'],methods[m]
        for seed,t in z['starts'].items():
            i,j=[v['starts'][seed]['correct'] for v in (a,b)]
            need(count(t['fixed'],min(i,n-j)) and count(t['lost'],min(j,n-i)) and i-j==t['fixed']-t['lost'],'seed change')
        need(all(sum(y[k] for y in z['starts'].values())==z[k] for k in ('fixed','lost')) and z['net']==z['fixed']-z['lost']==a['correct']-b['correct'] and z['delta']==z['net']/(2*n) and near(z['loss_delta'],a['ce']-b['ce']),'paired totals')

def recombine(o):
    need(set(o)==set(PANELS),'subsets');need(GIANT<ROOTS,'set sizes')
    for part,n in [('all',ROOTS),('largest',GIANT),('remaining',ROOTS-GIANT)]:check_panel(o[part],n)
    for method in POLICIES:
        for seed in STARTS:
            full,one,rest=[o[k]['methods'][method]['starts'][seed] for k in PANELS]
            need(full['correct']==one['correct']+rest['correct'] and near(full['ce']*ROOTS,one['ce']*GIANT+rest['ce']*(ROOTS-GIANT)),'weighted recombination')
    for m in CONTROLS:
        for seed in STARTS:
            a,b,c=[o[k]['changes'][m]['starts'][seed] for k in PANELS]
            need(all(a[k]==b[k]+c[k] for k in ('fixed','lost')),'switch recombination')

def compare_parent(r,ref):
    src=ref[4]['pooled'];full=r['outputs']['all']
    for m in POLICIES:
        v=full['methods'][m];earlier=src['methods'][m]
        for seed in STARTS:
            z=v['starts'][seed];old=earlier['seeds'][seed]
            need(z['correct']==old['correct'] and near(z['ce'],old['ce']) and old['n']==ROOTS,'original counts and loss')
    for m in CONTROLS:
        orig=src['contrasts']['aligned_minus_'+m];z=full['changes'][m]
        need(z['fixed']==orig['fixed'] and z['lost']==orig['lost'] and z['delta']==orig['difference'] and near(z['loss_delta'],orig['ce_change']) and r['original_intervals'][m]==orig['interval'],'original effect')
        for seed in STARTS:need(all(z['starts'][seed][t]==orig['seeds'][seed][t] for t in ('fixed','lost')),'paired baseline')

def possible(value,net,sizes):
    # Authenticate that the reported endpoints are on the grid of a possible omission.
    for size in sizes:
        denominator=2*(ROOTS-size);left=round(value*denominator)
        if left/denominator==value and abs(net-left)<=2*size:return True
    return False

def deletion_checks(r,p):
    sizes=list(map(int,p['root_histogram']));need(set(r['leave_out'])==set(CONTROLS),'deletion endpoints')
    for method,t in r['leave_out'].items():
        a,b=[r['outputs'][k]['changes'][method] for k in ('all','remaining')];lo,hi=t['minimum'],t['maximum']
        need(lo<=b['delta']<=hi and all(possible(v,a['net'],sizes) for v in (lo,hi)),'omission range')
        need(all(count(t[k],GROUPS) for k in ('negative','ties','positive','reaching_one_pp')) and t['negative']+t['ties']+t['positive']==GROUPS,'number of exclusions')
        need((lo>0)==(t['positive']==GROUPS) and (lo<0)==(t['negative']>0) and (hi>0)==(t['positive']>0) and (lo>=.01)==(t['reaching_one_pp']==GROUPS) and (hi<.01)==(t['reaching_one_pp']==0),'signs and threshold')

def order_stats(hist,draws):
    # denominator:net refers to an entire bootstrap sample, not to an individual component.
    values=Counter();den=Counter();low=0
    for text,c in hist.items():
        d,t=map(int,text.split(':'));need(text==f'{d}:{t}' and type(c) is int and c>0 and d>0 and d%2==0 and -d<=t<=d,'resample cell')
        values[Fraction(t,d)]+=c;den[d//2]+=c;low+=int(t<=0)*c
    need(sum(den.values())==draws,'resample count');ranks=[(numer*draws+39)//40 for numer in (1,39)];seen=0;out=[]
    for v,c in sorted(values.items()):
        for i in ranks:
            if seen<i<=seen+c:out.append(float(v))
        seen+=c
    need(len(out)==2,'percentiles');return den,dict(interval=out,nonpositive=low)

def boot_checks(meta,hist):
    need(meta['draws']==DRAWS and meta['rng']==RNG and set(hist)==set(meta['controls'])==set(CONTROLS),'bootstrap design')
    copies=[meta[k] for k in ('zero','once','multiple')];need(sum(copies)==DRAWS and all(count(x,DRAWS) for x in copies),'multiplicity bins')
    cache=None
    for m in CONTROLS:
        den,z=order_stats(hist[m],DRAWS);need(z==meta['controls'][m],'resampled quantiles')
        need(min(den)==meta['root_min']>=GROUPS and max(den)==meta['root_max']<=GIANT*GROUPS and sum(d*c for d,c in den.items())==meta['root_sum'],'denominator summary')
        need(cache is None or cache==den,'common resamples');cache=den
    need(sum(c for n,c in cache.items() if n<GROUPS+GIANT-1)<=copies[0] and sum(c for n,c in cache.items() if n<GROUPS+2*(GIANT-1))<=sum(copies[:2]),'small draws')

def validate(p,r,freq,ref=None):
    membership(p,ref);need(r['plan']==PLAN and r['membership']==SEAL and r['original_audit']==AUDIT and r['original_report']==REPORT and r['graph']==GRAPH and r['new_predictions']==r['new_fits']==0,'scope')
    a=r['audit'];need(a['endpoints']==24 and a['decisions']==ROOTS*6 and a['checked_deletions']==GROUPS and a['checked_draws']==DRAWS and 0<=a['max_mean_ce_difference']<1e-12,'accounting')
    recombine(r['outputs']);deletion_checks(r,p);boot_checks(r['bootstrap'],freq)
    for m,net in [('rotated',139),('uniform',101)]:
        src=r['outputs']['all']['changes'][m];lo,hi=r['original_intervals'][m];need(src['net']==net and lo<=src['delta']<=hi,'parent result')
    if ref:compare_parent(r,ref)

def bound(v):return f'[{v[0]*100:+.3f}, {v[1]*100:+.3f}]'

def rows(r):
    out=[];o=r['outputs']
    for m in CONTROLS:
        for scope,label in PANELS.items():
            x=o[scope]['changes'][m];s=[x['starts'][j]['fixed']-x['starts'][j]['lost'] for j in STARTS]
            out.append(f"| {METHOD[m]} | {label} | {o[scope]['decisions']:,} | {x['fixed']} / {x['lost']} | {s[0]:+d} / {s[1]:+d} | {x['net']:+d} | {100*x['delta']:+.3f} | {x['loss_delta']:+.5f} |")
        z=r['leave_out'][m];out.append(f"| {METHOD[m]} | {100*z['minimum']:+.4f} | {100*z['maximum']:+.4f} | {z['positive']:,} / {z['ties']} / {z['negative']} | {z['reaching_one_pp']:,} |")
        t=r['bootstrap']['controls'][m];out.append(f"| {METHOD[m]} | {100*o['all']['changes'][m]['delta']:+.3f} | {bound(r['original_intervals'][m])} | {bound(t['interval'])} | {t['nonpositive']} |")
    for scope,label in PANELS.items():
        z=o[scope]['methods'];vals=[f"{v['correct']:,} ({100*v['accuracy']:.3f}%)" for v in [z[m] for m in POLICIES]]
        out.append(f"| {label} | {o[scope]['roots']:,} | "+' | '.join(vals)+' |')
        out.append(f"| {label} | "+' | '.join(f"{z[m]['ce']:.5f}" for m in POLICIES)+' |')
    return out

def run(students=None,structural=None):
    need((students is None)==(structural is None),'supply both parents');ref=parents(students,structural) if students else None
    pin(ROOT/'PLAN.md',PLAN);p=load(ROOT/'membership.json',SEAL);r=load(ROOT/'results.json',RESULT);freq=load(ROOT/'frequencies.json',r['distribution'])
    need(set(r['source'])==set('identities.py regroup.py sensitivity.py test_operator.py'.split()) and p['source']==r['source']['regroup.py'],'source inventory')
    for f,z in r['source'].items():pin(ROOT/f,z)
    validate(p,r,freq,ref);lines=rows(r);readme=(ROOT/'README.md').read_text().splitlines();need(len(lines)==len(set(lines))==16 and all(readme.count(l)==1 for l in lines),'numerical tables')
    print('Verified full / largest / remainder accounting, 16 table rows and 20,000 resamples per contrast.')
    if ref:print('Matched both public parent chains, query order, component size profile, prior endpoint totals and intervals.')
    for m in CONTROLS:
        print(METHOD[m], 'remainder (pp)',round(100*r['outputs']['remaining']['changes'][m]['delta'],4),'group interval (pp)',bound(r['bootstrap']['controls'][m]['interval']),'positive deletions',r['leave_out'][m]['positive'])
    return p,r
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--students',type=Path);p.add_argument('--structural',type=Path);run(**vars(p.parse_args()))
