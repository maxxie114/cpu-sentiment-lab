"""Portable check for the add-back intervention. No model or private record access."""
import argparse,math
from collections import Counter
from fractions import Fraction
from pathlib import Path
import check_plan as cfg,verify_design as d
from verify_design import load,sha,pin,need,valid,near,BLOCKS,OLD,ROOTS,N,ROWS,FIT,VIEWS,HERE
PROTOCOL='1d29380c403df99cf18d774c8a44d0a49d689472028b224efef4407c85d266f5'
PACKAGE='ffbb65225a1ceddf0c25719c10d230a8fdfd7d0aa52adcb752ee793ac063581d'

def count(value,limit):return type(value) is int and 0<=value<=limit

def check_freeze(f,s):
    need(f['protocol']==PROTOCOL and f['package']==PACKAGE and set(f['ledger'])==set(f['records'])==set(s['cells']),'freeze inventory');hashes=[]
    for name,t in f['records'].items():
        k,v=name.split('-');b=s['blocks'][k];need(t['block']==k and t['method']==v and t['protocol']==PROTOCOL and t['n_fit']==b['fit'] and t['n']==b['queries'] and all(b[x]==t[x] for x in ('query_hash','fit_hash')),'cell identity')
        need(all(valid(t[z]) for z in ('score','check','vocab','scale')) and valid(f['ledger'][name]) and t['width']>0 and count(t['empty'],t['n']) and t['unknown']>=0,'features and hashes');hashes.extend([t['score'],t['check']])
        a=t['numerics'];grad=a['newton']['gradient'];need(0<=grad<1e-7 and 0<=a['max_margin_gap']<1e-4 and a['min_abs_margin']>a['margin_bound']>=0 and near(a['margin_bound'],math.sqrt(2)*grad/.25) and abs(a['lbfgs']['objective']-a['newton']['objective'])<1e-6,'solver checks')
        need(t['cpu_s']>0 and t['elapsed_s']>0 and 0<t['peak_mib']<=4096,'resource records')
    need(len(set(hashes))==20,'paired array inventory')
    for k in BLOCKS:
        a,b=[f['records'][k+'-'+v] for v in VIEWS];need(all(a[t]==b[t] for t in ('width','unknown','empty','vocab')) and a['scale']!=b['scale'],'feature alignment')

def metric(z,n):
    need(z['n']==n and count(z['correct'],n) and z['accuracy']==z['correct']/n,'metric count')
    need(0<=z['ce']<math.inf and near(z['ce']*n,z['loss_sum']) and z['loss_sum']+1e-8>=(n-z['correct'])*math.log(2),'loss')

def effect(t,n):
    a,b=t['grouped'],t['historical'];metric(a,n);metric(b,n);i,j=a['correct'],b['correct']
    need(count(t['fixed'],min(i,n-j)) and count(t['lost'],min(j,n-i)) and t['net']==t['fixed']-t['lost']==i-j and t['delta']==t['net']/n and near(t['loss_delta'],a['ce']-b['ce']),'paired change')

def total(t,items):
    for side in ('grouped','historical'):
        need(all(sum(z[side][k] for z in items)==t[side][k] for k in ('n','correct')) and near(math.fsum(z[side]['loss_sum'] for z in items),t[side]['loss_sum']),'weighted totals')
    need(all(sum(z[k] for z in items)==t[k] for k in ('fixed','lost','net')),'switch totals')

def verify_panels(r,s,refs=None):
    full=r['full'];sub=r['common'];b=r['balances'];need(set(full)==set(BLOCKS)|{'all'} and set(sub)==set(OLD)|{'all'} and set(b)==set(BLOCKS),'populations')
    for k,t in full.items():
        n=ROOTS if k=='all' else s['blocks'][k]['queries'];need(set(t)==set(VIEWS),'full views')
        if k!='all':
            a=b[k];p=s['blocks'][k];need(count(a['added_positive'],p['added']) and count(a['query_positive'],n) and count(a['previous_positive'],FIT) and a['fit_positive']==a['previous_positive']+a['added_positive'],'restoration balance')
            if refs:
                old=refs[2]['blocks'][k];need(old['query_positive']==a['query_positive'] and old['fit_positive']==a['previous_positive'],'historical balance')
        for v,z in t.items():
            effect(z,n)
            if refs:need(z['historical']==(refs[2]['all_grouped'][v] if k=='all' else refs[2]['blocks'][k]['methods'][v]),'grouped baseline')
    prev=sum(x['previous_positive'] for x in b.values());added=sum(x['added_positive'] for x in b.values());need(prev%4==0 and 0<=prev//4-added<=ROWS-cfg.POOL,'shared class accounting')
    for k,t in sub.items():
        n=N if k=='all' else d.SAMPLES[int(k)-1];need(set(t)==set(VIEWS),'common views')
        for v,z in t.items():
            need(set(z)=={'old','add','residual'},'three comparisons');a,w,h=[z[x] for x in ('add','residual','old')]
            for x in (a,w,h):effect(x,n)
            need(a['grouped']==w['grouped'] and a['historical']==h['grouped'] and w['historical']==h['historical'] and a['net']+h['net']==w['net'] and near(a['loss_delta']+h['loss_delta'],w['loss_delta']),'telescoping joins')
            if refs:need(h==refs[2]['paired'][k][v],'prior paired result')
            if refs and k!='all':
                record=refs[3][4][int(k)]['methods'][v];need(record['correct']==h['historical']['correct'] and near(record['ce'],h['historical']['ce']),'PR63 comparison')
    for v in VIEWS:
        t=full['all'][v];z=sub['all'][v];total(t,[full[k][v] for k in BLOCKS]);need(r['won_blocks'][v]==sum(full[k][v]['net']>0 for k in BLOCKS),'block wins')
        for kind,a in z.items():total(a,[sub[k][v][kind] for k in OLD])
        for side in ('grouped','historical'):
            need(count(t[side]['correct']-z['add'][side]['correct'],ROOTS-N) and t[side]['loss_sum']>=z['add'][side]['loss_sum'],'nested panels')
        need(t['fixed']>=z['add']['fixed'] and t['lost']>=z['add']['lost'] and t['fixed']+t['lost']-z['add']['fixed']-z['add']['lost']<=ROOTS-N,'nested switches')
        need(z['old']['net']==-cfg.DEFICIT[v] and r['recovered_fraction'][v]==z['add']['net']/cfg.DEFICIT[v],'recovered fraction')
    need(r['half_ratio'] is (2*sub['all']['ratio']['add']['net']>=cfg.DEFICIT['ratio']),'half criterion')

def exact(h,draws):
    sizes=Counter();dist=Counter()
    for key,n in h.items():
        q,change=map(int,key.split(':'));need(key==f'{q}:{change}' and type(n) is int and n>0 and q>0 and abs(change)<=q,'draw cell');sizes[q]+=n;dist[Fraction(change,q)]+=n
    need(sum(sizes.values())==draws,'sample count');cut=[(draws*t+39)//40 for t in (1,39)];out=[];before=0
    for t,n in sorted(dist.items()):
        out.extend(float(t) for k in cut if before<k<=before+n);before+=n
    need(len(out)==2,'ranks');return sizes,out

def check_boot(b,h):
    need(set(b)==set(h)=={'all','common'},'sampling populations')
    for name,nt,largest,keys in [('all',5213,436,{'add'}),('common',4232,368,{'add','residual'})]:
        x=b[name];need(x['draws']==d.DRAWS and x['rng']==cfg.SEEDS[name] and x['components']==nt and x['largest']==largest and set(x['intervals'])==set(h[name])==keys,'group design')
        prev=None
        for key in sorted(keys):
            need(set(x['intervals'][key])==set(h[name][key])==set(VIEWS),'paired views')
            for v in VIEWS:
                bins,ends=exact(h[name][key][v],d.DRAWS);need(ends==x['intervals'][key][v],'exact interval')
                need((prev is None or prev==bins) and nt<=min(bins)==x['roots_min'] and max(bins)==x['roots_max']<=nt*largest and sum(n*t for n,t in bins.items())==x['roots_sum'],'shared root denominator');prev=bins

def rows(r,s):
    lines=[]
    def score(z):return f"{z['correct']:,} ({z['accuracy']*100:.3f}%)"
    def limits(scope,key,v):
        lo,hi=r['bootstrap'][scope]['intervals'][key][v];return f'[{100*lo:+.3f}, {100*hi:+.3f}]'
    for v in VIEWS:
        x=r['full']['all'][v];lines.append(f"| {v.title()} | {score(x['historical'])} | {score(x['grouped'])} | {x['fixed']} / {x['lost']} | {x['net']:+d} | {x['delta']*100:+.3f} | {limits('all','add',v)} |")
        lines.append(f"| {v.title()} | {x['historical']['ce']:.5f} | {x['grouped']['ce']:.5f} | {x['loss_delta']:+.5f} | {r['won_blocks'][v]}/5 |")
        t=r['common']['all'][v];a=t['add'];w=t['residual'];lines.append(f"| {v.title()} | {w['historical']['correct']:,} | {a['historical']['correct']:,} | {a['grouped']['correct']:,} | {a['net']:+d} | {r['recovered_fraction'][v]*100:.2f}% | {w['net']:+d} |")
        for kind,label in [('add','Restored − grouped'),('residual','Restored − purged')]:
            z=t[kind];lines.append(f"| {v.title()} | {label} | {z['fixed']} / {z['lost']} | {100*z['delta']:+.3f} | {limits('common',kind,v)} | {z['loss_delta']:+.5f} |")
    for k in BLOCKS:
        q=s['blocks'][k];p=r['balances'][k];lines.append(f"| {k} | {q['queries']:,} | {q['added']:,} | {p['added_positive']:,} | {q['fit']:,} | {p['fit_positive']:,} |")
        for v in VIEWS:
            z=r['full'][k][v];lines.append(f"| {k} | {v.title()} | {z['historical']['correct']:,} | {z['grouped']['correct']:,} | {z['fixed']} / {z['lost']} | {z['net']:+d} | {z['delta']*100:+.3f} | {z['loss_delta']:+.5f} |")
    return lines
FREEZE='a4818b6a3f5252d4de77d1bf6dd86a0c27d4d4ff1ba59f133da0d78bd0751951'
REPORT='b21545fc3e287668c04af8c9a7bee7c70859c405cab39eb839e6f7b526992f31'

def inputs():
    s=load(HERE/'protocol.json',PROTOCOL);pin(HERE/'verify_design.py',s['source']['verify_design.py']);pin(HERE/'check_plan.py',s['source']['check_plan.py']);f=load(HERE/'freeze.json',FREEZE);r=load(HERE/'results.json',REPORT);return s,f,r,load(HERE/'analysis-start.json',r['analysis']),load(HERE/'frequencies.json',r['distribution'])

def checks(s,f,r,a,h,refs=None):
    cfg.validate(s,refs);check_freeze(f,s);need(a['protocol']==r['protocol']==PROTOCOL and a['freeze']==r['freeze']==FREEZE and a['grouped']==cfg.JOINT and a['earlier']==d.FROZEN,'analysis link')
    x=r['audit'];need(x['restored_pairs']==x['grouped_pairs']==2*ROOTS and x['purged_pairs']==2*N and x['checked_populations']==2 and x['draws_per_population']==d.DRAWS and x['scales']==20,'accounting')
    verify_panels(r,s,refs);check_boot(r['bootstrap'],h)

def run(prefit=None,grouped=None,structural=None,lexical=None,membership=None):
    refs=cfg.references(grouped,structural,lexical,membership);s,f,r,a,h=inputs();checks(s,f,r,a,h,refs)
    if prefit:need(pin(prefit/'protocol.json',PROTOCOL).read_bytes()==(HERE/'protocol.json').read_bytes() and cfg.run(root=prefit)==s,'pre-fit linkage')
    lines=(HERE/'README.md').read_text().splitlines();numerical=rows(r,s);need(len(set(numerical))==len(numerical)==25 and all(lines.count(z)==1 for z in numerical),'displayed numerical rows')
    print('Checked all 10 cells, 25 table rows, two populations and six paired distributions.')
    if refs:print('Grouped outcomes, PR72 split, PR63 purged controls and component membership match.')
    for v in VIEWS:
        t=r['full']['all'][v];a=r['common']['all'][v];print(v,'all 6047: net',t['net'],'pp',round(100*t['delta'],4),'common 4872: net',a['add']['net'],'residual',a['residual']['net'])
    print('Recovered at least half of prior ratio point deficit:',r['half_ratio']);return r
if __name__=='__main__':
    u=cfg.parser();u.add_argument('--prefit',type=Path);run(**vars(u.parse_args()))
