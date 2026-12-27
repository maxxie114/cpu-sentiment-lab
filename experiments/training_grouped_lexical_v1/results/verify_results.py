"""Offline aggregate checks with optional original public references. No training library."""
import math,argparse,json
from fractions import Fraction
from collections import Counter
from pathlib import Path
import verify_design as d
from verify_design import HERE,need,pin,load,sha,near,OLD,BLOCKS,VIEWS,ROOTS,FIT,N,DRAWS,G
PROTOCOL='a0c6eb12f2a1ba9a08f5ff7cd9b64e2853ab36a8f004853696f7eef274f4a611'
PACKAGE='226267f9cfd7e92082e34c2ec562748cce7ed79274f13e562e37528eec395bb7'

def count(v,n):return type(v) is int and 0<=v<=n

def freeze_checks(f,s):
    need(f['protocol']==PROTOCOL and f['package']==PACKAGE and set(f['ledger'])==set(f['records'])==set(s['cells']),'freeze inventory')
    tags=[]
    for key,r in f['records'].items():
        k,v=key.split('-');b=s['split']['blocks'][k];need(r['block']==k and r['method']==v and r['protocol']==PROTOCOL and all(r[t]==b[t] for t in ('fit_hash','query_hash')) and r['n']==b['queries'] and r['n_fit']==FIT,'frozen block')
        need(r['width']>0 and count(r['empty'],r['n']) and r['unknown']>=0 and all(d.valid(r[x]) for x in ('score','check','vocab','scale')) and d.valid(f['ledger'][key]),'solver receipts');tags.extend([r['score'],r['check']])
        a=r['numerics'];grad=a['newton']['gradient'];need(0<=grad<1e-7 and 0<=a['max_margin_gap']<1e-4 and a['min_abs_margin']>a['margin_bound']>=0 and near(a['margin_bound'],math.sqrt(2)*grad/.25) and abs(a['lbfgs']['objective']-a['newton']['objective'])<1e-6,'solver checks')
        need(r['cpu_s']>0 and r['elapsed_s']>0 and 0<r['peak_mib']<=4096,'resource records')
    need(len(set(tags))==20,'distinct margin arrays')
    for k in BLOCKS:
        a,b=[f['records'][k+'-'+v] for v in VIEWS];need(all(a[t]==b[t] for t in ('width','unknown','empty','vocab')) and a['scale']!=b['scale'],'matched features')

def metric(z,n):
    need(z['n']==n and count(z['correct'],n) and z['accuracy']==z['correct']/n,'accuracy')
    need(0<=z['ce']<math.inf and near(z['loss_sum'],n*z['ce']) and z['loss_sum']+1e-8>=(n-z['correct'])*math.log(2),'loss')

def combine(total,parts):
    need(sum(z['n'] for z in parts)==total['n'] and sum(z['correct'] for z in parts)==total['correct'] and near(math.fsum(z['loss_sum'] for z in parts),total['loss_sum']),'recombination')

def switched(t,n):
    a,b=t['grouped'],t['historical'];metric(a,n);metric(b,n);x,y=a['correct'],b['correct']
    need(count(t['fixed'],min(x,n-y)) and count(t['lost'],min(y,n-x)) and t['net']==t['fixed']-t['lost']==x-y and t['delta']==t['net']/n and near(t['loss_delta'],a['ce']-b['ce']),'paired change')

def paired_checks(r,s,refs=None):
    z=r['paired'];cross=r['intersections'];q=r['blocks'];need(set(q)==set(BLOCKS) and set(z)==set(cross)==set(OLD)|{'all'} and set(r['all_grouped'])==set(VIEWS),'block inventory')
    positives=sum(b['query_positive'] for b in q.values());total_y=sum(b['fit_positive'] for b in q.values());need(total_y%4==0 and positives<=total_y//4<=positives+d.ROWS-ROOTS,'fit prevalence')
    for k,b in q.items():
        n=s['split']['blocks'][k]['queries'];need(count(b['fit_positive'],FIT) and count(b['query_positive'],n) and count(total_y//4-b['fit_positive']-b['query_positive'],d.ROWS-FIT-n),'class margins')
        need(set(b['methods'])==set(VIEWS),'method inventory')
        for v in VIEWS:metric(b['methods'][v],n)
    for k in (*OLD,'all'):
        n=N if k=='all' else s['comparators'][k]['queries'];need(set(cross[k])==set(BLOCKS) and sum(cross[k].values())==n and all(count(x,n) for x in cross[k].values()),'intersection counts');need(set(z[k])==set(VIEWS),'comparators')
        for v in VIEWS:
            t=z[k][v];switched(t,n)
            if refs and k in OLD:
                prev=refs[4][int(k)]['methods'][v];need(all(t['historical'][x]==prev[x] for x in ('n','correct','accuracy')) and near(t['historical']['ce'],prev['ce']),'PR63 reference')
    for j in BLOCKS:need(sum(cross[k][j] for k in OLD)==cross['all'][j]<=s['split']['blocks'][j]['queries'],'intersection totals')
    for v in VIEWS:
        pooled=r['all_grouped'][v];metric(pooled,ROOTS);combine(pooled,[q[k]['methods'][v] for k in BLOCKS]);a=z['all'][v]
        for name in ('grouped','historical'):combine(a[name],[z[k][v][name] for k in OLD])
        need(all(sum(z[k][v][name] for k in OLD)==a[name] for name in ('fixed','lost','net')),'paired sums')
        need(count(pooled['correct']-a['grouped']['correct'],ROOTS-N) and pooled['loss_sum']>=a['grouped']['loss_sum'],'common subset')
    need(r['primary']==s['primary']=='ratio_grouped_minus_purged' and r['material_drop'] is (z['all']['ratio']['net']<=-49),'planning criterion')

def exact(hist,draws):
    den=Counter();values=Counter()
    for text,n in hist.items():
        size,net=map(int,text.split(':'));need(type(n) is int and n>0 and size>0 and abs(net)<=size and text==f'{size}:{net}','empirical cells')
        den[size]+=n;values[Fraction(net,size)]+=n
    need(sum(den.values())==draws,'draw count');ranks=[(draws*m+39)//40 for m in (1,39)];pos=0;out=[]
    for v,n in sorted(values.items()):
        out.extend(float(v) for t in ranks if pos<t<=pos+n);pos+=n
    need(len(out)==2,'quantile ranks');return den,out

def bootstrap_checks(b,freq):
    need(b['draws']==DRAWS and b['rng']==d.RNG and set(b['intervals'])==set(freq)==set(VIEWS),'sampling design');old=None
    for v in VIEWS:
        den,lim=exact(freq[v],DRAWS);need(lim==b['intervals'][v],'exact component limits');need((old is None or old==den) and G<=min(den)==b['roots_min'] and max(den)==b['roots_max']<=368*G and sum(k*n for k,n in den.items())==b['roots_sum'],'root denominators');old=den

def table_rows(r):
    rows=[]
    def pair(z):return f"{z['correct']:,}/{z['n']:,} ({100*z['accuracy']:.3f}%)"
    for v in VIEWS:
        a=r['paired']['all'][v];lo,hi=r['bootstrap']['intervals'][v]
        rows.append(f"| {v.title()} | {pair(a['historical'])} | {pair(a['grouped'])} | {a['fixed']} / {a['lost']} | {a['net']:+d} | {100*a['delta']:+.3f} | [{100*lo:+.3f}, {100*hi:+.3f}] |")
        rows.append(f"| {v.title()} | {a['historical']['ce']:.5f} | {a['grouped']['ce']:.5f} | {a['loss_delta']:+.5f} |")
    for k in (*OLD,'all'):
        name='Total' if k=='all' else k;z=r['paired'][k];cells=[f"{z[v]['net']:+d} ({z[v]['delta']*100:+.3f})" for v in VIEWS];rows.append(f"| {name} | {z['ratio']['grouped']['n']:,} | {cells[0]} | {cells[1]} |")
        rows.append(f"| {name} | "+' | '.join(f"{r['intersections'][k][j]:,}" for j in BLOCKS)+' |')
    for k in (*BLOCKS,'all'):
        name='Total' if k=='all' else k;z=r['all_grouped'] if k=='all' else r['blocks'][k]['methods'];rows.append(f"| {name} | {pair(z['ratio'])} | {z['ratio']['ce']:.5f} | {pair(z['plain'])} | {z['plain']['ce']:.5f} |")
        if k!='all':
            a=r['blocks'][k];rows.append(f"| {k} | {a['fit_positive']:,} | {100*a['fit_positive']/FIT:.2f}% | {a['query_positive']:,} | {100*a['query_positive']/z['ratio']['n']:.2f}% |")
    return rows

FREEZE='d85909bfc2b8024b4a4aa1615cb2a2a688fd6e322820a7dac65e5fe572e6efd7'
REPORT='7d83fe4d439d18d4c7249392737349232bb40e60d66de1defabc4fbcacce9a09'

def checks(s,f,r,start,freq,refs=None):
    d.validate(s,refs);freeze_checks(f,s);need(start['protocol']==r['protocol']==PROTOCOL and start['freeze']==r['freeze']==FREEZE and start['earlier']==d.FROZEN,'comparison marker')
    a=r['audit'];need(a['new_solver_pairs']==2*ROOTS and a['old_solver_pairs']==2*N and a['represented']==G and a['checked_draws']==DRAWS and a['checked_scales']==10,'audit population')
    paired_checks(r,s,refs);bootstrap_checks(r['bootstrap'],freq)

def inputs():
    s=load(HERE/'protocol.json',PROTOCOL);pin(HERE/'verify_design.py',s['source']['verify_design.py']);f=load(HERE/'freeze.json',FREEZE);r=load(HERE/'results.json',REPORT);return s,f,r,load(HERE/'analysis-start.json',r['analysis']),load(HERE/'frequencies.json',r['distribution'])

def run(prefit=None,lexical=None,structural=None,membership=None):
    need(len({p is None for p in (lexical,structural,membership)})==1,'all parents together');refs=d.parents(lexical,structural,membership) if lexical else None
    s,f,r,start,freq=inputs();checks(s,f,r,start,freq,refs)
    if prefit:need(pin(prefit/'protocol.json',PROTOCOL).read_bytes()==(HERE/'protocol.json').read_bytes() and d.run(root=prefit)==s,'source link')
    rows=table_rows(r);lines=(HERE/'README.md').read_text().splitlines();need(len(set(rows))==len(rows)==25 and all(lines.count(z)==1 for z in rows),'tables')
    print('Verified 10 cells, 20 new array commitments, two empirical distributions and 25 numerical rows.')
    if refs:print('PR63 historical purged counts and losses, PR72 partition, and the component membership receipt agree.')
    for v in VIEWS:
        t=r['paired']['all'][v];print(v,'net',t['net'],'on',N,'delta pp',round(100*t['delta'],4),'component interval pp',[round(100*z,4) for z in r['bootstrap']['intervals'][v]])
    print('Primary material-drop flag:',r['material_drop'],'(training-only sparse comparison)');return r
if __name__=='__main__':
    u=argparse.ArgumentParser()
    for k in ('prefit','lexical','structural','membership'):u.add_argument('--'+k,type=Path)
    run(**vars(u.parse_args()))
