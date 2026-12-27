"""Check public structure and accounting, without access to any individual input."""
from pathlib import Path
import json,math,hashlib,argparse
import graph_tools as g
from graph_tools import need,choose2
ROOT=Path(__file__).resolve().parent
PLAN='e05629c8f719a99c43e5c1140e6119acfcecfc782f80b9ff2452f5838e972c01'
ROSTER='154cb7c81b98e2a8c12b5247634be71f0e8f682d56eb9bf40594d81c3e645df1'
MEMBERS='b9b794fbabab272b1ab623275e972116566a92c91e4e643420cfe0c7bc54ef76'
TOOLS='2d8c4c012752dd64043a048d86c5d21711d9bdedcba59bc8eabf4d4eaa0550d2'
HELPER='c2e8b111119bf97aa43bd7f8b8dc8b3a6bbbb7f7050a15f8066ac3f82e67db80'
ANCHORS='5592050c3e590299916ac89121566379fb2d2d6f060bf913e4b68f655a517892'

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def load(p,t):need(sha(p)==t,'file: '+p.name);return json.loads(p.read_bytes())
def tag(h):return type(h) is str and len(h)==64 and set(h)<=set('0123456789abcdef')
def counts(v):return all(type(x) is int and x>=0 for x in v)

def public_inputs(rosters,membership,components):
    a=load(rosters,ROSTER)['remaining_folds'];b=load(membership,MEMBERS)['folds'];need(sha(components)==TOOLS,'PR64 source')
    need([x['fold'] for x in a]==[1,2,3,4] and set(b)==set('1234'),'participating folds');return a,b


def check_profile(p,n):
    hist={int(n):k for n,k in p['components_by_root_count'].items()};q=p['root_sharing'];need(set(q)=={'alone','other_only','same_only','both'} and counts(q.values()),'sharing categories')
    need(p['roots']==n==sum(q.values())==sum(k*m for k,m in hist.items()) and min(hist)>0 and min(hist.values())>0,'profile size')
    need(sum(hist.values())==p['root_components']==p['multi_root_components']+p['single_root_components'] and max(hist)==p['max_roots']<=p['max_component_rows'],'component count')
    need(p['single_root_components']==hist.get(1,0)==q['alone'] and p['cross_roots']==q['other_only']+q['both'] and p['cross_components']<=p['multi_root_components'] and 2*p['cross_components']<=p['cross_roots'],'component sharing')
    need(p['within_pairs']+p['between_pairs']==sum(choose2(k)*m for k,m in hist.items()) and 2*p['within_pairs']>=q['same_only']+q['both'] and 2*p['between_pairs']>=p['cross_roots'],'root pairs')

def check_history(z,k,parent=None,receipt=None):
    n=z['queries'];fit=z['fit'];drop=z['purged_nonroots'];bins=z['classification'];ind=z['induced'];edges=z['direct_edge_counts'];h={int(d):m for d,m in z['full_distance_hist'].items()}
    need(z['fold']==k and n==[1244,1205,1209,1214][k-1] and fit==[56718,57225,56964,56863][k-1] and fit+n+drop==66210 and drop>=0,'historical membership')
    need(tag(z['query_hash']) and tag(z['fit_hash']) and tag(z['strict_fit_hash']),'membership commitment')
    need(set(bins)==set(g.KINDS) and counts(bins.values()) and sum(bins.values())==n,'query classification')
    need(set(edges)==set(g.TYPES) and counts(edges.values()) and sum(edges.values())==z['direct_edges'] and edges['query_contains_nonroot']==0,'direct edges')
    need(0<=bins['direct']<=z['direct_edges'] and 0<=z['distinct_fit_neighbors']<=z['direct_edges'] and (z['direct_edges']==0)==(bins['direct']==0),'adjacency counts')
    need(all(d>0 and t>0 for d,t in h.items()) and h.get(1,0)==bins['direct'] and sum(h.values())==n-bins['separate'],'distances')
    need(0<=z['removed_two_edges']<=min(bins['removed_bridge'],h.get(2,0)) and z['removed_two_edges']>=h.get(2,0)-bins['via_queries'],'removed witness')
    need(0<=z['shared_components']<=min(z['touched_components'],n-bins['separate']) and z['touched_components']<=n,'touched components')
    need(ind['rows']==fit and 0<=ind['singletons']<=ind['distinct_components']<=fit and 1<=ind['largest']<=fit and counts(ind.values()),'induced graph')
    nr=z['extra_drop_roots'];nw=z['extra_drop_nonroots'];need(counts([nr,nw]) and z['strict_fit']==fit-nr-nw and z['strict_fit_roots']==6047-n-nr and z['strict_fit']-z['strict_fit_roots']==60163-drop-nw and 0<=z['strict_fit_roots']<=z['strict_fit'] and z['strict_crossing_components']==0,'component exclusion')
    if parent is not None:
        need(parent['queries']==n and parent['fit']==fit and all(parent[f]==z[f]==receipt[f] for f in ('fit_hash','query_hash','queries','fit')),'parent rosters')
        need(set(ind)=={'rows','distinct_components','singletons','largest','contained_pairs','bag_links'} and all(parent['inner'][f]==v for f,v in ind.items()),'parent components')


def check_split(s,graph,profiles):
    b=s['blocks'];need(set(b)==set('01234') and tag(s['assignment']),'block IDs');roots=graph['roots'];n=graph['rows']
    for v in b.values():
        need(v['fit']==n-v['rows'] and v['fit_roots']==roots-v['queries'] and 0<=v['queries']<=v['rows'] and 0<=v['rootless_withheld']<=v['rows']-v['queries'] and 0<v['components']<=v['rows'],'block margins')
        need(tag(v['query_hash']) and tag(v['fit_hash']),'block digests')
    for key,expected in [('rows',n),('queries',roots),('components',graph['distinct_components']),('rootless_withheld',profiles['all']['rootless_rows'])]:need(sum(v[key] for v in b.values())==expected,'partition totals')
    need(len({v['query_hash'] for v in b.values()})==len({v['fit_hash'] for v in b.values()})==5,'unique blocks')
    passed=s['crossing_components']==s['crossing_edges']==0 and all(v['queries']>0 and v['fit']>0 and 95*roots<=500*v['queries']<=105*roots and 95*n<=500*v['rows']<=105*n for v in b.values())
    need(passed is s['structurally_feasible'],'feasibility')


def check_records(d,rosters=None,previous=None):
    need(d['name']=='whole_component_audit_v1' and d['plan']==PLAN and d['rosters']==ROSTER and d['membership']==MEMBERS and d['component_source']==TOOLS,'source locks')
    a=d['graph'];p=d['profiles'];need(a['rows']==66210==a['nonroots']+a['roots'] and a['roots']==6047,'full inventory')
    need(a['edges']==a['contained_pairs']+a['bag_clique_edges'] and 0<=a['bag_classes']<=a['bag_star_edges']<=a['bag_clique_edges'],'graph inventory')
    need(0<=a['singletons']<=a['distinct_components']<=a['rows'] and 1<=a['largest']<=a['rows'],'component sizes')
    for k,n in [('all',6047),('replication',4872)]:check_profile(p[k],n)
    need(p['all']['rootless_components']+p['all']['root_components']==a['distinct_components'] and p['all']['max_component_rows']<=a['largest'] and p['replication']['root_components']<=p['all']['root_components'],'component totals')
    need(set(d['history'])==set('1234'),'no pilot results')
    for k,v in d['history'].items():check_history(v,int(k),rosters[int(k)-1] if rosters else None,previous[k]['roster'] if previous else None)
    need(sum(v['touched_components'] for v in d['history'].values())>=p['replication']['root_components']+p['replication']['cross_components'],'shared component check')
    check_split(d['proposed'],a,p)

EVIDENCE='88bbefc23018352a0944485b7a9d9e6c05f7b5a3880e107df03825f99b0a5a52'

def totals(d):
    v=d['history'].values();s={k:sum(z[k] for z in v) for k in ('queries','fit','direct_edges','removed_two_edges','extra_drop_roots','extra_drop_nonroots','strict_fit','purged_nonroots')}
    for field,keys in [('classification',g.KINDS),('direct_edge_counts',g.TYPES)]:s[field]={k:sum(z[field][k] for z in v) for k in keys}
    s['additional_exclusions']=s['extra_drop_roots']+s['extra_drop_nonroots'];s['exclusion_fraction']=s['additional_exclusions']/s['fit']
    need(s['queries']==4872==sum(s['classification'].values()) and s['strict_fit']==s['fit']-s['additional_exclusions'],'pooled assignment counts')
    p=d['profiles']['replication'];s['linked_within_replication']=p['roots']-p['single_root_components'];s['pairs']=p['within_pairs']+p['between_pairs'];s['largest_pair_count']=choose2(p['max_roots'])
    s['max_direct_decision_count']=2*s['classification']['direct'];return s


def table_rows(d):
    s=totals(d);rows=[]
    for k,t in zip(g.KINDS,['Direct fit neighbor','Via other omitted roots only','Removed bridge required','Separate full component']):
        val=s['classification'][k];rows.append(f"| {t} | {val:,} | {val/s['queries']:.3%} |")
    for j,q in d['history'].items():
        z=q['classification'];rows.append(f"| {j} | {q['queries']:,} | {z['direct']} | {z['via_queries']} | {z['removed_bridge']} | {q['removed_two_edges']} | {z['separate']:,} |")
    for j,q in d['history'].items():
        z=q['direct_edge_counts'];rows.append(f"| {j} | {z['query_contains_root']} | {z['root_contains_query']} | {z['nonroot_contains_query']} | {z['query_contains_nonroot']} | {z['equal_bag_root']+z['equal_bag_nonroot']} | {q['direct_edges']} |")
    for key,label in [('all','All training roots'),('replication','PR67 query roots')]:
        p=d['profiles'][key];rows.append(f"| {label} | {p['roots']:,} | {p['root_components']:,} | {p['single_root_components']:,} | {p['multi_root_components']} | {p['cross_components']} | {p['cross_roots']:,} | {p['max_roots']} |")
        rows.append(f"| {label} | {p['within_pairs']:,} | {p['between_pairs']:,} | {p['within_pairs']+p['between_pairs']:,} |")
    for j,q in d['history'].items():
        rows.append(f"| {j} | {q['fit']:,} | {q['extra_drop_roots']:,} | {q['extra_drop_nonroots']:,} | {q['strict_fit']:,} | {q['strict_fit_roots']:,} |")
    for j,q in d['proposed']['blocks'].items():
        rows.append(f"| {j} | {q['queries']:,} | {q['rows']:,} | {q['components']:,} | {q['rootless_withheld']:,} | {q['fit']:,} | {q['fit_roots']:,} |")
    return rows


def run(rosters=None,membership=None,components=None):
    need(sha(ROOT/'PLAN.md')==PLAN,'plan commitment');d=load(ROOT/'aggregate.json',EVIDENCE)
    need(set(d['source'])=={'graph_tools.py','census.py','test_operator.py'} and all(sha(ROOT/key)==digest for key,digest in d['source'].items()),'measurement sources')
    need(len({f is None for f in (rosters,membership,components)})==1,'supply all external inputs together')
    a,b=public_inputs(rosters,membership,components) if rosters else (None,None)
    check_records(d,a,b);rows=table_rows(d);text=(ROOT/'README.md').read_text().splitlines()
    need(len(set(rows))==len(rows)==25 and all(text.count(row)==1 for row in rows),'displayed rows')
    t=totals(d);need(json.loads((ROOT/'totals.json').read_bytes())==t,'pooled file');z=d['proposed']
    print('Checked 66,210 inputs and all 25 numerical rows from the aggregate commitments.')
    if a:print('PR64 source, PR66 roster and pair-audit commitments agree; four historical query orders, fit sets and induced graph counts match.')
    print('Structural categories:',t['classification']);print('Additional exclusions:',t['additional_exclusions'],'of',t['fit'],'fit incidences')
    print('Proposed blocks:',[(v['queries'],v['rows']) for v in z['blocks'].values()],'feasible:',z['structurally_feasible'],'crossing components:',z['crossing_components'],'edges:',z['crossing_edges'])
    return d,t

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('rosters','membership','components'):p.add_argument('--'+k,type=Path)
    run(**vars(p.parse_args()))
