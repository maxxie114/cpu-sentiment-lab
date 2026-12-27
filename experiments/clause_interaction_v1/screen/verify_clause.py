"""Aggregate-only public verifier. No input texts, responses or network needed."""
import math,hashlib,json
from pathlib import Path
BASE=Path(__file__).resolve().parent
PROTOCOL='21c75f111dca16ae0a0d107872da2ffef4985bb884b18c3534d79e35759f8a15'
AUDIT='0b78f192cc350a8ead84bbe9e737ccf182cccb37613334c3b791aeda1f9172ef'

def h(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_bytes())
def need(b,m):
    if not b:raise ValueError(m)

def verify(q):
    n=q['n'];need(n==1133,'pairs')
    for key in ['teacher','student']:
        m=q[key];b,a,i=[m[k] for k in ['but','although','interaction']]
        for t in (b,a,i):
            need(all(type(t[v]) is int and t[v]>=0 for v in ['positive','negative','zero']) and sum(t[v] for v in ['positive','negative','zero'])==n,'counts')
            need(-1<=t['mean']<=1 and -1<=t['median']<=1 and 0<=t['sd']<=1,'ranges')
        need(abs((b['mean']-a['mean'])/2-i['mean'])<1e-12,'interaction')
        need(max(0,b['positive']+a['negative']-n)<=m['both_expected']<=min(b['positive'],a['negative'],i['positive']),'joint constraints')
        need(all(0<=m[z+'_reversals']<=n for z in ('but','although')),'hard flips')
    t=q['teacher']['interaction'];s=q['student']['interaction'];c=q['contrast'];diff=t['mean']-s['mean']
    need(abs(diff-c['mean'])<1e-12 and abs(diff)<=c['mean_abs_difference']+1e-12 and 0<=c['teacher_greater']<=n and 0<=c['same_strict_sign']<=n,'gap')
    signs=dict(teacher_mean=t['mean']>=.1,teacher_positive=t['positive']/n>=.7,headroom=diff>=.05)
    need(q['criteria']==signs and q['eligible'] is all(signs.values()),'gate')

def main():
    loc=lambda k:BASE/(k+'.json');s,rc,r,a,b=[read(loc(k)) for k in ['protocol','receipt','report','audit','roster-audit']]
    need(PROTOCOL==h(loc('protocol'))==rc['protocol']==a['protocol']==r['protocol']==b['protocol'],'protocol')
    need(h(loc('audit'))==AUDIT and h(loc('receipt'))==a['receipt'] and h(loc('report'))==rc['report']==a['report'],'receipt')
    need(len(s['source'])==5 and all(h(BASE/k)==v for k,v in s['source'].items()),'sources');d=s['roster']
    need(d['training_digest']==b['training_digest'] and d['reserved_digest']==b['reserved_digest'] and d['source_count']==b['used_roots']==2834 and d['pairs']*4==b['unique_inputs']==5668,'rebuild')
    need(d['synthetic_labels']==d['overlap']==r['reserved_scored']==b['source_overlap']==0 and d['training_pairs']==1133 and d['reserved_pairs']==284,'exclusion')
    need(r['original_test_opened'] is s['original_test_opened'] is False and 0<sum(r['elapsed_by_model'].values())<=r['wall_s']<=s['cap_s']==450,'resources')
    need(a['logit_vectors']==9064 and a['scalar_response_pairs']==1133 and a['counts_match'] and a['largest_abs_summary_error']<=1e-12,'arithmetic')
    verify(r['summary']);need(a['gate'] is r['summary']['eligible'],'audit gate');print('Verified source pins, roster, 9,064 summarized responses and thresholds. Eligible for separate study:',a['gate'])
if __name__=='__main__':main()
