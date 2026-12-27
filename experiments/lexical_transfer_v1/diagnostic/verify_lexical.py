"""Standard-library public check. Optional comparison to published freeze records."""
from pathlib import Path
import argparse,json,math,hashlib,statistics
BASE=Path(__file__).resolve().parent
PIN='52726e3baf957d58324a7055b96680f3bee30d004b21d646f3bb5be2fc29a128'
def need(b,why):
    if not b:raise ValueError(why)
def h(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_bytes())
def verify(r,q):
    need(q['report']==PIN and q['non_special_rows']==6*(30522-104) and q['endpoint_reductions']==90 and 0<=q['max_abs_error']<1e-6,'cross-check')
    groups=r['inventory'];need(r['rows']==66215 and set(groups)=={'absent','1-3','4-100','101+'} and groups['absent']==dict(types=18873,occurrences=0),'roster')
    need(sum(v['types'] for v in groups.values())==30418 and sum(v['occurrences'] for v in groups.values())==745920,'counts')
    nn=r['single_piece'];a,b=nn['table'];n=sum(a+b);hit=a[0]+b[1]
    need([a,b]==q['neighbour_table'] and hit==nn['same'] and n==nn['n']==1804 and nn['agreement']==hit/n and nn['uniform_other']==sum(u*(u-1) for u in (sum(a),sum(b)))/(n*(n-1)),'neighbours')
    need(set(r['arms'])=={str(s)+'-'+m for s in (503,509,521) for m in ('context','replay')},'arms')
    for s in (503,509,521):
        x,y=[r['arms'][str(s)+'-'+n] for n in ('replay','context')]
        for key in ['initial','rates','trace']:need(x[key]==y[key],'pair')
        for z in (x,y):
            need(set(z['alignment'])==set(z['snapshots'])==set(map(str,(230,690,1380,2760,4830,5082))),'time points')
            for band in z['alignment'].values():
                need(set(band)==set(groups),'strata')
                for k,v in band.items():
                    need(-1<=v['cosine']<=1 and -1<=v['rotated']<=1 and math.isfinite(v['norm']) and v['norm']>0,'geometry')
                    need(v['by_position'] is None if k=='absent' else -1<=v['by_position']<=1,'position')
            need([i['n'] for i in z['passes']]==[690]*7+[63]*4,'lengths');n=0
            for row in z['passes']:
                n+=row['n'];need(n==row['step'] and 0<=row['above_one']<=row['n'] and 0<row['mean_clip_factor']<=1,'pass')
    print('36 snapshot summaries; 30,492 update diagnostics; single-piece same-label relations',hit,'of',nn['n'])
    for method in ('replay','context'):
        v=[r['arms'][str(i)+'-'+method] for i in (503,509,521)]
        print(method,'expansion above 1:',sum(p['above_one'] for t in v for p in t['passes'][:7]),'/14490, roots:',sum(p['above_one'] for t in v for p in t['passes'][7:]),'/756')
        for step in ('230','690','1380','2760','4830','5082'):
            val=statistics.mean(sum(f['occurrences']*t['alignment'][step][k]['by_position'] for k,f in groups.items() if f['occurrences'])/745920 for t in v)
            print(' ',step,'occurrence-weighted cosine',round(val,6))

def main():
    p=argparse.ArgumentParser();p.add_argument('--replay-freeze',type=Path);p.add_argument('--context-freeze',type=Path);a=p.parse_args()
    f=BASE/'diagnostic.json';need(h(f)==PIN,'diagnostic digest');r=read(f);verify(r,read(BASE/'independent.json'))
    for m,f in [('replay',a.replay_freeze),('context',a.context_freeze)]:
        if f is None:continue
        need(h(f)==r['locks'][m][1],'freeze');fr=read(f)
        for seed in [503,509,521]:
            tag=str(seed)+'-'+m;need(all(r['arms'][tag][k]==fr['arms'][tag][k] for k in ('initial','history','trace')),'arm identity')
        print('Linked all three',m,'histories to the earlier freeze.')
if __name__=='__main__':main()
