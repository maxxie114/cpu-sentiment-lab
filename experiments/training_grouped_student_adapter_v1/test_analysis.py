"""Invented evaluation inputs, including a full-shape 36,282-decision workload."""
import math,copy,unittest,hashlib,json,sys,time
import numpy as np
import analysis as a,independent as b,contracts as c

def fake(full=False):
    lens=c.QUERIES if full else [6,4,4,4,4];models={k:c.digest(['fictitious',k]) for k in c.names()};mark='fixture-only';records={};held={};groups=[];n=0;next_group=0
    for k,size in enumerate(lens):
        ix=list(range(n,n+size));n+=size;y=[int((i*79+13)%7<3) for i in ix];held[k]=(ix,[],y)
        if k==0:sizes=([436]+[1]*(size-436)) if full else [3,1,1,1]
        elif k==1 and full:sizes=[2]*399+[1]*(size-798)
        else:sizes=[1]*size
        for m in sizes:groups.extend([next_group]*m);next_group+=1
        for seed in c.SEEDS:
            for j,v in enumerate(c.MODES):
                arm=f'{k}-{seed}-{v}';z=[[0.,float(((i*(j+3)+seed)%23-11)/3)] for i in ix];pred=[int(x[1]>0) for x in z];cost=math.fsum(math.log1p(math.exp((1-2*t)*x[1])) for t,x in zip(y,z))/size
                records[arm]=dict(arm=arm,indices=c.tag(ix),model=models[arm],marker=mark,n=size,predictions=pred,logits=z,correct=sum(int(x==t) for x,t in zip(y,pred)),cross_entropy=cost)
    return records,held,groups,models,mark

def scaled_test():
    start=time.monotonic();inputs=fake(True);x=a.evaluate(*inputs);y=b.evaluate(*inputs);b.agree(x,y);comp=x['component'];c.check((x['decisions'],comp['groups'],comp['largest'],comp['draws'])==(36282,5213,436,20000),'synthetic full shape');c.check(x['pooled']['decisions_per_policy']==12094,'panel size')
    return dict(artificial_only=True,decisions=x['decisions'],groups=comp['groups'],largest=comp['largest'],paired_draws=comp['draws'],draw_totals_agree=comp['draw_digest']==y['component']['draw_digest'],omissions_per_control=comp['groups'],seconds=time.monotonic()-start)

class Paired(unittest.TestCase):
    def setUp(self):self.data=fake();self.row=self.data[0]['1-601-aligned']
    def reject(self):
        for op in (a.evaluate,b.evaluate):
            with self.assertRaises(ValueError):op(*self.data,draws=83)
    def test_match(self):
        x=a.evaluate(*self.data,draws=203);y=b.evaluate(*self.data,draws=203);b.agree(x,y);self.assertEqual(x['decisions'],132)
    def test_reordered_query(self):self.data[1][1][0].reverse();self.reject()
    def test_wrong_arm(self):self.row['arm']='old';self.reject()
    def test_wrong_model(self):self.row['model']='old';self.reject()
    def test_marker(self):self.row['marker']='other';self.reject()
    def test_missing_endpoint(self):self.data[0].pop('4-607-rotated');self.reject()
    def test_duplicated_response(self):self.row['predictions'].append(1);self.reject()
    def test_boolean(self):self.row['predictions'][0]=True;self.reject()
    def test_label(self):self.data[1][1][2][0]=2;self.reject()
    def test_float(self):self.row['logits'][0][1]=math.inf;self.reject()
    def test_positive_tie(self):self.row['logits'][1]=[0.,0.];self.row['predictions'][1]=1;self.reject()
    def test_count(self):self.row['correct']+=1;self.reject()
    def test_loss(self):self.row['cross_entropy']+=.01;self.reject()
    def test_group_split(self):self.data[2][6]=self.data[2][0];self.reject()
    def test_repeated_largest(self):
        groups=self.data[2];groups[3:6]=[1,1,1];lookup={g:i for i,g in enumerate(sorted(set(groups)))};groups[:]=[lookup[g] for g in groups];self.reject()
    def test_variable_denominator(self):
        z=[[1,1,2,1],[2,-1,0,1],[5,2,5,3]];x=a.grouped(np.asarray(z),417,81);y=b.grouped(z,417,81);b.agree(x,y);self.assertNotEqual(x['root_min'],x['root_max']);self.assertEqual(x['omissions']['aligned_minus_uniform']['without_largest_delta'],2/6)
    def test_sample_ranks(self):self.assertEqual(b.exact_interval([-1]+[1]*38+[3],[1]+[4]*38+[2]),[-.5,.125])
    def test_two_votes(self):self.assertEqual(b.exact_interval([1,2],[2,4]),[.25,.25])
    def test_no_nonpositive_den(self):
        with self.assertRaisesRegex(ValueError,'roots'):b.exact_interval([0],[0])
    def test_compare_corrupt_draw(self):
        x=a.evaluate(*self.data,draws=49);y=copy.deepcopy(x);y['component']['draw_digest']='x'
        with self.assertRaisesRegex(ValueError,'exact'):b.agree(x,y)
    def test_bad_loss_match(self):
        with self.assertRaisesRegex(ValueError,'floating'):b.agree({'x':.1},{'x':.10001})
    def test_zero_net_integer(self):
        h=np.ones((7,2,3),dtype='i8');t=a.panel(h,np.zeros_like(h,dtype=float));self.assertEqual(t['contrasts']['aligned_minus_uniform']['net'],0)
    def test_gates(self):
        z={m:dict(net=121,by_start=[61,60],by_block=[30,30,30,31,0],ce_change=0.) for m in c.MODES[1:]};self.assertTrue(c.advancement(z));z['uniform'].update(net=120,by_start=[60,60],by_block=[30,30,30,30,0]);self.assertFalse(c.advancement(z))
    def test_loss_gate(self):
        x=a.evaluate(*self.data,draws=43);z=x['pooled'];z['contrasts']['aligned_minus_rotated']['ce_change']=.01;self.assertFalse(a.decision(z,x['blocks'])['controls']['rotated']['no_worse_loss'])

if __name__=='__main__':print(json.dumps(scaled_test(),sort_keys=True))
