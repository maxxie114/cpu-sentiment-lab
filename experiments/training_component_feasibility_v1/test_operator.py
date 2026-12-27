"""Small artificial edge cases for the numerical operator; no original data or training."""
import unittest,random
from collections import defaultdict
import census as c
import graph_tools as g

class Synthetic:
    @staticmethod
    def relations(rows):
        out=set();groups=defaultdict(list)
        for i,row in enumerate(rows):
            groups[tuple(sorted(row))].append(i)
            if len(row)<4:continue
            for j,w in enumerate(rows):
                if i!=j and any(w[b:b+len(row)]==row for b in range(len(w)-len(row)+1)):out.add((i,j))
        return out,{(v[0],k) for v in groups.values() for k in v[1:]}
    check_edges=relations
    @staticmethod
    def groups(n,edges):return g.partitions(g.adjacent(n,edges),range(n))

class Operator(unittest.TestCase):
    def test_enumeration(self):
        short=(1,2,3);word=short+(4,);a,b,z,adj,p=c.complete([short,word,word*2,word[::-1]],Synthetic)
        self.assertEqual(a,{(1,2)});self.assertEqual(b,{(1,3)});self.assertEqual(p,[[0],[1,2,3]])
    def test_star_loss(self):
        x=[(1,2,3),(2,3,1),(3,1,2),(4,)];a,b,z,adj,p=c.complete(x,Synthetic)
        self.assertEqual(len(b),3);self.assertEqual(c.induced({1,2,3},adj,a,z,Synthetic),dict(rows=3,distinct_components=2,largest=2,singletons=1,contained_pairs=0,bag_links=1))
    def test_no_edges(self):self.assertEqual(c.sparse_parts(3,set()),[[0],[1],[2]])
    def test_duplicate(self):
        with self.assertRaisesRegex(ValueError,'duplicate'):c.complete([(1,),(1,)],Synthetic)
    def test_different_edges(self):
        class Other(Synthetic):
            @staticmethod
            def check_edges(rows):return set(),set()
        with self.assertRaisesRegex(ValueError,'trie'):c.complete([(1,2,3,4),(1,2,3,4,5)],Other)
    def test_mixed_order(self):
        gen=random.Random(2026)
        for n in (12,35,102,459):
            for root_count in (7,n//2,n):
                ids=list(range(n));gen.shuffle(ids);parts=[]
                while ids:
                    span=gen.randrange(1,6);parts.append(ids[:span]);ids=ids[span:]
                x=g.assign(parts,root_count,n);y=c.independent_order(parts[::-1],root_count,n);self.assertEqual(x,y)
    def test_empty_arms(self):
        parts=[list(range(15))];self.assertEqual(g.assign(parts,10,15),c.independent_order(parts,10,15));self.assertFalse(g.split_summary([0]*15,parts,10,set(),set())['structurally_feasible'])
    def test_multiset_repeats(self):
        a,b,z,adj,p=c.complete([(1,1,2),(2,2,1),(1,2,1)],Synthetic);self.assertEqual(b,{(0,2)})
    def test_sparse_disjoint(self):
        edges={(1,3),(0,2),(2,4),(1,5)};self.assertEqual(c.sparse_parts(7,edges),[[0,2,4],[1,3,5],[6]])
